"""ESA Best Available Science v2 pipeline.

Stages (each resumable; per-document outputs are skipped if present):
  extract  PDF -> lines -> reference sections -> segmented entries   output/extract/<doc>.json
  parse    entries -> structured references (LLM or rules)           output/parsed/<doc>.jsonl
  resolve  unique references -> OpenAlex / Crossref identifiers       output/resolved.jsonl
  export   tidy tables + v1-compatible CSVs                           output/*.csv
  report   per-document failure / warning report with reasons        output/report/

Examples:
  python scripts/run_pipeline.py --stage extract --types SSA RCV
  python scripts/run_pipeline.py --stage parse --method rules
  python scripts/run_pipeline.py --stage all --only Pleurobema_rubrum_SSA0_07_01_2021
  python scripts/run_pipeline.py --stage extract --pdf-dir <folder> --doc-type GOLD
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from tqdm import tqdm  # noqa: E402

from esabib import intext, parse_rules  # noqa: E402
from esabib.taxonomy import add_taxonomy
from esabib.dwc import data_dictionary, to_dwc  # noqa: E402
from esabib.evaluate import norm  # noqa: E402

FNAME = re.compile(r"^(?P<sp>.+?)_(?P<type>SSA|RVW|RCV|CHD)(?P<idx>\d+)_\s*(?P<m>\d{1,2})_(?P<d>\d{1,2})_(?P<y>\d{4})")


def cfg_load(path):
    c = yaml.safe_load(open(path, encoding="utf-8"))
    c["_out"] = (ROOT / c.get("output_dir", "output")).resolve()
    return c


def doc_meta(pdf: Path, doc_type: str | None = None) -> dict:
    stem = pdf.name[:-4] if pdf.name.lower().endswith(".pdf") else pdf.stem
    m = FNAME.match(stem)
    meta = {"doc_id": stem, "pdf": str(pdf)}
    if m:
        meta.update(species=m["sp"].replace("_", " "), doc_type=m["type"], doc_index=int(m["idx"]),
                    doc_date=f"{m['y']}-{int(m['m']):02d}-{int(m['d']):02d}")
    else:
        meta.update(species=None, doc_type=doc_type, doc_index=None, doc_date=None)
    return meta


def list_docs(c, types, pdf_dir=None, only=None, doc_type=None):
    docs = []
    if pdf_dir:
        docs = [doc_meta(p, doc_type) for p in sorted(Path(pdf_dir).glob("*.pdf"))]
    else:
        root = Path(c["inputs"]["root"])
        for t, sub in c["inputs"]["doc_types"].items():
            if types and t not in types:
                continue
            docs += [doc_meta(p, t) for p in sorted((root / sub).glob("*.pdf"))]
        sup = supporting_dir(c)
        if sup.exists() and (not types or "CHD" in types or "DOCKET" in types):
            # <sup>/<docket>/<regsgov document>_<file>.{pdf,docx} from scripts/fetch_dockets.py
            files = sorted(p for p in sup.glob("*/*") if p.suffix.lower() in (".pdf", ".docx"))
            docs += [{**doc_meta(p, "DOCKET"), "supporting": True, "docket": p.parent.name} for p in files]
    if only:
        docs = [d for d in docs if any(o in d["doc_id"] for o in only)]
    return docs


LIST_TIERS = ("reference_list", "docket_reference_list", "docket_attachment")


def supporting_dir(c) -> Path:
    return ROOT / c["inputs"].get("supporting", "data/pdfs/CHD_supporting")  # absolute paths win


def _first_author_year(title: str):
    """'Longcore and Rich 2004' / 'Enge_etal_2006_biological...' / 'CDFW 2020 (NCCP Info)' -> (author, year)."""
    t = re.sub(r"[_]+", " ", str(title or "")).strip()
    y = re.search(r"(?<!\d)(1[6-9]\d\d|20[0-3]\d)(?=[a-z]?(?:\D|$)|\d{4}(?:\D|$))", t)
    a = re.search(r"(?<![\w'])([A-Z][\w'\-]*[A-Za-z])", t)
    return (a.group(1) if a else None), (y.group(0) if y else None)


def docket_links(c, docs) -> dict:
    """parent doc_id -> list of reference rows taken from its Regulations.gov docket(s).

    Two tiers:
      docket_reference_list  entries parsed from the docket's 'Literature Cited' file(s)
      docket_attachment      titles of per-reference attachments (one file per cited work)
    A docket can hold the lists of both the proposed and the final rule, so rows are
    de-duplicated per parent on ref_key."""
    sup, out = supporting_dir(c), c["_out"]
    dd = sup / "doc_dockets.csv"
    if not dd.exists():
        return {}
    links = pd.read_csv(dd)
    by_docket: dict[str, list] = {}
    for d in docs:
        if not d.get("supporting"):
            continue
        pp = out / "parsed" / f"{d['doc_id']}.jsonl"
        if pp.exists():
            for l in open(pp, encoding="utf-8"):
                r = json.loads(l)
                if r.get("tier") == "reference_list":
                    by_docket.setdefault(d["docket"], []).append(
                        {**r, "tier": "docket_reference_list", "source_doc": d["doc_id"]})
    at = sup / "docket_attachment_titles.csv"
    if at.exists():
        for r in pd.read_csv(at).itertuples():
            a, y = _first_author_year(r.attachment_title)
            by_docket.setdefault(r.docket, []).append(
                {"tier": "docket_attachment", "source_doc": r.document_id, "raw": r.attachment_title,
                 "first_author": a, "year": y, "ref_type": "docket_attachment_title", "parser": "attachment_title",
                 "url": r.url})
    searched = set()
    fl = sup / "docket_files.csv"
    if fl.exists():
        searched = set(pd.read_csv(fl).docket)
    res = {}
    for doc_id, g in links.groupby("doc_id"):
        rows, seen = [], set()
        for dk in g.docket:
            for r in by_docket.get(dk, []):
                k = ref_key(r)
                if k not in seen:
                    seen.add(k)
                    rows.append({**r, "docket": dk})
        if rows or any(dk in searched for dk in g.docket):
            res[doc_id] = rows
    return res


# --------------------------------------------------------------------- extract
def _extract_one(meta, ex_cfg, out_dir):
    from esabib.pdftext import extract_lines
    from esabib.refsection import extract_entries
    out = Path(out_dir) / f"{meta['doc_id']}.json"
    if out.exists():
        return meta["doc_id"], "cached"
    from esabib import docxtext
    err_path = Path(out_dir) / f"{meta['doc_id']}.error.json"
    pre = precheck_file(meta["pdf"])
    is_docx = pre == "not_pdf" and docxtext.is_docx(meta["pdf"])
    repaired = False
    if pre and not is_docx:
        write_error(err_path, meta, "precheck", pre, None, _sniff_message(meta["pdf"], pre))
        return meta["doc_id"], f"ERROR {pre}"
    if not is_docx:
        try:
            import fitz
            with fitz.open(meta["pdf"]) as _d:
                n_pages, repaired, encrypted = _d.page_count, _d.is_repaired, _d.needs_pass
        except Exception as e:
            write_error(err_path, meta, "open", "pdf_open_error", e)
            return meta["doc_id"], f"ERROR pdf_open_error {e!r}"
        if encrypted:
            write_error(err_path, meta, "open", "pdf_encrypted", None)
            return meta["doc_id"], "ERROR pdf_encrypted"
        if n_pages == 0:
            write_error(err_path, meta, "open", "pdf_damaged", None,
                        "PDF has 0 readable pages" + (" after automatic repair (truncated download?)" if repaired else ""))
            return meta["doc_id"], "ERROR pdf_damaged"
    try:
        ocr_mode = ex_cfg.get("ocr", "auto")
        kw = dict(ocr_engine=ex_cfg.get("ocr_engine", "auto"), ocr_dpi=ex_cfg.get("ocr_dpi", 250))
        if is_docx:
            lines, info = docxtext.extract_lines(meta["pdf"])
            rows, secs, flags = extract_entries(lines, whole_doc=bool(meta.get("supporting")))
        elif ocr_mode == "auto":
            # Text layer first; OCR only when the image-only pages plausibly hold references.
            # (Most image-only pages in ESA documents are maps and photos.)
            lines, info = extract_lines(meta["pdf"], ocr="never", **kw)
            rows, secs, flags = extract_entries(lines, whole_doc=bool(meta.get("supporting")))
            skipped = info.get("ocr_skipped_pages", 0)
            if skipped:
                n_cited = len(intext.citations("\n".join(l.text for l in lines)))
                trigger = ((not rows and not flags.get("external_refs"))
                           or skipped / max(1, info["pages"]) > ex_cfg.get("ocr_page_fraction", 0.25)
                           or (n_cited >= 10 and len(rows) < 0.5 * n_cited))
                if trigger:
                    lines, info = extract_lines(meta["pdf"], ocr="auto", **kw)
                    rows, secs, flags = extract_entries(lines, whole_doc=bool(meta.get("supporting")))
            info["ocr_policy"] = "text_first"
        else:
            lines, info = extract_lines(meta["pdf"], ocr=ocr_mode, **kw)
            rows, secs, flags = extract_entries(lines, whole_doc=bool(meta.get("supporting")))
        in_sec = set()
        for s in secs:
            in_sec.update(range(s.start, s.end))
        body = "\n".join(l.text for i, l in enumerate(lines) if i not in in_sec)
        info["pdf_repaired"] = repaired
        rec = {"meta": meta, "info": info, "flags": flags,
               "sections": [{"page": lines[s.start].page + 1, "heading": s.heading, "method": s.method,
                             "seg_mode": s.seg_mode, "n_entries": len(s.entries)} for s in secs],
               "entries": rows, "body_citations": intext.citations(body).most_common()}
        rec["body_citations"] = [[a, y, n] for (a, y), n in rec["body_citations"]]
        out.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        err_path.unlink(missing_ok=True)  # clear a stale error from an earlier attempt
        return meta["doc_id"], f"{len(rows)} entries"
    except Exception as e:  # keep going; record the failure
        write_error(err_path, meta, "extract", "extract_exception", e)
        return meta["doc_id"], f"ERROR {e!r}"


def precheck_file(path) -> str | None:
    """Cheap file-level checks before PDF parsing. Returns a qa reason code or None."""
    p = Path(path)
    if not p.exists():
        return "file_missing"
    if p.stat().st_size == 0:
        return "file_empty"
    with open(p, "rb") as fh:
        head = fh.read(2048)
    if b"%PDF" in head[:1024]:
        return None
    low = head.lower()
    if b"<html" in low or b"<!doctype" in low or b"<head" in low:
        return "html_not_pdf"
    return "not_pdf"


def _sniff_message(path, reason: str) -> str:
    """Human-readable detail for non-PDF files (HTML <title>, zip contents, first bytes)."""
    try:
        head = open(path, "rb").read(65536)
    except Exception:
        return ""
    if reason == "html_not_pdf":
        m = re.search(rb"<title[^>]*>(.*?)</title>", head, re.I | re.S)
        hosts = [h.decode() for h in re.findall(rb"https?://([\w.-]+)", head)]
        gov = [h for h in hosts if re.search(r"\.gov$|govinfo|regulations|federalregister|fws", h)]
        host = (gov or hosts or [None])[0]
        return ("HTML page" + (f" titled '{m.group(1).decode('utf-8', 'replace').strip()[:80]}'" if m else "")
                + (f" from {host}" if host else ""))
    if reason == "not_pdf":
        if head[:8] == bytes.fromhex("d0cf11e0a1b11ae1"):
            return "legacy Microsoft Office file (Word 97-2003 .doc / .xls)"
        if head.lstrip()[:5] == b"<?xml":
            return "XML file (e.g. GovInfo Federal Register XML), not a PDF"
        if head[:2] == b"PK":
            return "ZIP container (not a Word .docx): e.g. xlsx/pptx/zip"
        return "starts with bytes " + repr(head[:16])
    return ""


def write_error(err_path: Path, meta: dict, stage: str, reason: str, exc: BaseException | None,
                message: str | None = None):
    import traceback
    rec = {"meta": meta, "stage": stage, "reason": reason,
           "error_type": type(exc).__name__ if exc else None,
           "message": message or (str(exc) if exc else ""),
           "traceback": "".join(traceback.format_exception(exc))[-4000:] if exc else None}
    Path(err_path).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")


def _run_pool(docs, ex, out_dir, workers, desc):
    """Run one pool round. Returns docs whose future died with the pool (BrokenProcessPool)."""
    died = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_extract_one, d, ex, str(out_dir)): d for d in docs}
        for f in tqdm(as_completed(futs), total=len(futs), desc=desc):
            d = futs[f]
            try:
                doc, msg = f.result()
            except Exception as e:  # a worker died (native crash / OOM / OS restart) -> pool is broken
                died.append(d)
                write_error(out_dir / f"{d['doc_id']}.error.json", d, "extract", "worker_crash", e)
                continue
            if msg.startswith("ERROR"):
                tqdm.write(f"{doc}: {msg}")
    return died


def stage_extract(c, docs):
    out_dir = c["_out"] / "extract"
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = c.get("extract", {})
    workers = ex.get("workers", 4)
    # Skip finished docs up front so restarts are cheap; error files are retried.
    todo = [d for d in docs if not (out_dir / f"{d['doc_id']}.json").exists()]
    print(f"{len(docs) - len(todo)} already extracted, {len(todo)} to do")
    # One crash breaks the whole pool and every pending future with it, so retry the
    # casualties in fresh pools; a doc that keeps dying is finally isolated on its own.
    died, rnd = _run_pool(todo, ex, out_dir, workers, "extract"), 1
    while died and rnd < 4:
        rnd += 1
        print(f"pool broke: retrying {len(died)} docs (round {rnd})")
        prev = len(died)
        died = _run_pool(died, ex, out_dir, workers, f"retry {rnd}")
        if len(died) >= prev:  # no progress -> isolate
            break
    for d in tqdm(died, desc="isolate crashed"):
        _run_pool([d], ex, out_dir, 1, "isolate")
    n_err = sum(1 for d in docs if _err_reason(out_dir, d["doc_id"]))
    print(f"extract finished: {n_err} documents with errors (see --stage report)")


def _err_reason(out_dir: Path, doc_id: str) -> str | None:
    p = Path(out_dir) / f"{doc_id}.error.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("reason")
    except Exception:
        return "extract_exception"


# --------------------------------------------------------------------- parse
def _llm(c):
    from esabib.parse_llm import LLMConfig, LLMParser
    l = c["parse"]["llm"]
    return LLMParser(LLMConfig(provider=l.get("provider", "openai_compatible"), base_url=l.get("base_url"),
                               api_key=os.environ.get(l.get("api_key_env", "LLM_API_KEY"), "EMPTY"),
                               model=l["model"], batch_size=l.get("batch_size", 20),
                               max_workers=l.get("max_workers", 8), max_tokens=l.get("max_tokens", 8000),
                               cache_path=str(c["_out"] / "cache/llm_cache.sqlite")))


def stage_parse(c, docs, method):
    ex_dir, out_dir = c["_out"] / "extract", c["_out"] / "parsed"
    out_dir.mkdir(parents=True, exist_ok=True)
    parser = _llm(c) if method == "llm" else None
    for d in tqdm(docs, desc=f"parse[{method}]"):
        src, dst = ex_dir / f"{d['doc_id']}.json", out_dir / f"{d['doc_id']}.jsonl"
        if not src.exists() or dst.exists():
            continue
        rec = json.loads(src.read_text(encoding="utf-8"))
        entries = [e["raw"] for e in rec["entries"]]
        if parser and entries:
            parsed = parser.parse_entries(entries)
        else:
            parsed = [[parse_rules.parse(e)] for e in entries]
        rows = []
        for e, parts in zip(rec["entries"], parsed):
            for p in parts:
                if p.get("ref_type") == "not_a_reference":
                    continue
                rows.append({"doc_id": d["doc_id"], "section": e["section"], "entry_idx": e["entry_idx"],
                             "tier": "reference_list", **p})
        # Federal Register rules with external reference lists and nothing parsed:
        # keep in-text citation stubs as a separate, clearly-labelled tier.
        if not rows and rec["flags"].get("external_refs"):
            for a, y, n in rec["body_citations"]:
                rows.append({"doc_id": d["doc_id"], "tier": "intext_only", "first_author": a, "year": y,
                             "n_mentions": n, "raw": f"{a} {y}", "ref_type": "intext_stub", "parser": "intext"})
        with open(dst, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------- resolve
def ref_key(r: dict) -> str:
    """Cross-document identity for a reference (before resolution)."""
    if r.get("doi"):
        return "doi:" + r["doi"].lower()
    a = norm(r.get("first_author") or r.get("authors_str") or "").split()
    y = re.search(r"\d{4}", str(r.get("year") or ""))
    t = norm(r.get("title") or r.get("raw") or "")[:80]
    return f"{a[-1] if a else ''}|{y.group(0) if y else ''}|{t}"


def stage_resolve(c, docs):
    from concurrent.futures import ThreadPoolExecutor
    from esabib.resolve import Resolver
    rc = c.get("resolve", {})
    res = Resolver(cache_path=str(c["_out"] / "cache/resolve_cache.sqlite"),
                   mailto=os.environ.get(rc.get("mailto_env", "OPENALEX_MAILTO")),
                   openalex_api_key=os.environ.get(rc.get("openalex_api_key_env", "OPENALEX_API_KEY")),
                   rps=rc.get("requests_per_second", 8), use_crossref=rc.get("use_crossref", True))
    uniq = {}
    for d in docs:
        p = c["_out"] / "parsed" / f"{d['doc_id']}.jsonl"
        if p.exists():
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                if r.get("tier") == "reference_list":
                    uniq.setdefault(ref_key(r), r)
    out = c["_out"] / "resolved.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["ref_key"] for l in open(out, encoding="utf-8")}
    todo = [(k, r) for k, r in uniq.items() if k not in done]
    with open(out, "a", encoding="utf-8") as fh, ThreadPoolExecutor(6) as pool:
        for k, m in tqdm(zip([k for k, _ in todo], pool.map(lambda kr: res.resolve(kr[1]), todo)),
                         total=len(todo), desc="resolve"):
            fh.write(json.dumps({"ref_key": k, **m}, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------- export
def stage_export(c, docs):
    from esabib.venues import VenueIndex
    out = c["_out"]
    vi = VenueIndex(ROOT / c.get("venues", {}).get("data_dir", "data"))
    resolved = {}
    rp = out / "resolved.jsonl"
    if rp.exists():
        for l in open(rp, encoding="utf-8"):
            r = json.loads(l)
            resolved[r["ref_key"]] = r
    rows, docrows = [], []
    dlinks = docket_links(c, docs)
    for d in docs:
        ex = out / "extract" / f"{d['doc_id']}.json"
        pp = out / "parsed" / f"{d['doc_id']}.jsonl"
        if not ex.exists():
            continue
        rec = json.loads(ex.read_text(encoding="utf-8"))
        refs = [json.loads(l) for l in open(pp, encoding="utf-8")] if pp.exists() else []
        n_docket = len(dlinks.get(d["doc_id"], []))
        if n_docket:  # the docket list replaces the in-text stubs
            refs = [r for r in refs if r.get("tier") != "intext_only"] + dlinks[d["doc_id"]]
        aud = intext.audit(rec["body_citations"], [r for r in refs if r.get("tier") in LIST_TIERS])
        docrows.append({**{k: v for k, v in rec["meta"].items()}, **rec["info"],
                        "external_refs": rec["flags"].get("external_refs"),
                        "dockets": ";".join(rec["flags"].get("dockets", [])),
                        "n_sections": len(rec["sections"]),
                        "n_refs": sum(r.get("tier") == "reference_list" for r in refs),
                        "n_intext_stubs": sum(r.get("tier") == "intext_only" for r in refs),
                        "n_docket_refs": sum(r.get("tier") == "docket_reference_list" for r in refs),
                        "n_docket_attachments": sum(r.get("tier") == "docket_attachment" for r in refs),
                        "intext_keys": aud["intext_keys"], "intext_unmatched": aud["intext_unmatched"],
                        "sections": "; ".join(f"p{s['page']}:{s['method']}/{s['seg_mode']}:{s['n_entries']}"
                                              for s in rec["sections"])})
        if d.get("supporting"):  # counted under the parent rule(s) instead
            continue
        # how often the document's own text cites each reference (first author + year), for every tier;
        # intext_only stubs already carry their count. Docket rows are counted in the citing rule's text.
        mentions = intext.mention_counts(rec["body_citations"], refs)
        for i, r in enumerate(refs):
            n_m, shared = (r.get("n_mentions"), False) if r.get("tier") == "intext_only" else mentions[i]
            k = ref_key(r) if r.get("tier") in ("reference_list", "docket_reference_list") else None
            m = resolved.get(k, {}) if k else {}
            # docket rows carry the docket file's own doc_id from parsing; the citing document is d (meta)
            merged = {**{kk: vv for kk, vv in r.items() if kk != "doc_id"},
                      **{f"res_{kk}" if kk in r else kk: vv for kk, vv in m.items()}}
            v = vi.flags({**r, **m})
            rows.append({**{kk: vv for kk, vv in rec["meta"].items() if kk != "pdf"},
                         "ref_id": i + 1, "ref_key": k, **merged, **v,
                         "authors": "; ".join(r["authors"]) if isinstance(r.get("authors"), list) else r.get("authors_str"),
                         "flags": ";".join(r.get("flags", []) or []),
                         "n_mentions": n_m, "mention_shared": shared})
    # GBIF taxonomy of the focal species (taxonID, kingdom..genus), cached in data/gbif_taxonomy.csv; the
    # exported tables use Darwin Core / Dublin Core terms (esabib/dwc.py), described in data_dictionary.csv
    df = add_taxonomy(pd.DataFrame(rows))
    ref_out, doc_out = to_dwc(df, "references"), to_dwc(add_taxonomy(pd.DataFrame(docrows)), "documents")
    ref_out.to_csv(out / "references.csv", index=False)
    doc_out.to_csv(out / "documents.csv", index=False)
    data_dictionary({"references": ref_out, "documents": doc_out}).to_csv(out / "data_dictionary.csv", index=False)
    if df.empty:
        return
    # v1-compatible tables for the existing R / network scripts
    for t, g in df[df.tier.isin(["reference_list", "docket_reference_list"])].groupby("doc_type"):
        leg = pd.DataFrame({"ref_id": g.ref_id, "title": g.title, "author": g.first_author, "year": g.year,
                            "journal": g.get("venue", pd.Series(dtype=str)).fillna(g.container),
                            "volume": g.volume, "issue": g.issue, "pages": g.pages,
                            "doi": g.get("doi_resolved", pd.Series(dtype=str)).fillna(g.doi),
                            "ssa_file": g.doc_id, "ref_type": g.ref_type,
                            "likely_peer_reviewed": g.likely_peer_reviewed, "wos_categories": g.wos_categories,
                            "openalex_id": g.get("openalex_id")})
        leg.to_csv(out / f"{t.lower()}_raw.csv", index=False)
        auth = g.assign(author=g.authors.fillna("").str.split(r";\s*")).explode("author")
        auth[["doc_id", "ref_id", "author", "year", "title"]].to_csv(out / f"{t.lower()}_authors.csv", index=False)


# --------------------------------------------------------------------- report
def stage_report(c, docs):
    from esabib import qa
    out, rep = c["_out"], c["_out"] / "report"
    rep.mkdir(parents=True, exist_ok=True)
    rows, unmatched_rows = [], []
    man = out.parent / "redownload_manifest.csv"  # written by scripts/redownload.py
    dups = {}
    if man.exists():
        mf = pd.read_csv(man)
        if "duplicate_of" in mf:
            dups = dict(mf[mf.status == "duplicate_of_existing"][["doc_id", "duplicate_of"]].values)
    dlinks = docket_links(c, docs)
    for d in docs:
        ex = out / "extract" / f"{d['doc_id']}.json"
        er = out / "extract" / f"{d['doc_id']}.error.json"
        pp = out / "parsed" / f"{d['doc_id']}.jsonl"
        extract = json.loads(ex.read_text(encoding="utf-8")) if ex.exists() else None
        error = json.loads(er.read_text(encoding="utf-8")) if er.exists() and extract is None else None
        parsed = [json.loads(l) for l in open(pp, encoding="utf-8")] if pp.exists() else None
        dl = dlinks.get(d["doc_id"])
        a = qa.assess(extract, error, parsed, None if dl is None else len(dl))
        if d["doc_id"] in dups and extract is None:
            r = qa.REASONS["duplicate_version"]
            a.update(status="duplicate", reasons="duplicate_version", reason_text=r[1], action=r[2],
                     error_message=f"duplicate_of={dups[d['doc_id']]}")
        if extract and (parsed or dl):
            aud = intext.audit(extract["body_citations"],
                               [r for r in (parsed or []) + (dl or []) if r.get("tier") in LIST_TIERS])
            a["intext_unmatched"] = aud["intext_unmatched"]
            a["intext_unmatched_examples"] = "; ".join(f"{x} {y}" for x, y in aud["intext_unmatched_keys"][:8])
            cnt = {(x, y): n for x, y, n in extract["body_citations"]}
            unmatched_rows += [{"doc_id": d["doc_id"], "doc_type": d.get("doc_type"), "author_key": x,
                                "year": y, "n_mentions": cnt.get((x, y), 0)} for x, y in aud["intext_unmatched_keys"]]
            if aud["intext_keys"] >= 10 and aud["intext_unmatched"] / aud["intext_keys"] > 0.4:
                a["reasons"] = ";".join(filter(None, [a["reasons"], "high_intext_unmatched"]))
                a["reason_text"] = " | ".join(filter(None, [a["reason_text"], qa.REASONS["high_intext_unmatched"][1]]))
                if a["status"] == "ok":
                    a["status"] = "warn"
        if extract:
            a["sections"] = "; ".join(f"p{s['page']}:{s['method']}/{s['seg_mode']}:{s['n_entries']}"
                                      for s in extract["sections"])
        rows.append({"doc_id": d["doc_id"], "doc_type": d.get("doc_type"), "species": d.get("species"),
                     "doc_date": d.get("doc_date"), **a, "pdf": d["pdf"]})
    df = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(["fail", "needs_docket", "duplicate", "warn", "not_run", "ok"])}
    df = df.sort_values(["status", "doc_type", "doc_id"], key=lambda s: s.map(order) if s.name == "status" else s)
    df.to_csv(rep / "extraction_report.csv", index=False)
    pd.DataFrame(unmatched_rows, columns=["doc_id", "doc_type", "author_key", "year", "n_mentions"]).to_csv(
        rep / "intext_unmatched.csv", index=False)

    long = df.assign(reason=df.reasons.replace("", "none").str.split(";")).explode("reason")
    summ = long.groupby(["status", "reason", "doc_type"], dropna=False).size().rename("n_docs").reset_index()
    summ.to_csv(rep / "extraction_report_summary.csv", index=False)

    lines = [f"# Extraction report ({len(df)} documents)", "",
             "## Status by document type", "",
             df.pivot_table(index="doc_type", columns="status", values="doc_id", aggfunc="count",
                            fill_value=0, margins=True, margins_name="total").to_string(), "",
             "## Reasons (documents can have several)", "",
             "| reason | severity | docs | meaning | action |", "|---|---|---|---|---|"]
    counts = long[long.reason != "none"].reason.value_counts()
    for r, n in counts.items():
        sev, why, act = qa.REASONS.get(r, ("?", r, ""))
        lines.append(f"| `{r}` | {sev} | {n} | {why} | {act} |")
    fails = df[df.status == "fail"]
    if len(fails):
        lines += ["", f"## Failed documents ({len(fails)}, first 50)", ""]
        for r in fails.head(50).itertuples():
            msg = f" ({r.error_message})" if "error_message" in df.columns and isinstance(r.error_message, str) else ""
            lines.append(f"- `{r.doc_id}`: {r.reasons}{msg}")
    (rep / "extraction_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\nreport -> {rep}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config/config.yaml"))
    ap.add_argument("--stage", choices=["extract", "parse", "resolve", "export", "report", "all"], default="all")
    ap.add_argument("--types", nargs="*", default=None, help="SSA RCV RVW CHD")
    ap.add_argument("--only", nargs="*", default=None, help="substring(s) of doc ids")
    ap.add_argument("--pdf-dir", default=None, help="process this folder instead of config inputs")
    ap.add_argument("--doc-type", default=None)
    ap.add_argument("--method", default=None, help="override parse.method (llm|rules)")
    ap.add_argument("--out", default=None, help="override output_dir")
    a = ap.parse_args()
    c = cfg_load(a.config)
    if a.out:
        c["_out"] = Path(a.out).resolve()
    docs = list_docs(c, a.types, a.pdf_dir, a.only, a.doc_type)
    print(f"{len(docs)} documents -> {c['_out']}")
    method = a.method or c["parse"]["method"]
    if a.stage in ("extract", "all"):
        stage_extract(c, docs)
    if a.stage in ("parse", "all"):
        stage_parse(c, docs, method)
    if a.stage in ("resolve", "all") and c.get("resolve", {}).get("enabled", True):
        stage_resolve(c, docs)
    if a.stage in ("export", "all"):
        stage_export(c, docs)
    if a.stage in ("report", "all"):
        stage_report(c, docs)


if __name__ == "__main__":
    main()
