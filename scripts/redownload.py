"""Re-download documents that v1 saved as HTML error/viewer pages instead of the file.

Sources (no API keys needed):
  * IRIS / ServCat (SSAs): the saved viewer page embeds the ServCat ReferenceId;
    /APPS/ServCat/Reference/GetHoldings?referenceId=<id> lists the attached files.
  * GovInfo link-service errors (CHDs, a few RVWs): the original link is lost, so the
    Federal Register is searched by species name + publication date from the file name
    (federalregister.gov API v1, 1994-present). The best match is scored on the title
    ("critical habitat", species name) and document type.

Every replaced file is first moved to <pdf root>/_bad_downloads/. A manifest
(<pdf root>/../redownload_manifest.csv) records source URL, matched title, scores and
status for each document, so every recovered file can be audited.

  python scripts/redownload.py --report D:/esabib_v2/output/report/extraction_report.csv \
      --pdf-root D:/esabib_v2/pdfs [--limit 5] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd

FR_API = "https://www.federalregister.gov/api/v1/documents.json"
IRIS = "https://iris.fws.gov/APPS/ServCat"
TYPE_DIR = {"SSA": "SSAs", "RCV": "RCVs", "RVW": "RVWs", "CHD": "CHDs"}
UA = {"User-Agent": "esabib-redownload/1.0 (research; ESA literature dataset)"}


class Client:
    def __init__(self, delay=1.0):
        self.http = httpx.Client(timeout=90, headers=UA, follow_redirects=True)
        self.delay, self._t = delay, 0.0

    def get(self, url, **kw):
        wait = self._t + self.delay - time.time()
        if wait > 0:
            time.sleep(wait)
        self._t = time.time()
        for attempt in range(3):
            try:
                r = self.http.get(url, **kw)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(5 * (attempt + 1))
                    continue
                return r
            except httpx.HTTPError:
                time.sleep(5 * (attempt + 1))
        return None


def file_kind(b: bytes) -> str:
    if b[:1024].find(b"%PDF") >= 0:
        return "pdf"
    if b[:2] == b"PK" and b"word/" in b[:4000]:
        return "docx"
    if b"<html" in b[:4000].lower() or b"<!doctype" in b[:4000].lower():
        return "html"
    return "other"


# ------------------------------------------------------------------ IRIS
def iris_reference_id(html: str) -> int | None:
    m = re.search(r'ReferenceCoreModel\.modelSerialize\(\{"ReferenceId":(\d+)', html)
    return int(m.group(1)) if m else None


def iris_citation(html: str) -> str | None:
    m = re.search(r'"DisplayCitation":"((?:[^"\\]|\\.)*)"', html)
    return json.loads(f'"{m.group(1)}"') if m else None


SERVCAT_SEARCH = "https://iris.fws.gov/APPS/ServCatServices/servcat/v4/rest/QuickSearch"


def servcat_search(cl: Client, species: str, doc_date: str) -> dict:
    """Fallback for shells without a ReferenceId: ServCat quick search by binomial."""
    r = cl.get(SERVCAT_SEARCH, params={"q": f"{binomial(species)} species status assessment"})
    if r is None or r.status_code != 200:
        return {"status": "servcat_search_error"}
    target = date.fromisoformat(doc_date)
    best, best_d = None, 10**6
    for it in r.json().get("items", []):
        t = (it.get("title") or "").lower()
        if "species status assessment" not in t and "ssa report" not in t:
            continue
        if any(w in t for w in ("peer review", "plan for", "addendum", "appendi", "summary")):
            continue
        if it.get("fileAccess") != "Public" or not it.get("fileCount"):
            continue
        try:
            d = abs((date.fromisoformat(it["dateOfIssue"][:10]) - target).days)
        except Exception:
            continue
        if d < best_d:
            best, best_d = it, d
    if best is None or best_d > 550:
        return {"status": "no_servcat_match"}
    return {"rid": best["referenceId"], "matched_title": best.get("citation") or best.get("title"),
            "date_diff_days": best_d}


def from_iris(cl: Client, html: str, species: str = "", doc_date: str = "") -> dict:
    rid = iris_reference_id(html)
    extra = {}
    if not rid:
        hit = servcat_search(cl, species, doc_date)
        if "rid" not in hit:
            return {**hit, "note": "IRIS viewer shell without a ReferenceId; no ServCat search match"}
        rid = hit.pop("rid")
        extra = {**hit, "via": "servcat_search"}
    r = cl.get(f"{IRIS}/Reference/GetHoldings", params={"referenceId": rid})
    if r is None or r.status_code != 200:
        return {"status": "holdings_error", "iris_reference_id": rid}
    holds = [h for h in r.json() if h.get("Url") and not h.get("DisableDownload")]
    rank = {"application/pdf": 0, "application/vnd.openxmlformats-officedocument.wordprocessingml.document": 1}
    holds.sort(key=lambda h: (rank.get(h.get("MimeType"), 9), h.get("DisplayOrder") or 99))
    if not holds:
        return {"status": "no_downloadable_file", "iris_reference_id": rid}
    h = holds[0]
    return {"status": "candidate", "url": h["Url"], "iris_reference_id": rid,
            "matched_title": iris_citation(html), "file_description": h.get("FileDescription"), **extra}


# ------------------------------------------------------------------ Federal Register
def binomial(species: str) -> str:
    s = re.sub(r"\(=[^)]*\)", " ", species or "")
    s = re.sub(r"\s+", " ", s).strip()
    return " ".join(s.split()[:2])


def fr_search(cl: Client, term: str, d0: date, d1: date) -> list[dict]:
    params = [("conditions[term]", f'"{term}"'),
              ("conditions[publication_date][gte]", d0.isoformat()),
              ("conditions[publication_date][lte]", d1.isoformat()),
              ("per_page", "50")]
    for f in ("title", "type", "document_number", "pdf_url", "publication_date", "docket_ids",
              "citation", "agencies", "html_url"):
        params.append(("fields[]", f))
    r = cl.get(FR_API, params=params)
    if r is None or r.status_code != 200:
        return []
    return r.json().get("results", [])


def score_fr(doc: dict, species: str, doc_type: str, target: date) -> float:
    t = (doc.get("title") or "").lower()
    s = 0.0
    if doc_type == "CHD":
        s += 3 if "critical habitat" in t else -3
    elif doc_type == "RVW":
        s += 3 if ("5-year" in t or "five-year" in t or "status review" in t) else -3
    if binomial(species).lower() in t:
        s += 1
    s += {"Rule": 1.0, "Proposed Rule": 0.5}.get(doc.get("type"), 0)
    try:
        s -= 0.2 * abs((date.fromisoformat(doc["publication_date"]) - target).days)
    except Exception:
        pass
    if any("fish and wildlife" in (a.get("name") or "").lower() or "marine fisheries" in (a.get("name") or "").lower()
           for a in doc.get("agencies") or []):
        s += 0.5
    return s


def from_fr(cl: Client, species: str, doc_type: str, doc_date: str) -> dict:
    target = date.fromisoformat(doc_date)
    term = binomial(species)
    best, best_s, n = None, -99.0, 0
    for window in (0, 3, 10):
        res = fr_search(cl, term, target - timedelta(days=window), target + timedelta(days=window))
        n = len(res)
        for d in res:
            s = score_fr(d, species, doc_type, target)
            if s > best_s:
                best, best_s = d, s
        if best is not None and best_s >= 3:
            break
    if best is None or best_s < 3 or not best.get("pdf_url"):
        return {"status": "no_fr_match", "search_term": term, "n_candidates": n,
                "best_title": (best or {}).get("title"), "best_score": round(best_s, 2)}
    return {"status": "candidate", "url": best["pdf_url"], "matched_title": best.get("title"),
            "fr_document_number": best.get("document_number"), "fr_type": best.get("type"),
            "fr_publication_date": best.get("publication_date"), "fr_citation": best.get("citation"),
            "dockets": ";".join(best.get("docket_ids") or []), "match_score": round(best_s, 2),
            "search_term": term}


def sibling_hashes(path: Path) -> dict:
    """sha1 -> doc_id for the other documents of the same species in the same folder.

    ServCat references can point to the newest version, so an 'SSA1' (older version)
    sometimes resolves to the file already held as 'SSA0'; keep only one copy."""
    stem = re.split(r"_(?:SSA|RCV|RVW|CHD)\d", path.stem)[0]
    out = {}
    for f in path.parent.glob(f"{stem}_*"):
        if f != path and f.is_file():
            out[hashlib.sha1(f.read_bytes()).hexdigest()] = f.stem
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--pdf-root", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path(a.pdf_root)
    bad_dir = root / "_bad_downloads"
    bad_dir.mkdir(exist_ok=True)
    man_path = root.parent / "redownload_manifest.csv"
    done = set(pd.read_csv(man_path).query("status == 'ok'").doc_id) if man_path.exists() else set()

    rep = pd.read_csv(a.report)
    t = rep[rep.reasons.fillna("").str.contains("html_not_pdf")]
    t = t[~t.doc_id.isin(done)]
    if a.limit:
        t = t.head(a.limit)
    cl = Client()
    rows = []
    for r in t.itertuples():
        path = root / TYPE_DIR[r.doc_type] / f"{r.doc_id}.pdf"
        html = path.read_bytes().decode("utf-8", "replace") if path.exists() else ""
        if "iris.fws.gov" in html or "ServCat" in html:
            info = {"source": "iris", **from_iris(cl, html, r.species, r.doc_date)}
        elif "Govinfo" in html or "govinfo" in html:
            info = {"source": "federalregister", **from_fr(cl, r.species, r.doc_type, r.doc_date)}
        else:
            info = {"source": "unknown", "status": "unrecognised_html"}
        if info["status"] == "candidate" and not a.dry_run:
            resp = cl.get(info["url"])
            body = resp.content if resp is not None and resp.status_code == 200 else b""
            kind = file_kind(body)
            sha = hashlib.sha1(body).hexdigest()
            dup = sibling_hashes(path).get(sha)
            if kind in ("pdf", "docx") and dup:
                info.update(status="duplicate_of_existing", duplicate_of=dup, sha1=sha)
            elif kind in ("pdf", "docx"):
                shutil.move(str(path), str(bad_dir / path.name)) if path.exists() else None
                path.write_bytes(body)
                info.update(status="ok", file_kind=kind, bytes=len(body),
                            sha1=hashlib.sha1(body).hexdigest())
            else:
                info.update(status=f"download_{kind or 'failed'}",
                            http=getattr(resp, "status_code", None))
        rows.append({"doc_id": r.doc_id, "doc_type": r.doc_type, "species": r.species,
                     "doc_date": r.doc_date, **info})
        print(f"{r.doc_id[:55]:55s} {info['source']:15s} {info['status']:20s} {str(info.get('matched_title') or info.get('best_title') or '')[:70]}",
              flush=True)
    new = pd.DataFrame(rows)
    if man_path.exists():
        old = pd.read_csv(man_path)
        new = pd.concat([old[~old.doc_id.isin(new.doc_id)], new], ignore_index=True)
    new.to_csv(man_path, index=False)
    print("\n", new.groupby(["source", "status"]).size().to_string())
    # same downloaded file used for several species (multi-species rules) is expected
    if "sha1" in new:
        dup = new[new.sha1.notna()].groupby("sha1").doc_id.count()
        print(f"\n{(dup > 1).sum()} files shared by multiple species documents (multi-species rules)")


if __name__ == "__main__":
    main()
