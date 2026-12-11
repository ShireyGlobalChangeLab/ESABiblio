"""Download Regulations.gov "Literature Cited" supporting documents for FR rules
(mostly CHDs) whose text says the reference list is posted to the docket.

Each docket is fetched once (many multi-species rules share a docket) into
  <dest>/<docket_id>/<regsgov_document_id>.<ext>
and two tables link them back to the parent documents:
  <dest>/doc_dockets.csv      doc_id, docket            (from the extracted rule text)
  <dest>/docket_files.csv     docket, document_id, title, format, path, status

Run after `run_pipeline.py --stage extract`. Needs REGSGOV_API_KEY (free:
https://open.gsa.gov/api/regulationsgov/). Resumable: dockets already in
docket_files.csv are skipped.

  python scripts/fetch_dockets.py --extract-dir D:/esabib_v2/output/extract \
      --dest D:/esabib_v2/pdfs/CHD_supporting --limit 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from esabib.regsgov import RegsGov  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-dir", default=str(ROOT / "output/extract"))
    ap.add_argument("--dest", default=str(ROOT / "data/pdfs/CHD_supporting"))
    ap.add_argument("--limit", type=int, default=None, help="max dockets this run")
    ap.add_argument("--list-only", action="store_true",
                    help="record reference files and URLs without downloading "
                         "(downloads.regulations.gov answers 403 to scripted clients)")
    ap.add_argument("--redo", nargs="*", default=None, help="re-list these dockets")
    ap.add_argument("--all-docs", action="store_true",
                    help="also try documents that print their own reference list")
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)

    links = []
    for p in sorted(Path(a.extract_dir).glob("*.json")):
        if p.name.endswith(".error.json"):
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        f = rec["flags"]
        if f.get("dockets") and (f.get("external_refs") or a.all_docs or not rec["entries"]):
            links += [{"doc_id": rec["meta"]["doc_id"], "docket": dk} for dk in f["dockets"]]
    links = pd.DataFrame(links)
    links.to_csv(dest / "doc_dockets.csv", index=False)
    dockets = links.docket.value_counts().index.tolist()  # most-shared first

    files_csv = dest / "docket_files.csv"
    done = pd.read_csv(files_csv) if files_csv.exists() else pd.DataFrame(columns=["docket"])
    if a.redo:
        done = done[~done.docket.isin(a.redo)]
        done.to_csv(files_csv, index=False)
    todo = [d for d in dockets if d not in set(done.docket)][: a.limit]
    print(f"{links.doc_id.nunique()} documents, {len(dockets)} dockets, {len(todo)} to fetch this run", flush=True)

    rg = RegsGov()
    for i, dk in enumerate(todo, 1):
        rows = []
        try:
            atts = rg.reference_attachments(dk)
        except Exception as e:
            atts = []
            rows.append({"docket": dk, "status": f"error: {e!r}"[:300]})
        if not atts and not rows:
            rows.append({"docket": dk, "status": "no_reference_attachment"})
        # one file per (document, attachment): prefer pdf > docx > doc > others.
        # A regs.gov document can carry several attachments (attachment_1, _2, ...).
        rank = {"pdf": 0, "docx": 1, "doc": 2}
        best = {}
        for att in atts:
            key = (att["document_id"], Path(att["url"] or "").stem)
            cur = best.get(key)
            if cur is None or rank.get(att["format"], 9) < rank.get(cur["format"], 9):
                best[key] = att
        for (_, stem), att in best.items():
            path = dest / dk / f"{att['document_id']}_{stem}.{att['format']}"
            if a.list_only:
                st = "listed"
            else:
                try:
                    rg.download(att["url"], path)
                    st = "ok"
                except Exception as e:
                    st = f"download_error: {e!r}"[:300]
            rows.append({"docket": dk, "document_id": att["document_id"], "title": att["title"],
                         "format": att["format"], "url": att["url"], "path": str(path), "status": st})
        pd.DataFrame(rows).to_csv(files_csv, mode="a", header=not files_csv.exists(), index=False)
        print(f"[{i}/{len(todo)}] {dk}: {len(best)} reference file(s) "
              f"({(links.docket == dk).sum()} docs) " + "; ".join(r.get("title") or r["status"] for r in rows)[:160],
              flush=True)


if __name__ == "__main__":
    main()
