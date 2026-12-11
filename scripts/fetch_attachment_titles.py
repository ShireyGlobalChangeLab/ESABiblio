"""Record the titles of per-reference attachments in Regulations.gov dockets.

Some dockets post the literature cited as one attachment per cited work (e.g. 160
attachments for the Hawaiian goose rule) instead of a single list. The attachment
title names the cited work, so the titles are captured as reference records rather
than downloading thousands of papers.

Reads <dest>/docket_files.csv (from fetch_dockets.py), writes <dest>/docket_attachment_titles.csv
with docket, document_id, document_title, attachment_order, attachment_title, format, url.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esabib.regsgov import API, RegsGov  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "data/pdfs/CHD_supporting"))
    a = ap.parse_args()
    dest = Path(a.dest)
    files = pd.read_csv(dest / "docket_files.csv")
    att = files[files.url.fillna("").str.contains("attachment_")]
    docs = att.drop_duplicates("document_id")[["docket", "document_id", "title"]]
    out_csv = dest / "docket_attachment_titles.csv"
    done = set(pd.read_csv(out_csv).document_id) if out_csv.exists() else set()
    rg = RegsGov()
    for i, r in enumerate(docs.itertuples(), 1):
        if r.document_id in done:
            continue
        rows = []
        try:
            det = rg._get(f"{API}/documents/{r.document_id}", {"include": "attachments"})
            for inc in det.get("included", []):
                at = inc.get("attributes") or {}
                fmts = at.get("fileFormats") or [{}]
                f = sorted(fmts, key=lambda x: {"pdf": 0}.get(x.get("format"), 9))[0]
                rows.append({"docket": r.docket, "document_id": r.document_id, "document_title": r.title,
                             "attachment_order": at.get("docOrder"), "attachment_title": at.get("title"),
                             "format": f.get("format"), "url": f.get("fileUrl")})
        except Exception as e:
            rows.append({"docket": r.docket, "document_id": r.document_id, "document_title": r.title,
                         "attachment_title": f"ERROR {e!r}"[:200]})
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        print(f"[{i}/{len(docs)}] {r.document_id}: {len(rows)} attachments", flush=True)


if __name__ == "__main__":
    main()
