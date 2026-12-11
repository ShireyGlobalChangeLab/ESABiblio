"""Benchmark v1 (GPT single-call JSONs) vs v2 extraction against the gold standard.

Usage:
  python scripts/benchmark_gold.py --pdf-dir <dir with gold PDFs> \
      [--v1-dir <old data/pdfs>] [--parsed output/gold/parsed.jsonl] [--out output/gold]

Without --parsed, v2 is scored on rule-parsed entries straight from segmentation.
With --parsed (output of scripts/run_pipeline.py --stage parse), it scores those.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from esabib.evaluate import evaluate, load_gold, summarize  # noqa: E402
from esabib.pdftext import extract_lines  # noqa: E402
from esabib.refsection import extract_entries  # noqa: E402
from esabib import parse_rules  # noqa: E402


def v1_preds(v1_dir: Path, doc_id: str):
    import re
    t = re.search(r"_(SSA|RVW|RCV|CHD)\d", doc_id).group(1) + "s"
    p = v1_dir / f"{t}_out" / f"{doc_id}.pdf_extract.json"
    if not p.exists():
        return []
    try:
        x = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(x, dict):
        x = x.get("references", [x])
    out = []
    for r in x if isinstance(x, list) else []:
        if not isinstance(r, dict):
            continue
        a = r.get("authors")
        a = "; ".join(a) if isinstance(a, list) else (a or "")
        out.append({"authors_str": a, "year": r.get("year"), "title": r.get("title"), "raw": ""})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--gold", default=str(ROOT / "data/gold/HumanAnnotations.csv"))
    ap.add_argument("--v1-dir", default=None)
    ap.add_argument("--parsed", default=None)
    ap.add_argument("--out", default=str(ROOT / "output/gold"))
    ap.add_argument("--ocr", default="auto")
    ap.add_argument("--exclude", nargs="*", default=["Ursus_arctos_horribilis_RCV0_05_16_2018"],
                    help="gold docs whose annotations do not match the PDF (see README)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gold = load_gold(a.gold)
    gold = gold[~gold.doc_id.isin(a.exclude or [])]
    docs = sorted(gold.doc_id.unique())

    preds_v2 = {}
    if a.parsed:
        for line in open(a.parsed, encoding="utf-8"):
            r = json.loads(line)
            preds_v2.setdefault(r["doc_id"], []).append(r)
    else:
        diag = []
        for d in docs:
            pdf = Path(a.pdf_dir) / f"{d}.pdf"
            if not pdf.exists():
                print("missing", pdf.name)
                continue
            lines, info = extract_lines(pdf, ocr=a.ocr)
            rows, secs, flags = extract_entries(lines)
            preds_v2[d] = [{**parse_rules.parse(r["raw"]), "section": r["section"]} for r in rows]
            diag.append({"doc_id": d, **info, **{k: v for k, v in flags.items() if k != "dockets"},
                         "sections": "; ".join(f"p{lines[s.start].page + 1}:{s.method}/{s.seg_mode}:{len(s.entries)}" for s in secs)})
            print(f"{d[:45]:45s} entries={len(rows):4d}  {diag[-1]['sections']}", flush=True)
        pd.DataFrame(diag).to_csv(out / "v2_extract_diagnostics.csv", index=False)
        with open(out / "v2_rules_parsed.jsonl", "w", encoding="utf-8") as f:
            for d, rs in preds_v2.items():
                for r in rs:
                    f.write(json.dumps({"doc_id": d, **r}, ensure_ascii=False) + "\n")

    res_v2, miss_v2 = evaluate(gold, preds_v2)
    res_v2.to_csv(out / "v2_per_doc.csv", index=False)
    pd.DataFrame(miss_v2, columns=["doc_id", "first_author", "year", "title"]).to_csv(out / "v2_misses.csv", index=False)
    print("\n=== v2 ===")
    print(summarize(res_v2).to_string())

    if a.v1_dir:
        p1 = {d: v1_preds(Path(a.v1_dir), d) for d in preds_v2}
        res_v1, _ = evaluate(gold, p1)
        res_v1.to_csv(out / "v1_per_doc.csv", index=False)
        print("\n=== v1 (same docs) ===")
        print(summarize(res_v1).to_string())
        cmp = res_v1[["doc_id", "gold", "recall"]].merge(res_v2[["doc_id", "recall", "precision"]],
                                                        on="doc_id", suffixes=("_v1", "_v2"))
        cmp.to_csv(out / "v1_vs_v2_per_doc.csv", index=False)
        print(cmp.round(2).to_string())


if __name__ == "__main__":
    main()
