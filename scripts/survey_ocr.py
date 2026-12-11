"""Count pages that would need OCR, per document type (fast: text-layer check only).

  python scripts/survey_ocr.py D:/esabib_v2/pdfs
Writes <root>/../ocr_survey.csv and prints totals, to size the OCR workload before a full run.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # also needed in spawned workers


def one(p):
    import fitz
    from esabib.pdftext import page_needs_ocr
    try:
        with fitz.open(p) as d:
            n = d.page_count
            need = sum(page_needs_ocr(pg) for pg in d)
        return {"pdf": str(p), "doc_type": Path(p).parent.name, "pages": n, "ocr_pages": need}
    except Exception as e:
        return {"pdf": str(p), "doc_type": Path(p).parent.name, "pages": None, "ocr_pages": None, "error": repr(e)[:200]}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    pdfs = sorted(root.glob("*/*.pdf"))
    with ProcessPoolExecutor(16) as ex:
        rows = list(ex.map(one, pdfs, chunksize=8))
    df = pd.DataFrame(rows)
    df.to_csv(root.parent / "ocr_survey.csv", index=False)
    g = df.groupby("doc_type").agg(docs=("pdf", "size"), pages=("pages", "sum"), ocr_pages=("ocr_pages", "sum"),
                                   docs_needing_ocr=("ocr_pages", lambda s: (s > 0).sum()),
                                   fully_scanned=("ocr_pages", lambda s: (s >= 0.9 * df.loc[s.index, "pages"]).sum()))
    print(g.to_string())
    print("total OCR pages:", int(df.ocr_pages.sum()), "| open errors:", int(df.pages.isna().sum()))
