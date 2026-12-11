"""Extraction accuracy of the v2 pipeline on the human-annotated gold set (no v1 comparison).

Scores the pipeline's final output (references.csv, reference-list tier) against
data/gold/HumanAnnotations.csv with the matcher in esabib/evaluate.py (first-author surname, year
within 1, fuzzy title).

Per document:
  - recall    = matched gold references / gold references
  - precision = matched / extracted references
  - F1        = harmonic mean of the two
For matched pairs (field accuracy; how good the parsed fields are once a reference is found):
  - year      = extracted year equals the gold year
  - title     = token-set similarity of extracted vs gold title >= 90
  - journal   = for gold references whose venue is a Web of Science journal (SCIE/SSCI/ESCI lists):
                the extracted container resolves to the same journal, or has token-set similarity >= 80
  - other venue = the same similarity test for the remaining gold venues (publishers, agencies, books,
                theses); these are mostly grey literature, where the parser often keeps an edition, place
                or page count instead of the publisher

Writes output/figures_v2/metrics_v2.png, metrics_v2_per_doc.csv and metrics_v2_summary.csv.

  python scripts/metrics_figure.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from figures_v1_style import journal_index, wos_title  # noqa: E402
from esabib.evaluate import load_gold, match_doc, norm, year_key  # noqa: E402

TITLE_OK, VENUE_OK = 90, 80
DETECT = ["Recall", "Precision", "F1"]
FIELDS = ["Year", "Title", "Journal", "Other venue"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="D:/esabib_v2/output/references.csv")
    ap.add_argument("--gold", default=str(ROOT / "data/gold/HumanAnnotations.csv"))
    ap.add_argument("--out", default=str(ROOT / "output/figures_v2"))
    ap.add_argument("--exclude", nargs="*", default=["Ursus_arctos_horribilis_RCV0_05_16_2018"],
                    help="gold docs whose annotations do not match the PDF (see README)")
    a = ap.parse_args()
    out = Path(a.out)

    gold = load_gold(a.gold)
    gold = gold[~gold.doc_id.isin(a.exclude)]
    r = pd.read_csv(a.refs, low_memory=False,
                    usecols=["isReferencedBy", "referenceSource", "bibliographicCitation", "verbatimCreator",
                             "firstCreator", "date", "title", "source"])
    r = r[r.isReferencedBy.isin(gold.doc_id.unique()) & r.referenceSource.eq("reference_list")]
    # esabib.evaluate.match_doc works on the pipeline's field names
    r = r.rename(columns={"bibliographicCitation": "raw", "verbatimCreator": "authors_str", "firstCreator": "first_author",
                          "date": "year", "source": "container"})
    preds = {d: g.drop(columns=["isReferencedBy", "referenceSource"]).astype(object).where(g.notna(), None)
             .to_dict("records") for d, g in r.groupby("isReferencedBy")}

    jidx = journal_index()
    rows, pairs_all = [], []
    for d, gd in gold.groupby("doc_id"):
        gd = gd.reset_index(drop=True)
        p = preds.get(d, [])
        pairs = match_doc(gd, p) if p else []
        tp = len(pairs)
        rec = tp / len(gd)
        prec = tp / len(p) if p else np.nan
        f1 = 2 * prec * rec / (prec + rec) if p and prec + rec else 0.0
        fy, ft, fj, fo = [], [], [], []
        for gi, pi, _ in pairs:
            g_, q = gd.iloc[gi], p[pi]
            gy, py = year_key(g_.year), year_key(q.get("year"))
            if gy:
                fy.append(gy == py)
            gt = norm(g_.title)
            if gt:
                ft.append(fuzz.token_set_ratio(gt, norm(q.get("title"))) >= TITLE_OK)
            gv = g_.venue if isinstance(g_.venue, str) and g_.venue.strip() else ""
            jt = wos_title(gv, jidx) if gv else None
            ok = None
            if gv:
                pc = q.get("container")
                ok = fuzz.token_set_ratio(norm(gv), norm(pc)) >= VENUE_OK or (jt is not None and wos_title(pc, jidx) == jt)
                (fj if jt else fo).append(ok)
            pairs_all.append({"doc_id": d, "year_ok": fy[-1] if gy else None, "title_ok": ft[-1] if gt else None,
                              "journal_ok": ok if jt else None, "other_ok": ok if gv and not jt else None})
        rows.append({"doc_id": d, "doc_type": gd.doc_type.iloc[0], "gold": len(gd), "pred": len(p), "tp": tp,
                     "Recall": rec, "Precision": prec, "F1": f1,
                     "Year": np.mean(fy) if fy else np.nan, "Title": np.mean(ft) if ft else np.nan,
                     "Journal": np.mean(fj) if fj else np.nan, "Other venue": np.mean(fo) if fo else np.nan,
                     "n_journal": len(fj), "n_other_venue": len(fo)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_v2_per_doc.csv", index=False)

    # pooled (micro) values: every reference counts once
    pa = pd.DataFrame(pairs_all)
    R = df.tp.sum() / df.gold.sum()
    P = df.tp.sum() / df.pred.sum()
    pooled = {"Recall": R, "Precision": P, "F1": 2 * P * R / (P + R),
              "Year": pa.year_ok.dropna().astype(bool).mean(), "Title": pa.title_ok.dropna().astype(bool).mean(),
              "Journal": pa.journal_ok.dropna().astype(bool).mean(),
              "Other venue": pa.other_ok.dropna().astype(bool).mean()}
    summ = pd.DataFrame({"pooled": pooled, "median_doc": df[DETECT + FIELDS].median(),
                         "mean_doc": df[DETECT + FIELDS].mean(), "n_docs": df[DETECT + FIELDS].notna().sum()})
    summ.to_csv(out / "metrics_v2_summary.csv")
    print(summ.round(3).to_string())

    # figure: per-document boxes + points; pooled value as a diamond
    metrics = DETECT + FIELDS
    colors = ["#0072b2"] * len(DETECT) + ["#009e73"] * len(FIELDS)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    data = [df[m].dropna().values for m in metrics]
    bp = ax.boxplot(data, positions=range(len(metrics)), widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#222222", lw=2), whiskerprops=dict(color="#555555"),
                    capprops=dict(color="#555555"), boxprops=dict(edgecolor="#555555"))
    for b, c in zip(bp["boxes"], colors):
        b.set_facecolor(c)
        b.set_alpha(0.25)
    rng = np.random.default_rng(0)
    for i, (v, c) in enumerate(zip(data, colors)):
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=14, color=c, alpha=0.8, lw=0, zorder=3)
        ax.scatter(i, pooled[metrics[i]], marker="D", s=46, color="white", edgecolor="#222222", lw=1.2, zorder=4)
        ax.text(i + 0.31, pooled[metrics[i]], f"{pooled[metrics[i]]:.2f}", va="center", fontsize=8.5, color="#222222")
    ax.axvline(2.5, color="#bbbbbb", lw=0.8, ls="--")
    ymin = min(0.0, np.floor(min(np.nanmin(v) for v in data) * 10) / 10)
    ax.set_ylim(ymin - 0.03, 1.04)
    ax.set_xlim(-0.6, len(metrics) - 0.25)
    ax.set_xticks(range(len(metrics)), metrics, fontsize=10.5)
    ax.text(1, 1.075, "Finding references", ha="center", fontsize=10, transform=ax.get_xaxis_transform())
    ax.text(4.5, 1.075, "Field accuracy of matched references", ha="center", fontsize=10,
            transform=ax.get_xaxis_transform())
    ax.set_ylabel("Score per document")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.scatter([], [], marker="D", s=40, color="white", edgecolor="#222222", label="Pooled over all references")
    ax.scatter([], [], s=14, color="#777777", label="One gold document")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    n_ref = int(df.gold.sum())
    nj, no = int(pa.journal_ok.notna().sum()), int(pa.other_ok.notna().sum())
    fig.text(0.99, 0.01, f"{len(df)} gold documents, {n_ref:,} gold references; field accuracy over {nj:,} matched "
             f"journal articles and {no:,} other matched references with a venue.\n"
             f"Title correct = similarity \u2265{TITLE_OK}; venue correct = similarity \u2265{VENUE_OK} "
             f"or the same Web of Science journal.", ha="right", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out / "metrics_v2.png", dpi=400)
    plt.close(fig)
    print(f"-> {out / 'metrics_v2.png'}")


if __name__ == "__main__":
    main()
