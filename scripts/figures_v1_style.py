"""Recreate the v1 manuscript figures from the v2 outputs.

v1 figures (2023_12_16_ESABestAvailableScience):
  scripts/metrics.png            VisualizeBibliography.R  gold-set recall / precision boxplot
  output/wordcloud.png           VisualizeBibliography.R  journals cited > 15 times
  output/modularity_over_time.png NetworkMetrics.ipynb    Louvain Q of the co-citation network per window
  output/author_trajectories.png NetworkMetrics.ipynb    degree centrality of 5 authors over time
  output/bumpplot.png            (script not in repo)     top-10 authors by degree per window
  output/betweennessHeat.png     VisualizeTGN.R          betweenness rank per author x window
  output/tgn_training.png        (TGN model; not recreated: training code is not in the v1 repo)

Network definition (same as v1): an edge joins the first authors of two references cited in the
same ESA document; only references in Web of Science-indexed journals (v1's raw tables held only
those); windows are 5 years wide, one starting at each document year that has data.

  python scripts/figures_v1_style.py --refs D:/esabib_v2/output/references.csv --out output/figures_v2
"""
from __future__ import annotations

import argparse
import itertools
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import igraph as ig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esabib.evaluate import norm  # noqa: E402
from esabib.venues import _expand  # noqa: E402

LIST_TIERS = ["reference_list", "docket_reference_list"]
INSTITUTION = re.compile(r"universit|institut|department|center|centre|agency|survey|laborator|\blab\b|"
                         r"program|society|association|committee|organi[sz]ation|service|council|"
                         r"commission|museum|foundation|government|national|state of|county|"
                         r"conservancy|district|fund\b|office|team|group\b", re.I)


# ------------------------------------------------------------------ authors
def first_author_clean(authors: str, first: str) -> str | None:
    """'Wolf, S. and R. Smith' -> 'Wolf, S'  (v1 key: 'Last, INITIALS'); None for institutions."""
    s = str(authors if isinstance(authors, str) and authors.strip() else first or "")
    s = re.sub(r"^\s*\d+[.)]\s*", "", s).strip()
    if not s or INSTITUTION.search(s[:60]) or re.search(r"U\.?S\.?|\d", s[:20]):
        return None
    sur = r"((?:(?:[Vv]an|[Dd]e|[Dd]el|[Dd]e la|[Vv]on|[Dd]u|[Ll]e|[Dd]a|[Dd]i|St\.?|Mc|Mac)\s)?[A-Z][\w'\u00C0-\u024F\-]+)"
    m = (re.match(sur + r",\s*((?:[A-Z][a-z]*\.?[\s\-]*){1,4})", s)              # Wolf, S. / Wolf, Steven R.
         or re.match(sur + r"\s+([A-Z]{1,3})\b(?![a-z])", s))                     # Pleasants JM
    if m:
        last, given = m.group(1), m.group(2)
    else:
        m = re.match(r"((?:[A-Z][a-z]*\.?\s*-?){1,3})\s+" + sur, s)               # S. Wolf / Steven Wolf
        if not m:
            return None
        given, last = m.group(1), m.group(2)
    initials = "".join(re.findall(r"[A-Z]", given))
    if not initials or len(last) < 2 or last.isupper():
        return None
    return f"{last}, {initials}"


# ------------------------------------------------------------------ journals
def journal_index() -> dict[str, str]:
    idx = {}
    for f in ("SCIE", "SSCI", "ESCI"):
        p = ROOT / "data" / f"{f}.csv"
        if p.exists():
            for t in pd.read_csv(p, usecols=["Journal title"])["Journal title"].dropna():
                idx.setdefault(norm(t), t)
    return idx


def wos_title(container, idx):
    if not isinstance(container, str):
        return None
    for k in (norm(container), _expand(container)):
        if k in idx:
            return idx[k]
    return None


# ------------------------------------------------------------------ figures
def fig_metrics(gold_dir: Path, out: Path):
    v1 = pd.read_csv(gold_dir / "v1_per_doc.csv")
    v2 = pd.read_csv(gold_dir / "v2_per_doc.csv")
    data = [x.dropna() for x in (v1.recall, v2.recall, v1.precision, v2.precision)]  # precision undefined if nothing extracted
    labels = ["v1\nRecall", "v2\nRecall", "v1\nPrecision", "v2\nPrecision"]
    colors = ["#56b4e9", "#0072b2", "#e69f00", "#d55e00"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bp = ax.boxplot(data, patch_artist=True, widths=0.75,
                    medianprops=dict(color="#333333", lw=2.5), whiskerprops=dict(color="#333333", lw=1.2),
                    capprops=dict(lw=0), flierprops=dict(marker="o", mfc="#333333", mec="#333333", ms=5),
                    boxprops=dict(edgecolor="#333333", lw=1.2))
    for b, c in zip(bp["boxes"], colors):
        b.set_facecolor(c)
    ax.set_xticks(range(1, 5), labels, fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_ylabel("Metric Value", fontsize=14)
    ax.set_xlabel("Performance Metric", fontsize=14)
    ax.grid(color="#d9d9d9", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.99, 0.02, f"{len(v2)} gold documents; v1 precision n={len(data[2])} (v1 extracted nothing from {len(v1) - len(data[2])})", transform=ax.transAxes, ha="right", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(out / "metrics.png", dpi=400)
    plt.close(fig)


def fig_wordcloud(w: pd.DataFrame | None, out: Path):
    from wordcloud import WordCloud
    if w is None:                           # --wordcloud-only: redraw from the saved counts
        counts = pd.read_csv(out / "wordcloud_journals.csv", index_col=0).n_citations
    else:
        counts = w.journal.value_counts()
        counts = counts[counts > 15]        # v1 threshold
        counts.rename("n_citations").to_csv(out / "wordcloud_journals.csv")
    counts = counts.head(100)               # v1 had ~90 journals above the threshold; keep the cloud legible
    pal = ["#3db5bb", "#4fa8c4", "#6aa1d0", "#86b07a", "#9aa85c", "#b3a35c", "#c2a25a", "#5fb38f", "#47ad9d", "#7fb05f"]
    rng = np.random.default_rng(1)
    colour = {j: pal[rng.integers(len(pal))] for j in counts.index}
    wc = WordCloud(width=4400, height=2200,   # landscape, ~half a page at full text width
                   background_color="white", prefer_horizontal=1.0,
                   max_words=len(counts), relative_scaling=0.6, min_font_size=8, random_state=3,
                   font_path="C:/Windows/Fonts/arial.ttf" if Path("C:/Windows/Fonts/arial.ttf").exists() else None, margin=10, color_func=lambda word, **k: colour.get(word, pal[0]))
    wc.generate_from_frequencies(counts.to_dict())
    wc.to_file(str(out / "wordcloud.png"))


def windows_from(edges: pd.DataFrame, width=5):
    years = sorted(edges.year.unique())
    return [(y, y + width - 1) for y in years if y + width - 1 <= max(years)]  # complete windows only


def window_graph(edges, y0, y1):
    e = edges[(edges.year >= y0) & (edges.year <= y1)]
    if e.empty:
        return None
    e = e.groupby(["a1", "a2"], as_index=False).weight.sum()
    return ig.Graph.TupleList(e[["a1", "a2", "weight"]].itertuples(index=False), weights=True)


def network_stats(edges: pd.DataFrame, top_n=10):
    rows, comm, cents = [], [], []
    for y0, y1 in windows_from(edges):
        g = window_graph(edges, y0, y1)
        if g is None or g.vcount() < 3:
            continue
        period = f"{y0}-{y1}"
        n = g.vcount()
        names = g.vs["name"]
        deg = np.array(g.degree()) / (n - 1)
        # unweighted, normalised -- as networkx defaults in the v1 notebook
        btw = np.array(g.betweenness(directed=False)) * (2 / ((n - 1) * (n - 2)) if n > 2 else 1)
        try:
            eig = np.array(g.eigenvector_centrality(scale=False))
        except Exception:
            eig = np.zeros(n)
        part = g.community_multilevel()
        comm.append({"period": period, "year_start": y0, "num_communities": len(part),
                     "modularity": g.modularity(part), "num_nodes": n, "num_edges": g.ecount()})
        cents.append({"period": period, "year_start": y0, "degree": dict(zip(names, deg))})
        for metric, v in (("degree", deg), ("eigenvector", eig), ("betweenness", btw)):
            order = np.argsort(-v, kind="stable")[:top_n]
            rows += [{"period": period, "year_start": y0, "author": names[i], "metric": metric,
                      "value": float(v[i]), "rank": r + 1} for r, i in enumerate(order)]
        print(f"  {period}: {n} authors, {g.ecount()} edges, Q={comm[-1]['modularity']:.3f}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(comm), cents


def fig_modularity(comm: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(comm.year_start, comm.modularity, "o-")
    ax.set_xlabel("Year")
    ax.set_ylabel("Modularity Q")
    ax.set_title("Network Fragmentation Over Time")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "modularity_over_time.png", dpi=300)
    plt.close(fig)


def fig_trajectories(top: pd.DataFrame, cents, out: Path):
    # v1 took the first 5 keys of an unsorted dict (all from the 1978 window); here: the 5 authors
    # that are most often in a window's top 20 by degree, as the notebook comment intended.
    appear = Counter()
    for c in cents:
        appear.update(a for a, _ in sorted(c["degree"].items(), key=lambda kv: -kv[1])[:20])
    authors = [a for a, _ in appear.most_common(5)]
    fig, ax = plt.subplots(figsize=(12, 6))
    for a in authors:
        ax.plot([c["year_start"] for c in cents], [c["degree"].get(a, 0) for c in cents], "o-", label=a, alpha=0.7)
    ax.set_xlabel("Year")
    ax.set_ylabel("Degree Centrality")
    ax.set_title("Author Influence Trajectories")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "author_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _sigmoid(x0, y0, x1, y1, n=40, k=10):
    t = np.linspace(0, 1, n)
    s = 1 / (1 + np.exp(-k * (t - 0.5)))
    s = (s - s[0]) / (s[-1] - s[0])
    return x0 + (x1 - x0) * t, y0 + (y1 - y0) * s


def fig_bump(top: pd.DataFrame, out: Path):
    d = top[top.metric == "degree"]
    authors = d.author.unique()
    cmap = plt.get_cmap("hsv")
    col = {a: cmap(i / max(1, len(authors))) for i, a in enumerate(sorted(authors))}
    fig, ax = plt.subplots(figsize=(8, 8))
    for a, g in d.sort_values("year_start").groupby("author"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            if g.year_start[i + 1] - g.year_start[i] <= 1:
                x, y = _sigmoid(g.year_start[i], g["rank"][i], g.year_start[i + 1], g["rank"][i + 1])
                ax.plot(x, y, color=col[a], lw=2, alpha=0.8, zorder=1)
        ax.scatter(g.year_start, g["rank"], color=col[a], s=45, zorder=2)
    last = d[d.year_start == d.year_start.max()]
    for r in last.itertuples():
        ax.text(r.year_start + 0.4, r.rank, r.author, color=col[r.author], va="center", fontsize=9)
    ax.set_ylim(d["rank"].max() + 0.5, 0.5)
    ax.set_yticks(range(1, int(d["rank"].max()) + 1))
    ax.set_xlim(d.year_start.min() - 2, d.year_start.max() + 7)
    ax.set_xlabel("Period Start", fontsize=12)
    ax.set_ylabel("Rank", fontsize=12)
    ax.set_title("Author Rank Over Time", loc="left", fontsize=14)
    ax.grid(color="#ebebeb")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "bumpplot.png", dpi=400)
    plt.close(fig)


def fig_betweenness(top: pd.DataFrame, out: Path):
    b = top[top.metric == "betweenness"]
    periods = sorted(b.period.unique(), key=lambda p: int(p[:4]))
    order = b.groupby("author")["rank"].mean().sort_values().index.tolist()   # reorder(author, -rank)
    m = b.pivot_table(index="author", columns="period", values="rank").reindex(index=order, columns=periods)
    h = max(6, 0.12 * len(order) + 2)
    fig, ax = plt.subplots(figsize=(9, h))
    cm = plt.get_cmap("viridis_r").copy()
    cm.set_bad("white")
    im = ax.imshow(np.ma.masked_invalid(m.values), aspect="auto", cmap=cm, vmin=1, vmax=10, interpolation="none")
    ax.set_xticks(range(len(periods)), periods, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(order)), order, fontsize=6.5)
    ax.set_xticks(np.arange(-.5, len(periods)), minor=True)
    ax.set_yticks(np.arange(-.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Author Interdisciplinarity by Period", loc="left")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.02, pad=0.06, shrink=0.25)
    cb.set_label("Rank")
    fig.tight_layout()
    fig.savefig(out / "betweennessHeat.png", dpi=400)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="D:/esabib_v2/output/references.csv")
    ap.add_argument("--gold", default=str(ROOT / "output/gold"))
    ap.add_argument("--out", default=str(ROOT / "output/figures_v2"))
    ap.add_argument("--wordcloud-only", action="store_true", help="redraw wordcloud.png from wordcloud_journals.csv")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.wordcloud_only:
        fig_wordcloud(None, out)
        print("wordcloud.png")
        return

    fig_metrics(Path(a.gold), out)
    print("metrics.png")

    r = pd.read_csv(a.refs, low_memory=False,
                    usecols=["isReferencedBy", "documentType", "documentDate", "referenceSource", "creator",
                             "firstCreator", "source", "wosMatchMethod"])
    w = r[r.referenceSource.isin(LIST_TIERS) & r.wosMatchMethod.notna()].copy()
    idx = journal_index()
    w["journal"] = [wos_title(c, idx) or (c.upper() if isinstance(c, str) else None) for c in w.source]
    w["journal"] = w.journal.str.upper()
    fig_wordcloud(w, out)
    print("wordcloud.png")

    w["author"] = [first_author_clean(a, f) for a, f in zip(w.creator, w.firstCreator)]
    w["year"] = pd.to_datetime(w.documentDate, errors="coerce").dt.year
    w = w.dropna(subset=["author", "year"])
    w["year"] = w.year.astype(int)
    pairs = defaultdict(int)
    doc_year = {}
    for doc, g in w.groupby("isReferencedBy"):
        au = sorted(set(g.author))
        y = int(g.year.iloc[0])
        doc_year[doc] = y
        for p in itertools.combinations(au, 2):
            pairs[(y,) + p] += 1
    edges = pd.DataFrame([(y, a1, a2, n) for (y, a1, a2), n in pairs.items()],
                         columns=["year", "a1", "a2", "weight"])
    print(f"network: {len(doc_year)} documents, {w.author.nunique()} first authors, {len(edges)} yearly edges")
    edges.to_csv(out / "temporal_edges.csv", index=False)

    top, comm, cents = network_stats(edges)
    top.to_csv(out / "top_authors_per_period.csv", index=False)
    comm.to_csv(out / "community_evolution.csv", index=False)
    fig_modularity(comm, out)
    fig_trajectories(top, cents, out)
    fig_bump(top, out)
    fig_betweenness(top, out)
    pd.DataFrame([{"documents": len(doc_year), "references_wos": len(w), "first_authors": w.author.nunique(),
                   "edges_yearly": len(edges), "windows": len(comm)}]).to_csv(out / "summary_statistics.csv", index=False)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
