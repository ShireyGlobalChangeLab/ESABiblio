"""Author co-citation network coloured by each author's primary taxon (v1 manuscript figure).

v1: VisualizeBibliography.R built the graph (authors joined when their works are cited in the same
ESA document; edge weight = number of such documents; node attribute dominant_taxon = the taxon
(phylum by default; --level group for plants & fungi / vertebrates / invertebrates, --level class for class) most often among the documents citing that author), kept the giant component
(coauthorship.gexf), and the figure was drawn in Tulip after a k-core filter and the largest
connected component (authors_graph_core_finalCC.tlpx). v1's EdgeBundling.ipynb bundled edges
with graph-tool.

Here: same graph from the v2 references (first authors of Web of Science-journal references, as in
scripts/figures_v1_style.py; taxonomy from the Darwin Core kingdom/phylum/class columns of references.csv).
  1. drop uncommon authors: keep those cited by >= --min-docs documents
  2. drop weak edges: keep pairs co-cited in >= --min-w documents
  3. optional k-core (--k), then the largest connected component
  4. Fruchterman-Reingold layout on log(1 + weight)
  5. edges bundled with datashader's hammer_bundle (--no-bundle draws straight lines);
     edges within one class take that class's colour, edges between classes are grey
Writes a PNG plus GraphML (for Tulip / Gephi) and a node table.

  python scripts/network_figure.py --min-docs 5 --min-w 3
"""
from __future__ import annotations

import argparse
import itertools
import random
import sys
from collections import Counter
from pathlib import Path

import igraph as ig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figures_v1_style import LIST_TIERS, first_author_clean  # noqa: E402

# Okabe-Ito + extensions; the most frequent classes get the most distinct colours
PALETTE = ["#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#56b4e9", "#f0e442", "#8c564b",
           "#7f3c8d", "#3969ac", "#80ba5a"]
GREY = "#bdbdbd"
# fixed class -> colour so figures made with different filters stay comparable
CLASS_COL = {"Mammalia": "#0072b2", "Aves": "#e69f00", "Magnoliopsida": "#009e73", "Testudines": "#d55e00",
             "Amphibia": "#cc79a7", "Insecta": "#56b4e9", "Bivalvia": "#f0e442", "Malacostraca": "#8c564b",
             "Gastropoda": "#7f3c8d", "Squamata": "#3969ac", "Arachnida": "#80ba5a", "Actinopterygii": "#332288",
             "Liliopsida": "#b07aa1", "Polypodiopsida": "#9c9c5e"}
# broad groups (--level group, the default)
GROUP_COL = {"Vertebrates": "#0072b2", "Invertebrates": "#d55e00", "Plants & fungi": "#009e73"}
# the four phyla that hold nearly all listed species (--level phylum, the default)
PHYLUM_COL = {"Chordata": "#0072b2", "Tracheophyta": "#009e73", "Arthropoda": "#d55e00", "Mollusca": "#e69f00"}


def broad_group(kingdom, phylum):
    """Plants & fungi / Vertebrates / Invertebrates from the GBIF kingdom and phylum (None if unknown).
    Uses the phylum, not the class: GBIF gives ray-finned fishes no class but does give them Chordata."""
    if kingdom in ("Plantae", "Fungi"):
        return "Plants & fungi"
    if kingdom == "Animalia":
        return "Vertebrates" if phylum == "Chordata" else "Invertebrates"
    return None


def taxon(r: pd.DataFrame, level: str) -> list:
    """Focal-species 'taxon' at the requested level (phylum, class or broad group), from the Darwin Core
    taxonomy columns of references.csv."""
    if level == "phylum":
        return list(r["phylum"])
    if level == "group":
        return [broad_group(k, p) for k, p in zip(r.kingdom, r.phylum)]
    return list(r["class"])


def build(refs: str, level: str = "group"):
    r = pd.read_csv(refs, low_memory=False,
                    usecols=["isReferencedBy", "kingdom", "phylum", "class", "referenceSource", "creator",
                             "firstCreator", "wosMatchMethod"])
    w = r[r.referenceSource.isin(LIST_TIERS) & r.wosMatchMethod.notna()].copy()
    w["author"] = [first_author_clean(x, f) for x, f in zip(w.creator, w.firstCreator)]
    w = w.dropna(subset=["author"])
    w["taxon"] = taxon(w, level)
    per = w.drop_duplicates(["isReferencedBy", "author"])
    dom = per.dropna(subset=["taxon"]).groupby("author")["taxon"].agg(lambda s: Counter(s).most_common(1)[0][0])
    n_docs = per.groupby("author").size()
    return per, dom, n_docs


def bundled_paths(lay, el, strength=1.0, bandwidth=0.05):
    """hammer_bundle the edges; returns one (n,2) array per edge, in edge order.

    strength < 1 relaxes each bundled path toward its straight line (0 = straight, 1 = fully bundled),
    matching points by fraction of arc length."""
    from datashader.bundling import hammer_bundle
    nodes = pd.DataFrame({"x": lay[:, 0], "y": lay[:, 1]})
    edges = pd.DataFrame({"source": el[:, 0], "target": el[:, 1]})
    b = hammer_bundle(nodes, edges, initial_bandwidth=bandwidth, decay=0.7, iterations=4, batch_size=20000)
    xy = b[["x", "y"]].to_numpy()
    brk = np.flatnonzero(np.isnan(xy[:, 0]))
    starts = np.r_[0, brk[:-1] + 1]
    paths = [xy[s:e] for s, e in zip(starts, brk) if e - s >= 2]
    if len(paths) != len(el):
        raise RuntimeError(f"bundling returned {len(paths)} paths for {len(el)} edges")
    if strength >= 1:
        return paths
    out = []
    for p, (i, j) in zip(paths, el):
        p = p.copy()
        p[0], p[-1] = lay[i], lay[j]          # the bundler may flip direction; pin to the edge's ends
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        t = (d / d[-1])[:, None] if d[-1] > 0 else np.linspace(0, 1, len(p))[:, None]
        out.append(strength * p + (1 - strength) * (lay[i] + t * (lay[j] - lay[i])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="D:/esabib_v2/output/references.csv")
    ap.add_argument("--out", default=str(ROOT / "output/figures_v2"))
    ap.add_argument("--min-docs", type=int, default=5, help="keep authors cited by >= this many documents")
    ap.add_argument("--min-w", type=int, default=3, help="keep edges co-cited in >= this many documents")
    ap.add_argument("--k", type=int, default=3, help="k-core threshold (trims pendant chains; 0 = off) (v1 used one in Tulip; value not recorded)")
    ap.add_argument("--n-classes", type=int, default=10, help="classes coloured; the rest are 'Other'")
    ap.add_argument("--no-bundle", action="store_true")
    ap.add_argument("--bundle-strength", type=float, default=0.5, help="0 = straight edges, 1 = fully bundled")
    ap.add_argument("--bandwidth", type=float, default=0.03, help="hammer_bundle initial bandwidth (larger = coarser bundles)")
    ap.add_argument("--edge-alpha", type=float, default=0.12, help="opacity of same-class edges (cross-class: 40%% of this)")
    ap.add_argument("--layout", choices=["fr", "fr-log", "kk", "drl"], default="kk",
                    help="kk = Kamada-Kawai (most even spread); fr = Fruchterman-Reingold unweighted; "
                         "fr-log = FR weighted by log(1+w), tightest clusters")
    ap.add_argument("--level", choices=["phylum", "group", "class"], default="phylum",
                    help="colour by GBIF phylum (Chordata, Tracheophyta, Arthropoda, Mollusca), by broad group "
                         "(plants & fungi / vertebrates / invertebrates) or by GBIF class")
    ap.add_argument("--seed", type=int, default=1, help="layout seed (igraph uses Python's random)")
    ap.add_argument("--name", default="author_network_taxon")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    per, dom, n_docs = build(a.refs, a.level)
    keep = set(n_docs[n_docs >= a.min_docs].index)
    per = per[per.author.isin(keep)]
    pairs = Counter()
    for _, g in per.groupby("isReferencedBy"):
        for p in itertools.combinations(sorted(g.author), 2):
            pairs[p] += 1
    e = pd.DataFrame([(x, y, n) for (x, y), n in pairs.items() if n >= a.min_w], columns=["a", "b", "weight"])
    g = ig.Graph.TupleList(e.itertuples(index=False), weights=True)
    g.vs["coreness"] = g.coreness()
    if a.k:
        g = g.induced_subgraph(np.flatnonzero(np.array(g.vs["coreness"]) >= a.k))
    g = g.connected_components().giant()
    names = g.vs["name"]
    g.vs["dominant_taxon"] = [dom.get(n, "Unknown") for n in names]
    g.vs["n_docs"] = [int(n_docs.get(n, 0)) for n in names]
    print(f"authors cited by >= {a.min_docs} docs: {len(keep)}; edges >= {a.min_w}: {len(e)}; "
          f"giant component: {g.vcount()} authors, {g.ecount()} edges")

    w8 = np.array(g.es["weight"], dtype=float)
    random.seed(a.seed)
    if a.layout == "fr-log":
        lay = g.layout_fruchterman_reingold(weights=list(np.log1p(w8)), niter=1000, grid=False)
    elif a.layout == "fr":
        lay = g.layout_fruchterman_reingold(niter=1500, grid=False)
    elif a.layout == "kk":
        lay = g.layout_kamada_kawai(maxiter=50 * g.vcount())
    else:
        lay = g.layout_drl()
    lay = np.array(lay.coords)
    lay = (lay - lay.min(0)) / (lay.max(0) - lay.min(0)).max()   # unit square for the bundler bandwidth
    g.vs["x"], g.vs["y"] = lay[:, 0].tolist(), lay[:, 1].tolist()

    counts = pd.Series(g.vs["dominant_taxon"]).value_counts()
    shown = [c for c in counts.index if c != "Unknown"][: a.n_classes]
    if a.level == "phylum":   # only the four main phyla get a colour; the rest are Other / unknown
        shown = [c for c in shown if c in PHYLUM_COL]
    fixed = {"phylum": PHYLUM_COL, "group": GROUP_COL, "class": CLASS_COL}[a.level]
    spare = iter(c for c in PALETTE if c not in fixed.values())
    col = {c: fixed.get(c) or next(spare, GREY) for c in shown}
    cls = g.vs["dominant_taxon"]
    node_col = [col.get(c, GREY) for c in cls]

    el = np.array(g.get_edgelist())
    paths = [lay[[i, j]] for i, j in el] if a.no_bundle else bundled_paths(lay, el, a.bundle_strength, a.bandwidth)
    same = np.array([cls[i] == cls[j] and cls[i] in col for i, j in el], dtype=bool)
    lw = 0.2 + 0.8 * (np.log1p(w8) / np.log1p(w8).max())

    fig, ax = plt.subplots(figsize=(12, 12))
    idx_x = np.flatnonzero(~same)
    ax.add_collection(LineCollection([paths[i] for i in idx_x], colors="#9e9e9e", linewidths=lw[idx_x],
                                     alpha=0.4 * a.edge_alpha, zorder=1, capstyle="round"))
    idx_s = np.flatnonzero(same)
    ax.add_collection(LineCollection([paths[i] for i in idx_s], colors=[node_col[el[i, 0]] for i in idx_s],
                                     linewidths=lw[idx_s], alpha=a.edge_alpha, zorder=2, capstyle="round"))
    nd = np.array(g.vs["n_docs"])
    ax.scatter(lay[:, 0], lay[:, 1], s=4 + 60 * (nd / nd.max()) ** 0.5, c=node_col, lw=0.3,
               edgecolors="white", alpha=0.95, zorder=3)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=col[c], label=f"{c} ({counts[c]})") for c in shown]
    n_other = g.vcount() - sum(counts[c] for c in shown)
    if n_other:
        handles.append(Line2D([], [], marker="o", ls="", color=GREY, label=f"Other / unknown ({n_other})"))
    ax.legend(handles=handles, title="Primary taxon" + {"class": " (class)", "phylum": " (phylum)"}.get(a.level, ""), loc="upper right", frameon=False, fontsize=9)
    ax.set_title(f"Co-cited author network: {g.vcount():,} authors cited by \u2265{a.min_docs} documents, "
                 f"{g.ecount():,} links co-cited in \u2265{a.min_w}" + ("" if a.no_bundle else " (edge-bundled)"),
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"{a.name}.png", dpi=400)
    plt.close(fig)

    g.write_graphml(str(out / f"{a.name}.graphml"))
    pd.DataFrame({"author": names, "dominant_taxon": cls, "n_docs": g.vs["n_docs"],
                  "coreness": g.vs["coreness"], "degree": g.degree(),
                  "strength": g.strength(weights="weight")}).to_csv(out / f"{a.name}_nodes.csv", index=False)
    a_r = g.assortativity_nominal(pd.Categorical(cls).codes.tolist(), directed=False)
    print(f"taxon assortativity = {a_r:.3f}; same-taxon edges = {same.mean():.1%}")
    print(f"-> {out / (a.name + '.png')}")


if __name__ == "__main__":
    main()
