"""Temporal Graph Network (TGN) on the v2 author co-citation events, rebuilt after v1.

v1 trained this model in code that was not kept in the repo; its architecture is recovered
from v1's saved weights (output/tgn_best.pt):
  memory          [n_authors, 64]           per-author state, updated by a GRU cell
  time_encoder    Linear(1,64) -> ReLU -> Linear(64,64)
  message_fn      Linear(64+64+64+3, 64) -> ReLU -> Linear(64,64)
                  (src memory, dst memory, time encoding, 3 edge features)
  memory_updater  GRUCell(64, 64)
  link_pred       Linear(128,64) -> ReLU -> Linear(64,64) -> ReLU -> Linear(64,1)
Loss: BCE(positive) + BCE(negative) (v1 started at 1.386 = 2 ln 2); 50 epochs; negatives are
in-batch (shuffled destinations), i.e. other active authors;
validation AUC every 3 epochs starting at epoch 2; the best epoch is kept.

Events: one per pair of first authors co-cited in the same ESA document (same definition as
scripts/figures_v1_style.py), timestamped with the document year. Edge features (as in v1's
NetworkMetrics notebook): taxonomic class, phylum (GBIF backbone) and document type, label-
encoded and scaled to [0, 1]. Split chronologically 70/15/15.

Stages:
  python scripts/tgn.py prepare   # events.csv + GBIF taxonomy cache (public API, no key)
  python scripts/tgn.py train     # tgn_best.pt, tgn_history.csv, tgn_training.png
  python scripts/tgn.py embed     # author_embeddings.csv, author_embeddings_temporal.csv
  python scripts/tgn.py figures   # author_embeddings_umap.png (VisualizeTGN.R equivalent)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from figures_v1_style import LIST_TIERS, first_author_clean  # noqa: E402

DIM, EDGE_DIM = 64, 3


# ------------------------------------------------------------------ prepare
def prepare(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(a.refs, low_memory=False,
                    usecols=["isReferencedBy", "phylum", "class", "documentType", "documentDate", "referenceSource",
                             "creator", "firstCreator", "wosMatchMethod"])
    w = r[r.referenceSource.isin(LIST_TIERS) & r.wosMatchMethod.notna()].copy()
    w["author"] = [first_author_clean(x, f) for x, f in zip(w.creator, w.firstCreator)]
    w["year"] = pd.to_datetime(w.documentDate, errors="coerce").dt.year
    w = w.dropna(subset=["author", "year"])
    rng = np.random.default_rng(0)
    ev = []
    for doc, g in w.groupby("isReferencedBy", sort=False):
        au = sorted(set(g.author))
        h = g.iloc[0]
        for a1, a2 in itertools.combinations(au, 2):
            if rng.random() < 0.5:  # undirected pairs: random orientation
                a1, a2 = a2, a1
            ev.append((int(h.year), a1, a2, doc, h.documentType, h["class"], h.phylum))
    ev = pd.DataFrame(ev, columns=["timestamp", "author1", "author2", "document_id", "doc_type", "class", "phylum"])
    # chronological, random order within a year (documents interleaved)
    ev = ev.sample(frac=1, random_state=0).sort_values("timestamp", kind="stable").reset_index(drop=True)
    ev.to_csv(out / "temporal_edges_tgn.csv", index=False)
    print(f"{len(ev)} events, {pd.unique(ev[['author1', 'author2']].values.ravel()).size} authors, "
          f"{ev.document_id.nunique()} documents, years {ev.timestamp.min()}-{ev.timestamp.max()}; "
          f"taxonomy matched for {w['class'].notna().mean():.1%} of references")


# ------------------------------------------------------------------ model
def build(n_nodes):
    import torch
    import torch.nn as nn

    class TGN(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("memory", torch.zeros(n_nodes, DIM))
            self.register_buffer("last_t", torch.zeros(n_nodes))
            self.time_encoder = nn.Sequential(nn.Linear(1, DIM), nn.ReLU(), nn.Linear(DIM, DIM))
            self.message_fn = nn.Sequential(nn.Linear(3 * DIM + EDGE_DIM, DIM), nn.ReLU(), nn.Linear(DIM, DIM))
            self.memory_updater = nn.GRUCell(DIM, DIM)
            self.link_pred = nn.Sequential(nn.Linear(2 * DIM, DIM), nn.ReLU(), nn.Linear(DIM, DIM), nn.ReLU(),
                                           nn.Linear(DIM, 1))

        def reset(self):
            self.memory.zero_()
            self.last_t.zero_()

        def updated_memory(self, nodes, pend):
            """Memory of `nodes` after applying the pending (previous-batch) messages, with grad."""
            mem = self.memory[nodes]
            if pend is None:
                return mem
            src, dst, t, ef = pend
            # each event sends a message to both endpoints; the last message per node wins (TGN 'last')
            tgt = torch.cat([src, dst])
            other = torch.cat([dst, src])
            tt = torch.cat([t, t])
            eff = torch.cat([ef, ef])
            dt = (tt - self.last_t[tgt]).unsqueeze(1) / 10.0
            msg = self.message_fn(torch.cat([self.memory[tgt], self.memory[other], self.time_encoder(dt), eff], 1))
            order = torch.arange(len(tgt), device=tgt.device)
            last = torch.full((self.memory.shape[0],), -1, dtype=torch.long, device=tgt.device)
            last.scatter_reduce_(0, tgt, order, reduce="amax")
            pos = last[nodes]
            has = pos >= 0
            out = mem.clone()
            if has.any():
                out[has] = self.memory_updater(msg[pos[has]], mem[has])
            return out

        def commit(self, pend):
            """Apply pending messages to the stored memory (no grad)."""
            if pend is None:
                return
            src, dst, t, _ = pend
            nodes = torch.unique(torch.cat([src, dst]))
            with torch.no_grad():
                self.memory[nodes] = self.updated_memory(nodes, pend)
                self.last_t[src] = t
                self.last_t[dst] = t

        def score(self, hs, hd):
            return self.link_pred(torch.cat([hs, hd], 1)).squeeze(1)

    return TGN()


def run_epoch(model, data, idx, opt, bs, n_nodes, train=True, seed=0):
    """Stream events in order. Returns mean loss and (labels, scores)."""
    import torch
    import torch.nn.functional as F
    src, dst, t, ef = data
    g = torch.Generator().manual_seed(seed)
    pend = model._pend if hasattr(model, "_pend") else None
    losses, ys, ss = [], [], []
    for b0 in range(idx[0], idx[1], bs):
        b1 = min(b0 + bs, idx[1])
        s, d, tt, e = src[b0:b1], dst[b0:b1], t[b0:b1], ef[b0:b1]
        # in-batch negatives: a shuffled batch destination, so negatives are active authors too
        # (uniform random authors are mostly not yet active, which makes the task trivially easy)
        neg = d[torch.randperm(b1 - b0, generator=g)]
        nodes = torch.unique(torch.cat([s, d, neg]))
        with torch.set_grad_enabled(train):
            h = model.updated_memory(nodes, pend)
            pos_map = torch.full((n_nodes,), -1, dtype=torch.long)
            pos_map[nodes] = torch.arange(len(nodes))
            hs, hd, hn = h[pos_map[s]], h[pos_map[d]], h[pos_map[neg]]
            ps, ns = model.score(hs, hd), model.score(hs, hn)
            loss = (F.binary_cross_entropy_with_logits(ps, torch.ones_like(ps)) +
                    F.binary_cross_entropy_with_logits(ns, torch.zeros_like(ns)))
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(loss.item())
        if not train:
            ys.append(np.r_[np.ones(len(ps)), np.zeros(len(ns))])
            ss.append(np.r_[ps.detach().numpy(), ns.detach().numpy()])
        model.commit(pend)
        pend = (s, d, tt, e)
    model._pend = pend
    return float(np.mean(losses)), (np.concatenate(ys) if ys else None, np.concatenate(ss) if ss else None)


def load_events(out: Path):
    import torch
    ev = pd.read_csv(out / "temporal_edges_tgn.csv")
    authors = np.array(sorted(pd.unique(ev[["author1", "author2"]].values.ravel())))
    aid = {a: i for i, a in enumerate(authors)}
    feats = []
    for col in ("class", "phylum", "doc_type"):
        codes = pd.Categorical(ev[col].fillna("Unknown")).codes.astype(float)
        feats.append(codes / max(1, codes.max()))
    data = (torch.tensor(ev.author1.map(aid).values), torch.tensor(ev.author2.map(aid).values),
            torch.tensor(ev.timestamp.values, dtype=torch.float32),
            torch.tensor(np.stack(feats, 1), dtype=torch.float32))
    return ev, authors, data


def splits(n, train=0.70, val=0.15):
    a, b = int(n * train), int(n * (train + val))
    return (0, a), (a, b), (b, n)


def train(a):
    import torch
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    ev, authors, data = load_events(out)
    n = len(ev) if not a.limit else min(a.limit, len(ev))
    data = tuple(x[:n] for x in data)
    tr, va, te = splits(n)
    model = build(len(authors))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    hist, best = [], -1.0
    print(f"{n} events ({tr[1]} train / {va[1] - va[0]} val / {te[1] - te[0]} test), {len(authors)} authors", flush=True)
    for ep in range(a.epochs):
        t0 = time.time()
        model.reset()
        model._pend = None
        model.train()
        loss, _ = run_epoch(model, data, tr, opt, a.batch, len(authors), True, seed=ep)
        row = {"epoch": ep, "loss": loss, "val_auc": np.nan, "seconds": round(time.time() - t0, 1)}
        if ep % 3 == 2:
            model.eval()
            vl, (y, s) = run_epoch(model, data, va, None, a.batch, len(authors), False, seed=10_000)
            row["val_auc"] = roc_auc_score(y, s)
            row["val_loss"] = vl
            if row["val_auc"] > best:
                best = row["val_auc"]
                torch.save({k: v for k, v in model.state_dict().items()}, out / "tgn_best.pt")
        hist.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        pd.DataFrame(hist).to_csv(out / "tgn_history.csv", index=False)
    # test AUC with the best weights: replay train + val to build memory, then score test
    model.load_state_dict(torch.load(out / "tgn_best.pt"))
    model.reset()
    model._pend = None
    model.eval()
    run_epoch(model, data, (0, va[1]), None, a.batch, len(authors), False, seed=1)
    _, (y, s) = run_epoch(model, data, te, None, a.batch, len(authors), False, seed=20_000)
    test_auc = roc_auc_score(y, s)
    json.dump({"best_val_auc": best, "test_auc": test_auc, "events": n, "authors": len(authors)},
              open(out / "tgn_metrics.json", "w"), indent=1)
    print(f"best val AUC {best:.3f}, test AUC {test_auc:.3f}")
    plot_history(out)


def plot_history(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.read_csv(out / "tgn_history.csv")
    v = h.dropna(subset=["val_auc"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h.epoch, h.loss)
    ax[0].set(title="Training Loss", xlabel="Epoch", ylabel="Loss")
    ax[1].plot(v.epoch, v.val_auc, "o-")
    ax[1].set(title="Validation AUC", xlabel="Epoch", ylabel="AUC")
    for x in ax:
        x.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "tgn_training.png", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ embeddings
def embed(a):
    import torch
    out = Path(a.out)
    ev, authors, data = load_events(out)
    model = build(len(authors))
    model.load_state_dict(torch.load(out / "tgn_best.pt"))
    model.reset()
    model._pend = None
    model.eval()
    years = ev.timestamp.values
    snaps = []
    bounds = np.flatnonzero(np.r_[True, years[1:] != years[:-1], True])
    for i in range(len(bounds) - 1):  # one year at a time; snapshot after each year
        y0, y1 = bounds[i], bounds[i + 1]
        run_epoch(model, data, (y0, y1), None, a.batch, len(authors), False, seed=i)
        model.commit(model._pend)
        model._pend = None
        active = torch.unique(torch.cat([data[0][y0:y1], data[1][y0:y1]])).numpy()
        m = model.memory[active].numpy()
        df = pd.DataFrame(m, columns=[str(k) for k in range(DIM)])
        df.insert(0, "author", authors[active])
        df["timestamp"] = int(years[y0])
        snaps.append(df)
    final = pd.DataFrame(model.memory.numpy(), columns=[str(k) for k in range(DIM)])
    final.insert(0, "author", authors)
    final.to_csv(out / "author_embeddings.csv", index=False)
    pd.concat(snaps).to_csv(out / "author_embeddings_temporal.csv", index=False)
    print(f"author_embeddings.csv ({len(final)}), author_embeddings_temporal.csv ({sum(len(s) for s in snaps)} rows; "
          f"authors active in each year)")


def figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap
    from sklearn.cluster import HDBSCAN
    from collections import Counter
    from matplotlib.lines import Line2D
    from network_figure import CLASS_COL, GREY, GROUP_COL, PALETTE, broad_group
    out = Path(a.out)
    e = pd.read_csv(out / "author_embeddings.csv")
    ev = pd.read_csv(out / "temporal_edges_tgn.csv", usecols=["author1", "author2", "document_id", "class", "phylum"])
    if a.level == "group":
        # broad group (plants & fungi / vertebrates / invertebrates) from the phylum, as in network_figure.py
        tax = pd.read_csv(ROOT / "data" / "gbif_taxonomy.csv").dropna(subset=["phylum"])
        kingdom_of = tax.drop_duplicates("phylum").set_index("phylum").kingdom
        ev["class"] = [broad_group(kingdom_of.get(p), p) for p in ev.phylum]
    else:
        # GBIF gives ray-finned fishes no class; every Chordata species without one in data/gbif_taxonomy.csv is a
        # ray-finned fish (Cypriniformes, Perciformes, Acipenseriformes, ...), so label them Actinopterygii
        ev.loc[ev["class"].isna() & ev.phylum.eq("Chordata"), "class"] = "Actinopterygii"
    deg = pd.concat([ev.author1, ev.author2]).value_counts()
    keep = e[e.author.isin(deg[deg >= a.min_events].index)].reset_index(drop=True)
    # dominant taxon = most common class (or broad group) among the documents citing the author (as in network_figure.py)
    ad = pd.concat([ev[["author1", "document_id", "class"]].rename(columns={"author1": "author"}),
                    ev[["author2", "document_id", "class"]].rename(columns={"author2": "author"})])
    ad = ad.drop_duplicates(["author", "document_id"]).dropna(subset=["class"])
    dom = ad.groupby("author")["class"].agg(lambda s: Counter(s).most_common(1)[0][0])
    keep["dominant_taxon"] = keep.author.map(dom).fillna("Unknown")

    xy = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(keep.iloc[:, 1:65].values)
    # coarse clusters: at least ~1% of the authors each
    mcs = max(50, len(keep) // 100)
    cl = HDBSCAN(min_cluster_size=mcs, min_samples=10).fit_predict(xy)
    keep[["x", "y"]] = xy
    keep["cluster"] = cl
    keep["n_events"] = keep.author.map(deg).astype(int)
    # cluster summary: size, purity of the dominant class, best-connected authors
    rows = []
    for c, g in keep[keep.cluster >= 0].groupby("cluster"):
        vc = g.dominant_taxon.value_counts()
        rows.append({"cluster": c, "n_authors": len(g), "top_taxon": vc.index[0], "top_taxon_share": vc.iloc[0] / len(g),
                     "x": g.x.median(), "y": g.y.median(),
                     "top_authors": "; ".join(g.nlargest(5, "n_events").author)})
    cs = pd.DataFrame(rows).sort_values("n_authors", ascending=False).reset_index(drop=True)

    counts = keep.dominant_taxon.value_counts()
    shown = [c for c in counts.index if c != "Unknown"][:10]
    fixed = GROUP_COL if a.level == "group" else CLASS_COL
    spare = iter(c for c in PALETTE if c not in fixed.values())
    col = {c: fixed.get(c) or next(spare, GREY) for c in shown}
    pc = np.array([col.get(c, GREY) for c in keep.dominant_taxon])
    # number clusters by size (1 = largest) and list them in a key instead of labelling authors on the plot:
    # the most-connected authors are generalists that all sit in one spot, so their labels always collide
    cs["label"] = np.arange(1, len(cs) + 1)
    cs.to_csv(out / "author_embeddings_clusters.csv", index=False)
    keep["cluster_label"] = keep.cluster.map(cs.set_index("cluster").label).astype("Int64")
    keep[["author", "x", "y", "cluster_label", "dominant_taxon", "n_events"]].to_csv(
        out / "author_embeddings_umap.csv", index=False)

    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_axes([0.01, 0.02, 0.62, 0.9])
    other = ~keep.dominant_taxon.isin(shown).values
    ax.scatter(xy[other, 0], xy[other, 1], s=3, c=GREY, alpha=0.4, lw=0, zorder=1)
    ax.scatter(xy[~other, 0], xy[~other, 1], s=4, c=pc[~other], alpha=0.7, lw=0, zorder=2)
    for _, r in cs.iterrows():   # cluster number at its median
        ax.text(r.x, r.y, str(r.label), fontsize=8, weight="bold", ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="#555555", lw=0.5, alpha=0.9))
    lo, hi = np.percentile(xy, 0.5, axis=0), np.percentile(xy, 99.5, axis=0)   # trim far outliers
    pad = 0.04 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set(xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", color=col[c], label=c) for c in shown]
    if other.any():
        handles.append(Line2D([], [], marker="o", ls="", color=GREY, label="Other / unknown"))
    fig.legend(handles=handles, title="Primary taxon" + (" (class)" if a.level == "class" else ""), loc="upper left", bbox_to_anchor=(0.64, 0.93),
               frameon=False, fontsize=9, title_fontsize=10, ncol=2, columnspacing=1.2)
    key = ["Clusters (HDBSCAN): size, main taxon (share), most-connected authors"]
    for _, r in cs.iterrows():
        names = "; ".join(r.top_authors.split("; ")[:3])
        key.append(f"{r.label:>2}  n={r.n_authors:,}  {r.top_taxon} ({r.top_taxon_share:.0%})\n      {names}")
    fig.text(0.64, 0.74, "\n".join(key), fontsize=7.5, va="top", ha="left", family="monospace", linespacing=1.35)
    fig.suptitle(f"TGN author embeddings (UMAP): {len(keep):,} authors with ≥{a.min_events} co-citation events",
                 x=0.33, y=0.97, fontsize=11)
    fig.savefig(out / "author_embeddings_umap.png", dpi=300)
    plt.close(fig)
    print(f"author_embeddings_umap.png ({len(cs)} clusters, min size {mcs}; noise {np.mean(cl < 0):.0%}); "
          f"author_embeddings_clusters.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "train", "embed", "figures", "plot"])
    ap.add_argument("--refs", default="D:/esabib_v2/output/references.csv")
    ap.add_argument("--out", default=str(ROOT / "output/tgn_v2"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=None, help="first N events only (smoke test)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min-events", type=int, default=20)
    ap.add_argument("--level", choices=["class", "group"], default="class",
                    help="figures: colour the UMAP by GBIF class or by broad group (plants & fungi / vertebrates / invertebrates)")
    a = ap.parse_args()
    {"prepare": prepare, "train": train, "embed": embed, "figures": figures,
     "plot": lambda a: plot_history(Path(a.out))}[a.stage](a)


if __name__ == "__main__":
    main()
