"""Draw every figure and write every LaTeX table of the report from the results.

The numbers in the report come straight from ``results/*.json``; nothing is
typed by hand.

Usage (from the repo root, after ``ablation`` and ``faiss_index``; the merged-variants
table also needs ``ablation --data processed_data/merged --out results/merged``)::

    python -m src.evaluation.report_assets           # docs/figures and docs/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.time_split import DATA_DIR, load_split

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

#: Name used in the text of the report for each model.
LABELS = {
    "popularity": "Popularity",
    "itemknn": "Item-kNN",
    "bpr": "BPR-MF",
    "content_text": "Text kNN",
    "content_image": "Image kNN",
    "text": "Text only",
    "image": "Image only",
    "text+image": "Text + image",
    "text+image+title": "Text + image + title",
    "text+image+collab": "Text + image + IDs",
    "text+bpr": "Text + BPR",
    "image+bpr": "Image + BPR",
    "text+image+bpr": "Text + image + BPR",
    "text+image+title+bpr": "Content tower + BPR",
    "full": "Two-tower",
    "full+bpr": "Two-tower + BPR",
    "fusion_early": "Early (concatenation)",
    "fusion_mean": "Equal average",
    "fusion_late": "Late (score average)",
    "no_id_dropout": "No ID dropout",
    "shuffled_images": "Shuffled images",
}
SETTINGS = ("overall", "warm", "cold")

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def grouped_bars(ax, stage: dict, names: list[str], settings=("warm", "cold"), colors=(BLUE, ORANGE)) -> None:
    """Horizontal grouped bars of Recall@20 with the std over seeds.

    Args:
        ax: Matplotlib axes.
        stage: One stage of ``ablation.json``.
        names: Variants, first one on top.
        settings: Settings to draw, one colour each.
        colors: Bar colours.
    """
    legend = {"overall": "All products", "warm": "Known products", "cold": "New products"}
    h = 0.8 / len(settings)
    y = np.arange(len(names))
    for j, (s, c) in enumerate(zip(settings, colors)):
        v = [stage["variants"][n]["mean"][s]["recall@20"] for n in names]
        sd = [stage["variants"][n]["std"][s]["recall@20"] for n in names]
        pos = y + (j - (len(settings) - 1) / 2) * h
        ax.barh(pos, v, h * 0.9, color=c, label=legend[s])
        ax.errorbar(v, pos, xerr=sd, fmt="none", ecolor=INK, elinewidth=0.8)
        for p, a, b in zip(pos, v, sd):
            ax.text(a + b + 0.002, p, f"{a:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [LABELS[n] for n in names], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Recall@20 (test)")
    ax.margins(x=0.1)


def fig_results(res: dict, out: Path) -> None:
    """Main comparison on known and new products."""
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    grouped_bars(ax, res["test"], ["popularity", "itemknn", "bpr", "content_text", "content_image",
                                   "full", "full+bpr", "text+image+title+bpr"])
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=2)
    fig.savefig(out / "results.pdf")
    fig.savefig(out / "results.png", dpi=200)
    plt.close(fig)


def fig_modalities(res: dict, out: Path) -> None:
    """Required ablation: text, image, both, both + collaborative signal."""
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    grouped_bars(ax, res["test"], ["text", "image", "text+image", "text+image+collab", "text+image+bpr"],
                 SETTINGS, (AQUA, BLUE, ORANGE))
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=3)
    fig.savefig(out / "modalities.pdf")
    fig.savefig(out / "modalities.png", dpi=200)
    plt.close(fig)


def fig_dataset(data: Path, out: Path) -> None:
    """Long tail of item popularity, and reviews per quarter with the split."""
    split = load_split(data)
    parts = [split[k] for k in ("train", "val", "test")]
    inter = pd.concat(parts)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    counts = np.sort(np.bincount(inter["item_idx"]))[::-1]
    a.plot(np.arange(1, len(counts) + 1), counts, color=BLUE, lw=2)
    a.set_yscale("log")
    a.set_xlabel("Product, by popularity rank")
    a.set_ylabel("Reviews (log scale)")
    top = counts[: round(0.1 * len(counts))].sum() / counts.sum()
    a.set_title(f"The top 10 % of products get {100 * top:.0f} % of reviews", fontsize=9, loc="left")
    # stacked, so a quarter that is cut by the split shows both parts
    quarters = [pd.to_datetime(p["timestamp"], unit="s").dt.to_period("Q").value_counts() for p in parts]
    idx = pd.period_range("2012Q1", max(q.index.max() for q in quarters), freq="Q")
    bottom = np.zeros(len(idx))
    for q, name, c in zip(quarters, ("Train", "Validation", "Test"), (BLUE, ORANGE, AQUA)):
        v = q.reindex(idx, fill_value=0).to_numpy()
        b.bar(np.arange(len(idx)), v, 0.8, bottom=bottom, color=c, label=name)
        bottom += v
    years = [i for i, p in enumerate(idx) if p.quarter == 1 and p.year % 2 == 0]
    b.set_xticks(years, [str(idx[i].year) for i in years])
    b.grid(axis="x", visible=False)
    b.set_ylabel("Reviews per quarter")
    b.set_title("The split follows time (2012 onwards)", fontsize=9, loc="left")
    b.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "dataset.pdf")
    fig.savefig(out / "dataset.png", dpi=200)
    plt.close(fig)


def fig_exposure(res: dict, out: Path) -> None:
    """Accuracy against catalogue coverage: who gets shown?"""
    names = ["popularity", "itemknn", "bpr", "content_text", "full", "full+bpr", "text+image", "text+image+title+bpr"]
    offsets = {"itemknn": (-7, 5, "right"), "content_text": (-7, 5, "right"), "full+bpr": (-7, -11, "right"), "text+image+title+bpr": (0, 9, "center")}
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    for n in names:
        r = res["test"]["variants"][n]
        x, y = r["exposure"]["coverage"], r["mean"]["overall"]["recall@20"]
        multimodal = n in ("full", "full+bpr", "text+image", "text+image+title+bpr")
        ax.scatter(x, y, s=55, color=ORANGE if multimodal else BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy, ha = offsets.get(n, (7, 5, "left") if x < 0.9 else (0, 9, "center"))
        ax.annotate(LABELS[n], (x, y), (dx, dy), textcoords="offset points", fontsize=8, ha=ha)
    for c, t in ((BLUE, "Baselines"), (ORANGE, "Multi-modal towers")):
        ax.scatter([], [], s=45, color=c, label=t)
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Share of the catalogue shown to at least one user")
    ax.set_ylabel("Recall@20, all products (test)")
    ax.margins(y=0.15)
    fig.savefig(out / "exposure.pdf")
    fig.savefig(out / "exposure.png", dpi=200)
    plt.close(fig)


def fig_gates(data: Path, out: Path) -> None:
    """Distribution over products of the weight of each modality."""
    with np.load(data / "serving" / "model.npz") as z:
        gates, names = z["gates"], [str(m) for m in z["modalities"]]
    title = {"text": "Description (MiniLM)", "image": "Picture (CLIP)", "clip_text": "Title (CLIP)"}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.0), sharex=True, sharey=True)
    for ax, m, g in zip(axes, names, gates.T):
        ax.hist(g, bins=np.linspace(0, 0.8, 25), color=BLUE)
        ax.axvline(g.mean(), color=INK, lw=1)
        ax.set_title(f"{title[m]}\nmean {g.mean():.2f}", fontsize=8.5, loc="left")
        ax.set_xlabel("Gate weight")
    axes[0].set_ylabel("Products")
    fig.tight_layout()
    fig.savefig(out / "gates.pdf")
    fig.savefig(out / "gates.png", dpi=200)
    plt.close(fig)


def fig_faiss(rows: list[dict], out: Path) -> None:
    """Search time per query against catalogue size."""
    n = [r["n_items"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    for key, label, c in (("flat", "Exact search", BLUE), ("hnsw", "HNSW graph", ORANGE)):
        v = [r[f"{key}_ms_per_query"] for r in rows]
        ax.plot(n, v, "o-", color=c, lw=2, ms=6)
        ax.annotate(label, (n[-1], v[-1]), (8, 0), textcoords="offset points", va="center", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(600, 420_000)
    ax.set_xlabel("Products in the index (log scale)")
    ax.set_ylabel("ms per query (log scale)")
    fig.savefig(out / "faiss.pdf")
    fig.savefig(out / "faiss.png", dpi=200)
    plt.close(fig)


def table(stage: dict, names: list[str | None], full: bool = False) -> str:
    """LaTeX rows of a results table; the best mean of each column is bold.

    Args:
        stage: One stage of ``ablation.json``.
        names: Variants in order; ``None`` draws a rule.
        full: Also report the cut-off 10.

    Returns:
        A complete ``tabular`` environment.
    """
    cols = [("overall", "recall@20"), ("overall", "ndcg@20"), ("warm", "recall@20"), ("warm", "ndcg@20"),
            ("cold", "recall@20"), ("cold", "ndcg@20")]
    if full:
        cols = [(s, m) for s in SETTINGS for m in ("recall@10", "ndcg@10")]
    var = stage["variants"]
    best = {c: max(round(var[n]["mean"][c[0]][c[1]], 4) for n in names if n) for c in cols}
    k = 10 if full else 20
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{All products} & \multicolumn{2}{c}{Known products} & \multicolumn{2}{c}{New products} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             "Model" + f" & R@{k} & N@{k}" * 3 + r" \\", r"\midrule"]
    for n in names:
        if n is None:
            lines.append(r"\midrule")
            continue
        cells = []
        for c in cols:
            v, sd = var[n]["mean"][c[0]][c[1]], var[n]["std"][c[0]][c[1]]
            t = f"{v:.3f}"
            if round(v, 4) == best[c]:
                t = rf"\textbf{{{t}}}"
            if var[n]["n_seeds"] > 1 and v > 0:
                t += rf"{{\scriptsize\,$\pm$\,{sd:.3f}}}"
            cells.append(t)
        lines.append(LABELS[n] + " & " + " & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def exposure_table(stage: dict, names: list[str]) -> str:
    """LaTeX table of the exposure metrics."""
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r"Model & Coverage & Gini & Mean popularity & New-product share \\", r"\midrule"]
    for n in names:
        e = stage["variants"][n]["exposure"]
        lines.append(f"{LABELS[n]} & {e['coverage']:.2f} & {e['gini']:.2f} & {e['avg_popularity']:.0f} & {100 * e['new_share']:.1f}\\,\\% \\\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def bootstrap_table(stage: dict) -> str:
    """LaTeX table of the paired bootstrap; intervals without 0 are bold."""
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Difference in Recall@20 & All products & Known products & New products \\", r"\midrule"]
    for pair, b in stage["bootstrap"].items():
        x, y = pair.split(" vs ")
        cells = []
        for s in SETTINGS:
            r = b[s]
            t = f"${r['diff']:+.3f}$"
            if r["ci_low"] > 0 or r["ci_high"] < 0:
                t = rf"\boldmath {t}\unboldmath"
            cells.append(f"{t} {{\\scriptsize$[{r['ci_low']:+.3f},\\,{r['ci_high']:+.3f}]$}}")
        lines.append(f"{LABELS[x]} vs {LABELS[y]} & " + " & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="Figures and tables of the report.")
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("docs"))
    args = p.parse_args()

    figs, tabs = args.out / "figures", args.out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    res = json.loads((args.results / "ablation.json").read_text())
    fig_results(res, figs)
    fig_modalities(res, figs)
    fig_dataset(args.data, figs)
    fig_exposure(res, figs)
    fig_gates(args.data, figs)
    faiss_rows = json.loads((args.results / "faiss_benchmark.json").read_text())
    fig_faiss(faiss_rows, figs)

    main_rows = ["popularity", "itemknn", "bpr", "content_text", "content_image", None,
                 "full", "full+bpr", "text+image+title+bpr"]
    modal = ["text", "image", "text+image", "text+image+title", None, "text+image+collab", "full", None,
             "text+bpr", "image+bpr", "text+image+bpr", "text+image+title+bpr"]
    fusion = ["full", "fusion_early", "fusion_mean", "fusion_late", None, "no_id_dropout", "shuffled_images"]
    for stage in ("val", "test"):
        (tabs / f"main_{stage}.tex").write_text(table(res[stage], main_rows))
        (tabs / f"modalities_{stage}.tex").write_text(table(res[stage], modal))
    (tabs / "main_test_at10.tex").write_text(table(res["test"], main_rows, full=True))
    # in this table the two-tower model is the "learned gate" row
    gate = table(res["test"], fusion).replace("Two-tower &", "Learned gate (two-tower) &")
    (tabs / "fusion_test.tex").write_text(gate)
    (tabs / "exposure.tex").write_text(exposure_table(res["test"], [n for n in main_rows if n]))
    (tabs / "bootstrap_test.tex").write_text(bootstrap_table(res["test"]))
    merged = args.results / "merged" / "ablation.json"
    if merged.exists():
        m = json.loads(merged.read_text())
        rows = ["popularity", "itemknn", "bpr", "content_text", None, "full", "full+bpr", "text+image+title+bpr"]
        for stage in ("val", "test"):
            (tabs / f"merged_{stage}.tex").write_text(table(m[stage], rows))
    lines = [r"\begin{tabular}{@{}rcccc@{}}", r"\toprule",
             r"Products & Exact (ms) & HNSW (ms) & Build (s) & Top-20 overlap \\", r"\midrule"]
    lines += [f"{r['n_items']:,} & {r['flat_ms_per_query']:.2f} & {r['hnsw_ms_per_query']:.2f} & "
              f"{r['hnsw_build_s']:.1f} & {100 * r['hnsw_overlap@20']:.1f}\\,\\% \\\\" for r in faiss_rows]
    (tabs / "faiss.tex").write_text("\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n")
    print(f"figures in {figs}, tables in {tabs}")


if __name__ == "__main__":
    main()
