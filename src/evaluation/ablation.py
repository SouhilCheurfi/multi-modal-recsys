"""Ablation study: what does each part of the two-tower model bring?

Three questions, all answered with the same protocol as the main results
(time split, 3 seeds, val and test):

1. **Modalities** (required by the course brief): text only, image only,
   text + image, text + image + collaborative signal.
2. **Fusion strategy**: early (concatenate, then project), equal average,
   learned gate, and late fusion (one model per modality, scores averaged).
3. **Controls**: no ID dropout, and images shuffled between products. If the
   shuffled images did as well as the real ones, the image branch would not be
   using what the pictures show.

Every variant keeps the hyper-parameters chosen for the full model on the
validation stage; none is tuned again, and nothing is selected on test.

Usage (from the repo root)::

    python -m src.evaluation.ablation                # results/ablation.json + .md
    python -m src.evaluation.ablation --jobs 3 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from src.data.time_split import DATA_DIR, load_split
from src.evaluation.beyond_accuracy import (
    exposure_metrics,
    paired_bootstrap,
    per_user_recall,
    recommend_lists,
)
from src.evaluation.evaluate import build_eval_set, build_model, evaluate

ALL = ("text", "image", "clip_text")
TI = ("text", "image")

#: Variant name -> (modalities, keyword arguments of ``TwoTower``).
VARIANTS: dict[str, tuple[tuple[str, ...], dict]] = {
    # 1. modalities, content only, then with the collaborative part
    "text": (("text",), {"use_ids": False}),
    "image": (("image",), {"use_ids": False}),
    "text+image": (TI, {"use_ids": False}),
    "text+image+collab": (TI, {}),
    "full": (ALL, {}),
    "full+bpr": (ALL, {"bpr_blend": 2.0}),
    # collaborative signal added by re-ranking only, without ID embeddings
    "text+bpr": (("text",), {"use_ids": False, "bpr_blend": 2.0}),
    "image+bpr": (("image",), {"use_ids": False, "bpr_blend": 2.0}),
    "text+image+bpr": (TI, {"use_ids": False, "bpr_blend": 2.0}),
    "text+image+title": (ALL, {"use_ids": False}),
    "text+image+title+bpr": (ALL, {"use_ids": False, "bpr_blend": 2.0}),
    # 2. fusion strategies of the full model ("full" itself is the gate)
    "fusion_early": (ALL, {"fusion": "concat"}),
    "fusion_mean": (ALL, {"fusion": "mean"}),
    # 3. controls
    "no_id_dropout": (ALL, {"id_dropout": 0.0}),
    "shuffled_images": (ALL, {}),
}
LATE = "fusion_late"
BASELINES = ("popularity", "itemknn", "bpr", "content_text", "content_image")
NAMES = (*BASELINES, *VARIANTS, LATE)
SEEDED_BASELINES = ("bpr",)
SETTINGS = ("overall", "warm", "cold")
METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")


class LateFusion:
    """Average of the standardised scores of one model per modality.

    Args:
        parts: Unfitted models with the usual ``fit`` / ``score`` interface.
    """

    def __init__(self, parts: list) -> None:
        """Store the models whose scores are averaged."""
        self.parts = parts

    def fit(self, inter, n_items: int, n_users: int | None = None) -> "LateFusion":
        """Fit every part on the same interactions and return ``self``."""
        for m in self.parts:
            m.fit(inter, n_items, n_users)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        """Mean over the parts of the per-user z-scored item scores."""
        total = 0.0
        for m in self.parts:
            s = m.score(users)
            total = total + (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
        return total / len(self.parts)


def make_variant(name: str, seed: int, feature_dir: Path):
    """Create an unfitted variant (or baseline) by name.

    Args:
        name: One of :data:`NAMES`.
        seed: Random seed (also used to shuffle the images).
        feature_dir: Folder with the ``.npy`` features.

    Returns:
        A model with ``fit`` and ``score``.
    """
    from src.models.two_tower import TwoTower, load_features

    if name in BASELINES:
        return build_model(name, seed, feature_dir)
    if name == LATE:
        # three towers that each see one modality, combined after scoring
        parts = []
        for m in ALL:
            feats, mask = load_features(feature_dir, (m,))
            # the mask would leave a one-modality item with no modality at all;
            # an item without a picture has a zero image vector instead
            parts.append(TwoTower(feats, None, seed=seed))
        return LateFusion(parts)
    modalities, kwargs = VARIANTS[name]
    feats, mask = load_features(feature_dir, modalities)
    if modalities == ("image",):
        mask = None
    if name == "shuffled_images":
        perm = np.random.default_rng(seed).permutation(len(feats["image"]))
        feats["image"] = feats["image"][perm]
        mask = None if mask is None else mask[perm]
    return TwoTower(feats, mask, seed=seed, **kwargs)


def run_one(job: tuple[str, str, int, str, str]) -> dict:
    """Fit and evaluate one (stage, variant, seed); runs in a worker process.

    Args:
        job: ``(stage, name, seed, data_dir, feature_dir)``.

    Returns:
        Dict with the ranking metrics, the exposure metrics and the per-user
        Recall@20 (used for the bootstrap).
    """
    import torch

    stage, name, seed, data, feature_dir = job
    torch.set_num_threads(2)
    np.random.seed(seed)
    ev = build_eval_set(load_split(Path(data)), stage)
    model = make_variant(name, seed, Path(feature_dir))
    if name == "popularity":
        model.fit(ev.fit, ev.n_items)
    else:
        model.fit(ev.fit, ev.n_items, ev.n_users)
    lists = recommend_lists(model.score, ev, 20)
    return {
        "stage": stage,
        "name": name,
        "seed": seed,
        "metrics": evaluate(model.score, ev),
        "exposure": exposure_metrics(lists, ev),
        "recall_per_user": {s: per_user_recall(lists, ev, s).tolist() for s in SETTINGS},
    }


def summarise(runs: list[dict]) -> dict:
    """Mean and standard deviation over seeds, plus bootstrap comparisons.

    Args:
        runs: Outputs of :func:`run_one`.

    Returns:
        ``{stage: {"variants": {...}, "bootstrap": {...}}}``.
    """
    out: dict = {}
    for stage in dict.fromkeys(r["stage"] for r in runs):
        rows, users = {}, {}
        for name in NAMES:
            rs = [r for r in runs if r["stage"] == stage and r["name"] == name]
            if not rs:
                continue
            rows[name] = {
                "n_seeds": len(rs),
                "mean": {s: {m: float(np.mean([r["metrics"][s][m] for r in rs])) for m in METRICS} for s in SETTINGS},
                "std": {s: {m: float(np.std([r["metrics"][s][m] for r in rs])) for m in METRICS} for s in SETTINGS},
                "exposure": {k: float(np.mean([r["exposure"][k] for r in rs])) for k in rs[0]["exposure"]},
            }
            # average over seeds first, so the bootstrap only resamples users
            users[name] = {
                s: np.mean([np.array(r["recall_per_user"][s], dtype=float) for r in rs], axis=0)
                for s in SETTINGS
            }
        boot = {}
        for a, b in (("full+bpr", "bpr"), ("full", "bpr"), ("full", "content_text"),
                     ("full", "text"), ("text+image", "text"), ("full", "shuffled_images"),
                     ("full", "fusion_mean"), ("full", "no_id_dropout"),
                     ("text+image+title+bpr", "bpr"), ("text+image+title+bpr", "full+bpr")):
            if a in users and b in users:
                boot[f"{a} vs {b}"] = {s: paired_bootstrap(users[a][s], users[b][s]) for s in SETTINGS}
        out[stage] = {"variants": rows, "bootstrap": boot}
    return out


def to_markdown(summary: dict, stage: str = "test") -> str:
    """Markdown tables of one stage: accuracy, exposure and bootstrap."""
    part = summary[stage]
    lines = ["| variant | overall R@20 | overall N@20 | warm R@20 | cold R@20 |", "|---|---|---|---|---|"]
    for name, r in part["variants"].items():
        def cell(s: str, m: str) -> str:
            """Format the mean and standard deviation of one metric."""
            sd = f" ± {r['std'][s][m]:.4f}" if r["n_seeds"] > 1 else ""
            return f"{r['mean'][s][m]:.4f}{sd}"

        lines.append(f"| {name} | {cell('overall', 'recall@20')} | {cell('overall', 'ndcg@20')} "
                     f"| {cell('warm', 'recall@20')} | {cell('cold', 'recall@20')} |")
    lines += ["", "| variant | coverage | gini | avg popularity | new-item share |", "|---|---|---|---|---|"]
    for name, r in part["variants"].items():
        e = r["exposure"]
        lines.append(f"| {name} | {e['coverage']:.3f} | {e['gini']:.3f} | {e['avg_popularity']:.1f} | {e['new_share']:.3f} |")
    lines += ["", "| Recall@20 difference (95 % CI) | overall | warm | cold |", "|---|---|---|---|"]
    for pair, b in part["bootstrap"].items():
        cells = [f"{b[s]['diff']:+.4f} [{b[s]['ci_low']:+.4f}, {b[s]['ci_high']:+.4f}]" for s in SETTINGS]
        lines.append(f"| {pair} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="Ablation study of the two-tower model.")
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--features", type=Path, default=None, help="default: <data>/features")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--stages", nargs="+", choices=("val", "test"), default=["val", "test"])
    p.add_argument("--variants", nargs="+", choices=NAMES, default=list(NAMES))
    p.add_argument("--jobs", type=int, default=3, help="worker processes")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    feature_dir = args.features or args.data / "features"
    jobs = []
    for stage in args.stages:
        for name in args.variants:
            seeded = name not in BASELINES or name in SEEDED_BASELINES
            for seed in args.seeds if seeded else args.seeds[:1]:
                jobs.append((stage, name, seed, str(args.data), str(feature_dir)))
    # "spawn" keeps PyTorch safe on macOS
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        runs = []
        for r in pool.map(run_one, jobs):
            runs.append(r)
            print(f"[{len(runs)}/{len(jobs)}] {r['stage']} {r['name']} seed {r['seed']}:",
                  {s: round(r["metrics"][s]["recall@20"], 4) for s in SETTINGS}, flush=True)

    summary = summarise(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ablation.json").write_text(json.dumps(summary, indent=2))
    md = "\n\n".join(f"## {stage}\n\n{to_markdown(summary, stage)}" for stage in summary)
    (args.out / "ablation.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
