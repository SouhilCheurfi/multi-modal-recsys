"""Evaluate every built-in model on val and test and write one results table.

Models with randomness (BPR-MF) are run with several seeds and reported as
mean ± std; deterministic models are run once.

Usage (from the repo root, after the split and the features exist)::

    python -m src.evaluation.run_baselines
    python -m src.evaluation.run_baselines --models popularity itemknn bpr --seeds 0 1 2

Writes ``results/baselines.json`` (every run) and ``results/baselines.md``
(a Markdown table of the test stage).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.time_split import DATA_DIR, load_split
from src.evaluation.evaluate import MODEL_NAMES, build_eval_set, build_model, evaluate

STOCHASTIC = {"bpr", "two_tower", "two_tower_bpr", "content_tower_bpr"}
SETTINGS = ("overall", "warm", "cold")
METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")


def run(
    data: Path, models: list[str], seeds: list[int], feature_dir: Path | None = None
) -> dict:
    """Fit and evaluate each model on both stages.

    Args:
        data: Folder with ``interactions.parquet``, ``splits/`` and ``features/``.
        models: Model names (see :data:`MODEL_NAMES`).
        seeds: Seeds for stochastic models.
        feature_dir: Feature folder (default ``<data>/features``).

    Returns:
        ``{stage: {model: {"runs": [...], "mean": {...}, "std": {...}}}}``.
    """
    split = load_split(data)
    feature_dir = feature_dir or data / "features"
    out: dict = {}
    for stage in ("val", "test"):
        ev = build_eval_set(split, stage)
        out[stage] = {}
        for name in models:
            runs = []
            for seed in seeds if name in STOCHASTIC else seeds[:1]:
                np.random.seed(seed)
                model = build_model(name, seed, feature_dir)
                if name == "popularity":
                    model.fit(ev.fit, ev.n_items)
                else:
                    model.fit(ev.fit, ev.n_items, ev.n_users)
                runs.append(evaluate(model.score, ev))
            mean = {s: {m: float(np.mean([r[s][m] for r in runs])) for m in METRICS} for s in SETTINGS}
            std = {s: {m: float(np.std([r[s][m] for r in runs])) for m in METRICS} for s in SETTINGS}
            out[stage][name] = {"runs": runs, "mean": mean, "std": std, "counts": runs[0]["counts"]}
            print(stage, name, {s: round(mean[s]["recall@20"], 4) for s in SETTINGS})
    return out


def to_markdown(results: dict, stage: str = "test") -> str:
    """Markdown table of one stage: rows = models, columns = setting × metric."""
    cols = [(s, m) for s in SETTINGS for m in ("recall@10", "ndcg@10", "recall@20", "ndcg@20")]
    head = "| model | " + " | ".join(f"{s} {m}" for s, m in cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    rows = []
    for name, r in results[stage].items():
        cells = []
        for s, m in cols:
            v, sd = r["mean"][s][m], r["std"][s][m]
            cells.append(f"{v:.4f}" + (f" ± {sd:.4f}" if len(r["runs"]) > 1 else ""))
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="Evaluate all baselines on val and test.")
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--features", type=Path, default=None)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    res = run(args.data, args.models, args.seeds, args.features)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "baselines.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res, "test")
    (args.out / "baselines.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
