"""Train the final model once and save what the demo needs in one ``.npz`` file.

The demo and the Faiss index then run with NumPy only: they start instantly
and never load PyTorch. The model is fitted on train + val, so the test period
stays unseen and the demo can show which recommendations were right.

Usage (from the repo root)::

    python -m src.serving.export                     # processed_data/serving/model.npz
    python -m src.serving.export --model two_tower_bpr
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.data.time_split import DATA_DIR, load_split
from src.evaluation.evaluate import build_eval_set, build_model, evaluate, format_results


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="Train the final model and export it.")
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--model", choices=("content_tower_bpr", "two_tower_bpr"), default="content_tower_bpr")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ev = build_eval_set(load_split(args.data), "test")
    model = build_model(args.model, args.seed, args.data / "features").fit(ev.fit, ev.n_items, ev.n_users)
    print(format_results(args.model, evaluate(model.score, ev)))
    out = args.data / "serving"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "model.npz", name=args.model, **model.serving_arrays())
    print(f"saved to {out / 'model.npz'}")


if __name__ == "__main__":
    main()
