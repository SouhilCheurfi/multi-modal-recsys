"""Shared top-K evaluation for every model: Recall@K and nDCG@K.

Protocol (the same for all models, so their numbers can be compared):

* Use the time split from ``src.data.time_split``.
* ``stage="val"``: fit on ``train``, score on ``val``.
  ``stage="test"``: fit on ``train + val``, score on ``test``.
* Full ranking: every item in the catalogue is a candidate, except the items
  the user already interacted with in the fitting data (those are masked).
* Only users with at least one fitting interaction are evaluated (we need a
  history to personalise). Users seen for the first time in the scored part
  are counted in ``n_cold_users`` but not scored.
* Three settings are reported:

  - ``overall``: ground truth = all the user's items in the scored part.
  - ``warm``: ground truth = only the items that appear in the fitting data.
  - ``cold``: ground truth = only cold items (never seen in the fitting data).
    Pure collaborative models cannot score these; content models can.

* Metrics use binary relevance and are averaged over users:

  - Recall@K = |top-K ∩ truth| / |truth|
  - nDCG@K  = DCG@K / IDCG@K, with DCG = sum over hits of 1 / log2(rank + 1)
    and IDCG the DCG of a perfect list of min(|truth|, K) hits.

A model only has to provide ``score(user_idx_array) -> (n_users, n_items)``.
See ``src/models/popularity.py`` for the smallest example.

Command line (from the repo root)::

    python -m src.evaluation.evaluate --model popularity --stage test
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

KS = (10, 20)
SEED = 42
ScoreFn = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------------
# Metrics for a single user
# --------------------------------------------------------------------------
def recall_at_k(ranked: np.ndarray, truth: set, k: int) -> float:
    """Recall@K for one user.

    Args:
        ranked: Item ids ordered from best to worst (at least ``k`` long).
        truth: Relevant item ids.
        k: Cut-off.

    Returns:
        Share of the relevant items found in the top ``k``.
    """
    if not truth:
        return 0.0
    hits = sum(1 for i in ranked[:k] if i in truth)
    return hits / len(truth)


def ndcg_at_k(ranked: np.ndarray, truth: set, k: int) -> float:
    """nDCG@K with binary relevance for one user.

    Args:
        ranked: Item ids ordered from best to worst (at least ``k`` long).
        truth: Relevant item ids.
        k: Cut-off.

    Returns:
        DCG of the top ``k`` divided by the best achievable DCG.
    """
    if not truth:
        return 0.0
    dcg = sum(1.0 / np.log2(r + 2) for r, i in enumerate(ranked[:k]) if i in truth)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(truth), k)))
    return dcg / idcg


# --------------------------------------------------------------------------
# Evaluation set
# --------------------------------------------------------------------------
@dataclass
class EvalSet:
    """Everything needed to score one stage of the split.

    Attributes:
        stage: ``"val"`` or ``"test"``.
        fit: Interactions a model should be trained on for this stage.
        n_users: Size of the user index space.
        n_items: Size of the item index space.
        users: Users that are evaluated (have a history and a ground truth).
        history: user -> items seen in ``fit`` (masked at ranking time).
        truth: user -> items in the scored part.
        cold_items: Boolean mask over items, True if never seen in ``fit``.
        n_cold_users: Users in the scored part with no history (not scored).
    """

    stage: str
    fit: pd.DataFrame
    n_users: int
    n_items: int
    users: np.ndarray
    history: dict = field(repr=False)
    truth: dict = field(repr=False)
    cold_items: np.ndarray = field(repr=False)
    n_cold_users: int = 0


def build_eval_set(split: dict, stage: str = "test") -> EvalSet:
    """Build the evaluation set of a stage from a time split.

    Args:
        split: Output of ``src.data.time_split.load_split`` (or of
            ``time_split`` with ``n_users`` / ``n_items`` added).
        stage: ``"val"`` (fit on train) or ``"test"`` (fit on train + val).

    Returns:
        An :class:`EvalSet`.
    """
    if stage == "val":
        fit, target = split["train"], split["val"]
    elif stage == "test":
        fit, target = pd.concat([split["train"], split["val"]], ignore_index=True), split["test"]
    else:
        raise ValueError("stage must be 'val' or 'test'")

    n_items = int(split.get("n_items", 0)) or int(
        max(fit["item_idx"].max(), target["item_idx"].max()) + 1
    )
    n_users = int(split.get("n_users", 0)) or int(
        max(fit["user_idx"].max(), target["user_idx"].max()) + 1
    )
    history = {u: g.to_numpy() for u, g in fit.groupby("user_idx")["item_idx"]}
    cold_items = np.ones(n_items, dtype=bool)
    cold_items[fit["item_idx"].unique()] = False

    truth = {}
    n_cold_users = 0
    for u, g in target.groupby("user_idx")["item_idx"]:
        if u not in history:
            n_cold_users += 1
            continue
        items = set(g.to_numpy().tolist()) - set(history[u].tolist())
        if items:
            truth[u] = items
    users = np.array(sorted(truth), dtype=np.int64)
    return EvalSet(stage, fit, n_users, n_items, users, history, truth, cold_items, n_cold_users)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` highest scores in each row, best first."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def evaluate(
    score_fn: ScoreFn, ev: EvalSet, ks: tuple[int, ...] = KS, batch_size: int = 1024
) -> dict:
    """Score a model on an evaluation set.

    Args:
        score_fn: Maps an array of user ids to a float array of shape
            ``(len(users), ev.n_items)``; higher means more relevant.
        ev: Output of :func:`build_eval_set`.
        ks: Cut-offs to report.
        batch_size: Users scored per call to ``score_fn``.

    Returns:
        ``{"overall": {...}, "warm": {...}, "cold": {...}, "counts": {...}}``,
        where each setting maps ``"recall@K"`` / ``"ndcg@K"`` to the mean over
        its users, and ``counts`` gives how many users each setting covers.
    """
    kmax = max(ks)
    settings = ("overall", "warm", "cold")
    sums = {s: {f"{m}@{k}": 0.0 for m in ("recall", "ndcg") for k in ks} for s in settings}
    n = dict.fromkeys(settings, 0)

    for start in range(0, len(ev.users), batch_size):
        batch = ev.users[start : start + batch_size]
        scores = np.asarray(score_fn(batch), dtype=np.float64).copy()
        if scores.shape != (len(batch), ev.n_items):
            raise ValueError(f"score_fn returned {scores.shape}, expected {(len(batch), ev.n_items)}")
        for row, u in enumerate(batch):
            scores[row, ev.history[u]] = -np.inf
        ranked = top_k(scores, kmax)

        for row, u in enumerate(batch):
            t_all = ev.truth[u]
            t_cold = {i for i in t_all if ev.cold_items[i]}
            subsets = {"overall": t_all, "warm": t_all - t_cold, "cold": t_cold}
            for s, t in subsets.items():
                if not t:
                    continue
                n[s] += 1
                for k in ks:
                    sums[s][f"recall@{k}"] += recall_at_k(ranked[row], t, k)
                    sums[s][f"ndcg@{k}"] += ndcg_at_k(ranked[row], t, k)

    result = {
        s: {m: (v / n[s] if n[s] else float("nan")) for m, v in sums[s].items()} for s in settings
    }
    result["counts"] = {
        **{f"users_{s}": n[s] for s in settings},
        "cold_users_skipped": ev.n_cold_users,
        "cold_items_in_catalogue": int(ev.cold_items.sum()),
    }
    return result


def cold_only(score_fn: ScoreFn, ev: EvalSet) -> ScoreFn:
    """Wrap a model so that it can only recommend cold items.

    In the standard ``cold`` setting, new items compete with every warm item
    in one ranking, so the result mixes two things: how high the model puts
    new items in general, and how well it orders them. Ranking among cold
    items only isolates the second (content quality). Read the ``cold``
    entry of :func:`evaluate` on the wrapped model.

    Args:
        score_fn: The model's ``score`` function.
        ev: Evaluation set (gives the cold-item mask).

    Returns:
        A score function where every warm item gets ``-inf``.
    """
    penalty = np.where(ev.cold_items, 0.0, -np.inf)
    return lambda users: np.asarray(score_fn(users), dtype=np.float64) + penalty


def format_results(name: str, res: dict) -> str:
    """One readable block of results for printing."""
    lines = [f"== {name} =="]
    for s in ("overall", "warm", "cold"):
        vals = "  ".join(f"{m}={v:.4f}" for m, v in res[s].items())
        lines.append(f"{s:>8}: {vals}")
    lines.append(f"  counts: {res['counts']}")
    return "\n".join(lines)


def build_model(name: str, seed: int = SEED, feature_dir: Path | None = None):
    """Create an unfitted built-in model by name.

    Hyper-parameters are the ones picked on the validation stage (see the
    README); content models read their features from ``feature_dir``.

    Args:
        name: One of :data:`MODEL_NAMES`.
        seed: Random seed for models that use one.
        feature_dir: Folder with the ``.npy`` item features.

    Returns:
        An object with ``fit(inter, n_items, n_users)`` and ``score(users)``.
    """
    from src.models.bpr_mf import BPRMF
    from src.models.content_knn import ContentKNN, load_item_features
    from src.models.itemknn import ItemKNN
    from src.models.popularity import Popularity

    content = {
        "content_text": ("text",),
        "content_image": ("image",),
        "content_text_image": ("text", "image"),
    }
    if name == "popularity":
        return Popularity()
    if name == "itemknn":
        return ItemKNN(k=50, shrink=50.0)
    if name == "bpr":
        return BPRMF(dim=64, reg=0.03, lr=1e-3, epochs=40, seed=seed)
    if name in content:
        return ContentKNN(load_item_features(feature_dir, content[name]))
    if name == "two_tower":
        from src.models.two_tower import TwoTower, load_features

        feats, image_mask = load_features(feature_dir)
        return TwoTower(feats, image_mask, seed=seed)
    if name == "two_tower_bpr":
        from src.models.two_tower import TwoTower, load_features

        feats, image_mask = load_features(feature_dir)
        return TwoTower(feats, image_mask, bpr_blend=2.0, seed=seed)
    raise ValueError(f"unknown model {name!r}")


MODEL_NAMES = (
    "popularity",
    "itemknn",
    "bpr",
    "content_text",
    "content_image",
    "content_text_image",
    "two_tower",
    "two_tower_bpr",
)


def main() -> None:
    """Command-line entry point: evaluate a built-in model on a split."""
    from src.data.time_split import DATA_DIR, load_split

    p = argparse.ArgumentParser(description="Evaluate a model with Recall@K / nDCG@K.")
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--features", type=Path, default=None, help="default: <data>/features")
    p.add_argument("--model", choices=MODEL_NAMES, default="popularity")
    p.add_argument("--stage", choices=("val", "test"), default="test")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--ks", type=int, nargs="+", default=list(KS))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    np.random.seed(args.seed)
    ev = build_eval_set(load_split(args.data), args.stage)
    model = build_model(args.model, args.seed, args.features or args.data / "features")
    if args.model == "popularity":
        model.fit(ev.fit, ev.n_items)
    else:
        model.fit(ev.fit, ev.n_items, ev.n_users)
    res = evaluate(model.score, ev, tuple(args.ks))
    print(format_results(f"{args.model} ({args.stage})", res))

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.model}_{args.stage}.json"
    path.write_text(json.dumps(res, indent=2))
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
