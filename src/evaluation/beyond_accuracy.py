"""Metrics that Recall and nDCG do not show: coverage, popularity bias, novelty.

They answer the question "what does the model actually put in front of
people?", which matters for the ethics / limitations part of the project:

* ``coverage``       -- share of the catalogue that appears in at least one
  user's top-K list.
* ``gini``           -- how unequally the recommendation slots are shared
  between items (0 = all items shown equally, 1 = one item takes everything).
* ``avg_popularity`` -- mean number of fitting interactions of a recommended
  item, compared with ``history_popularity``, the same mean over the items the
  users really chose. A ratio above 1 means the model amplifies popularity.
* ``new_share``      -- share of the slots given to cold items.

The module also has a paired bootstrap to check whether the difference between
two models is larger than what the choice of test users could explain.
"""

from __future__ import annotations

import numpy as np

from src.evaluation.evaluate import EvalSet, ScoreFn, recall_at_k, top_k


def recommend_lists(score_fn: ScoreFn, ev: EvalSet, k: int = 20) -> np.ndarray:
    """Top-``k`` list of every evaluated user, history masked.

    Args:
        score_fn: The model's ``score`` function.
        ev: Evaluation set.
        k: List length.

    Returns:
        Integer array ``(len(ev.users), k)``, best item first.
    """
    scores = np.asarray(score_fn(ev.users), dtype=np.float64).copy()
    for row, u in enumerate(ev.users):
        scores[row, ev.history[u]] = -np.inf
    return top_k(scores, k)


def per_user_recall(lists: np.ndarray, ev: EvalSet, setting: str = "overall") -> np.ndarray:
    """Recall of each user's list (NaN for users outside the setting).

    Args:
        lists: Output of :func:`recommend_lists`.
        ev: Evaluation set.
        setting: ``"overall"``, ``"warm"`` or ``"cold"``.

    Returns:
        Float array with one value per evaluated user.
    """
    out = np.full(len(ev.users), np.nan)
    for row, u in enumerate(ev.users):
        truth = ev.truth[u]
        if setting != "overall":
            truth = {i for i in truth if ev.cold_items[i] == (setting == "cold")}
        if truth:
            out[row] = recall_at_k(lists[row], truth, lists.shape[1])
    return out


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of non-negative counts (0 = equal, 1 = concentrated)."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def exposure_metrics(lists: np.ndarray, ev: EvalSet) -> dict[str, float]:
    """Coverage, Gini, popularity and new-item share of a set of lists.

    Args:
        lists: Output of :func:`recommend_lists`.
        ev: Evaluation set (gives item popularity and the cold items).

    Returns:
        Dict with the metrics described in the module docstring.
    """
    pop = np.bincount(ev.fit["item_idx"], minlength=ev.n_items).astype(np.float64)
    shown = np.bincount(lists.ravel(), minlength=ev.n_items)
    history = np.concatenate([ev.history[u] for u in ev.users])
    return {
        "coverage": float((shown > 0).mean()),
        "gini": gini(shown),
        "avg_popularity": float(pop[lists].mean()),
        "history_popularity": float(pop[history].mean()),
        "new_share": float(ev.cold_items[lists].mean()),
    }


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap over users for the difference ``mean(a) - mean(b)``.

    Args:
        a: Per-user metric of model A.
        b: Per-user metric of model B, same users in the same order.
        n_boot: Number of resamples.
        seed: Random seed.

    Returns:
        ``diff`` and the bounds ``ci_low`` / ``ci_high`` of the 95 % interval.
    """
    d = np.asarray(a) - np.asarray(b)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}
