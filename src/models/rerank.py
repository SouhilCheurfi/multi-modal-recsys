"""Collaborative re-ranking of the known items of a recommendation list.

NumPy only, so the demo can use it without loading PyTorch.
"""

from __future__ import annotations

import numpy as np


def rerank_warm(
    main: np.ndarray,
    collab: np.ndarray,
    candidates: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Re-order each user's warm items with a collaborative score, keeping slots.

    For each user, the warm candidates are ordered by
    ``z(main) + alpha · z(collab)`` (both standardised over that user's warm
    candidates) and then receive the **same set of score values** that
    ``main`` gave them, best value to best item. Cold items keep their
    ``main`` score. So the number of new items in every top-K list does not
    change; only *which* known items fill the other slots does. (A plain sum
    would also change how many new items are shown, which on 5-core data
    inflates the scores, see notebook 03.)

    Args:
        main: ``(n_users, n_items)`` scores of the multi-modal model.
        collab: ``(n_users, n_items)`` scores of a collaborative model.
        candidates: Boolean ``(n_users, n_items)``: warm items not yet seen by
            the user (seen items are masked by the evaluation anyway).
        alpha: Weight of the collaborative score (0 = order of ``main``).

    Returns:
        ``(n_users, n_items)`` scores.
    """
    out = np.array(main, dtype=np.float64, copy=True)
    for r in range(len(out)):
        idx = np.flatnonzero(candidates[r])
        if len(idx) < 2:
            continue
        m, c = out[r, idx], np.asarray(collab[r, idx], dtype=np.float64)
        order = (m - m.mean()) / (m.std() + 1e-9) + alpha * (c - c.mean()) / (c.std() + 1e-9)
        out[r, idx[np.argsort(-order, kind="stable")]] = np.sort(m)[::-1]
    return out
