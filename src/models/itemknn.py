"""Item-kNN baseline: item-based collaborative filtering with cosine similarity.

For each pair of items we compute the cosine similarity of their binary
user vectors (who interacted with them in the fitting data), optionally with a
shrinkage term that pulls down similarities supported by few common users::

    sim(i, j) = |U_i ∩ U_j| / (sqrt(|U_i|) * sqrt(|U_j|) + shrink)

Only the ``k`` most similar neighbours of each item are kept. A user's score
for item ``j`` is the sum of ``sim(i, j)`` over the items ``i`` in their
history. Items with no interactions in the fitting data (cold items) have an
all-zero column and therefore always score 0, so this model cannot recommend
them; that is the gap the content-based models fill.

Reference: B. Sarwar, G. Karypis, J. Konstan, J. Riedl, "Item-Based
Collaborative Filtering Recommendation Algorithms", WWW 2001.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


class ItemKNN:
    """Item-based kNN recommender.

    Args:
        k: Neighbours kept per item (``None`` keeps all of them).
        shrink: Shrinkage added to the cosine denominator.
    """

    def __init__(self, k: int | None = 100, shrink: float = 10.0) -> None:
        """Store the hyper-parameters."""
        self.k = k
        self.shrink = shrink
        self.sim: np.ndarray | None = None
        self.user_items: sp.csr_matrix | None = None

    def fit(self, inter: pd.DataFrame, n_items: int, n_users: int | None = None) -> "ItemKNN":
        """Build the item-item similarity matrix.

        Args:
            inter: Fitting interactions with ``user_idx`` and ``item_idx``.
            n_items: Size of the item index space.
            n_users: Size of the user index space (inferred if ``None``).

        Returns:
            ``self``, fitted.
        """
        pairs = inter[["user_idx", "item_idx"]].drop_duplicates()
        n_users = n_users or int(pairs["user_idx"].max()) + 1
        x = sp.csr_matrix(
            (np.ones(len(pairs), dtype=np.float64), (pairs["user_idx"], pairs["item_idx"])),
            shape=(n_users, n_items),
        )
        co = (x.T @ x).toarray()  # co-occurrence counts, n_items x n_items
        norms = np.sqrt(np.diag(co))
        sim = co / (np.outer(norms, norms) + self.shrink + 1e-12)
        np.fill_diagonal(sim, 0.0)

        if self.k is not None and self.k < n_items:
            # keep the k largest similarities in each row (neighbours of item i)
            drop = np.argpartition(-sim, self.k, axis=1)[:, self.k :]
            np.put_along_axis(sim, drop, 0.0, axis=1)

        self.sim = sim
        self.user_items = x
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        """Score every item for each user.

        Args:
            users: User ids to score.

        Returns:
            Array of shape ``(len(users), n_items)``.
        """
        if self.sim is None:
            raise RuntimeError("call fit() first")
        return np.asarray(self.user_items[users] @ self.sim)
