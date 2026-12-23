"""Popularity baseline: recommend the most-interacted items to everyone.

It is the sanity check for the evaluation code: any personalised model should
beat it overall, and it scores close to zero on cold items because they have
no interactions in the fitting data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class Popularity:
    """Score every item by its number of interactions in the fitting data."""

    def __init__(self) -> None:
        """Create an empty model."""
        self.counts: np.ndarray | None = None

    def fit(self, inter: pd.DataFrame, n_items: int) -> "Popularity":
        """Count interactions per item.

        Args:
            inter: Fitting interactions with an ``item_idx`` column.
            n_items: Size of the item index space.

        Returns:
            ``self``, fitted.
        """
        self.counts = np.bincount(inter["item_idx"].to_numpy(), minlength=n_items).astype(
            np.float64
        )
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        """Same popularity scores for every user.

        Args:
            users: User ids to score.

        Returns:
            Array of shape ``(len(users), n_items)``.
        """
        if self.counts is None:
            raise RuntimeError("call fit() first")
        return np.tile(self.counts, (len(users), 1))
