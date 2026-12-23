"""Content-kNN baseline: recommend items whose features look like the user's history.

Each item has a frozen, L2-normalised feature vector (MiniLM text, CLIP image
or both, from ``src/features/extract_features.py``). A user's profile is the
mean of the vectors of the items in their history, and the score of item ``j``
is the cosine similarity between the profile and the vector of ``j``.

No interaction is needed to place an item in the feature space, so this model
*can* rank cold items. It is the simplest content model and the reference the
multi-modal model has to beat on the ``cold`` setting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_FILES = {
    "text": "text_minilm.npy",
    "image": "image_clip.npy",
    "clip_text": "text_clip.npy",
}


def load_item_features(feature_dir: Path, kinds: tuple[str, ...] = ("text",)) -> np.ndarray:
    """Load and concatenate item feature blocks.

    Each block is L2-normalised and divided by ``sqrt(len(kinds))`` so that the
    concatenation is unit-norm and every modality weighs the same.

    Args:
        feature_dir: Folder with the ``.npy`` files (``processed_data/features``).
        kinds: Keys of :data:`FEATURE_FILES` to use.

    Returns:
        Float array of shape ``(n_items, total_dim)``.
    """
    blocks = []
    for k in kinds:
        x = np.load(Path(feature_dir) / FEATURE_FILES[k]).astype(np.float64)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        blocks.append(x / np.sqrt(len(kinds)))
    return np.hstack(blocks)


class ContentKNN:
    """Cosine similarity between a user's mean item vector and every item.

    Args:
        item_features: Array ``(n_items, d)``; row ``i`` is item ``i``.
    """

    def __init__(self, item_features: np.ndarray) -> None:
        """Store the product features, scaled to length 1."""
        f = np.asarray(item_features, dtype=np.float64)
        self.features = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
        self.profiles: np.ndarray | None = None

    def fit(self, inter: pd.DataFrame, n_items: int, n_users: int | None = None) -> "ContentKNN":
        """Build one profile per user from the fitting interactions.

        Args:
            inter: Fitting interactions with ``user_idx`` and ``item_idx``.
            n_items: Size of the item index space (must match the features).
            n_users: Size of the user index space (inferred if ``None``).

        Returns:
            ``self``, fitted.
        """
        if n_items != len(self.features):
            raise ValueError(f"{len(self.features)} feature rows for {n_items} items")
        pairs = inter[["user_idx", "item_idx"]].drop_duplicates()
        n_users = n_users or int(pairs["user_idx"].max()) + 1
        prof = np.zeros((n_users, self.features.shape[1]))
        np.add.at(prof, pairs["user_idx"].to_numpy(), self.features[pairs["item_idx"].to_numpy()])
        self.profiles = prof / (np.linalg.norm(prof, axis=1, keepdims=True) + 1e-12)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        """Score every item for each user.

        Args:
            users: User ids to score.

        Returns:
            Array of shape ``(len(users), n_items)``.
        """
        if self.profiles is None:
            raise RuntimeError("call fit() first")
        return self.profiles[users] @ self.features.T
