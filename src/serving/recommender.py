"""Recommend from an exported model, without PyTorch.

:class:`Recommender` answers the four requests of the demo: lists for a known
user, lists for a new visitor who only picked a few products, similar products
(Faiss search on the content vectors), and a short explanation of each
recommendation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.models.rerank import rerank_warm
from src.retrieval.faiss_index import ItemIndex


def _normalise(x: np.ndarray) -> np.ndarray:
    """L2-normalise the rows of a matrix (or one vector)."""
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


class Recommender:
    """Serve the exported two-tower model.

    Args:
        path: ``model.npz`` written by ``src/serving/export.py``.
    """

    def __init__(self, path: Path) -> None:
        """Load the exported arrays and build the search index."""
        with np.load(path) as z:
            self.a = {k: z[k] for k in z.files}
        self.warm = self.a["warm"].astype(bool)
        self.n_items = len(self.warm)
        self.unit_content = _normalise(self.a["content"])
        self.similar_index = ItemIndex(self.unit_content, "flat")

    def _top(self, scores: np.ndarray, seen: list[int], k: int) -> list[int]:
        """Best ``k`` items of a score vector, without the seen ones."""
        s = np.array(scores, dtype=np.float64)
        s[list(seen)] = -np.inf
        return [int(i) for i in np.argsort(-s, kind="stable")[:k] if np.isfinite(s[i])]

    def for_user(self, user: int, seen: list[int], k: int = 10) -> list[int]:
        """Multi-modal recommendations of a known user.

        Args:
            user: User id.
            seen: Items of the user's history (never recommended again).
            k: List length.

        Returns:
            Item ids, best first.
        """
        s = (self.a["user_vecs"][user] @ self.a["item_vecs"].T)[None]
        if "bpr_user" in self.a:
            cand = self.warm.copy()
            cand[list(seen)] = False
            s = rerank_warm(s, self._bpr(user)[None], cand[None], float(self.a["alpha"]))
        return self._top(s[0], seen, k)

    def _bpr(self, user: int) -> np.ndarray:
        """BPR-MF scores of one user."""
        return self.a["bpr_user"][user] @ self.a["bpr_item"].T + self.a["bpr_bias"]

    def bpr_for_user(self, user: int, seen: list[int], k: int = 10) -> list[int]:
        """The BPR-MF baseline list of a known user (known items only)."""
        s = np.where(self.warm, self._bpr(user), -np.inf)
        return self._top(s, seen, k)

    def for_new_visitor(self, liked: list[int], k: int = 10) -> list[int]:
        """Recommendations for someone who only picked a few products.

        The picked products are pooled like the history of a known user; there
        is no user ID and no collaborative score (user cold start).

        Args:
            liked: Item ids, at least one.
            k: List length.

        Returns:
            Item ids, best first.
        """
        if not liked:
            raise ValueError("pick at least one product")
        q = self.a["hist_w"] @ self.a["content"][list(liked)].mean(0) + self.a["hist_b"]
        vec = np.zeros(self.a["item_vecs"].shape[1])
        vec[: len(q)] = _normalise(q) / float(self.a["temperature"])
        vec[-1] = 1.0  # multiplies the item bias
        return self._top(self.a["item_vecs"] @ vec, liked, k)

    def similar(self, item: int, k: int = 10) -> list[int]:
        """Products whose text and picture are closest to ``item`` (Faiss)."""
        _, ids = self.similar_index.search(self.unit_content[item], k, exclude={item})
        return [int(i) for i in ids[0]]

    def explain(self, item: int, history: list[int]) -> dict:
        """Why was this item recommended?

        Args:
            item: Recommended item.
            history: The user's items.

        Returns:
            ``because``: the history item with the closest content,
            ``similarity``: their cosine, ``gates``: the weight the model gave
            to each modality of the item, ``new``: True for a cold item.
        """
        sim = self.unit_content[list(history)] @ self.unit_content[item]
        best = int(np.argmax(sim))
        gates = {}
        if "gates" in self.a:
            gates = {str(m): float(w) for m, w in zip(self.a["modalities"], self.a["gates"][item])}
        return {"because": int(history[best]), "similarity": float(sim[best]),
                "gates": gates, "new": bool(~self.warm[item])}
