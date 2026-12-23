"""BPR-MF baseline: matrix factorisation trained with Bayesian Personalised Ranking.

Each user ``u`` and item ``i`` gets a ``dim``-dimensional embedding (plus an
item bias). The score is ``s(u, i) = p_u · q_i + b_i``. Training samples
triples ``(u, i, j)`` where ``i`` is an item the user interacted with and
``j`` a random item they did not, and minimises (Rendle et al., 2009)::

    -log sigmoid(s(u, i) - s(u, j)) + reg * (|p_u|² + |q_i|² + |q_j|²)

Cold items never appear as positives, so their embeddings only get pushed
down as negatives; like Item-kNN, BPR-MF cannot rank them well.

Reference: S. Rendle, C. Freudenthaler, Z. Gantner, L. Schmidt-Thieme,
"BPR: Bayesian Personalized Ranking from Implicit Feedback", UAI 2009.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

SEED = 42


class BPRMF:
    """Matrix factorisation with the BPR loss, trained with Adam on CPU or GPU.

    Args:
        dim: Embedding size.
        reg: L2 weight on the embeddings used in each triple.
        lr: Adam learning rate.
        epochs: Passes over the positive interactions.
        batch_size: Triples per step.
        seed: Random seed (initialisation and negative sampling).
        device: ``"cpu"``, ``"cuda"`` or ``None`` (auto).
    """

    def __init__(
        self,
        dim: int = 64,
        reg: float = 1e-4,
        lr: float = 5e-3,
        epochs: int = 50,
        batch_size: int = 1024,
        seed: int = SEED,
        device: str | None = None,
    ) -> None:
        """Store the hyper-parameters; the weights are created in ``fit``."""
        self.dim, self.reg, self.lr = dim, reg, lr
        self.epochs, self.batch_size, self.seed = epochs, batch_size, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.user_emb: np.ndarray | None = None
        self.item_emb: np.ndarray | None = None
        self.item_bias: np.ndarray | None = None
        self.losses: list[float] = []

    def fit(self, inter: pd.DataFrame, n_items: int, n_users: int | None = None) -> "BPRMF":
        """Train the embeddings.

        Args:
            inter: Fitting interactions with ``user_idx`` and ``item_idx``.
            n_items: Size of the item index space.
            n_users: Size of the user index space (inferred if ``None``).

        Returns:
            ``self``, fitted. ``self.losses`` holds the mean loss per epoch.
        """
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        pairs = inter[["user_idx", "item_idx"]].drop_duplicates().to_numpy()
        n_users = n_users or int(pairs[:, 0].max()) + 1
        seen = set(map(tuple, pairs.tolist()))

        dev = self.device
        p = torch.nn.Embedding(n_users, self.dim).to(dev)
        q = torch.nn.Embedding(n_items, self.dim).to(dev)
        b = torch.nn.Embedding(n_items, 1).to(dev)
        for e in (p, q):
            torch.nn.init.normal_(e.weight, std=0.01)
        torch.nn.init.zeros_(b.weight)
        opt = torch.optim.Adam([*p.parameters(), *q.parameters(), *b.parameters()], lr=self.lr)

        self.losses = []
        for _ in range(self.epochs):
            order = rng.permutation(len(pairs))
            users, pos = pairs[order, 0], pairs[order, 1]
            neg = rng.integers(0, n_items, size=len(pairs))
            # resample negatives that are actually positives for that user
            bad = np.array([(u, j) in seen for u, j in zip(users, neg)])
            while bad.any():
                neg[bad] = rng.integers(0, n_items, size=int(bad.sum()))
                bad[bad] = np.array([(u, j) in seen for u, j in zip(users[bad], neg[bad])])

            total = 0.0
            for s in range(0, len(pairs), self.batch_size):
                u = torch.as_tensor(users[s : s + self.batch_size], device=dev)
                i = torch.as_tensor(pos[s : s + self.batch_size], device=dev)
                j = torch.as_tensor(neg[s : s + self.batch_size], device=dev)
                pu, qi, qj = p(u), q(i), q(j)
                diff = (pu * (qi - qj)).sum(1) + b(i).squeeze(1) - b(j).squeeze(1)
                loss = -torch.nn.functional.logsigmoid(diff).mean() + self.reg * (
                    pu.pow(2).sum(1) + qi.pow(2).sum(1) + qj.pow(2).sum(1)
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(u)
            self.losses.append(total / len(pairs))

        self.user_emb = p.weight.detach().cpu().numpy()
        self.item_emb = q.weight.detach().cpu().numpy()
        self.item_bias = b.weight.detach().cpu().numpy().ravel()
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        """Score every item for each user.

        Args:
            users: User ids to score.

        Returns:
            Array of shape ``(len(users), n_items)``.
        """
        if self.user_emb is None:
            raise RuntimeError("call fit() first")
        return self.user_emb[users] @ self.item_emb.T + self.item_bias
