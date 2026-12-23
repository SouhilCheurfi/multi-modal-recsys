"""Two-tower multi-modal recommender with gated fusion and ID dropout.

This is the "advanced model" of the project. It is built to do two things at
once:

* rank items that already have interactions (``warm``) like a collaborative
  model such as BPR-MF, and
* rank **new** items (``cold``, no interaction in the fitting data) from their
  text and image alone, like the content-kNN baselines.

Architecture
------------
**Item tower.** Every item has up to three frozen, pre-computed feature
vectors (see ``src/features/extract_features.py``): MiniLM text (384-d),
CLIP image (512-d) and CLIP title (512-d). Each one goes through its own
projection ``f_m`` to ``dim`` dimensions. A *gate* looks at all the raw
features of the item and outputs one weight per modality (a softmax, so the
weights sum to 1)::

    g(i)       = softmax(W_g [x_text; x_image; x_title])
    content(i) = Σ_m g_m(i) · f_m(x_m(i))

The gate lets the model learn, per item, how much to trust each modality
instead of averaging them (images on their own are weak on this dataset).
Items without an image get their image weight forced to 0.

Warm items also have a collaborative part: a free ID embedding ``e_i`` and a
bias ``b_i``, exactly as in matrix factorisation.

**User tower.** A user has a *content query* built from the mean content
vector of the items in their history (history pooling) plus a user embedding
in the same space, and a collaborative embedding ``p_u``::

    q_u = W_h · mean_{j ∈ hist(u)} content(j) + c_u

During training the target item is left out of the mean (leave-one-out), so
the model cannot score an item just by finding it in its own history.

**Score.**::

    s(u, i) = cos(q_u, content(i)) / τ  +  keep(i) · (p_u · e_i + b_i)  +  w · x(i)

* the first term is the content match (works for any item),
* the second is the collaborative term, ``keep(i) = 0`` for cold items,
* the last is a content-based bias: the model can guess from text and image
  whether a new item will be popular.

The score is a dot product between ``[q_u/|q_u|/τ, p_u, 1]`` and
``[content(i)/|content(i)|, keep(i)·e_i, keep(i)·b_i + w·x(i)]``, so items can
be indexed for fast retrieval (e.g. Faiss) like any two-tower model.

**ID dropout.** During training ``keep(i)`` is also set to 0 at random with
probability ``id_dropout`` for warm items (DropoutNet, Volkovs et al. 2017).
The model then often has to rank warm items from content alone, so the
content term learns to carry the ranking by itself, and the scores of cold
items (content only) end up on the same scale as those of warm items.

**Loss.** The catalogue is small, so training uses the full softmax over all
warm items (cold items are unknown to the model until scoring time)::

    L = - log softmax_i s(u, i)                         (each fitting pair)
        + reg · (|p_u|² + mean_i |e_i|²)                 (L2, like BPR-MF)
        + align_weight · InfoNCE(content(i), e_i)       (optional)

The alignment term pulls the content vector of each warm item towards its
ID vector, so content alone lands near the collaborative signal.

References:
    M. Volkovs, G. Yu, T. Poutanen, "DropoutNet: Addressing Cold Start in
    Recommender Systems", NeurIPS 2017.
    X. Yi et al., "Sampling-Bias-Corrected Neural Modeling for Large Corpus
    Item Recommendations" (two-tower retrieval), RecSys 2019.
    J. Arevalo, T. Solorio, M. Montes-y-Gómez, F. González, "Gated Multimodal
    Units for Information Fusion", ICLR Workshop 2017.
    S. Rendle et al., "BPR: Bayesian Personalized Ranking from Implicit
    Feedback", UAI 2009.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.models.rerank import rerank_warm

SEED = 42

#: Feature name -> file in ``processed_data/features``.
FEATURE_FILES = {
    "text": "text_minilm.npy",
    "image": "image_clip.npy",
    "clip_text": "text_clip.npy",
}


def load_features(
    feature_dir: Path, modalities: tuple[str, ...] = ("text", "image", "clip_text")
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Load the frozen item features for the two-tower model.

    Args:
        feature_dir: Folder with the ``.npy`` files.
        modalities: Keys of :data:`FEATURE_FILES` to load.

    Returns:
        ``(features, image_mask)``: a dict modality -> ``(n_items, d)`` float32
        array (L2-normalised rows), and a boolean array that is True when the
        item has an image (``None`` if ``image_mask.npy`` is missing).
    """
    feature_dir = Path(feature_dir)
    feats = {}
    for m in modalities:
        x = np.load(feature_dir / FEATURE_FILES[m]).astype(np.float32)
        feats[m] = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    mask_path = feature_dir / "image_mask.npy"
    mask = np.load(mask_path).astype(bool) if mask_path.exists() else None
    return feats, mask


class _Projection(nn.Module):
    """Feature size → ``dim``: Dropout → Linear, or a two-layer MLP."""

    def __init__(self, d_in: int, dim: int, dropout: float, mlp: bool = False) -> None:
        """Create the layers."""
        super().__init__()
        if mlp:
            self.net = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(d_in, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
            )
        else:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project the features of a batch."""
        return self.net(x)


class _Residual(nn.Module):
    """``x + B(A(x))`` with a rank-``r`` correction that starts at zero.

    At initialisation the output equals the input, so the model starts from
    the frozen encoder's own similarity and only learns how to correct it.
    """

    def __init__(self, d: int, rank: int, dropout: float) -> None:
        """Create the layers, with the correction set to zero."""
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the input plus its learned correction."""
        return x + self.up(self.down(self.drop(x)))


class TwoTowerNet(nn.Module):
    """The PyTorch module behind :class:`TwoTower` (see the module docstring).

    Args:
        feature_dims: Modality -> input feature size, in a fixed order.
        n_users: Size of the user index space.
        n_items: Size of the item index space.
        dim: Size of the content space and of the ID embeddings.
        fusion: ``"gate"`` (learned per-item weights), ``"mean"`` (equal
            weights) or ``"concat"`` (one projection of the concatenation).
        dropout: Dropout on the input features.
        mlp: Two-layer projections instead of one linear layer.
        use_ids: Use the collaborative part (``p_u``, ``e_i``, ``b_i``, ``c_u``).
            False gives a pure content model.
        use_history: Use the pooled history in the user's content query.
        content_bias: Add the content-based item bias ``w · x(i)``.
        residual: Keep the raw feature space: each modality becomes
            ``x + B(A(x))`` (rank ``dim``, starting at the identity) and the
            gated modalities are concatenated instead of summed. The model
            then starts exactly from the content-kNN similarity.
    """

    def __init__(
        self,
        feature_dims: dict[str, int],
        n_users: int,
        n_items: int,
        dim: int = 64,
        fusion: str = "gate",
        dropout: float = 0.1,
        mlp: bool = False,
        use_ids: bool = True,
        use_history: bool = True,
        content_bias: bool = False,
        residual: bool = False,
    ) -> None:
        """Create the projections, the gate and the ID embeddings."""
        super().__init__()
        if fusion not in ("gate", "mean", "concat"):
            raise ValueError("fusion must be 'gate', 'mean' or 'concat'")
        if not (use_ids or use_history):
            raise ValueError("the user tower needs the IDs, the history or both")
        self.modalities = list(feature_dims)
        self.fusion = fusion
        self.residual = residual
        total = sum(feature_dims.values())
        if residual:
            self.proj = nn.ModuleDict(
                {m: _Residual(d, dim, dropout) for m, d in feature_dims.items()}
            )
            content_dim = total
        elif fusion == "concat":
            self.proj = nn.ModuleDict({"concat": _Projection(total, dim, dropout, mlp)})
            content_dim = dim
        else:
            self.proj = nn.ModuleDict(
                {m: _Projection(d, dim, dropout, mlp) for m, d in feature_dims.items()}
            )
            content_dim = dim
        self.content_dim = content_dim
        self.gate = nn.Linear(total, len(self.modalities)) if fusion == "gate" else None
        if not use_history:
            self.hist_proj = None
        elif residual:
            self.hist_proj = _Residual(content_dim, dim, 0.0)
        else:
            self.hist_proj = nn.Linear(dim, dim)
        self.content_bias = nn.Linear(total, 1) if content_bias else None

        self.use_ids = use_ids
        if use_ids:
            self.user_content = nn.Embedding(n_users, content_dim)  # c_u
            self.user_id = nn.Embedding(n_users, dim)  # p_u
            self.item_id = nn.Embedding(n_items, dim)  # e_i
            self.item_bias = nn.Embedding(n_items, 1)  # b_i
            for e in (self.user_content, self.user_id, self.item_id):
                nn.init.normal_(e.weight, std=0.01)
            nn.init.zeros_(self.item_bias.weight)

    def gate_weights(self, x: dict[str, torch.Tensor], avail: torch.Tensor) -> torch.Tensor:
        """Per-item modality weights ``(n_items, n_modalities)`` summing to 1.

        Args:
            x: Modality -> feature tensor.
            avail: Boolean ``(n_items, n_modalities)``; False forces a weight to 0.
        """
        n = next(iter(x.values())).shape[0]
        if self.gate is None:
            logits = torch.zeros(n, len(self.modalities), device=avail.device)
        else:
            logits = self.gate(torch.cat([x[m] for m in self.modalities], dim=1))
        logits = logits.masked_fill(~avail, float("-inf"))
        return torch.softmax(logits, dim=1)

    def content(
        self, x: dict[str, torch.Tensor], avail: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Content vector of every item, from its features only.

        Returns:
            ``(content, weights)``: ``(n_items, dim)`` and the gate weights
            (``None`` for ``fusion="concat"``).
        """
        if self.fusion == "concat" and not self.residual:
            return self.proj["concat"](torch.cat([x[m] for m in self.modalities], dim=1)), None
        w = self.gate_weights(x, avail)
        if self.residual:
            # gated concatenation: the cosine of two items is then a weighted
            # sum of their per-modality similarities
            parts = [w[:, k : k + 1].sqrt() * self.proj[m](x[m]) for k, m in enumerate(self.modalities)]
            return torch.cat(parts, dim=1), w
        parts = torch.stack([self.proj[m](x[m]) for m in self.modalities], dim=1)
        return (w.unsqueeze(2) * parts).sum(1), w

    def item_vectors(
        self, x: dict[str, torch.Tensor], content: torch.Tensor, keep: torch.Tensor
    ) -> torch.Tensor:
        """Item side of the dot product: ``[content/|content|, keep·e_i, keep·b_i + w·x]``.

        Args:
            x: Modality -> feature tensor (for the content bias).
            content: Output of :meth:`content`.
            keep: Float ``(n_items,)``; 1 keeps the ID part, 0 drops it.
        """
        parts = [F.normalize(content, dim=1)]
        bias = torch.zeros(len(content), device=content.device)
        if self.content_bias is not None:
            bias = bias + self.content_bias(torch.cat([x[m] for m in self.modalities], 1)).squeeze(1)
        if self.use_ids:
            parts.append(keep.unsqueeze(1) * self.item_id.weight)
            bias = bias + keep * self.item_bias.weight.squeeze(1)
        return torch.cat([*parts, bias.unsqueeze(1)], dim=1)

    def user_vectors(
        self, users: torch.Tensor, pooled: torch.Tensor | None, temperature: float
    ) -> torch.Tensor:
        """User side of the dot product: ``[q_u/|q_u|/τ, p_u, 1]``.

        Args:
            users: User ids.
            pooled: Mean history content of these users (``None`` if unused).
            temperature: τ of the content term.
        """
        q = 0.0
        if self.hist_proj is not None and pooled is not None:
            q = q + self.hist_proj(pooled)
        if self.use_ids:
            q = q + self.user_content(users)
        parts = [F.normalize(q, dim=1) / temperature]
        if self.use_ids:
            parts.append(self.user_id(users))
        ones = torch.ones(len(users), 1, device=parts[0].device)
        return torch.cat([*parts, ones], dim=1)


class TwoTower:
    """Two-tower recommender with gated multi-modal fusion and ID dropout.

    Follows the same interface as the baselines: ``fit(inter, n_items,
    n_users)`` then ``score(users)``. See the module docstring for the model.
    The defaults are the setting picked on the validation stage.

    Args:
        features: Modality -> ``(n_items, d)`` array (from :func:`load_features`).
        image_mask: True if the item has an image (``None``: all have one).
        dim: Size of the content space and of the ID embeddings.
        fusion: ``"gate"``, ``"mean"`` or ``"concat"``.
        id_dropout: Probability of hiding a warm item's ID part at each
            training step (0 = no ID dropout).
        align_weight: Weight of the content/ID alignment loss (0 = off).
        temperature: τ of the content term.
        reg: L2 weight on the collaborative embeddings ``p_u`` and ``e_i``.
        use_ids: Use the collaborative part (False = pure content model).
        use_history: Use the pooled history in the user tower.
        content_bias: Add the content-based item bias.
        mlp: Two-layer projections instead of one linear layer.
        residual: Start from the raw feature space and learn rank-``dim``
            corrections (see :class:`TwoTowerNet`).
        bpr_blend: Weight ``α`` of a BPR-MF model (trained after the towers,
            same setting as the baseline) used to re-order the known items at
            scoring time, see :func:`rerank_warm` (0 = off). New items keep
            their place.
        dropout: Dropout on the input features.
        lr: Peak AdamW learning rate (cosine decay to 0 over training).
        weight_decay: AdamW weight decay (projections, gate, biases).
        epochs: Passes over the fitting interactions.
        batch_size: Interactions per step.
        seed: Random seed.
        device: ``"cpu"``, ``"cuda"`` or ``None`` (auto).
    """

    def __init__(
        self,
        features: dict[str, np.ndarray],
        image_mask: np.ndarray | None = None,
        dim: int = 64,
        fusion: str = "gate",
        id_dropout: float = 0.3,
        align_weight: float = 0.0,
        temperature: float = 0.1,
        reg: float = 0.05,
        use_ids: bool = True,
        use_history: bool = True,
        content_bias: bool = False,
        mlp: bool = False,
        residual: bool = False,
        bpr_blend: float = 0.0,
        dropout: float = 0.1,
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        epochs: int = 20,
        batch_size: int = 512,
        seed: int = SEED,
        device: str | None = None,
    ) -> None:
        """Store the features and the hyper-parameters."""
        self.features = {m: np.asarray(x, dtype=np.float32) for m, x in features.items()}
        n = {len(x) for x in self.features.values()}
        if len(n) != 1:
            raise ValueError("all feature arrays need the same number of rows")
        self.n_feat_items = n.pop()
        self.image_mask = image_mask
        self.dim, self.fusion = dim, fusion
        self.id_dropout, self.align_weight = id_dropout, align_weight
        self.temperature, self.reg = temperature, reg
        self.use_ids, self.use_history, self.content_bias = use_ids, use_history, content_bias
        self.mlp, self.residual, self.dropout = mlp, residual, dropout
        self.bpr_blend = bpr_blend
        self.bpr = None
        self.lr, self.weight_decay = lr, weight_decay
        self.epochs, self.batch_size, self.seed = epochs, batch_size, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: TwoTowerNet | None = None
        self.losses: list[float] = []
        self.warm_items: np.ndarray | None = None
        self.user_vecs: np.ndarray | None = None
        self.item_vecs: np.ndarray | None = None
        self._gates: np.ndarray | None = None

    def _tensors(self) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Return the features and the modality mask as tensors on the device."""
        dev = self.device
        x = {m: torch.as_tensor(v, device=dev) for m, v in self.features.items()}
        avail = torch.ones(self.n_feat_items, len(x), dtype=torch.bool, device=dev)
        if self.image_mask is not None and "image" in x:
            col = list(x).index("image")
            avail[:, col] = torch.as_tensor(np.asarray(self.image_mask, bool), device=dev)
        return x, avail

    def fit(
        self,
        inter: pd.DataFrame,
        n_items: int,
        n_users: int | None = None,
        on_epoch: Callable[[int, "TwoTower"], None] | None = None,
    ) -> "TwoTower":
        """Train the two towers on the fitting interactions.

        Args:
            inter: Fitting interactions with ``user_idx`` and ``item_idx``.
            n_items: Size of the item index space (must match the features).
            n_users: Size of the user index space (inferred if ``None``).
            on_epoch: Optional ``f(epoch, model)`` called after every epoch with
                a model that can already ``score`` (e.g. to draw a validation
                curve). Only use validation data here, never test data.

        Returns:
            ``self``, fitted. ``self.losses`` holds the mean loss per epoch.
        """
        if n_items != self.n_feat_items:
            raise ValueError(f"{self.n_feat_items} feature rows for {n_items} items")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = self.device

        pairs = inter[["user_idx", "item_idx"]].drop_duplicates().to_numpy()
        n_users = n_users or int(pairs[:, 0].max()) + 1
        warm = np.zeros(n_items, dtype=bool)
        warm[pairs[:, 1]] = True
        self.warm_items = warm
        self._seen = {int(u): g.to_numpy() for u, g in
                      pd.Series(pairs[:, 1]).groupby(pairs[:, 0])}

        # history as a sparse user x item matrix, and its row sums
        hist = torch.sparse_coo_tensor(
            torch.as_tensor(pairs.T.copy(), device=dev),
            torch.ones(len(pairs), device=dev),
            (n_users, n_items),
            check_invariants=False,
        ).coalesce()
        hist_len = torch.as_tensor(np.bincount(pairs[:, 0], minlength=n_users), device=dev)
        hist_len = hist_len.float()

        x, avail = self._tensors()
        self.net = net = TwoTowerNet(
            {m: v.shape[1] for m, v in x.items()},
            n_users,
            n_items,
            dim=self.dim,
            fusion=self.fusion,
            dropout=self.dropout,
            mlp=self.mlp,
            use_ids=self.use_ids,
            use_history=self.use_history,
            content_bias=self.content_bias,
            residual=self.residual,
        ).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * -(-len(pairs) // self.batch_size)
        # cosine decay to 0: the last steps are small, so the final model does
        # not depend on the noise of the last few mini-batches
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))

        warm_t = torch.as_tensor(warm, device=dev).float()
        warm_idx = torch.nonzero(warm_t).squeeze(1)
        # position of each item among the warm items (targets of the softmax)
        pos_in_warm = torch.full((n_items,), -1, dtype=torch.long, device=dev)
        pos_in_warm[warm_idx] = torch.arange(len(warm_idx), device=dev)

        self.losses = []
        net.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(pairs))
            total = 0.0
            for s in range(0, len(pairs), self.batch_size):
                b = pairs[order[s : s + self.batch_size]]
                u = torch.as_tensor(b[:, 0], device=dev)
                i = torch.as_tensor(b[:, 1], device=dev)

                content, _ = net.content(x, avail)
                keep = warm_t
                if self.id_dropout > 0:
                    keep = keep * (torch.rand(n_items, device=dev) >= self.id_dropout).float()
                items = net.item_vectors(x, content, keep)[warm_idx]

                pooled = None
                if self.use_history:
                    # leave-one-out mean of the history content
                    summed = torch.sparse.mm(hist, content)[u] - content[i]
                    pooled = summed / (hist_len[u] - 1).clamp(min=1).unsqueeze(1)
                users = net.user_vectors(u, pooled, self.temperature)

                loss = F.cross_entropy(users @ items.T, pos_in_warm[i])
                if self.use_ids:
                    loss = loss + self.reg * (
                        net.user_id(u).pow(2).sum(1).mean()
                        + net.item_id.weight[warm_idx].pow(2).sum(1).mean()
                    )
                if self.align_weight > 0 and self.use_ids:
                    c = F.normalize(content[warm_idx], dim=1)
                    e = F.normalize(net.item_id.weight[warm_idx], dim=1)
                    target = torch.arange(len(warm_idx), device=dev)
                    loss = loss + self.align_weight * F.cross_entropy(
                        c @ e.T / self.temperature, target
                    )

                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(b)
            self.losses.append(total / len(pairs))
            if on_epoch is not None:
                self._precompute(hist, hist_len, x, avail, warm_t)
                on_epoch(len(self.losses), self)
                net.train()

        self._precompute(hist, hist_len, x, avail, warm_t)
        if self.bpr_blend > 0:
            from src.models.bpr_mf import BPRMF

            # same setting as the BPR-MF baseline (picked on val)
            self.bpr = BPRMF(dim=64, reg=0.03, lr=1e-3, epochs=40, seed=self.seed, device=self.device)
            self.bpr.fit(inter, n_items, n_users)
        return self

    @torch.no_grad()
    def _precompute(self, hist, hist_len, x, avail, warm_t) -> None:
        """Cache the user and item vectors used by :meth:`score`."""
        net = self.net
        net.eval()
        content, w = net.content(x, avail)
        self.item_vecs = net.item_vectors(x, content, warm_t).cpu().numpy()
        pooled = None
        if self.use_history:
            pooled = torch.sparse.mm(hist, content) / hist_len.clamp(min=1).unsqueeze(1)
        users = torch.arange(hist.shape[0], device=self.device)
        self.user_vecs = net.user_vectors(users, pooled, self.temperature).cpu().numpy()
        self._gates = None if w is None else w.cpu().numpy()

    def score(self, users: np.ndarray) -> np.ndarray:
        """Score every item for each user (dot product of the two towers).

        Args:
            users: User ids to score.

        Returns:
            Array of shape ``(len(users), n_items)``.
        """
        if self.user_vecs is None:
            raise RuntimeError("call fit() first")
        s = self.user_vecs[users] @ self.item_vecs.T
        if self.bpr is None:
            return s
        cand = np.broadcast_to(self.warm_items, s.shape).copy()
        for r, u in enumerate(users):
            cand[r, self._seen.get(int(u), [])] = False
        return rerank_warm(s, self.bpr.score(users), cand, self.bpr_blend)

    @torch.no_grad()
    def serving_arrays(self) -> dict[str, np.ndarray]:
        """Everything needed to recommend without PyTorch (see ``src/serving``).

        Returns:
            Dict of arrays: ``item_vecs``, ``user_vecs``, ``content`` (item
            content before normalisation), ``hist_w`` / ``hist_b`` (user-side
            projection of the pooled history), ``temperature``, ``warm``,
            ``gates`` and, with re-ranking, the BPR-MF factors.
        """
        if self.net is None or self.net.hist_proj is None or self.residual:
            raise RuntimeError("needs a fitted model with use_history=True, residual=False")
        self.net.eval()
        x, avail = self._tensors()
        content, _ = self.net.content(x, avail)
        out = {
            "item_vecs": self.item_vecs,
            "user_vecs": self.user_vecs,
            "content": content.cpu().numpy(),
            "hist_w": self.net.hist_proj.weight.cpu().numpy(),
            "hist_b": self.net.hist_proj.bias.cpu().numpy(),
            "temperature": np.float32(self.temperature),
            "warm": self.warm_items,
        }
        if self._gates is not None:
            out["gates"] = self._gates
            out["modalities"] = np.array(list(self.features))
        if self.bpr is not None:
            out.update(bpr_user=self.bpr.user_emb, bpr_item=self.bpr.item_emb,
                       bpr_bias=self.bpr.item_bias, alpha=np.float32(self.bpr_blend))
        return out

    def gate_weights(self) -> pd.DataFrame | None:
        """Learned modality weights per item, for interpretability.

        Returns:
            DataFrame ``(n_items, n_modalities)`` (rows sum to 1), or ``None``
            if the model does not use a gate.
        """
        if self._gates is None:
            return None
        return pd.DataFrame(self._gates, columns=list(self.features))
