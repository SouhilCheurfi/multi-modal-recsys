"""Merge product variants that share the same reviews.

In the Amazon 2018 data, the variants of one product (for example the shades
of a nail polish) are separate products, but a review of one variant is copied
to all of them. One purchase then counts several times, and recommending any
shade gives several hits at once. This module finds such groups and keeps one
product per group, so we can check that the conclusions do not depend on them.

Two products are variants when the Jaccard overlap of their (user, timestamp)
pairs is at least ``threshold``; groups are the connected components.

Usage (from the repo root)::

    python -m src.data.merge_variants      # processed_data/merged/ (data, split and features)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from src.data.time_split import DATA_DIR

FEATURES = ("text_minilm.npy", "image_clip.npy", "text_clip.npy", "image_mask.npy")


def variant_groups(inter: pd.DataFrame, n_items: int, threshold: float = 0.5) -> np.ndarray:
    """Group label of every item (items sharing their reviews get the same one).

    Args:
        inter: Interactions with ``user_idx``, ``item_idx``, ``timestamp``.
        n_items: Size of the item index space.
        threshold: Minimum Jaccard overlap to link two items.

    Returns:
        Integer array of length ``n_items``.
    """
    review = inter.groupby(["user_idx", "timestamp"]).ngroup().to_numpy()
    m = sp.csr_matrix(
        (np.ones(len(inter)), (inter["item_idx"].to_numpy(), review)), shape=(n_items, review.max() + 1)
    )
    m.data[:] = 1.0
    size = np.asarray(m.sum(1)).ravel()
    both = (m @ m.T).tocoo()
    jaccard = both.data / (size[both.row] + size[both.col] - both.data)
    ok = jaccard >= threshold
    graph = sp.coo_matrix((np.ones(ok.sum()), (both.row[ok], both.col[ok])), shape=(n_items, n_items))
    return connected_components(graph, directed=False)[1]


def merge(inter: pd.DataFrame, groups: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Replace every item by its group and drop the copied reviews.

    Args:
        inter: Interactions.
        groups: Output of :func:`variant_groups`.

    Returns:
        ``(interactions, representatives)``: item ids are now group labels, and
        ``representatives[g]`` is the original item that stands for group ``g``
        (the lowest id).
    """
    out = inter.assign(item_idx=groups[inter["item_idx"].to_numpy()])
    out = out.sort_values("timestamp", kind="stable").drop_duplicates(["user_idx", "item_idx"])
    out = out.sort_values(["user_idx", "timestamp"], kind="stable").reset_index(drop=True)
    return out, np.unique(groups, return_index=True)[1]


def main() -> None:
    """Command-line entry point."""
    from src.data.time_split import save_split, time_split

    p = argparse.ArgumentParser(description="Merge variants that share reviews.")
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    inter = pd.read_parquet(args.data / "interactions.parquet")
    items = pd.read_parquet(args.data / "items.parquet").sort_values("item_idx")
    groups = variant_groups(inter, len(items), args.threshold)
    merged, keep = merge(inter, groups)
    sizes = np.bincount(groups)
    print(f"{(sizes > 1).sum()} groups of variants cover {sizes[sizes > 1].sum()} products; largest: {sizes.max()}")
    print(f"products {len(items)} -> {len(keep)}, reviews {len(inter)} -> {len(merged)}")

    out = args.data / "merged"
    (out / "features").mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out / "interactions.parquet", index=False)
    items.iloc[keep].assign(item_idx=np.arange(len(keep))).to_parquet(out / "items.parquet", index=False)
    for f in FEATURES:
        np.save(out / "features" / f, np.load(args.data / "features" / f)[keep])
    save_split(time_split(merged), out)


if __name__ == "__main__":
    main()
