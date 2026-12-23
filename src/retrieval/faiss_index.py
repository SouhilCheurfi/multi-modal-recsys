"""Fast retrieval with Faiss: exact and approximate top-K search.

The score of the two-tower model is a dot product, so the item vectors can be
stored in a maximum-inner-product index and searched without scoring the whole
catalogue. Our catalogue has only 838 items, where exact search is already
instant; ``benchmark`` therefore also measures larger catalogues made of the
real vectors plus small random noise. Those timings show how the *search*
scales. They say nothing about recommendation quality at that size.

This module must not be imported together with PyTorch: on macOS the two
libraries load two copies of OpenMP and the process crashes. That is why the
model is exported to a file first (``src/serving/export.py``).

Usage (from the repo root)::

    python -m src.serving.export
    python -m src.retrieval.faiss_index              # results/faiss_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np


class ItemIndex:
    """Maximum-inner-product index over item vectors.

    Args:
        vectors: ``(n_items, d)`` item vectors.
        kind: ``"flat"`` (exact) or ``"hnsw"`` (approximate graph search).
        m: Number of links per node of the HNSW graph.
        ef_search: Size of the HNSW candidate list; higher = better, slower.
    """

    def __init__(self, vectors: np.ndarray, kind: str = "flat", m: int = 32, ef_search: int = 128) -> None:
        """Build the index over the product vectors."""
        x = np.ascontiguousarray(vectors, dtype=np.float32)
        if kind == "flat":
            self.index = faiss.IndexFlatIP(x.shape[1])
        elif kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(x.shape[1], m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = ef_search
        else:
            raise ValueError("kind must be 'flat' or 'hnsw'")
        self.index.add(x)

    def search(self, queries: np.ndarray, k: int, exclude: set[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Top-``k`` items of each query.

        Args:
            queries: ``(n, d)`` or ``(d,)`` query vectors.
            k: Number of results.
            exclude: Items to leave out. Extra results are requested so that
                ``k`` remain; only supported for a single query.

        Returns:
            ``(scores, ids)``, each ``(n, k)``.
        """
        q = np.atleast_2d(np.ascontiguousarray(queries, dtype=np.float32))
        if not exclude:
            return self.index.search(q, k)
        if len(q) != 1:
            raise ValueError("exclude works with one query at a time")
        s, i = self.index.search(q, min(k + len(exclude), self.index.ntotal))
        ok = ~np.isin(i[0], list(exclude)) & (i[0] >= 0)
        return s[:, ok][:, :k], i[:, ok][:, :k]


def benchmark(items: np.ndarray, users: np.ndarray, sizes: tuple[int, ...], k: int = 20, seed: int = 0) -> list[dict]:
    """Compare exact and HNSW search for several catalogue sizes.

    Args:
        items: Real item vectors.
        users: Real user vectors, used as queries.
        sizes: Catalogue sizes. Sizes above ``len(items)`` are filled with
            noisy copies of the real vectors.
        k: List length.
        seed: Random seed.

    Returns:
        One dict per size: milliseconds per query for both indexes, HNSW build
        time and the share of the exact top-``k`` that HNSW finds.
    """
    rng = np.random.default_rng(seed)
    faiss.omp_set_num_threads(1)  # one thread, so the times are comparable
    rows = []
    for n in sizes:
        x = np.asarray(items, dtype=np.float32)
        if n > len(x):
            base = x[rng.integers(0, len(x), n)]
            x = base + rng.normal(0, 0.3 * x.std(), base.shape).astype(np.float32)
        t = time.perf_counter()
        hnsw = ItemIndex(x, "hnsw")
        build = time.perf_counter() - t
        flat = ItemIndex(x, "flat")
        out = {"n_items": len(x), "hnsw_build_s": build}
        found = {}
        for name, idx in (("flat", flat), ("hnsw", hnsw)):
            t = time.perf_counter()
            _, found[name] = idx.search(users, k)
            out[f"{name}_ms_per_query"] = 1000 * (time.perf_counter() - t) / len(users)
        out[f"hnsw_overlap@{k}"] = float(
            np.mean([len(set(a) & set(b)) / k for a, b in zip(found["flat"], found["hnsw"])])
        )
        rows.append(out)
        print(out, flush=True)
    return rows


def main() -> None:
    """Command-line entry point: time the search on the exported model."""
    p = argparse.ArgumentParser(description="Benchmark Faiss retrieval.")
    p.add_argument("--model", type=Path, default=Path("processed_data/serving/model.npz"),
                   help="output of python -m src.serving.export")
    p.add_argument("--sizes", type=int, nargs="+", default=[838, 10_000, 50_000, 100_000])
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    with np.load(args.model) as z:
        items, users = z["item_vecs"], z["user_vecs"][:200]
    rows = benchmark(items, users, tuple(args.sizes))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "faiss_benchmark.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
