"""Tests for the Item-kNN, BPR-MF and content-kNN baselines on synthetic data.

Run from the repo root with ``python -m pytest tests``.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.make_synthetic import make_interactions
from src.data.time_split import time_split
from src.evaluation.evaluate import build_eval_set, evaluate
from src.models.bpr_mf import BPRMF
from src.models.content_knn import ContentKNN
from src.models.itemknn import ItemKNN
from src.models.popularity import Popularity


@pytest.fixture(scope="module")
def ev():
    """Evaluation set built from synthetic data."""
    inter = make_interactions()
    s = time_split(inter)
    s["n_users"], s["n_items"] = int(inter["user_idx"].max()) + 1, 120
    return build_eval_set(s, "test")


def test_itemknn_by_hand():
    """The similarity matches a small example computed by hand."""
    # users 0 and 1 both have items 0 and 1; user 2 has item 2 only
    inter = pd.DataFrame({"user_idx": [0, 0, 1, 1, 2], "item_idx": [0, 1, 0, 1, 2]})
    m = ItemKNN(k=None, shrink=0.0).fit(inter, n_items=4)
    assert m.sim[0, 1] == pytest.approx(1.0)  # identical user sets
    assert m.sim[0, 2] == 0.0 and m.sim[0, 0] == 0.0  # no overlap, no self-similarity
    assert m.score(np.array([2]))[0, 3] == 0.0  # cold item 3 is never scored


def test_itemknn_keeps_k_neighbours(ev):
    """Each product keeps at most ``k`` neighbours."""
    m = ItemKNN(k=5, shrink=10.0).fit(ev.fit, ev.n_items, ev.n_users)
    assert ((m.sim > 0).sum(axis=1) <= 5).all()


def test_bpr_is_seeded_and_learns(ev):
    """The same seed gives the same scores, and the training loss goes down."""
    a = BPRMF(dim=16, epochs=5, seed=1).fit(ev.fit, ev.n_items, ev.n_users)
    b = BPRMF(dim=16, epochs=5, seed=1).fit(ev.fit, ev.n_items, ev.n_users)
    np.testing.assert_allclose(a.score(ev.users[:5]), b.score(ev.users[:5]))
    assert a.losses[-1] < a.losses[0]


def test_itemknn_beats_popularity_on_warm_items(ev):
    """Item-kNN is at least as good as Popularity on known products."""
    pop = evaluate(Popularity().fit(ev.fit, ev.n_items).score, ev)["warm"]["recall@20"]
    knn = evaluate(ItemKNN().fit(ev.fit, ev.n_items, ev.n_users).score, ev)["warm"]["recall@20"]
    assert knn >= pop


def test_content_knn_reaches_cold_items(ev):
    """Content-kNN finds new products."""
    # one-hot "features" per cluster of 10 items: items of the same cluster look alike
    rng = np.random.default_rng(0)
    feats = np.eye(12)[np.arange(ev.n_items) // 10] + 0.01 * rng.normal(size=(ev.n_items, 12))
    m = ContentKNN(feats).fit(ev.fit, ev.n_items, ev.n_users)
    scores = m.score(ev.users)
    assert scores.shape == (len(ev.users), ev.n_items)
    assert np.abs(scores[:, ev.cold_items]).sum() > 0  # cold items get non-zero scores
    with pytest.raises(ValueError):
        ContentKNN(feats[:10]).fit(ev.fit, ev.n_items)
