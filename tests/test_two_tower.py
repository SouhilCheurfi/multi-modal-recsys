"""Tests for the two-tower multi-modal model on synthetic data.

Run from the repo root with ``python -m pytest tests``.
"""

import numpy as np
import pytest

from src.data.make_synthetic import make_interactions
from src.data.time_split import time_split
from src.evaluation.evaluate import build_eval_set, cold_only, evaluate
from src.models.two_tower import TwoTower

N_ITEMS = 120


@pytest.fixture(scope="module")
def ev():
    """Evaluation set built from synthetic data."""
    inter = make_interactions(n_items=N_ITEMS)
    s = time_split(inter)
    s["n_users"], s["n_items"] = int(inter["user_idx"].max()) + 1, N_ITEMS
    return build_eval_set(s, "test")


@pytest.fixture(scope="module")
def feats():
    """Synthetic product features."""
    # items of the same cluster of 10 look alike in "text"; "image" is noise
    rng = np.random.default_rng(0)
    text = np.eye(12)[np.arange(N_ITEMS) // 10] + 0.05 * rng.normal(size=(N_ITEMS, 12))
    image = rng.normal(size=(N_ITEMS, 8))
    return {"text": text.astype(np.float32), "image": image.astype(np.float32)}


def small(feats, **kw):
    """A small two-tower model that trains fast."""
    return TwoTower(feats, dim=8, epochs=kw.pop("epochs", 5), batch_size=128, device="cpu", **kw)


def test_scores_have_the_right_shape_and_are_seeded(ev, feats):
    """Scores have one row per user, and a seed fixes them."""
    a = small(feats, seed=3).fit(ev.fit, ev.n_items, ev.n_users)
    b = small(feats, seed=3).fit(ev.fit, ev.n_items, ev.n_users)
    s = a.score(ev.users[:7])
    assert s.shape == (7, ev.n_items) and np.isfinite(s).all()
    np.testing.assert_allclose(s, b.score(ev.users[:7]), rtol=1e-5)
    assert a.losses[-1] < a.losses[0]


def test_cold_items_have_no_id_part(ev, feats):
    """The ID part of a new product is zero."""
    m = small(feats).fit(ev.fit, ev.n_items, ev.n_users)
    cold = np.flatnonzero(~m.warm_items)
    assert len(cold) > 0
    # item vector = [content (dim), ID (dim), bias]; the ID block is zero for cold items
    np.testing.assert_array_equal(m.item_vecs[cold, 8:16], 0.0)
    # but content still separates them, so cold items get different scores
    assert m.score(ev.users[:5])[:, cold].std() > 0


def test_gate_weights_sum_to_one_and_respect_the_image_mask(ev, feats):
    """Gate weights sum to 1, and a missing image gets weight 0."""
    mask = np.ones(N_ITEMS, dtype=bool)
    mask[:20] = False
    m = small(feats, image_mask=mask).fit(ev.fit, ev.n_items, ev.n_users)
    g = m.gate_weights()
    np.testing.assert_allclose(g.sum(axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(g.loc[:19, "image"], 0.0)
    assert small(feats, fusion="concat").fit(ev.fit, ev.n_items, ev.n_users).gate_weights() is None


def test_variants_run(ev, feats):
    """Every fusion and ID option trains and scores."""
    for kw in ({"use_ids": False}, {"use_history": False}, {"fusion": "mean"},
               {"residual": True}, {"mlp": True, "content_bias": True, "align_weight": 0.1}):
        m = small(feats, epochs=2, **kw).fit(ev.fit, ev.n_items, ev.n_users)
        assert np.isfinite(m.score(ev.users[:3])).all()


def test_reaches_cold_items_where_collaborative_models_cannot(ev, feats):
    """The model finds new products, and more of them when only new products are ranked."""
    m = small(feats, epochs=10).fit(ev.fit, ev.n_items, ev.n_users)
    res = evaluate(m.score, ev)
    assert res["counts"]["users_cold"] > 0
    assert res["cold"]["recall@20"] > 0
    only = evaluate(cold_only(m.score, ev), ev)
    assert only["cold"]["recall@20"] >= res["cold"]["recall@20"]


def test_feature_rows_must_match_items(ev, feats):
    """A wrong number of feature rows raises an error."""
    with pytest.raises(ValueError):
        small(feats).fit(ev.fit, ev.n_items + 1, ev.n_users)


def test_rerank_warm_keeps_the_slots_of_new_items():
    """Re-ranking leaves new products at the same places."""
    from src.models.two_tower import rerank_warm

    rng = np.random.default_rng(1)
    main, collab = rng.normal(size=(4, 10)), rng.normal(size=(4, 10))
    cand = np.ones((4, 10), dtype=bool)
    cand[:, 7:] = False  # items 7-9 are new
    out = rerank_warm(main, collab, cand, alpha=100.0)
    np.testing.assert_array_equal(out[:, 7:], main[:, 7:])  # new items untouched
    np.testing.assert_allclose(np.sort(out[:, :7], 1), np.sort(main[:, :7], 1))  # same values
    # with a huge alpha the known items follow the collaborative order
    np.testing.assert_array_equal(np.argsort(-out[:, :7], 1), np.argsort(-collab[:, :7], 1))
    np.testing.assert_array_equal(rerank_warm(main, collab, cand, 0.0), main)


def test_bpr_blend_runs_and_keeps_cold_scores(ev, feats):
    """Blending with BPR-MF does not change the scores of new products."""
    plain = small(feats, seed=0).fit(ev.fit, ev.n_items, ev.n_users)
    blend = small(feats, seed=0, bpr_blend=2.0).fit(ev.fit, ev.n_items, ev.n_users)
    cold = ~plain.warm_items
    np.testing.assert_allclose(blend.score(ev.users[:5])[:, cold], plain.score(ev.users[:5])[:, cold], rtol=1e-5)
