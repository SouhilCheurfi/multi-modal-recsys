"""Tests for the exposure metrics, the ablation variants, re-ranking and serving.

Faiss is only exercised in a child process: on macOS it cannot share a process
with PyTorch (see ``src/retrieval/faiss_index.py``).
"""

import subprocess
import sys

import numpy as np
import pytest

from src.data.make_synthetic import make_interactions
from src.data.time_split import time_split
from src.evaluation.ablation import LateFusion
from src.evaluation.beyond_accuracy import (
    exposure_metrics,
    gini,
    paired_bootstrap,
    per_user_recall,
    recommend_lists,
)
from src.evaluation.evaluate import build_eval_set, evaluate
from src.models.popularity import Popularity
from src.models.two_tower import TwoTower

N_USERS, N_ITEMS = 200, 120


@pytest.fixture(scope="module")
def ev():
    """Evaluation set on synthetic interactions."""
    split = time_split(make_interactions(n_users=N_USERS, n_items=N_ITEMS, seed=0))
    split["n_users"], split["n_items"] = N_USERS, N_ITEMS
    return build_eval_set(split, "test")


@pytest.fixture(scope="module")
def model(ev):
    """Small content tower with BPR re-ranking."""
    rng = np.random.default_rng(0)
    feats = {m: rng.normal(size=(N_ITEMS, 10)).astype(np.float32) for m in ("text", "image")}
    m = TwoTower(feats, dim=8, epochs=3, use_ids=False, bpr_blend=2.0, seed=0, device="cpu")
    return m.fit(ev.fit, ev.n_items, ev.n_users)


def test_gini():
    """Gini is 0 for equal exposure and high when one product takes all."""
    assert gini(np.ones(10)) == pytest.approx(0.0)
    assert gini(np.r_[np.zeros(99), 1]) == pytest.approx(0.99)


def test_lists_agree_with_the_main_evaluation(ev, model):
    """Recall computed from the top lists equals the main evaluation."""
    lists = recommend_lists(model.score, ev, 20)
    for row, u in enumerate(ev.users):
        assert not set(lists[row]) & set(ev.history[u])
    res = evaluate(model.score, ev)
    for s in ("overall", "warm", "cold"):
        assert np.nanmean(per_user_recall(lists, ev, s)) == pytest.approx(res[s]["recall@20"])


def test_popularity_shows_no_new_item(ev):
    """Popularity shows few products, all of them known."""
    pop = Popularity().fit(ev.fit, ev.n_items)
    e = exposure_metrics(recommend_lists(pop.score, ev, 10), ev)
    counts = np.bincount(ev.fit["item_idx"], minlength=ev.n_items)
    assert e["new_share"] == 0
    # it can only skip products the user already has, so lists stay far above average
    assert e["avg_popularity"] > counts.mean()
    assert e["coverage"] < 0.5


def test_bootstrap_detects_only_real_differences():
    """The interval excludes zero only when the models differ."""
    rng = np.random.default_rng(0)
    a = rng.random(300)
    b = paired_bootstrap(a + 0.1, a, n_boot=500)
    assert b["ci_low"] > 0 and b["diff"] == pytest.approx(0.1)
    c = paired_bootstrap(a, rng.permutation(a), n_boot=500)
    assert c["ci_low"] < 0 < c["ci_high"]


def test_late_fusion_averages_standardised_scores(ev):
    """Late fusion is the mean of the standardised scores."""
    pop = LateFusion([Popularity()])
    pop.parts[0].fit(ev.fit, ev.n_items)
    s = pop.score(ev.users[:3])
    np.testing.assert_allclose(s.mean(1), 0, atol=1e-9)
    np.testing.assert_allclose(s.std(1), 1, rtol=1e-6)


CHILD = """
import sys
import numpy as np
from src.serving.recommender import Recommender

r = Recommender(sys.argv[1])
want = np.load(sys.argv[2])
for user, seen, top in zip(want["users"], want["seen"], want["top"]):
    seen = [int(i) for i in seen if i >= 0]
    assert r.for_user(int(user), seen, 10) == top.tolist()
    # a visitor with the same history gets a valid list without seen items
    new = r.for_new_visitor(seen, 10)
    assert len(new) == 10 and not set(new) & set(seen)
near = r.similar(5, 7)
assert len(near) == 7 and 5 not in near
sims = r.unit_content @ r.unit_content[5]
assert abs(sims[near[0]] - np.sort(sims)[-2]) < 1e-5
why = r.explain(5, [1, 2])
assert why["because"] in (1, 2) and abs(sum(why["gates"].values()) - 1) < 1e-5
assert "torch" not in sys.modules
print("ok")
"""


def test_exported_model_gives_the_same_lists_without_torch(ev, model, tmp_path):
    """The exported model recommends the same products as the trained one."""
    np.savez(tmp_path / "model.npz", **model.serving_arrays())
    users = ev.users[:15]
    width = max(len(ev.history[u]) for u in users)
    seen = np.full((len(users), width), -1)
    for r, u in enumerate(users):
        seen[r, : len(ev.history[u])] = ev.history[u]
    top = recommend_lists(model.score, ev, 10)[:15]
    np.savez(tmp_path / "want.npz", users=users, seen=seen, top=top)
    out = subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path / "model.npz"), str(tmp_path / "want.npz")],
        capture_output=True, text=True,
    )
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


def test_merge_variants_keeps_one_product_and_one_review():
    """Variants with the same reviews become one product."""
    import pandas as pd

    from src.data.merge_variants import merge, variant_groups

    # items 0 and 1 carry the same reviews; item 2 shares only one user, on another day
    inter = pd.DataFrame({
        "user_idx": [0, 0, 1, 1, 2, 2, 0],
        "item_idx": [0, 1, 0, 1, 0, 1, 2],
        "rating": 5.0,
        "timestamp": [10, 10, 20, 20, 30, 30, 40],
    })
    groups = variant_groups(inter, 3)
    assert groups[0] == groups[1] != groups[2]
    merged, keep = merge(inter, groups)
    assert len(merged) == 4 and keep.tolist() == [0, 2]
