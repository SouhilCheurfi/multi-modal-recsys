"""Tests for the time split and the evaluation code on synthetic data.

Run from the repo root with ``python -m pytest tests``.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.make_synthetic import make_interactions
from src.data.time_split import load_split, save_split, time_split
from src.evaluation.evaluate import build_eval_set, evaluate, ndcg_at_k, recall_at_k
from src.models.popularity import Popularity


@pytest.fixture(scope="module")
def inter():
    """Synthetic interactions."""
    return make_interactions()


@pytest.fixture(scope="module")
def split(inter):
    """Time split of the synthetic interactions."""
    s = time_split(inter)
    s["n_users"], s["n_items"] = int(inter["user_idx"].max()) + 1, 120
    return s


def test_metrics_by_hand():
    """Recall and nDCG match values computed by hand."""
    ranked = np.array([5, 1, 7, 3])
    truth = {1, 3, 9}
    assert recall_at_k(ranked, truth, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, truth, 4) == pytest.approx(2 / 3)
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert ndcg_at_k(ranked, truth, 4) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(np.array([1, 3, 9]), truth, 3) == pytest.approx(1.0)
    assert recall_at_k(ranked, set(), 4) == 0.0


def test_split_is_time_ordered_and_complete(inter, split):
    """The parts follow each other in time and lose no row."""
    tr, va, te = split["train"], split["val"], split["test"]
    assert len(tr) + len(va) + len(te) == len(inter)
    assert tr["timestamp"].max() < va["timestamp"].min()
    assert va["timestamp"].max() < te["timestamp"].min()
    assert 0.7 < len(tr) / len(inter) < 0.9


def test_cold_flags(split):
    """Products first seen in val or test are flagged as cold."""
    f = split["item_flags"].set_index("item_idx")
    seen_trainval = set(split["train"]["item_idx"]) | set(split["val"]["item_idx"])
    cold = set(f.index[f["cold_test"]])
    assert cold == set(split["test"]["item_idx"]) - seen_trainval
    assert len(cold) > 0  # the synthetic data has late-launched items
    assert set(f.index[~f["cold_val"]]) == set(split["train"]["item_idx"])


def test_save_load_roundtrip(tmp_path, inter, split):
    """A saved split is read back unchanged."""
    inter.to_parquet(tmp_path / "interactions.parquet", index=False)
    save_split(split, tmp_path)
    loaded = load_split(tmp_path)
    pd.testing.assert_frame_equal(loaded["test"], split["test"])
    assert loaded["info"]["t_val"] == split["info"]["t_val"]


def test_oracle_scores_one_and_history_is_masked(split):
    """A perfect model scores 1 and past purchases are never recommended."""
    ev = build_eval_set(split, "test")

    def oracle(users):
        """Score 1 for the true test products."""
        s = np.zeros((len(users), ev.n_items))
        for r, u in enumerate(users):
            s[r, list(ev.truth[u])] = 1.0
            s[r, ev.history[u]] = 10.0  # must be masked, or the oracle fails
        return s

    res = evaluate(oracle, ev, ks=(10, 20))
    # Recall@K < 1 only when a user has more than K relevant items.
    assert res["overall"]["ndcg@20"] == pytest.approx(1.0)

    def cold_oracle(users):
        """Score 1 for the true cold test products only."""
        s = oracle(users)
        s[:, ev.cold_items] += 5.0  # cold truth items first
        return s

    assert evaluate(cold_oracle, ev)["cold"]["ndcg@10"] == pytest.approx(1.0)


def test_popularity_beats_random_and_fails_on_cold(split):
    """Popularity beats random scores but never finds a cold product."""
    ev = build_eval_set(split, "test")
    pop = evaluate(Popularity().fit(ev.fit, ev.n_items).score, ev)
    rng = np.random.default_rng(0)
    rnd = evaluate(lambda u: rng.random((len(u), ev.n_items)), ev)
    assert pop["overall"]["recall@10"] > rnd["overall"]["recall@10"]
    assert pop["cold"]["recall@20"] == pytest.approx(0.0, abs=0.05)
    assert set(pop["overall"]) == {"recall@10", "recall@20", "ndcg@10", "ndcg@20"}
