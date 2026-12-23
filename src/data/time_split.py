"""Global time-based train / validation / test split.

The Amazon 2018 data has no official split, so we cut the timeline: every
interaction before the first cutoff goes to ``train``, the next slice goes to
``val`` and the newest slice goes to ``test``. A model therefore never sees
interactions from the future of the period it is evaluated on.

Because ``unixReviewTime`` has day granularity, all interactions of the same
day land in the same part, so the realised fractions are close to, not
exactly, the requested ones. The exact numbers are written to
``split_info.json``.

Cold-start flags
----------------
Each item gets a ``first_split`` column ("train", "val" or "test"): the part
where the item first appears. Two boolean columns derive from it:

* ``cold_val``  -- item never appears in ``train`` (cold when a model is
  fitted on ``train`` and scored on ``val``).
* ``cold_test`` -- item never appears in ``train`` or ``val`` (cold when a
  model is fitted on ``train + val`` and scored on ``test``).

Usage (from the repo root, after ``build_processed_dataset.py``)::

    python -m src.data.time_split
    python -m src.data.time_split --data processed_data --val-frac 0.1 --test-frac 0.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("processed_data")
SPLIT_DIRNAME = "splits"
VAL_FRAC = 0.1
TEST_FRAC = 0.1
SEED = 42  # the split is deterministic; the seed is kept for the record only


def time_cutoffs(
    timestamps: np.ndarray, val_frac: float = VAL_FRAC, test_frac: float = TEST_FRAC
) -> tuple[int, int]:
    """Return the two cutoff timestamps of a global time split.

    Args:
        timestamps: Unix timestamps of all interactions.
        val_frac: Target share of interactions in the validation part.
        test_frac: Target share of interactions in the test part.

    Returns:
        ``(t_train, t_val)``: an interaction with ``ts <= t_train`` is in
        train, ``t_train < ts <= t_val`` is in val, ``ts > t_val`` is in test.
    """
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to < 1")
    ts = np.sort(np.asarray(timestamps))
    n = len(ts)
    t_train = int(ts[int(np.floor(n * (1 - val_frac - test_frac))) - 1])
    t_val = int(ts[int(np.floor(n * (1 - test_frac))) - 1])
    if t_val <= t_train:
        raise ValueError("val part is empty: too many ties around the cutoff")
    return t_train, t_val


def time_split(
    inter: pd.DataFrame, val_frac: float = VAL_FRAC, test_frac: float = TEST_FRAC
) -> dict[str, pd.DataFrame | dict]:
    """Split interactions by global time and flag cold-start items.

    Args:
        inter: Interactions with columns ``user_idx``, ``item_idx``,
            ``rating``, ``timestamp`` (the ``interactions.parquet`` of
            ``build_processed_dataset.py``).
        val_frac: Target share of interactions in validation.
        test_frac: Target share of interactions in test.

    Returns:
        A dict with ``train``, ``val``, ``test`` (DataFrames, same columns as
        ``inter``), ``item_flags`` (DataFrame: ``item_idx``, ``first_split``,
        ``cold_val``, ``cold_test``) and ``info`` (dict of statistics).
    """
    t_train, t_val = time_cutoffs(inter["timestamp"].to_numpy(), val_frac, test_frac)
    ts = inter["timestamp"]
    parts = {
        "train": inter.loc[ts <= t_train],
        "val": inter.loc[(ts > t_train) & (ts <= t_val)],
        "test": inter.loc[ts > t_val],
    }
    parts = {k: v.reset_index(drop=True) for k, v in parts.items()}

    order = {"train": 0, "val": 1, "test": 2}
    first = pd.concat(
        [pd.DataFrame({"item_idx": v["item_idx"], "o": order[k]}) for k, v in parts.items()]
    ).groupby("item_idx")["o"].min()
    names = np.array(["train", "val", "test"])
    item_flags = pd.DataFrame(
        {"item_idx": first.index.to_numpy(), "first_split": names[first.to_numpy()]}
    )
    item_flags["cold_val"] = item_flags["first_split"] != "train"
    item_flags["cold_test"] = item_flags["first_split"] == "test"

    users_train = set(parts["train"]["user_idx"])
    users_trainval = users_train | set(parts["val"]["user_idx"])
    cold_test_items = set(item_flags.loc[item_flags["cold_test"], "item_idx"])
    cold_val_items = set(item_flags.loc[item_flags["cold_val"], "item_idx"])

    def _date(t: int) -> str:
        """Format a Unix timestamp as YYYY-MM-DD."""
        return pd.Timestamp(t, unit="s").strftime("%Y-%m-%d")

    info = {
        "val_frac_target": val_frac,
        "test_frac_target": test_frac,
        "t_train": t_train,
        "t_val": t_val,
        "train_end_date": _date(t_train),
        "val_end_date": _date(t_val),
        "n_interactions": {k: int(len(v)) for k, v in parts.items()},
        "frac_interactions": {k: round(len(v) / len(inter), 4) for k, v in parts.items()},
        "n_users": {k: int(v["user_idx"].nunique()) for k, v in parts.items()},
        "n_items": {k: int(v["item_idx"].nunique()) for k, v in parts.items()},
        "n_cold_items_val": int(len(cold_val_items & set(parts["val"]["item_idx"]))),
        "n_cold_items_test": int(len(cold_test_items)),
        "test_interactions_on_cold_items": int(
            parts["test"]["item_idx"].isin(cold_test_items).sum()
        ),
        "val_users_seen_in_train": int(
            parts["val"]["user_idx"].drop_duplicates().isin(users_train).sum()
        ),
        "test_users_seen_in_train_or_val": int(
            parts["test"]["user_idx"].drop_duplicates().isin(users_trainval).sum()
        ),
    }
    return {**parts, "item_flags": item_flags, "info": info}


def save_split(split: dict, data_dir: Path = DATA_DIR) -> Path:
    """Write the split as parquet files plus ``split_info.json``.

    Args:
        split: Output of :func:`time_split`.
        data_dir: Folder holding ``interactions.parquet``; the split goes to
            ``data_dir / "splits"``.

    Returns:
        The folder the files were written to.
    """
    out = Path(data_dir) / SPLIT_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test", "item_flags"):
        split[name].to_parquet(out / f"{name}.parquet", index=False)
    (out / "split_info.json").write_text(json.dumps(split["info"], indent=2))
    return out


def load_split(data_dir: Path = DATA_DIR) -> dict:
    """Read a split written by :func:`save_split`.

    Args:
        data_dir: Folder holding ``interactions.parquet`` and ``splits/``.

    Returns:
        Same structure as :func:`time_split`, plus ``n_users`` and
        ``n_items`` (sizes of the full index spaces).
    """
    data_dir = Path(data_dir)
    out = data_dir / SPLIT_DIRNAME
    split = {n: pd.read_parquet(out / f"{n}.parquet") for n in ("train", "val", "test", "item_flags")}
    split["info"] = json.loads((out / "split_info.json").read_text())
    users = data_dir / "users.parquet"
    items = data_dir / "items.parquet"
    all_inter = pd.concat([split["train"], split["val"], split["test"]])
    split["n_users"] = (
        len(pd.read_parquet(users)) if users.exists() else int(all_inter["user_idx"].max()) + 1
    )
    split["n_items"] = (
        len(pd.read_parquet(items)) if items.exists() else int(all_inter["item_idx"].max()) + 1
    )
    return split


def main() -> None:
    """Command-line entry point: split ``interactions.parquet`` and save."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--val-frac", type=float, default=VAL_FRAC)
    p.add_argument("--test-frac", type=float, default=TEST_FRAC)
    args = p.parse_args()

    inter = pd.read_parquet(args.data / "interactions.parquet")
    split = time_split(inter, args.val_frac, args.test_frac)
    out = save_split(split, args.data)
    print(json.dumps(split["info"], indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
