from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset_loader import (
    build_text,
    first_image_url,
    has_image,
    has_text,
    load_category_meta,
    load_category_reviews,
)

CATEGORY = "Luxury_Beauty"
K = 5
MAX_ROWS = 30_000
SEED = 42
OUT = Path("processed_data")
EXCLUDE_ASINS = [
    "B01EBNHEQO",
    "B01EBTAU5K",
    "B01EBTBC6G",
    "B01EBTBIMO",
]  # these asins' images are banners not product images (they just add noise)


def keep_usable(reviews: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    usable_filter = meta.apply(has_image, axis=1) & meta.apply(has_text, axis=1)
    usable_asins = meta.loc[usable_filter, "asin"]

    keep_filter = reviews["asin"].isin(usable_asins)
    df = pd.DataFrame(reviews.loc[keep_filter])
    df = df.sort_values(by="unixReviewTime").drop_duplicates(["reviewerID", "asin"])
    return pd.DataFrame(df)


def kcore(df: pd.DataFrame, k: int = K) -> pd.DataFrame:
    while True:
        users = df["reviewerID"].to_numpy()
        items = df["asin"].to_numpy()
        _, user_inv, user_cnt = np.unique(
            users, return_inverse=True, return_counts=True
        )
        _, item_inv, item_cnt = np.unique(
            items, return_inverse=True, return_counts=True
        )
        mask = (user_cnt[user_inv] >= k) & (item_cnt[item_inv] >= k)
        if mask.all():
            return df
        df = pd.DataFrame(df.loc[mask])


def index_ids(df: pd.DataFrame):
    user_ids, user_inv = np.unique(df["reviewerID"].to_numpy(), return_inverse=True)
    item_ids, item_inv = np.unique(df["asin"].to_numpy(), return_inverse=True)
    inter = pd.DataFrame(
        {
            "user_idx": user_inv,
            "item_idx": item_inv,
            "rating": df["overall"].to_numpy(),
            "timestamp": df["unixReviewTime"].to_numpy(),
        }
    )
    inter = inter.sort_values(["user_idx", "timestamp"], kind="stable")
    return pd.DataFrame(inter).reset_index(drop=True), user_ids, item_ids


def build_items(meta: pd.DataFrame, item_ids: np.ndarray) -> pd.DataFrame:
    items = pd.DataFrame({"item_idx": np.arange(len(item_ids)), "asin": item_ids})
    items = items.merge(meta, on="asin", how="left")
    assert bool(items["title"].notna().all()), "some items have no metadata"
    items["text"] = items.apply(build_text, axis=1)
    items["image_url"] = items.apply(first_image_url, axis=1)
    return pd.DataFrame(
        items[["item_idx", "asin", "title", "brand", "text", "image_url"]]
    )


def save(inter: pd.DataFrame, items: pd.DataFrame, user_ids: np.ndarray) -> None:
    OUT.mkdir(exist_ok=True)
    inter.to_parquet(OUT / "interactions.parquet", index=False)
    items.to_parquet(OUT / "items.parquet", index=False)
    users = pd.DataFrame({"user_idx": np.arange(len(user_ids)), "reviewerID": user_ids})
    users.to_parquet(OUT / "users.parquet", index=False)


def build() -> None:
    reviews = load_category_reviews(CATEGORY)
    meta = load_category_meta(CATEGORY)
    print(f"raw 5-core rows: {len(reviews)}")

    df = keep_usable(reviews, meta)
    print(
        f"after keeping usable items: {len(df)} rows | "
        f"users: {df['reviewerID'].nunique()} | items: {df['asin'].nunique()}"
    )
    df = pd.DataFrame(
        df.loc[~df["asin"].isin(EXCLUDE_ASINS)]
    )  # excluding the asins that do not have product images before the kcore filter and the indexing

    df = kcore(df)
    assert len(df) <= MAX_ROWS, f"{len(df)} rows exceeds the {MAX_ROWS} cap"

    inter, user_ids, item_ids = index_ids(df)
    items = build_items(meta, item_ids)
    save(inter, items, user_ids)

    n_u, n_i, n_r = len(user_ids), len(item_ids), len(inter)
    print(f"final: {n_r} rows | {n_u} users | {n_i} items")
    print(f"density: {n_r / (n_u * n_i):.4%} | avg history length: {n_r / n_u:.1f}")
    print(
        f"min user count: {inter.groupby('user_idx').size().min()} "
        f"| min item count: {inter.groupby('item_idx').size().min()}"
    )


if __name__ == "__main__":
    build()
