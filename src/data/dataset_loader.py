import gzip
import json
import re
from pathlib import Path

import pandas as pd

RAW_PATH = Path("raw_data")

REVIEW_COLUMNS = ["reviewerID", "asin", "overall", "unixReviewTime"]
META_FIELDS = [
    "asin",
    "title",
    "brand",
    "feature",
    "description",
    "imageURL",
    "imageURLHighRes",
]


def read_reviews(path: Path) -> pd.DataFrame:
    df = pd.read_json(
        path,
        lines=True,
        compression="gzip",
        dtype={"asin": str, "reviewerID": str},
    )
    return pd.DataFrame(df[REVIEW_COLUMNS])


def load_category_reviews(category: str) -> pd.DataFrame:
    return read_reviews(RAW_PATH / category / f"{category}_5.json.gz")


def read_meta(path: Path) -> pd.DataFrame:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rows.append({k: d.get(k) for k in META_FIELDS})
    return pd.DataFrame(rows)


def load_category_meta(category: str) -> pd.DataFrame:
    df = read_meta(RAW_PATH / category / f"meta_{category}.json.gz")
    return df.drop_duplicates("asin")


def first_image_url(row) -> str | None:
    for col in ("imageURLHighRes", "imageURL"):
        v = row[col]
        if isinstance(v, list) and len(v) > 0:
            return v[0]
    return None


def has_image(row) -> bool:
    return first_image_url(row) is not None


def has_text(row) -> bool:
    text = build_text(row)
    return bool(row["title"]) and len(text) >= 20


def build_text(row) -> str:
    parts = [row["title"] or "", row["brand"] or ""]
    for col in ("feature", "description"):
        v = row[col]
        parts += v if isinstance(v, list) else [v or ""]
    text = " ".join(p for p in parts if isinstance(p, str))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()
