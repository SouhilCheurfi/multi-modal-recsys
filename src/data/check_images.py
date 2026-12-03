from concurrent.futures import ThreadPoolExecutor

import requests

from src.data.dataset_loader import (
    first_image_url,
    has_image,
    has_text,
    load_category_meta,
    load_category_reviews,
)

CATEGORY = "Luxury_Beauty"


def check_url(url: str) -> bool:
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        return r.status_code == 200 and r.headers.get("content-type", "").startswith(
            "image"
        )
    except requests.RequestException:
        return False


if __name__ == "__main__":
    reviews = load_category_reviews(CATEGORY)
    meta = load_category_meta(CATEGORY)
    meta["usable"] = meta.apply(has_image, axis=1) & meta.apply(has_text, axis=1)
    meta["image_url"] = meta.apply(first_image_url, axis=1)

    in_core = meta[meta["asin"].isin(reviews["asin"]) & meta["usable"]]
    print(f"usable items that appear in the 5-core data: {len(in_core)}")

    sample = in_core.sample(100, random_state=42)
    with ThreadPoolExecutor(16) as ex:
        results = list(ex.map(check_url, sample["image_url"]))
    print(f"image download success on 100 sampled items: {sum(results)}%")
