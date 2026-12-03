from src.data.dataset_loader import (
    has_image,
    has_text,
    load_category_meta,
    load_category_reviews,
)

CATEGORIES = ["Industrial_and_Scientific", "Luxury_Beauty", "Musical_Instruments"]


def summarize(category: str) -> None:
    reviews = load_category_reviews(category)
    meta = load_category_meta(category)
    meta["has_image"] = meta.apply(has_image, axis=1)
    meta["has_text"] = meta.apply(has_text, axis=1)
    meta["usable"] = meta["has_image"] & meta["has_text"]

    usable_asins = meta.loc[meta["usable"], "asin"]
    kept = reviews[reviews["asin"].isin(usable_asins)]

    print(f"\n=== {category} ===")
    print(
        f"5-core rows: {len(reviews)} | users: {reviews.reviewerID.nunique()} "
        f"| items: {reviews.asin.nunique()}"
    )
    print(
        f"metadata items: {len(meta)} | with image: {meta.has_image.mean():.0%} "
        f"| with text: {meta.has_text.mean():.0%} | usable: {meta.usable.mean():.0%}"
    )
    print(
        f"rows kept after keeping usable items: {len(kept)} ({len(kept) / len(reviews):.0%})"
    )


if __name__ == "__main__":
    for c in CATEGORIES:
        summarize(c)
