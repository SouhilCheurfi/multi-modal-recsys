import pandas as pd

status = pd.read_csv("processed_data/image_status.csv")
items = pd.read_parquet("processed_data/items.parquet")

sizes = status.groupby("md5").size()
for md5 in sizes[sizes >= 3].index:  # pyright: ignore
    idx = status.loc[status["md5"] == md5, "item_idx"].tolist()
    print(
        f"\nhash {md5[:8]} shared by {len(idx)} items, e.g. file processed_data/images/{idx[0]}.jpg"  # pyright: ignore
    )
    print(
        items.loc[items["item_idx"].isin(idx), ["item_idx", "title"]].to_string(
            index=False
        )
    )
