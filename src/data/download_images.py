import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

PROCESSED_DATA = Path("processed_data")
IMG_DIR = PROCESSED_DATA / "images"
MAX_SIDE = 256
RETRIES = 3
TIMEOUT = 10
HEADERS = {"User-Agent": "Mozilla/5.0"}


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download_one(item_idx: int, url: str) -> dict:
    path = IMG_DIR / f"{item_idx}.jpg"
    if path.exists():
        return {"item_idx": item_idx, "status": "ok", "md5": file_md5(path)}
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, timeout=TIMEOUT, headers=HEADERS)
            if r.status_code != 200:
                time.sleep(1 + attempt)
                continue
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            if min(img.size) < 32:
                return {"item_idx": item_idx, "status": "too_small", "md5": ""}
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            img.save(path, format="JPEG", quality=90)
            return {"item_idx": item_idx, "status": "ok", "md5": file_md5(path)}
        except (requests.RequestException, OSError):
            time.sleep(1 + attempt)
    return {"item_idx": item_idx, "status": "failed", "md5": ""}


def download_all() -> None:
    items = pd.read_parquet(PROCESSED_DATA / "items.parquet")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    jobs = list(zip(items["item_idx"].tolist(), items["image_url"].tolist()))
    with ThreadPoolExecutor(max_workers=16) as ex:
        records = list(ex.map(lambda j: download_one(*j), jobs))

    status = pd.DataFrame(records)
    status.to_csv(PROCESSED_DATA / "image_status.csv", index=False)
    print(status["status"].value_counts().to_string())

    shared = status.loc[status["md5"] != ""].groupby("md5").size()
    print(f"largest group of identical images: {int(shared.max())} items")


if __name__ == "__main__":
    download_all()
