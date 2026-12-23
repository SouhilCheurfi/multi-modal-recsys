"""Download the raw Amazon files (about 15 MB) into ``raw_data/Luxury_Beauty/``.

Source: J. Ni, J. Li, J. McAuley, Amazon Review Data (2018),
https://nijianmo.github.io/amazon/index.html

Usage (from the repo root)::

    python -m src.data.download_raw
"""

from __future__ import annotations

from pathlib import Path

import requests

from src.data.dataset_loader import RAW_PATH

CATEGORY = "Luxury_Beauty"
BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2"
FILES = {
    f"{CATEGORY}_5.json.gz": f"{BASE_URL}/categoryFilesSmall/{CATEGORY}_5.json.gz",
    f"meta_{CATEGORY}.json.gz": f"{BASE_URL}/metaFiles2/meta_{CATEGORY}.json.gz",
}


def download(url: str, path: Path) -> None:
    """Download one file; a partial download never keeps the final name."""
    part = path.with_name(path.name + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.replace(path)


def main() -> None:
    """Download the files that are not there yet."""
    folder = RAW_PATH / CATEGORY
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = folder / name
        if not path.exists():
            download(url, path)
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
