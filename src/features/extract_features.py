"""Frozen text and image features for every item, saved as ``.npy`` files.

Three encoders, all frozen (no fine-tuning):

* **MiniLM** (``sentence-transformers/all-MiniLM-L6-v2``) on the item text
  (title + brand + description, the ``text`` column of ``items.parquet``):
  mean pooling over tokens, then L2 normalisation -> 384-d. This is the same
  pipeline as ``SentenceTransformer("all-MiniLM-L6-v2").encode(...,
  normalize_embeddings=True)``.
* **CLIP image** (``openai/clip-vit-base-patch16``) on the product image
  downloaded by ``src/data/download_images.py`` to
  ``processed_data/images/{item_idx}.jpg`` -> 512-d, L2-normalised.
* **CLIP text** (same CLIP model) on the item title -> 512-d, L2-normalised.
  It lives in the same space as the CLIP image vectors, which allows
  cross-modal search and an image-text alignment check.

References: N. Reimers, I. Gurevych, "Sentence-BERT", EMNLP 2019;
A. Radford et al., "Learning Transferable Visual Models From Natural Language
Supervision" (CLIP), ICML 2021.

Row ``i`` of every array is item ``item_idx == i``. Items without an image get
a zero vector and ``False`` in ``image_mask.npy``.

Outputs in ``processed_data/features/``::

    text_minilm.npy   (n_items, 384) float32
    image_clip.npy    (n_items, 512) float32
    text_clip.npy     (n_items, 512) float32
    image_mask.npy    (n_items,)     bool
    features_info.json

Usage (from the repo root; a GPU helps for images but CPU works for 838 items)::

    python -m src.data.download_images            # once, needs internet
    python -m src.features.extract_features
    python -m src.features.extract_features --only text
    python -m src.features.extract_features --text-model /path/to/local/minilm

``--text-model`` / ``--clip-model`` accept a Hugging Face id or a local folder
with the same files (``config.json``, weights, tokenizer).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATA_DIR = Path("processed_data")
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL = "openai/clip-vit-base-patch16"
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch (inference is deterministic anyway)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _device() -> str:
    """Use the GPU if there is one."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _l2(x: torch.Tensor) -> torch.Tensor:
    """Scale each row to length 1."""
    return torch.nn.functional.normalize(x, dim=-1)


@torch.no_grad()
def encode_text_minilm(
    texts: list[str], model_name: str = TEXT_MODEL, batch_size: int = 64, max_length: int = 256
) -> np.ndarray:
    """Embed texts with MiniLM (mean pooling + L2 normalisation).

    Args:
        texts: One string per item.
        model_name: Hugging Face id or local folder of the MiniLM model.
        batch_size: Texts per forward pass.
        max_length: Token limit; longer texts are truncated (MiniLM was
            trained with 256 tokens).

    Returns:
        Float32 array of shape ``(len(texts), 384)``.
    """
    from transformers import AutoModel, AutoTokenizer

    dev = _device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    out = []
    for s in range(0, len(texts), batch_size):
        enc = tok(
            texts[s : s + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(dev)
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        out.append(_l2(pooled).cpu())
    return torch.cat(out).numpy().astype(np.float32)


@torch.no_grad()
def encode_clip(
    image_paths: list[Path | None],
    titles: list[str],
    model_name: str = CLIP_MODEL,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embed images and titles with CLIP.

    Args:
        image_paths: One path per item, or ``None`` / a missing file when the
            item has no image.
        titles: One title per item (truncated to CLIP's 77 tokens).
        model_name: Hugging Face id or local folder of the CLIP model.
        batch_size: Items per forward pass.

    Returns:
        ``(image_emb, text_emb, image_mask)``: float32 arrays of shape
        ``(n, d)`` and a boolean mask of items that had an image.
    """
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dev = _device()
    model = CLIPModel.from_pretrained(model_name).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(model_name)
    dim = model.config.projection_dim
    n = len(titles)

    def _as_tensor(x):
        """Return the feature tensor, whatever the transformers version."""
        # transformers versions differ: some return a tensor, some an output object
        return x if isinstance(x, torch.Tensor) else x.pooler_output

    text_emb = []
    for s in range(0, n, batch_size):
        enc = proc(
            text=titles[s : s + batch_size], return_tensors="pt", padding=True, truncation=True
        ).to(dev)
        text_emb.append(_l2(_as_tensor(model.get_text_features(**enc))).cpu())
    text_emb = torch.cat(text_emb).numpy().astype(np.float32)

    image_emb = np.zeros((n, dim), dtype=np.float32)
    mask = np.array([p is not None and Path(p).exists() for p in image_paths])
    idx = np.flatnonzero(mask)
    for s in range(0, len(idx), batch_size):
        rows = idx[s : s + batch_size]
        imgs = [Image.open(image_paths[i]).convert("RGB") for i in rows]
        enc = proc(images=imgs, return_tensors="pt").to(dev)
        image_emb[rows] = _l2(_as_tensor(model.get_image_features(**enc))).cpu().numpy()
    return image_emb, text_emb, mask


def main() -> None:
    """Command-line entry point: write the feature files."""
    p = argparse.ArgumentParser(description="Extract frozen MiniLM / CLIP item features.")
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--images", type=Path, default=None, help="default: <data>/images")
    p.add_argument("--out", type=Path, default=None, help="default: <data>/features")
    p.add_argument("--text-model", default=TEXT_MODEL)
    p.add_argument("--clip-model", default=CLIP_MODEL)
    p.add_argument("--only", choices=("text", "clip"), default=None)
    args = p.parse_args()

    set_seed()
    items = pd.read_parquet(args.data / "items.parquet").sort_values("item_idx")
    assert (items["item_idx"].to_numpy() == np.arange(len(items))).all(), "item_idx must be 0..n-1"
    img_dir = args.images or args.data / "images"
    out = args.out or args.data / "features"
    out.mkdir(parents=True, exist_ok=True)
    info_path = out / "features_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info["n_items"] = len(items)

    if args.only in (None, "text"):
        texts = items["text"].fillna("").astype(str).tolist()
        emb = encode_text_minilm(texts, args.text_model)
        np.save(out / "text_minilm.npy", emb)
        info["text_minilm"] = {"model": TEXT_MODEL, "dim": emb.shape[1], "input": "text column"}
        print("text_minilm", emb.shape)

    if args.only in (None, "clip"):
        paths = [img_dir / f"{i}.jpg" for i in items["item_idx"]]
        titles = items["title"].fillna("").astype(str).tolist()
        img, txt, mask = encode_clip(paths, titles, args.clip_model)
        np.save(out / "image_clip.npy", img)
        np.save(out / "text_clip.npy", txt)
        np.save(out / "image_mask.npy", mask)
        info["image_clip"] = {"model": CLIP_MODEL, "dim": img.shape[1], "n_with_image": int(mask.sum())}
        info["text_clip"] = {"model": CLIP_MODEL, "dim": txt.shape[1], "input": "title"}
        print("image_clip", img.shape, "with image:", int(mask.sum()), "| text_clip", txt.shape)

    info_path.write_text(json.dumps(info, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
