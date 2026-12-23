# Multi-Modal Recommendation System (text + images)

Machine Learning project P18, Recommendation Systems 2026-2027 (Prof. A. Moussaoui), Ferhat Abbas
University, Sétif 1. The system recommends Amazon *Luxury Beauty* products from their text, their
picture and past purchases, so that it can also recommend **new products** that nobody has bought yet.

**Checkpoint 2:** one baseline (BPR-MF, Recall@20 0.082 on test) and one advanced model (two-tower
multi-modal model with BPR re-ranking, 0.108, mean of 3 seeds), both working, plus a web demo.

## Team

| Part of the work | Members |
|---|---|
| Data and features: cleaning, time split, text and image vectors | Souhil Cheurfi, helped by Zinedine Sassi |
| Baselines | Souhil Cheurfi, Rabah Messai |
| Two-tower model | Rabah Messai |
| Evaluation, demo and report | Zinedine Sassi, Rabah Messai |

## Development

```bash
python -m virtualenv venv # setup virtual environment
source venv/bin/activate # activate the virtual environment
pip install -r requirements.txt # install the dependencies
```

## Folder Structure

```text
mmrecsys/
├── processed_data/ # ignored
├── raw_data/ # ignored
├── README.md
├── requirements.txt
├── requirements-demo.txt  # extra packages for the demo and the figures
├── src/
│   ├── models/
│   ├── data/
│   ├── features/
│   ├── evaluation/
│   ├── retrieval/   # Faiss index
│   ├── serving/     # model export, recommender without PyTorch
│   └── demo/        # local web demo
├── notebooks/
├── tests/
├── docs/            # figures, diagrams, demo screenshots
├── venv/ # ignored
├── .git/
└── .gitignore
```
## Data

The data used in this repo is the Amazon Review Data (2018); one category is used:

- Luxury Beauty (within the dataset limit + has the most usable rows.)

**NOTE**: This repo uses the 5-core + the metadata datasets only.

Download the raw files with `python -m src.data.download_raw` (into `raw_data/Luxury_Beauty/`), or put them there by hand.

### Datasets links:

[Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)

## Time split and evaluation

Run from the repo root after `python -m src.data.build_processed_dataset`:

```bash
python -m src.data.time_split                       # processed_data/splits/ + split_info.json
python -m src.evaluation.evaluate --model popularity --stage test   # results/popularity_test.json
python -m pytest tests                              # checks on synthetic data
```

On Colab, use `notebooks/01_time_split_and_eval.ipynb`.

- **Split**: global time split, 80 / 10 / 10 of interactions (oldest → train, newest → test).
  `item_flags.parquet` marks items first seen in val or test (`cold_val`, `cold_test`).
- **Protocol**: for `--stage test`, fit on train + val and score on test; full ranking over
  all items with the user's history masked; users with no history are skipped and counted.
- **Metrics**: Recall@K and nDCG@K (K = 10, 20), reported for `overall`, `warm` (items seen
  in training) and `cold` (items never seen in training).
- **New models** only need `score(user_ids) -> (len(user_ids), n_items)` array; see
  `src/models/popularity.py`.

## Features and baselines

```bash
python -m src.data.download_images                  # processed_data/images/{item_idx}.jpg
python -m src.features.extract_features             # processed_data/features/*.npy
python -m src.evaluation.run_baselines              # results/baselines.json + baselines.md
python -m src.evaluation.evaluate --model bpr --stage test --seed 0   # one model
```

On Colab, use `notebooks/02_baselines_and_features.ipynb` (after notebook 01).

**Frozen features** (one row per `item_idx`, L2-normalised, nothing fine-tuned):

| file | encoder | input | dim |
|---|---|---|---|
| `text_minilm.npy` | `sentence-transformers/all-MiniLM-L6-v2` (mean pooling) | `text` (title + brand + description) | 384 |
| `image_clip.npy` | `openai/clip-vit-base-patch16` image tower | product image | 512 |
| `text_clip.npy` | `openai/clip-vit-base-patch16` text tower | title | 512 |
| `image_mask.npy` | | True if the item has an image | |

**Baselines** (`src/models/`), all with `fit(inter, n_items, n_users)` and `score(users)`:

- `popularity`: interaction counts.
- `itemknn`: item-item cosine on binary interactions, shrink 50, 50 neighbours.
- `bpr`: BPR-MF, 64 dims, L2 0.03, Adam lr 1e-3, 40 epochs; reported over seeds 0, 1, 2.
- `content_text`, `content_image`, `content_text_image`: cosine between the mean feature
  vector of the user's history and each item (the only baselines that can rank cold items).

Hyper-parameters were chosen on the `val` stage (Item-kNN: k ∈ {20, 50, 100, all} ×
shrink ∈ {0, 10, 50}; BPR-MF: dim ∈ {32, 64} × L2 ∈ {1e-4 … 0.1} × epochs ∈ {10 … 100} ×
lr ∈ {1e-3, 5e-3}, by val Recall@20 / nDCG@20).

Test results (Luxury Beauty, fit on train + val; BPR-MF mean over 3 seeds):

| model | overall R@10 | overall N@10 | overall R@20 | overall N@20 | warm R@20 | cold R@20 |
|---|---|---|---|---|---|---|
| popularity | 0.0187 | 0.0080 | 0.0560 | 0.0207 | 0.1386 | 0.0000 |
| itemknn | 0.0608 | 0.0438 | 0.0757 | 0.0486 | 0.1752 | 0.0000 |
| bpr | 0.0640 | 0.0451 | 0.0824 | 0.0507 | 0.1913 | 0.0000 |
| content_text | 0.0294 | 0.0161 | 0.0526 | 0.0237 | 0.0669 | 0.0354 |
| content_image | 0.0081 | 0.0054 | 0.0199 | 0.0088 | 0.0268 | 0.0123 |
| content_text_image | 0.0239 | 0.0152 | 0.0442 | 0.0221 | 0.0672 | 0.0297 |

## Two-tower multi-modal model

```bash
python -m src.evaluation.run_baselines --models bpr content_text two_tower two_tower_bpr   # 3 seeds, val + test
python -m src.evaluation.evaluate --model two_tower --stage test --seed 0
```

On Colab, use `notebooks/03_two_tower.ipynb` (after notebooks 01 and 02).

`src/models/two_tower.py`: the item tower projects MiniLM text, CLIP image and CLIP title features
and mixes them with a learned **gate** (one weight per modality and item); warm items add an ID
embedding and bias. The user tower pools the content of the user's history and adds user embeddings.
**ID dropout** hides the item ID part at random during training, so new items (content only) are
scored on the same scale as known ones. Full softmax over warm items, L2 on the ID embeddings,
AdamW with cosine decay, 20 epochs.

Picked on `val` (3 seeds each): linear projections, dim 64, τ = 0.1, ID dropout 0.3, L2 0.05,
lr 3e-3. Tried and dropped: MLP projections, residual (identity-start) projections, a content bias,
the content/ID alignment loss, higher temperatures (better warm, much worse cold).

**`two_tower_bpr`** (`bpr_blend=2.0`): the same model, but each user's known items are re-ordered by
`z(two-tower) + 2 · z(BPR-MF)` and take over the two-tower score values, so new items keep exactly
the same slots (`rerank_warm`). α = 2 was picked on val from {0, 0.5, 1, 2, 3, 4}. Adding the BPR
score directly was dropped (known items push new ones out of the lists), and so was initialising
the ID embeddings from BPR-MF (no gain).

Test results (Recall@20, mean of seeds 0, 1, 2):

| model | overall | warm | cold |
|---|---|---|---|
| bpr | 0.0824 | 0.1913 | 0.0000 |
| content_text | 0.0526 | 0.0669 | 0.0354 |
| two_tower | 0.0744 | 0.0842 | 0.0655 |
| two_tower_bpr | 0.1077 | 0.1643 | 0.0655 |

`evaluate.cold_only(score_fn, ev)` ranks among new items only, to separate "how well new items are
ordered" from "how high they are placed". Note: the data is 5-core, so an item still cold at the
cut-off is certain to get reviews later; a constant boost for new items inflates the scores a lot
(see notebook 03). No reported model uses such a boost.

## Demo

```bash
pip install -r requirements-demo.txt
python -m src.serving.export      # train the demo model (about 15 s) and save it as NumPy arrays
python -m src.demo.app            # http://localhost:8000
```

![Demo](docs/screenshots/demo_known_user.png)

The demo shows a known customer (BPR-MF and our model side by side), a new visitor who picks a few
products, and a search for similar products. It runs a simpler variant of the model, with content only
and no ID embeddings. On macOS, PyTorch and Faiss cannot share one process, so training and export use
PyTorch while serving uses NumPy and Faiss only.

## Ablations

```bash
python -m src.evaluation.ablation         # modalities, fusion strategies, controls; 3 seeds
python -m src.evaluation.report_assets    # figures in docs/figures
```
