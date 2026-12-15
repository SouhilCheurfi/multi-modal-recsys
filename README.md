# Multi-Modal Recommendation System (text + images)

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
├── src/
│   ├── models/
│   ├── data/
│   └── evaluation/
├── notebooks/
├── venv/ # ignored
├── .git/
└── .gitignore
```

## Data

The data used in this repo is the Amazon Review Data (2018); 1 categorie have been used:

- Luxury Beauty (within the dataset limit + has the most usable rows.)

**NOTE**: This repo uses the 5-core + the metadata datasets only.

Please put the raw downloaded data in a seperate folder outside the `src` folder.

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
