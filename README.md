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
