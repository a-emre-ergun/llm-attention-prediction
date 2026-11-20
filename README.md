# Predicting LLM Attention with Classical and Neural Models

CS 464 term project, Bilkent University, Group 24.

Sparse attention lets each token attend to a small set of earlier tokens chosen by a lightweight indexer. This repository studies how well that set can be predicted. We record the attention of a frozen Qwen3-0.6B on PG-19 books and train models to predict, for each query token, the 32 earlier tokens it attends to most.

The models are a nearest-k baseline, logistic regression, linear SVM and random forest on hand-designed features, and a small neural indexer modeled on DeepSeek's lightning indexer, trained with KL divergence or with binary top-32 labels. Models are compared by recall@32 on fixed query positions, and by a passkey test that hides a 5-digit key at different depths of a 2048-token text.

## Install

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If the default PyTorch build does not match your hardware, install the right one from pytorch.org.

## Data

The dataset is about 9.3 GB and is shared through Google Drive. Put its contents in `data/` at the repository root, so that `data/manifest.csv` exists, and the small sample in `data_sample/`.

Each file holds one 2048-token window. For layers 2, 14 and 26 it stores the hidden states entering the layer (2048 × 1024) and the attention averaged over the 16 heads (2048 × 2048). Load files with the functions in `shared/data.py`, which skip the files the manifest marks as excluded. See [dataset/README.md](dataset/README.md) for the format and how the dataset was built.

## Usage

Run everything from the repository root.

`notebooks/indexer.ipynb` trains and tunes the neural indexer. `notebooks/dataset_stats.ipynb` computes the dataset statistics and attention figures. Recall@32 and the nearest-k baseline are defined in `shared/metrics.py`, and all models are evaluated with it.

The dataset scripts run as modules, for example:

```
python -m dataset.check_data --out data
```

## Layout

```
shared/
  config.py          model, window length, layers, k, seed
  data.py            manifest, window files, query lists
  metrics.py         recall@k and the nearest-k baseline
dataset/             builds the dataset from PG-19 with Qwen3-0.6B
notebooks/           training, tuning and analysis
models/              trained model weights
results/             tables and figures
data/                dataset, not tracked
```