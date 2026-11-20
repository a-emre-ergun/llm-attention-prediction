# Predicting LLM Attention with Classical and Neural Models

CS 464 (Bilkent University) term project, Group 24.

We record which earlier tokens a frozen Qwen3-0.6B model attends to on PG-19 book text, and train models to predict, for each query token, the 32 earlier tokens with the highest attention.

The teacher model runs on windows of 2048 tokens. For layers 2, 14 and 26 we store the hidden states H (the input to the layer, 2048 × 1024) and the attention A averaged over the 16 heads (2048 × 2048).

We compare a nearest-k baseline that picks the 32 closest earlier tokens, logistic regression, linear SVM and random forest on hand-designed features, and a small neural indexer in the style of DeepSeek's lightning indexer, trained once with KL divergence and once with binary top-32 labels.

The main metric is recall@32: the fraction of Qwen's top-32 keys that a model also places in its own top-32, averaged over 64 fixed query positions per validation and test window. A passkey test hides a 5-digit key at depths from 10 to 90% of a 2048-token text and checks whether a model's top-32 at the last token contains the key's digit tokens.

## Install

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If the default PyTorch build does not fit your hardware, install the matching one from pytorch.org.

## Data

The dataset (about 9.3 GB) is in a shared Google Drive folder. Download it and put its contents in `data/` at the repository root, so that `data/manifest.csv` exists. The small sample folder goes in `data_sample/`.

Load files through `shared/data.py` (`usable_files`, `load_window`, `load_queries`), which skips the files the manifest marks as excluded. The file format and how the dataset was built are described in [dataset/README.md](dataset/README.md).

## Layout

```
shared/          settings and data loading used by the whole project
  config.py      fixed settings (model, window length, layers, k, seed)
  data.py        manifest, window files, query lists
dataset/         code that builds the dataset (runs Qwen); see dataset/README.md
data/            the dataset (not in git)
data_sample/     small sample of the dataset (not in git)
requirements.txt
```

Run scripts from the repository root as modules, for example `python -m dataset.check_data --out data`.