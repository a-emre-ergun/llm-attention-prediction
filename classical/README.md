# Classical models

Logistic regression, linear SVM and random forest that predict whether an earlier key is among the 32 keys a query attends to most, for layers 2, 14 and 26.

Features of a (query, key) pair: `log(query - key + 1)`, `key / 2048`, whether the key is the first token, the cosine similarity of the hidden states of query and key, and the norm of the key's hidden state. Every model is trained twice: with the three positional features (`pos`) and with all five (`all`).

## Run

From the repository root, with the dataset in `data/` (or `notebooks/classical.ipynb` in Colab):

```
python -m classical.selftest       # checks on fake data, about a minute
python -m classical.build_cache    # feature tables -> cache/classical/ (not tracked)
python -m classical.tune           # tuning on validation -> results/classical/, models/classical/
```

`build_cache` uses the usable files from `shared/data.py` (99 train, 50 validation), reads each window once for all three layers, and computes the features with PyTorch on the GPU if there is one. It stops if nearest-k does not give 0.504 / 0.585 / 0.359 on validation. Test and passkey data are never read.

Training data: 48 random query positions (>= 64) per training window; for each, the 32 keys of Qwen's top-32 (label 1) and 160 random other earlier keys (label 0). Validation: the 64 fixed queries per window from `queries_validation.json`, all earlier keys, scored with `recall_at_k` from `shared/metrics.py`.

Grid: logistic regression C in {0.001, 0.01, 0.1, 1, 10}, linear SVM C in {0.001, 0.01, 0.1, 1}, both with class_weight None or balanced; random forest n_estimators in {100, 300}, max_depth in {8, 16, None}, min_samples_leaf 20, each tree on a 25% bootstrap sample. The best setting per layer, feature set and model is kept.

## Files

```
features.py      the five features (PyTorch)
build_cache.py   step 1: feature cache
models.py        models and grids
tune.py          step 2: tuning and selection
score.py         score(H, query_positions) for the selected models
selftest.py      checks on fake data
```

## Model files

`models/classical/` holds the 18 selected models (scalers included in the logistic regression and SVM pipelines). Two of them, `L2_all_rf.joblib` (74 MB) and `L14_all_rf.joblib` (77 MB), are larger than GitHub's web upload limit and are kept on Google Drive instead; rebuild them with `python -m classical.tune` or copy them from Drive.

## Using a model

```python
from classical.score import load_scorer
scorer = load_scorer("rf", layer=14, feature_set="all")
scores = scorer.score(d["H"][14], queries)     # (Q, 2048), -inf for future keys
recall = recall_at_k(d["A"][14][queries].float(), queries, scores)
```
