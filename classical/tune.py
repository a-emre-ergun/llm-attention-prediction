"""Step 2: train every setting on the cached training tables and select by validation recall@32.

    python -m classical.tune                                   # everything
    python -m classical.tune --layers 14 --models logreg       # a quick slice

For each layer x feature set (pos, all) x model (logreg, svm, rf) x grid setting: fit on the training
table (scikit-learn, CPU), score every valid key of the 64 fixed queries of every validation window,
and compute recall@32 with shared/metrics.recall_at_k. The best setting of each
(layer, feature set, model) is saved, which gives 18 models.

Outputs
    results/classical/tuning_runs.csv     every setting tried, validation recall@32, fit time
    results/classical/best_models.csv     best setting per layer, feature set and model, plus nearest-k
    results/classical/rf_importances.csv  feature importances of the selected random forests
    models/classical/L{layer}_{features}_{model}.joblib   selected models (scalers included)

Runs already in tuning_runs.csv are skipped, so the script can be stopped and restarted.
"""

import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch

from shared.config import LAYERS
from shared.metrics import causal_mask, recall_at_k
from classical.features import FEATURE_NAMES, FEATURE_SETS, scores_to_matrix
from classical.models import GRIDS, make_model, model_scores

RESULTS_DIR = os.path.join("results", "classical")
MODEL_DIR = os.path.join("models", "classical")
RUNS_CSV = os.path.join(RESULTS_DIR, "tuning_runs.csv")
COLUMNS = ["layer", "feature_set", "model", "params", "val_recall", "fit_seconds"]


class Validation:
    """Cached validation data of one layer, evaluated with shared/metrics.recall_at_k."""

    def __init__(self, path):
        z = np.load(path)
        self.X = z["X"]
        self.offsets = np.r_[0, np.cumsum(z["n_pairs"])]
        self.queries = [torch.from_numpy(q).long() for q in z["queries"]]
        self.rows = [torch.from_numpy(r).float() for r in z["rows"]]
        self.masks = [causal_mask(q, r.shape[1]) for q, r in zip(self.queries, self.rows)]

    def recall(self, flat_scores):
        per_query = []
        for i, (q, rows, mask) in enumerate(zip(self.queries, self.rows, self.masks)):
            s = scores_to_matrix(flat_scores[self.offsets[i]:self.offsets[i + 1]], mask)
            per_query.append(recall_at_k(rows, q, s))
        return float(torch.cat(per_query).mean())


def key(params):
    return json.dumps(params, sort_keys=True)


def model_path(L, fs, name):
    return os.path.join(MODEL_DIR, f"L{L}_{fs}_{name}.joblib")


def load_runs():
    return pd.read_csv(RUNS_CSV) if os.path.exists(RUNS_CSV) else pd.DataFrame(columns=COLUMNS)


def best_of(runs, L, fs, name):
    sub = runs[(runs.layer == L) & (runs.feature_set == fs) & (runs.model == name)]
    if sub.empty:
        return None, -1.0
    row = sub.loc[sub.val_recall.astype(float).idxmax()]
    return row.params, float(row.val_recall)


def save(model, L, fs, name, params, recall):
    joblib.dump({"model": model, "layer": L, "feature_set": fs, "model_name": name,
                 "columns": FEATURE_SETS[fs], "feature_names": [FEATURE_NAMES[c] for c in FEATURE_SETS[fs]],
                 "params": params, "val_recall": recall},
                model_path(L, fs, name), compress=3)


def tune_one(L, fs, name, Xtr, ytr, val):
    cols = FEATURE_SETS[fs]
    Xt, Xv = Xtr[:, cols], val.X[:, cols]
    runs = load_runs()
    done = set(runs[(runs.layer == L) & (runs.feature_set == fs) & (runs.model == name)].params)
    best_key, best_recall = best_of(runs, L, fs, name)

    for params in GRIDS[name]:
        k = key(params)
        if k in done:
            continue
        t0 = time.time()
        model = make_model(name, params).fit(Xt, ytr)
        fit_s = time.time() - t0
        recall = val.recall(model_scores(model, Xv))
        print(f"  L{L:<2} {fs:<3} {name:<6} {k:<60} recall@32 = {recall:.4f}  (fit {fit_s:.0f}s)", flush=True)
        pd.DataFrame([dict(zip(COLUMNS, [L, fs, name, k, recall, round(fit_s, 1)]))]).to_csv(
            RUNS_CSV, mode="a", header=not os.path.exists(RUNS_CSV), index=False)
        if recall > best_recall:
            best_key, best_recall = k, recall
            save(model, L, fs, name, params, recall)

    path = model_path(L, fs, name)
    if best_key is not None and (not os.path.exists(path) or key(joblib.load(path)["params"]) != best_key):
        params = json.loads(best_key)                      # e.g. after a restart: refit the best setting once
        save(make_model(name, params).fit(Xt, ytr), L, fs, name, params, best_recall)
    print(f"  -> best L{L} {fs} {name}: {best_key}  recall@32 = {best_recall:.4f}")


def summarize(cache_dir):
    runs = load_runs()
    nk_path = os.path.join(cache_dir, "nearest_k.json")
    nk = json.load(open(nk_path)) if os.path.exists(nk_path) else {}
    best, imps = [], []
    for L in LAYERS:
        if str(L) in nk:
            best.append({"layer": L, "feature_set": "-", "model": "nearest_k", "params": "-",
                         "val_recall": nk[str(L)]})
        for fs in FEATURE_SETS:
            for name in GRIDS:
                p, r = best_of(runs, L, fs, name)
                if p is not None:
                    best.append({"layer": L, "feature_set": fs, "model": name, "params": p, "val_recall": r})
                if name == "rf" and os.path.exists(model_path(L, fs, name)):
                    saved = joblib.load(model_path(L, fs, name))
                    for f, v in zip(saved["feature_names"], saved["model"].feature_importances_):
                        imps.append({"layer": L, "feature_set": fs, "feature": f, "importance": round(float(v), 4)})
    best = pd.DataFrame(best)
    best.to_csv(os.path.join(RESULTS_DIR, "best_models.csv"), index=False)
    if imps:
        pd.DataFrame(imps).to_csv(os.path.join(RESULTS_DIR, "rf_importances.csv"), index=False)
    print("\nValidation recall@32 of the selected models:")
    print(best.pivot_table(index=["model", "feature_set"], columns="layer", values="val_recall").round(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join("cache", "classical"))
    ap.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    ap.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS))
    ap.add_argument("--models", nargs="+", default=list(GRIDS))
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    for L in args.layers:
        tr = np.load(os.path.join(args.cache, f"train_L{L}.npz"))
        Xtr, ytr = tr["X"], tr["y"]
        val = Validation(os.path.join(args.cache, f"val_L{L}.npz"))
        for fs in args.feature_sets:
            for name in args.models:
                tune_one(L, fs, name, Xtr, ytr, val)
    summarize(args.cache)


if __name__ == "__main__":
    main()
