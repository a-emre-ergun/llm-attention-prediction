"""Final-phase classical tuning: all vs all_lognorm comparison and wider RF search.

Writes only to new result files (results/classical/tuning_runs_final.csv and
results/classical/best_models_final.csv) and new model files
(models/classical/final_L{layer}_{feature_set}_{model}.joblib), leaving all
progress-report models and CSVs untouched.
"""

import gc
import json
import os
import resource
import shutil
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
import psutil

from classical.features import FEATURE_NAMES, FEATURE_SETS
from classical.models import DEFAULT_N_JOBS, GRIDS, WIDER_RF_GRID, make_model, model_scores
from classical.tune import Validation
from shared.config import LAYERS

RESULTS_DIR = os.path.join("results", "classical")
MODEL_DIR = os.path.join("models", "classical")
FINAL_RUNS_CSV = os.path.join(RESULTS_DIR, "tuning_runs_final.csv")
FINAL_BEST_CSV = os.path.join(RESULTS_DIR, "best_models_final.csv")
MAX_MODEL_MB = 100.0
COLUMNS = [
    "layer",
    "feature_set",
    "model",
    "search_tag",
    "params",
    "val_recall",
    "fit_seconds",
    "rss_after_mb",
    "peak_rss_mb",
]


def _params_key(params):
    return json.dumps(params, sort_keys=True)


def _rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2)


def _peak_rss_mb():
    # On Linux ru_maxrss is in kilobytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_final_runs(runs_csv=FINAL_RUNS_CSV):
    if os.path.exists(runs_csv):
        return pd.read_csv(runs_csv)
    return pd.DataFrame(columns=COLUMNS)


def final_model_path(layer, feature_set, model_name, model_dir=MODEL_DIR):
    return os.path.join(model_dir, f"final_L{layer}_{feature_set}_{model_name}.joblib")


def final_meta_path(layer, feature_set, model_name, model_dir=MODEL_DIR):
    return os.path.join(model_dir, f"final_L{layer}_{feature_set}_{model_name}.meta.json")


def save_compressed_model(
    model,
    layer,
    feature_set,
    model_name,
    params,
    val_recall,
    model_dir=MODEL_DIR,
    max_mb=MAX_MODEL_MB,
    compress=("lzma", 6),
):
    """Save a model compressed with lzma; refuse to write if compressed size exceeds max_mb."""
    os.makedirs(model_dir, exist_ok=True)
    dst = final_model_path(layer, feature_set, model_name, model_dir=model_dir)
    meta_dst = final_meta_path(layer, feature_set, model_name, model_dir=model_dir)
    payload = {
        "model": model,
        "layer": layer,
        "feature_set": feature_set,
        "model_name": model_name,
        "columns": FEATURE_SETS[feature_set],
        "feature_names": [FEATURE_NAMES[c] for c in FEATURE_SETS[feature_set]],
        "params": params,
        "val_recall": float(val_recall),
    }
    fd, tmp_path = tempfile.mkstemp(prefix="classical_save_", suffix=".joblib", dir=model_dir)
    os.close(fd)
    try:
        joblib.dump(payload, tmp_path, compress=compress)
        size_mb = os.path.getsize(tmp_path) / (1024.0 ** 2)
        if size_mb > max_mb:
            os.remove(tmp_path)
            print(
                f"  WARNING: {dst} would be {size_mb:.1f} MB (> {max_mb:.0f} MB limit). "
                "Model not saved; confirm before saving.",
                flush=True,
            )
            return None, size_mb
        shutil.move(tmp_path, dst)
        with open(meta_dst, "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "params": _params_key(params),
                    "val_recall": float(val_recall),
                    "size_mb": round(size_mb, 2),
                },
                mf,
            )
        print(f"  saved {dst} ({size_mb:.2f} MB)", flush=True)
        return dst, size_mb
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def run_grid_for_layer(
    layer,
    feature_set,
    model_name,
    grid,
    Xtr,
    ytr,
    val,
    search_tag="baseline_grid",
    runs_csv=FINAL_RUNS_CSV,
    model_dir=MODEL_DIR,
    n_jobs=DEFAULT_N_JOBS,
    save_best=True,
    max_mb=MAX_MODEL_MB,
):
    """Run a resumable grid search for one (layer, feature_set, model_name) slice."""
    parent = os.path.dirname(runs_csv)
    if parent:
        os.makedirs(parent, exist_ok=True)
    cols = FEATURE_SETS[feature_set]
    Xt = Xtr[:, cols]
    Xv = val.X[:, cols]

    runs = load_final_runs(runs_csv)
    sub = runs[
        (runs["layer"] == layer)
        & (runs["feature_set"] == feature_set)
        & (runs["model"] == model_name)
    ]
    done = set(sub["params"].tolist())
    best_recall = float(sub["val_recall"].max()) if not sub.empty else -1.0
    best_key = sub.loc[sub["val_recall"].astype(float).idxmax(), "params"] if not sub.empty else None

    for idx, params in enumerate(grid, start=1):
        pk = _params_key(params)
        if pk in done:
            continue
        t0 = time.time()
        model = make_model(model_name, params, n_jobs=n_jobs).fit(Xt, ytr)
        fit_s = time.time() - t0
        recall = val.recall(model_scores(model, Xv))
        rss_mb = _rss_mb()
        peak_mb = _peak_rss_mb()

        print(
            f"  [L{layer:<2} {feature_set:<11} {model_name:<6} {idx:2d}/{len(grid)}] "
            f"{pk} -> recall@32={recall:.4f}  fit={fit_s:.1f}s  rss={rss_mb:.0f}MB  peak={peak_mb:.0f}MB",
            flush=True,
        )

        row = {
            "layer": layer,
            "feature_set": feature_set,
            "model": model_name,
            "search_tag": search_tag,
            "params": pk,
            "val_recall": recall,
            "fit_seconds": round(fit_s, 2),
            "rss_after_mb": round(rss_mb, 1),
            "peak_rss_mb": round(peak_mb, 1),
        }
        pd.DataFrame([row]).to_csv(
            runs_csv, mode="a", header=not os.path.exists(runs_csv), index=False
        )
        done.add(pk)

        if recall > best_recall:
            best_recall = recall
            best_key = pk
            if save_best:
                save_compressed_model(
                    model,
                    layer=layer,
                    feature_set=feature_set,
                    model_name=model_name,
                    params=params,
                    val_recall=recall,
                    model_dir=model_dir,
                    max_mb=max_mb,
                )

        del model
        gc.collect()

    print(
        f"  -> best L{layer} {feature_set} {model_name}: {best_key}  recall@32={best_recall:.4f}",
        flush=True,
    )
    return best_key, best_recall


def summarize_final_runs(runs_csv=FINAL_RUNS_CSV, best_csv=FINAL_BEST_CSV, model_dir=MODEL_DIR):
    """Summarize best run per (layer, feature_set, model) to best_models_final.csv."""
    runs = load_final_runs(runs_csv)
    if runs.empty:
        return pd.DataFrame()
    best_rows = []
    for (layer, fs, model_name), grp in runs.groupby(["layer", "feature_set", "model"], sort=True):
        idx = grp["val_recall"].astype(float).idxmax()
        row = grp.loc[idx]
        mpath = final_model_path(int(layer), fs, model_name, model_dir=model_dir)
        meta_path = final_meta_path(int(layer), fs, model_name, model_dir=model_dir)
        saved_matches = False
        size_mb = None
        if os.path.exists(mpath) and os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as mf:
                meta = json.load(mf)
            if meta.get("params") == row["params"]:
                saved_matches = True
                size_mb = round(os.path.getsize(mpath) / (1024.0 ** 2), 2)
        best_rows.append(
            {
                "layer": int(layer),
                "feature_set": fs,
                "model": model_name,
                "search_tag": row["search_tag"],
                "params": row["params"],
                "val_recall": float(row["val_recall"]),
                "fit_seconds": float(row["fit_seconds"]),
                "peak_rss_mb": float(row["peak_rss_mb"]),
                "saved_path": mpath if saved_matches else "",
                "saved_mb": size_mb,
            }
        )
    best_df = pd.DataFrame(best_rows).sort_values(["layer", "feature_set", "model"])
    parent = os.path.dirname(best_csv)
    if parent:
        os.makedirs(parent, exist_ok=True)
    best_df.to_csv(best_csv, index=False)
    return best_df


def run_feature_comparison(
    cache_dir,
    layers=LAYERS,
    feature_sets=("all", "all_lognorm"),
    models=("logreg", "svm", "rf"),
    runs_csv=FINAL_RUNS_CSV,
    best_csv=FINAL_BEST_CSV,
    model_dir=MODEL_DIR,
    n_jobs=DEFAULT_N_JOBS,
):
    """Compare feature sets using the original grids on the fixed-generator cache."""
    for L in layers:
        print(f"\n=== Layer {L} (feature comparison, n_jobs={n_jobs}) ===", flush=True)
        tr = np.load(os.path.join(cache_dir, f"train_L{L}.npz"))
        Xtr, ytr = tr["X"], tr["y"]
        val = Validation(os.path.join(cache_dir, f"val_L{L}.npz"))
        for fs in feature_sets:
            for name in models:
                run_grid_for_layer(
                    layer=L,
                    feature_set=fs,
                    model_name=name,
                    grid=GRIDS[name],
                    Xtr=Xtr,
                    ytr=ytr,
                    val=val,
                    search_tag="feature_comparison",
                    runs_csv=runs_csv,
                    model_dir=model_dir,
                    n_jobs=n_jobs,
                )
        del tr, Xtr, ytr, val
        gc.collect()
    return summarize_final_runs(runs_csv=runs_csv, best_csv=best_csv, model_dir=model_dir)


def run_wider_rf_search(
    cache_dir,
    layers=LAYERS,
    feature_sets=("all",),
    grid=WIDER_RF_GRID,
    runs_csv=FINAL_RUNS_CSV,
    best_csv=FINAL_BEST_CSV,
    model_dir=MODEL_DIR,
    n_jobs=DEFAULT_N_JOBS,
):
    """Run the wider memory-safe random forest search for selected feature sets."""
    for L in layers:
        print(f"\n=== Layer {L} (wider RF search, n_jobs={n_jobs}) ===", flush=True)
        tr = np.load(os.path.join(cache_dir, f"train_L{L}.npz"))
        Xtr, ytr = tr["X"], tr["y"]
        val = Validation(os.path.join(cache_dir, f"val_L{L}.npz"))
        for fs in feature_sets:
            run_grid_for_layer(
                layer=L,
                feature_set=fs,
                model_name="rf",
                grid=grid,
                Xtr=Xtr,
                ytr=ytr,
                val=val,
                search_tag="wider_rf",
                runs_csv=runs_csv,
                model_dir=model_dir,
                n_jobs=n_jobs,
            )
        del tr, Xtr, ytr, val
        gc.collect()
    return summarize_final_runs(runs_csv=runs_csv, best_csv=best_csv, model_dir=model_dir)
