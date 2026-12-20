"""Train Qwen3-1.7B models reusing 0.6B-selected configurations (no new search)."""

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from classical.build_cache import build_train, build_validation
from classical.features import FEATURE_SETS
from classical.models import get_n_jobs, make_model, model_scores
from classical.tune import Validation
from classical.tune_final import save_compressed_model
from indexer.bce import train_bce
from indexer.model import load_checkpoint
from indexer.train import (
    load_layer_rows,
    make_train_query_sampler,
    make_val_query_lookup,
    train_kl,
)
from qwen17b.extract import DATA_DIR_1_7B
from shared.config import K, LAYERS, SEED
from shared.data import load_queries, load_window, usable_files
from shared.metrics import nearest_k_scores, recall_at_k

MODEL_DIR_1_7B = Path("models/qwen17b")
RESULTS_DIR_1_7B = Path("results/qwen17b")
CACHE_DIR_1_7B = Path("cache/classical_1_7b")


def get_selected_0_6b_kl_configs():
    """Return per-layer KL configs selected on 0.6B validation (Optuna L2/L26, original L14)."""
    opt_df = pd.read_csv("results/neural_indexer/kl_tuning_summary.csv").set_index("layer")
    orig_df = pd.read_csv("results/neural_indexer/results_kl_val.csv").set_index("layer")
    configs = {}
    for L in LAYERS:
        orig_rec = float(orig_df.loc[L, "neural indexer (KL)"])
        opt_rec = float(opt_df.loc[L, "optuna_best_val_recall"])
        if opt_rec > orig_rec:
            r = opt_df.loc[L]
            configs[L] = {
                "source": "0.6B_kl_optuna",
                "val_recall_0_6b": opt_rec,
                "lr": float(r["lr"]),
                "n_heads": int(r["n_heads"]),
                "d_head": int(r["d_head"]),
                "weight_decay": float(r["weight_decay"]),
                "epochs": 40,
            }
        else:
            r = orig_df.loc[L]
            configs[L] = {
                "source": "0.6B_kl_original",
                "val_recall_0_6b": orig_rec,
                "lr": float(r["lr"]),
                "n_heads": 4,
                "d_head": 32,
                "weight_decay": 0.01,
                "epochs": 40,
            }
    return configs


def get_selected_0_6b_classical_configs():
    """Return best classical (model, feature_set, params) per layer from best_models_final.csv if present."""
    final_p = Path("results/classical/best_models_final.csv")
    orig_p = Path("results/classical/best_models.csv")
    orig_df = pd.read_csv(orig_p)
    orig_df = orig_df[orig_df["model"] != "nearest_k"].copy()
    final_df = pd.read_csv(final_p) if final_p.exists() else pd.DataFrame()

    configs = {}
    for L in LAYERS:
        cands = []
        for _, r in orig_df[orig_df["layer"] == L].iterrows():
            cands.append(
                (
                    float(r["val_recall"]),
                    str(r["model"]),
                    str(r["feature_set"]),
                    json.loads(r["params"]),
                    "0.6B_classical_baseline",
                )
            )
        if not final_df.empty:
            for _, r in final_df[final_df["layer"] == L].iterrows():
                cands.append(
                    (
                        float(r["val_recall"]),
                        str(r["model"]),
                        str(r["feature_set"]),
                        json.loads(r["params"]),
                        f"0.6B_classical_final:{r['search_tag']}",
                    )
                )
        best_rec, best_model, best_fs, best_params, best_src = max(cands, key=lambda x: x[0])
        configs[L] = {
            "model": best_model,
            "feature_set": best_fs,
            "params": best_params,
            "val_recall_0_6b": best_rec,
            "source": best_src,
        }
    return configs


def evaluate_nearest_k_1_7b(data_dir=DATA_DIR_1_7B):
    """Evaluate nearest-k on 1.7B validation split (50 windows, 3,200 queries/layer)."""
    files = usable_files(data_dir, "validation")
    queries_dict = load_queries(data_dir, "validation")
    totals = {L: 0.0 for L in LAYERS}
    counts = {L: 0 for L in LAYERS}
    for path in files:
        d = load_window(path)
        q = torch.tensor(queries_dict[Path(path).stem], dtype=torch.long)
        for L in LAYERS:
            rec = recall_at_k(d["A"][L][q].float(), q, nearest_k_scores(d["H"][L], q), k=K)
            totals[L] += rec.sum().item()
            counts[L] += rec.numel()
        del d
    return {L: totals[L] / counts[L] for L in LAYERS}


def train_neural_models_1_7b(data_dir=DATA_DIR_1_7B, device=None, verbose=False):
    """Train KL and BCE (v2_neg_sampling, lr=3e-3, 40 ep) indexers on 1.7B (resumable)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_DIR_1_7B.mkdir(parents=True, exist_ok=True)
    log_dir = RESULTS_DIR_1_7B / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    train_files = usable_files(data_dir, "train")
    val_files = usable_files(data_dir, "validation")
    val_queries = load_queries(data_dir, "validation")

    kl_cfgs = get_selected_0_6b_kl_configs()
    bce_0_6 = pd.read_csv("results/neural_indexer/bce_val.csv")
    bce_0_6 = bce_0_6[bce_0_6["status"] == "selected"].set_index("layer")

    summary_rows = []
    for L in LAYERS:
        kl_ckpt = MODEL_DIR_1_7B / f"indexer_kl_L{L}.pt"
        bce_ckpt = MODEL_DIR_1_7B / f"indexer_bce_L{L}.pt"
        need_kl = not kl_ckpt.exists()
        need_bce = not bce_ckpt.exists()

        tr_L = va_L = None
        if need_kl or need_bce:
            tr_L = load_layer_rows(train_files, L, make_train_query_sampler(512, SEED))
            va_L = load_layer_rows(val_files, L, make_val_query_lookup(val_queries))

        # KL indexer
        kc = kl_cfgs[L]
        if need_kl:
            t0 = time.time()
            res = train_kl(
                tr_L,
                va_L,
                device=device,
                epochs=kc["epochs"],
                lr=kc["lr"],
                weight_decay=kc["weight_decay"],
                n_heads=kc["n_heads"],
                d_head=kc["d_head"],
                seed=SEED,
                save_path=str(kl_ckpt),
                metadata={"teacher": "Qwen3-1.7B", "layer": L, "source": kc["source"]},
                log_csv=str(log_dir / f"kl_1_7b_L{L}.csv"),
                verbose=verbose,
            )
            kl_rec = res["best_recall"]
            print(
                f"[1.7B KL  L{L:2d}] best_epoch={res['best_epoch']:2d}  "
                f"val_recall@32={kl_rec:.4f}  ({time.time() - t0:.1f}s)",
                flush=True,
            )
        else:
            _, info = load_checkpoint(str(kl_ckpt), map_location="cpu")
            kl_rec = float(info["metadata"]["val_recall"])
            print(f"[1.7B KL  L{L:2d}] cached val_recall@32={kl_rec:.4f} ({kl_ckpt})", flush=True)

        summary_rows.append(
            {
                "layer": L,
                "method": "neural_kl",
                "feature_set": "hidden_states",
                "source": kc["source"],
                "val_recall_0_6b": kc["val_recall_0_6b"],
                "val_recall_1_7b": kl_rec,
                "model_path": str(kl_ckpt),
                "params": json.dumps(
                    {
                        "lr": kc["lr"],
                        "n_heads": kc["n_heads"],
                        "d_head": kc["d_head"],
                        "weight_decay": kc["weight_decay"],
                        "epochs": kc["epochs"],
                    },
                    sort_keys=True,
                ),
            }
        )

        # BCE indexer (v2_neg_sampling, lr=3e-3, 40 epochs; collapse fallback lr=1e-3)
        if need_bce:
            t0 = time.time()
            res = train_bce(
                tr_L,
                va_L,
                device=device,
                variant="v2_neg_sampling",
                neg_per_pos=5,
                epochs=40,
                lr=3e-3,
                weight_decay=0.01,
                n_heads=4,
                d_head=32,
                seed=SEED,
                save_path=str(bce_ckpt),
                metadata={"teacher": "Qwen3-1.7B", "layer": L, "source": "0.6B_bce_v2"},
                log_csv=str(log_dir / f"bce_1_7b_L{L}_lr0.003.csv"),
                verbose=verbose,
            )
            used_lr = 3e-3
            if res["collapsed"]:
                print(f"[1.7B BCE L{L:2d}] collapsed at lr=3e-3; retrying lr=1e-3", flush=True)
                res = train_bce(
                    tr_L,
                    va_L,
                    device=device,
                    variant="v2_neg_sampling",
                    neg_per_pos=5,
                    epochs=40,
                    lr=1e-3,
                    weight_decay=0.01,
                    n_heads=4,
                    d_head=32,
                    seed=SEED,
                    save_path=str(bce_ckpt),
                    metadata={"teacher": "Qwen3-1.7B", "layer": L, "source": "0.6B_bce_v2_retrain"},
                    log_csv=str(log_dir / f"bce_1_7b_L{L}_lr0.001.csv"),
                    verbose=verbose,
                )
                used_lr = 1e-3
            bce_rec = res["best_recall"]
            print(
                f"[1.7B BCE L{L:2d}] lr={used_lr}  best_epoch={res['best_epoch']:2d}  "
                f"val_recall@32={bce_rec:.4f}  ({time.time() - t0:.1f}s)",
                flush=True,
            )
        else:
            _, info = load_checkpoint(str(bce_ckpt), map_location="cpu")
            bce_rec = float(info["metadata"]["val_recall"])
            used_lr = float(info["metadata"]["lr"])
            print(f"[1.7B BCE L{L:2d}] cached val_recall@32={bce_rec:.4f} ({bce_ckpt})", flush=True)

        summary_rows.append(
            {
                "layer": L,
                "method": "neural_bce",
                "feature_set": "hidden_states",
                "source": "v2_neg_sampling",
                "val_recall_0_6b": float(bce_0_6.loc[L, "val_recall"]),
                "val_recall_1_7b": bce_rec,
                "model_path": str(bce_ckpt),
                "params": json.dumps({"variant": "v2_neg_sampling", "lr": used_lr, "epochs": 40}, sort_keys=True),
            }
        )

        del tr_L, va_L
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summary_rows


def train_classical_models_1_7b(data_dir=DATA_DIR_1_7B, cache_dir=CACHE_DIR_1_7B, device=None, n_jobs=None):
    """Build 1.7B classical cache and refit the 0.6B-selected best classical model per layer."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = get_n_jobs(n_jobs)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    done = all((cache_dir / f"{s}_L{L}.npz").exists() for s in ("train", "val") for L in LAYERS)
    if not done:
        with torch.no_grad():
            build_validation(str(data_dir), str(cache_dir), device=device, check=False)
            build_train(str(data_dir), str(cache_dir), device=device, queries_per_window=48, neg_per_pos=5)

    cfgs = get_selected_0_6b_classical_configs()
    MODEL_DIR_1_7B.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for L in LAYERS:
        c = cfgs[L]
        mname, fs, params = c["model"], c["feature_set"], c["params"]
        dst = MODEL_DIR_1_7B / f"final_L{L}_{fs}_{mname}.joblib"
        meta_dst = MODEL_DIR_1_7B / f"final_L{L}_{fs}_{mname}.meta.json"

        if dst.exists() and meta_dst.exists():
            meta = json.load(open(meta_dst, encoding="utf-8"))
            rec = float(meta["val_recall"])
            print(f"[1.7B {mname:<6} L{L:2d} {fs}] cached val_recall@32={rec:.4f} ({dst})", flush=True)
        else:
            t0 = time.time()
            tr = np.load(cache_dir / f"train_L{L}.npz")
            val = Validation(str(cache_dir / f"val_L{L}.npz"))
            cols = FEATURE_SETS[fs]
            model = make_model(mname, params, n_jobs=jobs).fit(tr["X"][:, cols], tr["y"])
            rec = val.recall(model_scores(model, val.X[:, cols]))
            saved_path, sz_mb = save_compressed_model(
                model,
                layer=L,
                feature_set=fs,
                model_name=mname,
                params=params,
                val_recall=rec,
                model_dir=str(MODEL_DIR_1_7B),
            )
            if saved_path is None:
                raise RuntimeError(
                    f"1.7B classical model {mname} L{L} ({fs}) exceeded 100 MB ({sz_mb:.1f} MB) and was not saved."
                )
            print(
                f"[1.7B {mname:<6} L{L:2d} {fs}] val_recall@32={rec:.4f}  fit={time.time() - t0:.1f}s",
                flush=True,
            )
            del model, tr, val
            gc.collect()

        summary_rows.append(
            {
                "layer": L,
                "method": f"{mname}_best",
                "feature_set": fs,
                "source": c["source"],
                "val_recall_0_6b": c["val_recall_0_6b"],
                "val_recall_1_7b": rec,
                "model_path": str(dst) if dst.exists() else "",
                "params": json.dumps(params, sort_keys=True),
            }
        )
    return summary_rows


def build_validation_summary_1_7b(neural_rows, classical_rows, data_dir=DATA_DIR_1_7B):
    """Combine nearest-k, classical, KL, and BCE 1.7B validation results with 0.6B side by side."""
    nk_1_7 = evaluate_nearest_k_1_7b(data_dir)
    base_0_6 = pd.read_csv("results/evaluation/baseline_validation.csv").set_index("layer")

    rows = []
    for L in LAYERS:
        rows.append(
            {
                "layer": L,
                "method": "nearest_k",
                "feature_set": "-",
                "source": "baseline",
                "val_recall_0_6b": float(base_0_6.loc[L, "recall_at_32"]),
                "val_recall_1_7b": nk_1_7[L],
                "model_path": "",
                "params": "-",
            }
        )
    rows.extend(classical_rows)
    rows.extend(neural_rows)

    df = pd.DataFrame(rows)
    df["delta_1_7b_minus_0_6b"] = df["val_recall_1_7b"] - df["val_recall_0_6b"]
    RESULTS_DIR_1_7B.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR_1_7B / "validation_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)
    return df
