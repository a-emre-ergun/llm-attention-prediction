"""Model selection proposal and freeze-confirmation gate (Step 5).

Reads all validation results (0.6B KL original and Optuna, BCE, classical baseline
and final, and 1.7B validation summary if present) and writes a proposed
results/final_models.csv with `confirmed=false`.

Test and passkey evaluation code calls `require_freeze_confirmed()` before reading
any test or passkey data; it refuses to run until every row in results/final_models.csv
has `confirmed` set to `true` (or `yes` / `1`) by hand.
"""

import csv
import json
import os
from pathlib import Path

import pandas as pd

from shared.config import LAYERS

FREEZE_CSV = Path("results/final_models.csv")
CONFIRM_TRUTHY = {"true", "yes", "1", "confirmed"}


def _read_csv_if_exists(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def propose_final_models(out_csv=FREEZE_CSV, overwrite=False):
    """Build proposed results/final_models.csv from validation results only.

    Selection rule (per teacher, method family, and layer):
    - nearest_k: fixed parameter-free baseline.
    - classical (logreg, svm, rf):
      - positional (`pos`): from results/classical/best_models.csv (not retrained in the final phase).
      - all-features (`*_all`): every logreg_all, svm_all, and rf_all row (Qwen3-0.6B, all layers)
        comes from results/classical/best_models_final.csv with feature_set == "all".
        `all_lognorm` is kept as a validation-only ablation and is not frozen.
    - neural_kl (0.6B): compare progress-report KL (results/neural_indexer/results_kl_val.csv)
      against Optuna best (results/neural_indexer/kl_tuning_summary.csv) and pick the
      higher validation recall@32.
    - neural_bce (0.6B): selected row per layer from results/neural_indexer/bce_val.csv.
    - Qwen3-1.7B: all rows from results/qwen17b/validation_summary.csv (if present).
    """
    out_path = Path(out_csv)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"{out_path} already exists. Pass overwrite=True only if you want to regenerate the proposal."
        )

    rows = []

    # 1. 0.6B baseline & classical
    base_val = _read_csv_if_exists("results/evaluation/baseline_validation.csv")
    orig_cl = _read_csv_if_exists("results/classical/best_models.csv")
    final_cl = _read_csv_if_exists("results/classical/best_models_final.csv")

    for L in LAYERS:
        # nearest_k
        nk_rec = None
        if not base_val.empty:
            m = base_val[base_val["layer"] == L]
            if not m.empty:
                nk_rec = float(m["recall_at_32"].iloc[0])
        elif not orig_cl.empty:
            m = orig_cl[(orig_cl["layer"] == L) & (orig_cl["model"] == "nearest_k")]
            if not m.empty:
                nk_rec = float(m["val_recall"].iloc[0])
        rows.append(
            {
                "teacher": "Qwen3-0.6B",
                "layer": L,
                "method": "nearest_k",
                "feature_set": "-",
                "source": "baseline",
                "val_recall": nk_rec,
                "model_path": "",
                "params": "-",
                "selection_rule": "parameter-free baseline",
                "confirmed": "false",
            }
        )

        # classical positional (from original best_models.csv)
        for cname in ("logreg", "svm", "rf"):
            sub = orig_cl[(orig_cl["layer"] == L) & (orig_cl["feature_set"] == "pos") & (orig_cl["model"] == cname)]
            if not sub.empty:
                r = sub.iloc[0]
                rows.append(
                    {
                        "teacher": "Qwen3-0.6B",
                        "layer": L,
                        "method": f"{cname}_pos",
                        "feature_set": "pos",
                        "source": "classical_baseline",
                        "val_recall": float(r["val_recall"]),
                        "model_path": f"models/classical/L{L}_pos_{cname}.joblib",
                        "params": str(r["params"]),
                        "selection_rule": "best positional model from results/classical/best_models.csv",
                        "confirmed": "false",
                    }
                )

        # classical all-features: strictly classical_final with feature_set == "all"
        # (all_lognorm stays a validation-only ablation; keeps feature set and training split uniform)
        for cname in ("logreg", "svm", "rf"):
            sub_f = final_cl[
                (final_cl["layer"] == L)
                & (final_cl["feature_set"] == "all")
                & (final_cl["model"] == cname)
            ] if not final_cl.empty else pd.DataFrame()
            if sub_f.empty:
                raise RuntimeError(
                    f"Missing classical_final (feature_set='all') row for L{L} {cname} in results/classical/best_models_final.csv"
                )
            rf = sub_f.loc[sub_f["val_recall"].astype(float).idxmax()]
            sp = "" if pd.isna(rf.get("saved_path")) else str(rf.get("saved_path"))
            if not sp or not os.path.exists(sp):
                raise FileNotFoundError(
                    f"Missing saved classical_final model for L{L} all {cname}: {sp}"
                )
            rows.append(
                {
                    "teacher": "Qwen3-0.6B",
                    "layer": L,
                    "method": f"{cname}_all",
                    "feature_set": "all",
                    "source": f"classical_final:{rf['search_tag']}",
                    "val_recall": float(rf["val_recall"]),
                    "model_path": sp,
                    "params": str(rf["params"]),
                    "selection_rule": "classical_final with feature_set=all (all_lognorm kept as validation-only ablation)",
                    "confirmed": "false",
                }
            )

    # 2. 0.6B Neural Indexer (KL: max of original vs Optuna; BCE: selected row)
    kl_orig = _read_csv_if_exists("results/neural_indexer/results_kl_val.csv")
    kl_opt = _read_csv_if_exists("results/neural_indexer/kl_tuning_summary.csv")
    bce_val = _read_csv_if_exists("results/neural_indexer/bce_val.csv")

    for L in LAYERS:
        kl_cands = []
        if not kl_orig.empty:
            m = kl_orig[kl_orig["layer"] == L]
            if not m.empty:
                r = m.iloc[0]
                kl_cands.append(
                    (
                        float(r["neural indexer (KL)"]),
                        "kl_original",
                        f"models/neural_indexer/indexer_kl_L{L}.pt",
                        json.dumps({"lr": float(r["lr"]), "n_heads": 4, "d_head": 32, "weight_decay": 0.01}, sort_keys=True),
                    )
                )
        if not kl_opt.empty:
            m = kl_opt[kl_opt["layer"] == L]
            if not m.empty:
                r = m.iloc[0]
                kl_cands.append(
                    (
                        float(r["optuna_best_val_recall"]),
                        "kl_optuna",
                        str(r["optuna_checkpoint"]),
                        json.dumps(
                            {
                                "lr": float(r["lr"]),
                                "n_heads": int(r["n_heads"]),
                                "d_head": int(r["d_head"]),
                                "weight_decay": float(r["weight_decay"]),
                            },
                            sort_keys=True,
                        ),
                    )
                )
        if kl_cands:
            best_rec, best_src, best_path, best_params = max(kl_cands, key=lambda x: x[0])
            rows.append(
                {
                    "teacher": "Qwen3-0.6B",
                    "layer": L,
                    "method": "neural_kl",
                    "feature_set": "hidden_states",
                    "source": best_src,
                    "val_recall": best_rec,
                    "model_path": best_path,
                    "params": best_params,
                    "selection_rule": "max val_recall between progress-report KL and Optuna KL",
                    "confirmed": "false",
                }
            )

        if not bce_val.empty:
            m = bce_val[(bce_val["layer"] == L) & (bce_val["status"] == "selected")]
            if not m.empty:
                r = m.iloc[0]
                rows.append(
                    {
                        "teacher": "Qwen3-0.6B",
                        "layer": L,
                        "method": "neural_bce",
                        "feature_set": "hidden_states",
                        "source": str(r["variant"]),
                        "val_recall": float(r["val_recall"]),
                        "model_path": str(r["checkpoint"]),
                        "params": json.dumps(
                            {
                                "variant": str(r["variant"]),
                                "lr": float(r["lr"]),
                                "epochs": int(r["epochs"]),
                                "best_epoch": int(r["best_epoch"]),
                            },
                            sort_keys=True,
                        ),
                        "selection_rule": "selected BCE variant from results/neural_indexer/bce_val.csv",
                        "confirmed": "false",
                    }
                )

    # 3. Qwen3-1.7B models (from results/qwen17b/validation_summary.csv if present)
    q17 = _read_csv_if_exists("results/qwen17b/validation_summary.csv")
    if not q17.empty:
        for _, r in q17.iterrows():
            rows.append(
                {
                    "teacher": "Qwen3-1.7B",
                    "layer": int(r["layer"]),
                    "method": str(r["method"]),
                    "feature_set": str(r["feature_set"]),
                    "source": str(r["source"]),
                    "val_recall": float(r["val_recall_1_7b"]),
                    "model_path": "" if pd.isna(r.get("model_path")) else str(r.get("model_path")),
                    "params": "" if pd.isna(r.get("params")) else str(r.get("params")),
                    "selection_rule": "0.6B-selected configuration transferred to Qwen3-1.7B (no new search)",
                    "confirmed": "false",
                }
            )

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Proposed freeze table written to {out_path} ({len(df)} rows, all confirmed=false).")
    print("Freeze rule summary:")
    print("  - 0.6B *_pos: progress-report classical models (pos was not retrained).")
    print("  - 0.6B *_all (logreg_all, svm_all, rf_all): classical_final with feature_set='all' (all_lognorm is a validation-only ablation).")
    print("  - 0.6B neural_kl: max val_recall between progress-report KL and Optuna KL.")
    print("  - 0.6B neural_bce: selected BCE v2_neg_sampling model per layer.")
    print("  - 1.7B: 0.6B-selected configurations transferred without new search.")
    print("Review results/final_models.csv (including model_path) and change every `false` in `confirmed` to `true` before running test/passkey evaluation.")
    return df


def is_freeze_confirmed(freeze_csv=FREEZE_CSV):
    """Return (bool, reason) indicating whether results/final_models.csv is manually confirmed."""
    p = Path(freeze_csv)
    if not p.exists():
        return False, f"Freeze file {p} does not exist. Run Step 5 model freeze first."
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return False, f"Freeze file {p} is empty."
    if "confirmed" not in rows[0]:
        return False, f"Freeze file {p} has no `confirmed` column."
    unconfirmed = [
        (r.get("teacher"), r.get("layer"), r.get("method"))
        for r in rows
        if str(r.get("confirmed", "")).strip().lower() not in CONFIRM_TRUTHY
    ]
    if unconfirmed:
        return (
            False,
            f"{len(unconfirmed)}/{len(rows)} rows in {p} are not confirmed (first: {unconfirmed[0]}). "
            "Set `confirmed` to `true` on every row in results/final_models.csv to unlock test/passkey evaluation.",
        )
    return True, f"All {len(rows)} frozen models confirmed in {p}."


def require_freeze_confirmed(freeze_csv=FREEZE_CSV):
    """Raise RuntimeError if results/final_models.csv is missing or not fully confirmed."""
    ok, msg = is_freeze_confirmed(freeze_csv)
    if not ok:
        raise RuntimeError(f"TEST/PASSKEY EVALUATION BLOCKED: {msg}")
    return True


def load_frozen_models(freeze_csv=FREEZE_CSV):
    """Load confirmed frozen models table as a list of dicts (enforces confirmation gate)."""
    require_freeze_confirmed(freeze_csv)
    with open(freeze_csv, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    propose_final_models(overwrite=False)
