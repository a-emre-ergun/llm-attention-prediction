"""Pipeline precision check: Qwen3-0.6B in BF16 on GPU vs saved FP32-CPU windows."""

import gc
import os
from pathlib import Path

import pandas as pd
import torch

from qwen17b.extract import DTYPE_1_7B, extract_window, load_hooked_qwen
from shared.config import DATA_DIR, K, LAYERS, MODEL_NAME
from shared.data import load_queries, load_window, usable_files
from shared.metrics import recall_at_k

CHECK_CSV = Path("results/qwen17b/pipeline_check_bf16_vs_fp32.csv")


def run_pipeline_check(
    data_dir=DATA_DIR,
    out_csv=CHECK_CSV,
    n_windows=2,
    dtype=DTYPE_1_7B,
    device=None,
    force=False,
):
    """Compare BF16-GPU hook extraction of Qwen3-0.6B against saved FP32-CPU validation files."""
    out_path = Path(out_csv)
    if out_path.exists() and not force:
        print(f"Pipeline check already exists at {out_path}; loading saved CSV.")
        return pd.read_csv(out_path)

    val_files = usable_files(data_dir, "validation")[:n_windows]
    val_queries = load_queries(data_dir, "validation")

    _tok, model, state, handles, device = load_hooked_qwen(
        model_name=MODEL_NAME, dtype=dtype, device=device
    )
    rows = []
    try:
        for path in val_files:
            win_id = Path(path).stem
            d = load_window(path)
            queries = torch.tensor(val_queries[win_id], dtype=torch.long)
            H_new, A_new = extract_window(model, state, d["token_ids"], device)

            for L in LAYERS:
                H_ref = d["H"][L].float()
                A_ref = d["A"][L].float()
                H_bf = H_new[L].float()
                A_bf = A_new[L].float()

                diff_H = (H_bf - H_ref).abs()
                diff_A = (A_bf - A_ref).abs()
                overlap = recall_at_k(A_ref[queries], queries, A_bf[queries], k=K)

                rows.append(
                    {
                        "window": win_id,
                        "layer": L,
                        "precision": str(dtype),
                        "device": str(device),
                        "max_abs_diff_H": float(diff_H.max().item()),
                        "mean_abs_diff_H": float(diff_H.mean().item()),
                        "max_abs_diff_A": float(diff_A.max().item()),
                        "mean_abs_diff_A": float(diff_A.mean().item()),
                        "top32_overlap_mean": float(overlap.mean().item()),
                        "top32_overlap_min": float(overlap.min().item()),
                    }
                )
            del d, H_new, A_new
    finally:
        for h in handles:
            h.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved pipeline check to {out_path}")
    return df
