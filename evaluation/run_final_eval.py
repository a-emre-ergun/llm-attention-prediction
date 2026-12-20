"""Step 6: Single-pass test and passkey evaluation for all frozen 0.6B and 1.7B models.

Enforces two hard safety guards:
1. `require_freeze_confirmed()` before reading any test or passkey data.
2. Refuses to overwrite existing test/passkey result CSVs.
"""

import gc
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from classical.score import load_scorer as load_classical_scorer
from evaluation.freeze import FREEZE_CSV, load_frozen_models, require_freeze_confirmed
from indexer.model import N_BUCKETS, distance_bucket
from indexer.score import load_scorer as load_indexer_scorer
from shared.config import DATA_DIR, K, LAYERS, PASSKEY_DEPTHS, WINDOW
from shared.data import load_queries, load_window, usable_files
from shared.metrics import causal_mask, nearest_k_scores, recall_at_k

OUT_DIR = Path("results/final_eval")
TEACHER_DATA_DIRS = {
    "Qwen3-0.6B": DATA_DIR,
    "Qwen3-1.7B": "data_1_7b",
}


class _NearestKScorer:
    def score(self, H, query_positions):
        return nearest_k_scores(H, query_positions)


def _load_model_scorer(row, device):
    method = row["method"]
    mpath = (row.get("model_path") or "").strip()
    if method == "nearest_k":
        return _NearestKScorer()
    if not mpath:
        raise ValueError(f"Missing model_path for non-baseline frozen model: {row}")
    if mpath.endswith(".joblib"):
        return load_classical_scorer(path=mpath)
    if mpath.endswith(".pt"):
        return load_indexer_scorer(path=mpath, device=device, layer=int(row["layer"]), variant=method)
    raise ValueError(f"Unsupported model_path for {row}: {mpath}")


def _split_memory_groups(rows):
    """Group lightweight models together; keep each Random Forest in its own group to cap RAM."""
    light, heavy = [], []
    for r in rows:
        if "rf" in r["method"] and (r.get("model_path") or "").endswith(".joblib"):
            heavy.append([r])
        else:
            light.append(r)
    groups = ([light] if light else []) + heavy
    return groups


def run_test_evaluation(freeze_csv=FREEZE_CSV, out_dir=OUT_DIR, device=None):
    """Evaluate every frozen model once on the test set (50 windows, 3,200 queries/layer)."""
    require_freeze_confirmed(freeze_csv)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_files = {
        "per_query": out_dir / "test_per_query.csv",
        "per_window": out_dir / "test_per_window.csv",
        "summary": out_dir / "test_summary.csv",
        "dist_bins": out_dir / "test_distance_bins.csv",
    }
    for p in out_files.values():
        if p.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing test result {p}. "
                "Test evaluation may only be run once per freeze."
            )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frozen = load_frozen_models(freeze_csv)
    by_teacher = defaultdict(list)
    for row in frozen:
        by_teacher[row["teacher"]].append(row)

    per_query_rows = []
    per_window_rows = []
    dist_counts = defaultdict(lambda: {"found": np.zeros(N_BUCKETS, dtype=np.int64), "missed": np.zeros(N_BUCKETS, dtype=np.int64)})

    for teacher, t_rows in by_teacher.items():
        data_dir = TEACHER_DATA_DIRS[teacher]
        files = usable_files(data_dir, "test")
        queries_dict = load_queries(data_dir, "test")
        if not files:
            raise RuntimeError(f"No usable test files found for {teacher} in {data_dir}")

        by_layer = defaultdict(list)
        for r in t_rows:
            by_layer[int(r["layer"])].append(r)

        print(f"\n=== Test evaluation: {teacher} ({len(files)} windows) ===", flush=True)
        for L in sorted(by_layer.keys()):
            t0 = time.time()
            for group in _split_memory_groups(by_layer[L]):
                layer_models = [(r, _load_model_scorer(r, device)) for r in group]
                for w_idx, path in enumerate(files, start=1):
                    d = load_window(path)
                    win_id = Path(path).stem
                    queries = torch.tensor(queries_dict[win_id], dtype=torch.long)
                    H = d["H"][L].float()
                    A_q = d["A"][L][queries].float()
                    mask = causal_mask(queries, H.shape[0])
                    qwen_top = A_q.masked_fill(~mask, -1.0).topk(K, dim=1).indices
                    in_qwen = torch.zeros_like(mask).scatter_(1, qwen_top, True)

                    keys_ar = torch.arange(H.shape[0], dtype=torch.long)
                    buckets = distance_bucket(queries[:, None] - keys_ar[None, :])

                    for r, scorer in layer_models:
                        scores = scorer.score(H, queries)
                        assert scores.shape == (len(queries), H.shape[0])
                        recalls = recall_at_k(A_q, queries, scores, k=K)

                        model_top = scores.masked_fill(~mask, float("-inf")).topk(K, dim=1).indices
                        in_model = torch.zeros_like(mask).scatter_(1, model_top, True)

                        found_b = buckets[in_qwen & in_model].numpy()
                        missed_b = buckets[in_qwen & (~in_model)].numpy()
                        dkey = (teacher, L, r["method"], r["feature_set"])
                        dist_counts[dkey]["found"] += np.bincount(found_b, minlength=N_BUCKETS)
                        dist_counts[dkey]["missed"] += np.bincount(missed_b, minlength=N_BUCKETS)

                        rec_list = recalls.tolist()
                        q_list = queries.tolist()
                        for qp, rv in zip(q_list, rec_list):
                            per_query_rows.append(
                                {
                                    "teacher": teacher,
                                    "layer": L,
                                    "method": r["method"],
                                    "feature_set": r["feature_set"],
                                    "window": win_id,
                                    "query_pos": int(qp),
                                    "recall_at_32": float(rv),
                                }
                            )
                        per_window_rows.append(
                            {
                                "teacher": teacher,
                                "layer": L,
                                "method": r["method"],
                                "feature_set": r["feature_set"],
                                "window": win_id,
                                "n_queries": len(rec_list),
                                "mean_recall_at_32": float(np.mean(rec_list)),
                            }
                        )
                    del d, H, A_q
                del layer_models
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"  {teacher} Layer {L:2d}: {len(by_layer[L])} models evaluated in {time.time() - t0:.1f}s", flush=True)

    pq_df = pd.DataFrame(per_query_rows)
    pw_df = pd.DataFrame(per_window_rows)

    summary_rows = []
    for (teacher, L, method, fs), grp in pw_df.groupby(["teacher", "layer", "method", "feature_set"], sort=True):
        q_grp = pq_df[
            (pq_df["teacher"] == teacher)
            & (pq_df["layer"] == L)
            & (pq_df["method"] == method)
            & (pq_df["feature_set"] == fs)
        ]
        vals = grp["mean_recall_at_32"].to_numpy(dtype=np.float64)
        q25, q75 = np.percentile(vals, [25, 75])
        summary_rows.append(
            {
                "teacher": teacher,
                "layer": int(L),
                "method": method,
                "feature_set": fs,
                "mean_recall_at_32": float(q_grp["recall_at_32"].mean()),
                "std_across_windows": float(np.std(vals, ddof=1)),
                "median_across_windows": float(np.median(vals)),
                "iqr_across_windows": float(q75 - q25),
                "n_windows": int(len(vals)),
                "n_queries": int(len(q_grp)),
            }
        )
    sum_df = pd.DataFrame(summary_rows)

    dist_rows = []
    for (teacher, L, method, fs), cnts in sorted(dist_counts.items()):
        for b in range(N_BUCKETS):
            f_c = int(cnts["found"][b])
            m_c = int(cnts["missed"][b])
            tot = f_c + m_c
            dist_rows.append(
                {
                    "teacher": teacher,
                    "layer": int(L),
                    "method": method,
                    "feature_set": fs,
                    "bucket": b,
                    "dist_min": (2 ** b) - 1,
                    "dist_max": min(WINDOW - 1, (2 ** (b + 1)) - 2),
                    "found_count": f_c,
                    "missed_count": m_c,
                    "miss_rate": (m_c / tot) if tot > 0 else 0.0,
                }
            )
    dist_df = pd.DataFrame(dist_rows)

    pq_df.to_csv(out_files["per_query"], index=False)
    pw_df.to_csv(out_files["per_window"], index=False)
    sum_df.to_csv(out_files["summary"], index=False)
    dist_df.to_csv(out_files["dist_bins"], index=False)
    print(f"\nSaved test results to {out_dir}", flush=True)
    return sum_df


def run_passkey_evaluation(freeze_csv=FREEZE_CSV, out_dir=OUT_DIR, device=None):
    """Evaluate every frozen model (+ Qwen attention) once on the 44 passkey examples."""
    require_freeze_confirmed(freeze_csv)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_files = {
        "per_example": out_dir / "passkey_per_example.csv",
        "by_depth": out_dir / "passkey_by_depth.csv",
        "overall": out_dir / "passkey_overall.csv",
    }
    for p in out_files.values():
        if p.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing passkey result {p}. "
                "Passkey evaluation may only be run once per freeze."
            )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frozen = load_frozen_models(freeze_csv)
    by_teacher = defaultdict(list)
    for row in frozen:
        by_teacher[row["teacher"]].append(row)

    queries = torch.tensor([WINDOW - 1], dtype=torch.long)
    detail_rows = []

    for teacher, t_rows in by_teacher.items():
        data_dir = TEACHER_DATA_DIRS[teacher]
        files = usable_files(data_dir, "passkey")
        if not files:
            raise RuntimeError(f"No usable passkey files found for {teacher} in {data_dir}")

        by_layer = defaultdict(list)
        for r in t_rows:
            by_layer[int(r["layer"])].append(r)

        print(f"\n=== Passkey evaluation: {teacher} ({len(files)} examples) ===", flush=True)
        for L in sorted(by_layer.keys()):
            qwen_recorded = False
            for group in _split_memory_groups(by_layer[L]):
                layer_models = [(r, _load_model_scorer(r, device)) for r in group]
                for path in files:
                    d = load_window(path)
                    ex_id = Path(path).stem
                    depth = int(d["depth"])
                    digit_positions = set(map(int, d["digit_positions"]))
                    H = d["H"][L].float()
                    A_last = d["A"][L][WINDOW - 1].float()
                    tot = len(digit_positions)

                    if not qwen_recorded:
                        qwen_top = set(A_last.topk(K).indices.tolist())
                        q_hits = len(digit_positions & qwen_top)
                        detail_rows.append(
                            {
                                "teacher": teacher,
                                "layer": L,
                                "method": "qwen_attention",
                                "feature_set": "-",
                                "example": ex_id,
                                "depth": depth,
                                "digit_hits": q_hits,
                                "digit_tokens": tot,
                                "digit_recall": q_hits / tot,
                                "any_found": int(q_hits > 0),
                                "all_found": int(q_hits == tot),
                            }
                        )

                    for r, scorer in layer_models:
                        scores = scorer.score(H, queries)[0]
                        top32 = set(scores.topk(K).indices.tolist())
                        hits = len(digit_positions & top32)
                        detail_rows.append(
                            {
                                "teacher": teacher,
                                "layer": L,
                                "method": r["method"],
                                "feature_set": r["feature_set"],
                                "example": ex_id,
                                "depth": depth,
                                "digit_hits": hits,
                                "digit_tokens": tot,
                                "digit_recall": hits / tot,
                                "any_found": int(hits > 0),
                                "all_found": int(hits == tot),
                            }
                        )
                    del d, H, A_last
                qwen_recorded = True
                del layer_models
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    det_df = pd.DataFrame(detail_rows)

    depth_rows = []
    for (teacher, L, method, fs, depth), grp in det_df.groupby(
        ["teacher", "layer", "method", "feature_set", "depth"], sort=True
    ):
        depth_rows.append(
            {
                "teacher": teacher,
                "layer": int(L),
                "method": method,
                "feature_set": fs,
                "depth": int(depth),
                "n_examples": int(len(grp)),
                "digit_recall": float(grp["digit_hits"].sum() / grp["digit_tokens"].sum()),
                "any_found_rate": float(grp["any_found"].mean()),
                "all_found_rate": float(grp["all_found"].mean()),
            }
        )
    depth_df = pd.DataFrame(depth_rows)

    overall_rows = []
    for (teacher, L, method, fs), grp in det_df.groupby(
        ["teacher", "layer", "method", "feature_set"], sort=True
    ):
        overall_rows.append(
            {
                "teacher": teacher,
                "layer": int(L),
                "method": method,
                "feature_set": fs,
                "n_examples": int(len(grp)),
                "digit_recall": float(grp["digit_hits"].sum() / grp["digit_tokens"].sum()),
                "any_found_rate": float(grp["any_found"].mean()),
                "all_found_rate": float(grp["all_found"].mean()),
            }
        )
    overall_df = pd.DataFrame(overall_rows)

    det_df.to_csv(out_files["per_example"], index=False)
    depth_df.to_csv(out_files["by_depth"], index=False)
    overall_df.to_csv(out_files["overall"], index=False)
    print(f"\nSaved passkey results to {out_dir}", flush=True)
    return overall_df
