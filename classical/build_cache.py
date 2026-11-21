"""Step 1: read every window file once and cache the feature tables for all three layers.

    python -m classical.build_cache                  # data/ -> cache/classical/
    python -m classical.build_cache --data /content/data

Validation (done first): for the 64 fixed queries of each window, the features of ALL valid keys
(key <= query, no subsampling) and Qwen's attention rows for those queries. The nearest-k baseline
is computed with shared/metrics.py and must give 0.504 / 0.585 / 0.359; otherwise the script stops.

Training: per window, 48 random query positions (>= 64), shared by the three layers. For each query
the 32 Qwen top-32 keys (label 1) and 160 random other valid keys (label 0).

Features are computed with PyTorch (on the GPU if there is one), one window at a time, and only the
final feature arrays are moved to NumPy. Test and passkey data are never read.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from shared.config import DATA_DIR, K, LAYERS, SEED, MIN_QUERY_POS, WINDOW
from shared.data import load_queries, load_window, usable_files
from shared.metrics import causal_mask, nearest_k_scores, recall_at_k
from classical.features import check_is_first, pair_features, valid_pair_features

EXPECTED_NEAREST_K = {2: 0.504, 14: 0.585, 26: 0.359}
EXPECTED_COUNTS = {"train": 99, "validation": 50}


def build_validation(data_dir, cache_dir, device, check):
    files = usable_files(data_dir, "validation")
    queries_of = load_queries(data_dir, "validation")
    parts = {L: {"X": [], "n_pairs": [], "queries": [], "rows": [], "names": []} for L in LAYERS}
    nearest = {L: [] for L in LAYERS}
    t0 = time.time()

    for i, path in enumerate(files):
        name = os.path.basename(path)[:-3]
        d = load_window(path)                                   # read once, used for all layers
        q = torch.tensor(queries_of[name], device=device)
        for L in LAYERS:
            H = d["H"][L].to(device).float()
            rows = d["A"][L][q.cpu()].to(device).float()        # Qwen's attention rows of the queries
            nearest[L].append(recall_at_k(rows, q, nearest_k_scores(H, q)).cpu())
            X, _ = valid_pair_features(H, q)
            parts[L]["X"].append(X.cpu().numpy())
            parts[L]["n_pairs"].append(X.shape[0])
            parts[L]["queries"].append(q.cpu().numpy())
            parts[L]["rows"].append(rows.half().cpu().numpy())
            parts[L]["names"].append(name)
        del d
        print(f"  validation {i + 1}/{len(files)}  ({time.time() - t0:.0f}s)", flush=True)

    nk = {L: float(torch.cat(nearest[L]).mean()) for L in LAYERS}
    print("nearest-k validation recall@32:", {L: round(v, 4) for L, v in nk.items()})
    if check:
        bad = {L: (round(nk[L], 4), EXPECTED_NEAREST_K[L]) for L in LAYERS
               if abs(nk[L] - EXPECTED_NEAREST_K[L]) > 6e-4}
        if bad:
            raise SystemExit(f"STOP: nearest-k does not match the expected values {bad}. "
                             "Report this before training anything.")
        print("nearest-k check passed (0.504 / 0.585 / 0.359)")

    for L in LAYERS:
        p = parts[L]
        np.savez(os.path.join(cache_dir, f"val_L{L}.npz"),
                 X=np.concatenate(p["X"]), n_pairs=np.array(p["n_pairs"]),
                 queries=np.stack(p["queries"]), rows=np.stack(p["rows"]),
                 names=np.array(p["names"]))
    with open(os.path.join(cache_dir, "nearest_k.json"), "w") as f:
        json.dump({str(L): v for L, v in nk.items()}, f, indent=1)


def build_train(data_dir, cache_dir, device, queries_per_window, neg_per_pos):
    files = usable_files(data_dir, "train")
    gen = torch.Generator(device=device).manual_seed(SEED)
    n_neg = neg_per_pos * K
    parts = {L: {"X": [], "y": [], "window": [], "query": []} for L in LAYERS}
    t0 = time.time()

    for w, path in enumerate(files):
        d = load_window(path)
        q = torch.randperm(WINDOW - MIN_QUERY_POS, generator=gen, device=device)[:queries_per_window] + MIN_QUERY_POS
        Q = q.shape[0]
        mask = causal_mask(q, WINDOW)
        ar = torch.arange(Q, device=device)[:, None]
        for L in LAYERS:
            H = d["H"][L].to(device).float()
            rows = d["A"][L][q.cpu()].to(device).float()
            pos = rows.masked_fill(~mask, -1.0).topk(K, dim=1).indices          # Qwen's top-32 (label 1)
            is_pos = torch.zeros_like(mask).scatter_(1, pos, True)
            r = torch.rand(mask.shape, generator=gen, device=device)
            r = r.masked_fill(~mask | is_pos, -1.0)                              # only valid non-positive keys
            vals, neg = r.topk(n_neg, dim=1)
            ok = vals >= 0                                                       # early queries have < 160 candidates

            F = pair_features(H, q)                                              # (Q, T, 5)
            Xp = F[ar, pos].reshape(-1, 5)
            Xn = F[ar, neg][ok]
            qp = q[:, None].expand(Q, K).reshape(-1)
            qn = q[:, None].expand(Q, n_neg)[ok]
            X = torch.cat([Xp, Xn]).cpu().numpy()
            parts[L]["X"].append(X)
            parts[L]["y"].append(np.r_[np.ones(len(Xp), np.int8), np.zeros(len(Xn), np.int8)])
            parts[L]["window"].append(np.full(len(X), w, np.int32))
            parts[L]["query"].append(torch.cat([qp, qn]).cpu().numpy().astype(np.int32))
        del d
        print(f"  train {w + 1}/{len(files)}  ({time.time() - t0:.0f}s)", flush=True)

    for L in LAYERS:
        p = parts[L]
        X = np.concatenate(p["X"])
        y = np.concatenate(p["y"])
        np.savez(os.path.join(cache_dir, f"train_L{L}.npz"), X=X, y=y,
                 window=np.concatenate(p["window"]), query=np.concatenate(p["query"]))
        same = np.array_equal(X[:, 2] == 1, X[:, 1] == 0)
        print(f"layer {L}: {len(y):,} rows, {y.mean():.1%} positive; "
              f"is_first == (key/2048 == 0) on every row: {same}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--cache", default=os.path.join("cache", "classical"))
    ap.add_argument("--queries-per-window", type=int, default=48)
    ap.add_argument("--neg-per-pos", type=int, default=5)
    ap.add_argument("--skip-checks", action="store_true", help="for data_sample/ or test data")
    ap.add_argument("--force", action="store_true", help="rebuild even if the cache exists")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    check_is_first()
    print("is_first check passed: 1 exactly at key 0, and key/2048 is 0 only at key 0")

    if not args.skip_checks:
        for split, n in EXPECTED_COUNTS.items():
            got = len(usable_files(args.data, split))
            if got != n:
                raise SystemExit(f"STOP: {got} usable {split} files in {args.data}, expected {n}.")
        print("file counts OK: 99 train, 50 validation")

    os.makedirs(args.cache, exist_ok=True)
    done = all(os.path.exists(os.path.join(args.cache, f"{s}_L{L}.npz"))
               for s in ["train", "val"] for L in LAYERS)
    if done and not args.force:
        print(f"cache already complete in {args.cache} (use --force to rebuild)")
        return
    with torch.no_grad():
        build_validation(args.data, args.cache, device, check=not args.skip_checks)
        build_train(args.data, args.cache, device, args.queries_per_window, args.neg_per_pos)
    print("cache written to", args.cache)


if __name__ == "__main__":
    main()
