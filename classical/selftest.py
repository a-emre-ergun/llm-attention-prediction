"""Self-test of the classical pipeline on small fake data (no real data needed, about a minute on CPU).

    python -m classical.selftest          (from the repository root)

Builds fake windows in a temporary folder with the real file format, one of them marked excluded in the
manifest, runs build_cache and a reduced tuning grid, and checks that
  - is_first is 1 exactly at key 0,
  - the excluded file is skipped,
  - the training labels are Qwen's top-32 as defined in shared/metrics.py,
  - score() gives exactly the validation recall that tuning measured.
Nothing is written inside the repository.
"""

import csv
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from shared.config import K, LAYERS, WINDOW  # noqa: E402
from shared.data import usable_files  # noqa: E402
from shared.metrics import causal_mask, nearest_k_scores, recall_at_k  # noqa: E402
import classical.build_cache as bc  # noqa: E402
import classical.tune as tune  # noqa: E402
from classical.features import check_is_first  # noqa: E402
from classical.score import load_scorer  # noqa: E402

g = torch.Generator().manual_seed(0)


def fake_window():
    H, A = {}, {}
    base = torch.randn(WINDOW, 32, generator=g)
    base[0] *= 20
    unit = base / base.norm(dim=1, keepdim=True)
    q = torch.arange(WINDOW)[:, None]
    k = torch.arange(WINDOW)[None, :]
    for L, sim_w, sink in zip(LAYERS, [3.0, 2.0, 1.0], [0.0, 3.0, 5.0]):
        logits = sink * (k == 0) - 1.0 * torch.log((q - k).clamp(min=0) + 1.0) + sim_w * (unit @ unit.T)
        logits = logits + 0.3 * torch.randn(WINDOW, WINDOW, generator=g)
        logits = logits.masked_fill(k > q, float("-inf"))
        H[L] = base.half()
        A[L] = torch.softmax(logits, dim=1).half()
    return {"token_ids": torch.zeros(WINDOW, dtype=torch.long), "title": "fake", "url": "",
            "chunk_start_char": 0, "H": H, "A": A}


def make_data(root):
    rows = []
    for split, n in [("train", 4), ("validation", 2)]:
        os.makedirs(os.path.join(root, split))
        for i in range(n):
            status = "excluded_test" if (split == "train" and i == 2) else "ok"
            torch.save(fake_window(), os.path.join(root, split, f"{i:04d}.pt"))
            rows.append({"split": split, "idx": f"{i:04d}", "status": status, "title": "fake"})
    with open(os.path.join(root, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "idx", "status", "title"])
        w.writeheader()
        w.writerows(rows)
    rng = np.random.default_rng(1)
    qs = {f"{i:04d}": sorted(rng.choice(np.arange(64, WINDOW), 64, replace=False).tolist()) for i in range(2)}
    json.dump(qs, open(os.path.join(root, "queries_validation.json"), "w"))


def main():
    tmp = tempfile.mkdtemp(prefix="classical_selftest_")
    data, cache = os.path.join(tmp, "data"), os.path.join(tmp, "cache")
    os.makedirs(cache)
    print("temporary folder:", tmp)

    check_is_first()
    print("[ok] is_first is 1 exactly at key 0")

    make_data(data)
    train_files = usable_files(data, "train")
    assert len(train_files) == 3 and not any(p.endswith("0002.pt") for p in train_files), train_files
    print("[ok] excluded file skipped: 3 of 4 train files used")

    device = torch.device("cpu")
    with torch.no_grad():
        bc.build_validation(data, cache, device, check=False)
        bc.build_train(data, cache, device, queries_per_window=48, neg_per_pos=5)

    # labels: every positive pair must be in Qwen's top-32 of its query
    tr = np.load(os.path.join(cache, f"train_L14.npz"))
    d = torch.load(os.path.join(data, "train", "0000.pt"))
    sel = tr["window"] == 0
    for qpos in np.unique(tr["query"][sel])[:5]:
        rows = d["A"][14][[int(qpos)]].float()
        top = set(rows.masked_fill(~causal_mask(torch.tensor([int(qpos)]), WINDOW), -1).topk(K).indices[0].tolist())
        m = sel & (tr["query"] == qpos)
        keys = np.rint(tr["X"][m, 1] * WINDOW).astype(int)
        assert set(keys[tr["y"][m] == 1].tolist()) == top, "positives differ from Qwen's top-32"
        assert not (set(keys[tr["y"][m] == 0].tolist()) & top), "a negative is in Qwen's top-32"
        assert (keys <= qpos).all(), "a future key was sampled"
    print("[ok] labels: positives = Qwen's top-32, negatives outside it, no future keys")

    # reduced grid, outputs into the temporary folder
    for name, grid in tune.GRIDS.items():
        grid[:] = grid[:2]
    tune.RESULTS_DIR = os.path.join(tmp, "results")
    tune.MODEL_DIR = os.path.join(tmp, "models")
    tune.RUNS_CSV = os.path.join(tune.RESULTS_DIR, "tuning_runs.csv")
    os.makedirs(tune.RESULTS_DIR)
    os.makedirs(tune.MODEL_DIR)
    for L in LAYERS:
        z = np.load(os.path.join(cache, f"train_L{L}.npz"))
        val = tune.Validation(os.path.join(cache, f"val_L{L}.npz"))
        for fs in ["pos", "all"]:
            for name in tune.GRIDS:
                tune.tune_one(L, fs, name, z["X"], z["y"], val)
    tune.summarize(cache)

    # score() must reproduce the tuning recall exactly, through recall_at_k
    best = json.load(open(os.path.join(data, "queries_validation.json")))
    runs = tune.load_runs()
    for L in LAYERS:
        for fs in ["pos", "all"]:
            for name in tune.GRIDS:
                scorer = load_scorer(name, L, fs, model_dir=tune.MODEL_DIR)
                rec = []
                for stem in ["0000", "0001"]:
                    d = torch.load(os.path.join(data, "validation", f"{stem}.pt"))
                    q = torch.tensor(best[stem])
                    s = scorer.score(d["H"][L], q)
                    assert s.shape == (64, WINDOW) and torch.isinf(s[~causal_mask(q, WINDOW)]).all()
                    rec.append(recall_at_k(d["A"][L][q].float(), q, s))
                r = float(torch.cat(rec).mean())
                _, expected = tune.best_of(runs, L, fs, name)
                assert abs(r - expected) < 1e-9, (L, fs, name, r, expected)
    print("[ok] score() reproduces the validation recall of all 18 selected models exactly")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
