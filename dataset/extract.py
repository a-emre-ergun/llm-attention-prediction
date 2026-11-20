"""Run each window through Qwen3-0.6B once and save H and A.

Output: <out>/<split>/0007.pt   (existing files are skipped, so the run can resume)

Usage:
  python -m dataset.extract --out data
  python -m dataset.extract --out data --splits train --limit 3     (quick test)
"""
import argparse
import os
import time

import torch

from dataset.utils import extract, load_model, run_info, save_atomic
from shared.config import CHUNK_CHARS, DATA_DIR, LAYERS, MODEL_NAME
from shared.data import read_manifest, window_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--limit", type=int, default=None, help="max windows per split")
    args = ap.parse_args()

    windows = torch.load(os.path.join(args.out, "cache", "windows.pt"), map_location="cpu")["windows"]
    manifest = [r for r in read_manifest(args.out) if r["status"] == "ok"]
    tok, model, captured, device = load_model()
    info = run_info(model, device)
    print(f"Device: {device}")

    for split in args.splits:
        os.makedirs(os.path.join(args.out, split), exist_ok=True)
        rows = [r for r in manifest if r["split"] == split][: args.limit]
        for r in rows:
            path = window_path(args.out, split, r["idx"])
            if os.path.exists(path):
                continue
            t0 = time.time()
            ids = windows[split][int(r["idx"])]
            assert len(ids) == 2048, f"{split}/{r['idx']}: {len(ids)} tokens"
            H, A = extract(model, captured, ids, device)
            save_atomic({
                "split": split, "idx": int(r["idx"]),
                "title": r["title"], "url": r["url"],
                "chunk_start_char": int(r["chunk_start_char"]),
                "window_start_char": int(r["window_start_char"]),
                "window_end_char": int(r["window_end_char"]),
                "chunk_chars": CHUNK_CHARS, "model": MODEL_NAME, "layers": LAYERS,
                **info,
                "token_ids": torch.tensor(ids, dtype=torch.long),   # (2048,)
                "H": H,                                             # {L: (2048, 1024) fp16}
                "A": A,                                             # {L: (2048, 2048) fp16}
            }, path)
            print(f"{split}/{int(r['idx']):04d}  {time.time() - t0:5.1f}s  {r['title'][:50]}")
    print("Done.")


if __name__ == "__main__":
    main()
