"""Small sample folder so the team can start coding early.

Copies 2 train windows, 1 validation window, the manifest, its query list and the
README into <out>_sample/.
Usage:  python -m dataset.make_sample --out data
"""
import argparse
import json
import os
import shutil

from shared.config import DATA_DIR
from shared.data import window_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--sample", default=None)
    args = ap.parse_args()
    dst = args.sample or args.out.rstrip("/\\") + "_sample"
    picks = [("train", 0), ("train", 1), ("validation", 0)]
    for split, idx in picks:
        src = window_path(args.out, split, idx)
        os.makedirs(os.path.join(dst, split), exist_ok=True)
        shutil.copy2(src, window_path(dst, split, idx))
    with open(os.path.join(args.out, "queries_validation.json")) as f:
        q = json.load(f)
    with open(os.path.join(dst, "queries_validation.json"), "w") as f:
        json.dump({"0000": q["0000"]}, f)
    shutil.copy2(os.path.join(args.out, "manifest.csv"), dst)
    shutil.copy2(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md"), dst)
    print(f"Sample folder ready: {dst}")


if __name__ == "__main__":
    main()
