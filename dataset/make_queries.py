"""Fixed 64 query positions for every validation and test window.

Output: <out>/queries_validation.json and <out>/queries_test.json
  {"0000": [71, 130, ...64 positions...], "0001": [...], ...}
Positions are drawn from 64..2047 and sorted. All models are evaluated on exactly these queries.

Usage:  python -m dataset.make_queries --out data
"""
import argparse
import json
import os

from dataset.utils import rng_for
from shared.config import DATA_DIR, MIN_QUERY_POS, N_QUERIES, WINDOW
from shared.data import read_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA_DIR)
    args = ap.parse_args()
    manifest = [r for r in read_manifest(args.out) if r["status"] == "ok"]
    for split in ["validation", "test"]:
        q = {}
        for r in manifest:
            if r["split"] == split:
                rng = rng_for("queries", split, r["idx"])
                q[r["idx"]] = sorted(rng.sample(range(MIN_QUERY_POS, WINDOW), N_QUERIES))
        path = os.path.join(args.out, f"queries_{split}.json")
        with open(path, "w") as f:
            json.dump(q, f)
        print(f"{path}: {len(q)} windows x {N_QUERIES} queries")


if __name__ == "__main__":
    main()
