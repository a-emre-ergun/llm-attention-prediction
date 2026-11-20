"""Sanity checks.

- shapes and dtypes: token_ids (2048,), H (2048, 1024), A (2048, 2048), fp16
- each row of A sums to ~1 and is zero above the diagonal; no nan/inf
- no book in two splits, no book twice within a split
- no window dominated by a single token; a few decoded windows for a visual check
- query lists: 64 distinct positions per window, all >= 64
- passkey: digit positions give the key, files match passkey_results.json and the report

Rows that are skipped or excluded in the manifest are ignored.

Usage:  python -m dataset.check_data --out data
        python -m dataset.check_data --out data_sample --partial   (folder with only some files)
"""
import argparse
import collections
import json
import os

import torch

from dataset.make_passkey import is_correct, make_report
from dataset.utils import load_tokenizer
from shared.config import DATA_DIR, LAYERS, MIN_QUERY_POS, N_QUERIES, WINDOW
from shared.data import load_window, read_manifest, usable_files, window_path

MAX_TOKEN_SHARE = 0.3            # normal text: the most frequent token is under 10%
SPLITS = ["train", "validation", "test", "passkey"]

errors = []


def check(cond, msg):
    if not cond:
        errors.append(msg)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--n_decode", type=int, default=3)
    ap.add_argument("--partial", action="store_true", help="do not require every file to exist")
    args = ap.parse_args()
    tok = load_tokenizer()
    manifest = read_manifest(args.out)
    usable = [r for r in manifest if r["status"] == "ok"]

    # books: never in two splits, never twice in one split
    where = collections.defaultdict(set)
    for r in manifest:
        for key in (r["title"], r["url"]):
            where[key].add(r["split"])
    for key, splits in where.items():
        check(len(splits) == 1, f"'{key}' in more than one split: {splits}")
    for split in SPLITS:
        for field in ("title", "url"):
            counts = collections.Counter(r[field] for r in usable if r["split"] == split)
            for value, n in counts.items():
                check(n == 1, f"{split}: '{value}' used {n} times")

    # window files
    meta = {(r["split"], int(r["idx"])): r for r in usable}
    worst_sum, decoded, n_files = 0.0, 0, 0
    for split in SPLITS:
        files = usable_files(args.out, split)
        if split != "passkey" and not args.partial:
            n_rows = sum(r["split"] == split for r in usable)
            check(len(files) == n_rows, f"{split}: {len(files)} files for {n_rows} manifest rows")
        for path in files:
            n_files += 1
            name = os.path.relpath(path, args.out)
            d = load_window(path)
            r = meta[(split, int(os.path.basename(path)[:-3]))]
            check(d["url"] == r["url"] and d["chunk_start_char"] == int(r["chunk_start_char"]),
                  f"{name}: does not match manifest")
            ids = d["token_ids"]
            check(tuple(ids.shape) == (WINDOW,), f"{name}: token_ids shape")
            share = torch.bincount(ids).max().item() / len(ids)
            check(share <= MAX_TOKEN_SHARE, f"{name}: one token is {share:.0%} of the window")
            for L in LAYERS:
                H, A = d["H"][L], d["A"][L]
                check(tuple(H.shape) == (WINDOW, 1024) and H.dtype == torch.float16, f"{name} L{L}: H")
                check(tuple(A.shape) == (WINDOW, WINDOW) and A.dtype == torch.float16, f"{name} L{L}: A")
                check(torch.isfinite(H).all().item() and torch.isfinite(A).all().item(),
                      f"{name} L{L}: nan/inf")
                row_err = (A.float().sum(-1) - 1).abs().max().item()
                worst_sum = max(worst_sum, row_err)
                check(row_err < 1e-2, f"{name} L{L}: row sum off by {row_err:.4f}")
                check(torch.triu(A, diagonal=1).abs().max().item() == 0, f"{name} L{L}: nonzero above diagonal")
            if split == "passkey":
                digits = "".join(tok.decode([ids[p].item()]) for p in d["digit_positions"])
                check(digits == str(d["key"]), f"{name}: digits {digits} != key {d['key']}")
                check(is_correct(d["qwen_answer"], d["key"]), f"{name}: stored answer is wrong")
            if decoded < args.n_decode and split == "train":
                print(f"\n--- {name} | {d['title']} ---\n{tok.decode(ids[:120])!r}")
                decoded += 1
            del d
    print(f"\n{n_files} files checked, worst row sum error: {worst_sum:.5f}")

    # query lists
    for split in ["validation", "test"]:
        path = os.path.join(args.out, f"queries_{split}.json")
        if not os.path.exists(path):
            check(args.partial, f"{path} missing")
            continue
        q = load_json(path)
        expected = {r["idx"] for r in usable if r["split"] == split}
        present = {os.path.basename(p)[:-3] for p in usable_files(args.out, split)}
        if args.partial:
            check(present <= set(q) <= expected, f"queries_{split}: windows do not match the files")
        else:
            check(set(q) == expected, f"queries_{split}: windows do not match the manifest")
        for idx, pos in q.items():
            check(len(set(pos)) == N_QUERIES and min(pos) >= MIN_QUERY_POS and max(pos) < WINDOW,
                  f"queries_{split}[{idx}] invalid")

    # passkey results and report
    res_path = os.path.join(args.out, "passkey_results.json")
    rep_path = os.path.join(args.out, "passkey_report.json")
    if os.path.exists(res_path) and os.path.exists(rep_path):
        results = load_json(res_path)
        for ex_id, v in results.items():
            saved = os.path.exists(window_path(args.out, "passkey", ex_id))
            check(v["correct"] == is_correct(v["answer"], v["key"]), f"passkey_results[{ex_id}]: correct flag")
            check(v.get("saved") == saved, f"passkey_results[{ex_id}]: saved flag")
            check(not saved or v["correct"], f"passkey/{ex_id}.pt exists for a wrong answer")
        pk_dir = os.path.join(args.out, "passkey")
        on_disk = {f[:-3] for f in os.listdir(pk_dir) if f.endswith(".pt")} if os.path.isdir(pk_dir) else set()
        check(on_disk <= set(results), "passkey files without an entry in passkey_results.json")
        check(load_json(rep_path) == make_report(args.out, results), "passkey_report.json is out of date")
    else:
        check(args.partial, "passkey_results.json or passkey_report.json missing")

    # summary
    for split in SPLITS:
        n_ok = sum(r["split"] == split for r in usable)
        n_excl = sum(r["split"] == split and r["status"].startswith("excluded") for r in manifest)
        n_files = len(usable_files(args.out, split))
        print(f"{split:10s}: {n_ok:3d} usable rows, {n_excl} excluded, {n_files:3d} usable files")
    if errors:
        print(f"\n{len(errors)} ERRORS:")
        for e in errors[:50]:
            print("  -", e)
        raise SystemExit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
