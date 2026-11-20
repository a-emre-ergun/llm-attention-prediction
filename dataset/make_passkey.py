"""Passkey test set.

The sentence " The pass key is XXXXX. Remember it." is inserted into filler text from a
passkey book at depth 10/30/50/70/90% (10 examples per depth), and the text ends with
"\nWhat is the pass key? The pass key is". Total length is exactly 2048 tokens.
Qwen generates the answer; only correctly answered examples are saved.

Outputs:
  <out>/passkey/0007.pt        same format as a window + key, depth, digit_positions
                               (file idx = example idx; wrong answers have no file)
  <out>/passkey_results.json   every example: key, depth, Qwen's answer, correct, saved
  <out>/passkey_report.json    per depth: total, correct, kept

Usage:
  python -m dataset.make_passkey --out data
  python -m dataset.make_passkey --out data --report_only   (rebuild the report, no model)
"""
import argparse
import json
import os
import re

import torch

from dataset.utils import extract, load_model, rng_for, run_info, save_atomic
from shared.config import (CHUNK_CHARS, DATA_DIR, LAYERS, MODEL_NAME, NEEDLE_TEMPLATE,
                           PASSKEY_DEPTHS, PASSKEY_PER_DEPTH, QUESTION, WINDOW)
from shared.data import read_manifest, usable_files, window_path


def is_correct(answer, key):
    """The first number in the answer must equal the key."""
    m = re.search(r"\d+", answer)
    return bool(m) and m.group() == str(key)


def snap_to_break(tok, filler, target, radius=64):
    """Move the insertion point to the nearest token ending in . ! ? or containing a newline."""
    for d in range(radius + 1):
        for p in (target - d, target + d):
            if 1 <= p <= len(filler):
                piece = tok.decode([filler[p - 1]])
                if piece.rstrip().endswith((".", "!", "?")) or "\n" in piece:
                    return p
    return target


def build_example(tok, filler_ids, key, depth):
    needle = tok(NEEDLE_TEMPLATE.format(key=key), add_special_tokens=False)["input_ids"]
    question = tok(QUESTION, add_special_tokens=False)["input_ids"]
    n_fill = WINDOW - len(needle) - len(question)
    filler = filler_ids[:n_fill]
    pos = snap_to_break(tok, filler, round(depth / 100 * n_fill))
    ids = filler[:pos] + needle + filler[pos:] + question
    assert len(ids) == WINDOW
    digit_pos = [pos + i for i, t in enumerate(needle) if tok.decode([t]).strip().isdigit()]
    assert "".join(tok.decode([ids[p]]) for p in digit_pos) == str(key), "wrong digit positions"
    return ids, pos, pos + len(needle), digit_pos


def make_report(out_dir, results):
    """Per-depth counts over examples whose manifest row is usable.
    total = examples run, correct = Qwen answered correctly, kept = files in the evaluation set."""
    status = {r["idx"]: r["status"] for r in read_manifest(out_dir) if r["split"] == "passkey"}
    kept_ids = {os.path.basename(p)[:-3] for p in usable_files(out_dir, "passkey")}
    report = {}
    for d in PASSKEY_DEPTHS:
        rs = {k: v for k, v in results.items() if v["depth"] == d and status.get(k) == "ok"}
        report[f"{d}%"] = {"total": len(rs),
                           "correct": sum(v["correct"] for v in rs.values()),
                           "kept": sum(k in kept_ids for k in rs)}
    return report


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()

    res_path = os.path.join(args.out, "passkey_results.json")
    rep_path = os.path.join(args.out, "passkey_report.json")
    results = {}
    if os.path.exists(res_path):
        with open(res_path) as f:
            results = json.load(f)

    if args.report_only:
        for ex_id, v in results.items():
            v["correct"] = is_correct(v["answer"], v["key"])
            v["saved"] = os.path.exists(window_path(args.out, "passkey", ex_id))
        write_json(results, res_path)
        report = make_report(args.out, results)
        write_json(report, rep_path)
        print("Per depth:", json.dumps(report))
        return

    windows = torch.load(os.path.join(args.out, "cache", "windows.pt"),
                         map_location="cpu")["windows"]["passkey"]
    rows = {int(r["idx"]): r for r in read_manifest(args.out)
            if r["split"] == "passkey" and r["status"] == "ok"}
    depths = [d for d in PASSKEY_DEPTHS for _ in range(PASSKEY_PER_DEPTH)]
    rng_for("passkey_depths").shuffle(depths)
    if len(rows) < len(depths):
        print(f"WARNING: {len(depths)} examples requested but {len(rows)} usable passkey windows")

    os.makedirs(os.path.join(args.out, "passkey"), exist_ok=True)
    tok, model, captured, device = load_model()
    info = run_info(model, device)

    for i in range(len(depths))[: args.limit]:
        ex_id = f"{i:04d}"
        if ex_id in results or i not in rows:
            continue
        r, depth = rows[i], depths[i]
        key = rng_for("passkey_key", i).randint(10000, 99999)
        ids, n_start, n_end, digit_pos = build_example(tok, windows[i], key, depth)

        H, A = extract(model, captured, ids, device)
        with torch.no_grad():
            gen = model.generate(torch.tensor([ids], device=device), max_new_tokens=10,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        answer = tok.decode(gen[0, WINDOW:], skip_special_tokens=True)
        correct = is_correct(answer, key)

        if correct:
            save_atomic({
                "split": "passkey", "idx": i, "title": r["title"], "url": r["url"],
                "chunk_start_char": int(r["chunk_start_char"]),
                "window_start_char": int(r["window_start_char"]),
                "window_end_char": int(r["window_end_char"]),
                "chunk_chars": CHUNK_CHARS, "model": MODEL_NAME, "layers": LAYERS,
                **info,
                "token_ids": torch.tensor(ids, dtype=torch.long),
                "H": H, "A": A,
                "key": key, "depth": depth,
                "needle_start": n_start, "needle_end": n_end,    # token span of the needle
                "digit_positions": digit_pos,                    # positions of the 5 digit tokens
                "qwen_answer": answer,
            }, window_path(args.out, "passkey", i))
        results[ex_id] = {"title": r["title"], "depth": depth, "key": key,
                          "answer": answer, "correct": correct, "saved": correct}
        write_json(results, res_path)
        print(f"passkey/{ex_id}  depth {depth:2d}%  key {key}  answer {answer!r:16}  "
              f"{'KEPT' if correct else 'DROPPED'}")

    report = make_report(args.out, results)
    write_json(report, rep_path)
    print("Per depth:", json.dumps(report))


if __name__ == "__main__":
    main()
