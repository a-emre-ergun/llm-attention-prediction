"""Select books, cut one window per book, write manifest.csv.

Uses only the tokenizer, not the model (no GPU needed).
Outputs:
  <out>/manifest.csv          one row per book: split, file idx, title, URL, start character
  <out>/cache/windows.pt      token ids of every window (read by extract and make_passkey)

Usage:  python -m dataset.select_books --out data
"""
import argparse
import csv
import os

import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download

from dataset.utils import MANIFEST_FIELDS, cut_window, load_tokenizer, rng_for
from shared.config import (DATA_DIR, DATASET, N_PASSKEY_BOOKS, N_TEST_WINDOWS, N_TRAIN_BOOKS,
                           TRAIN_SHARDS)


def split_files(split):
    files = sorted(f for f in HfApi().list_repo_files(DATASET, repo_type="dataset")
                   if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
    assert files, f"no parquet files for {split}"
    return files


def read_books(files):
    books = []
    for f in files:
        print(f"  downloading: {f}")
        table = pq.read_table(hf_hub_download(DATASET, f, repo_type="dataset"))
        for row in table.to_pylist():
            row["source_file"] = f
            books.append(row)
    return books


def make_row(split, idx, status, book, win):
    return {"split": split, "idx": "" if idx is None else f"{idx:04d}", "status": status,
            "title": book["short_book_title"], "url": book["url"],
            "publication_date": book.get("publication_date", ""), "n_chars": len(book["text"]),
            "chunk_start_char": win["chunk_start_char"] if win else "",
            "window_start_char": win["window_start_char"] if win else "",
            "window_end_char": win["window_end_char"] if win else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--train_shards", type=int, default=TRAIN_SHARDS,
                    help="lower only for quick tests")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "cache"), exist_ok=True)
    tok = load_tokenizer()

    rows, windows = [], {"train": [], "validation": [], "test": [], "passkey": []}

    def add(split, books, n_wanted):
        """Take the first n_wanted books from which a window can be cut."""
        for book in books:
            if len(windows[split]) >= n_wanted:
                break
            win = cut_window(tok, book["text"], rng_for("window", split, book["url"]))
            if win is None:
                rows.append(make_row(split, None, "skipped_too_short", book, None))
                continue
            idx = len(windows[split])
            windows[split].append(win["ids"])
            rows.append(make_row(split, idx, "ok", book, win))
        print(f"  {split}: {len(windows[split])} windows")

    print("train")
    files = split_files("train")
    chosen = sorted(rng_for("train_shards").sample(files, args.train_shards))
    train_books = read_books(chosen)
    rng_for("train_books").shuffle(train_books)
    add("train", train_books, N_TRAIN_BOOKS)

    print("validation")
    add("validation", read_books(split_files("validation")), 10**9)

    # 100 test books, shuffled: 50 for test windows, 50 for passkey filler
    print("test")
    test_books = read_books(split_files("test"))
    rng_for("test_split").shuffle(test_books)
    add("test", test_books[:N_TEST_WINDOWS], N_TEST_WINDOWS)
    passkey_books = test_books[N_TEST_WINDOWS:N_TEST_WINDOWS + N_PASSKEY_BOOKS]
    add("passkey", passkey_books, N_PASSKEY_BOOKS)
    # If a passkey book is too short, a second window is cut from another passkey book.
    # Such rows reuse a book and are marked excluded_duplicate_book in the manifest.
    extra = 0
    while len(windows["passkey"]) < N_PASSKEY_BOOKS and extra < 10 * N_PASSKEY_BOOKS:
        book = passkey_books[extra % len(passkey_books)]
        extra += 1
        win = cut_window(tok, book["text"], rng_for("window", "passkey_extra", book["url"], extra))
        if win is not None:
            rows.append(make_row("passkey", len(windows["passkey"]), "ok", book, win))
            windows["passkey"].append(win["ids"])
            print(f"  passkey: extra filler window -> {book['short_book_title'][:50]}")

    seen = {}
    for r in rows:
        for key in (r["url"], r["title"]):
            if key in seen and seen[key] != r["split"]:
                raise SystemExit(f"ERROR: '{key}' is in both {seen[key]} and {r['split']}")
            seen[key] = r["split"]

    with open(os.path.join(args.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    torch.save({"train_shards": chosen, "windows": windows},
               os.path.join(args.out, "cache", "windows.pt"))
    skipped = sum(r["status"] != "ok" for r in rows)
    print(f"Done. manifest.csv: {len(rows)} rows ({skipped} books skipped as too short)")


if __name__ == "__main__":
    main()
