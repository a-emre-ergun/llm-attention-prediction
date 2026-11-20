# Dataset

Teacher model: **Qwen3-0.6B** (frozen) · window **2048** tokens · layers **2, 14, 26** · **k = 32** · seed **464**

## Folder layout

```
data/                       about 9.3 GB
  manifest.csv              every selected book: split, idx, status, title, URL, publication date,
                            n_chars, chunk/window start and end characters
  train/0000.pt … 0099.pt   100 files, 99 usable (train/0042 excluded)
  validation/0000 … 0049    50 files, one per PG-19 validation book
  test/0000.pt … 0049.pt    50 files from PG-19 test
  passkey/00XX.pt           45 files, 44 usable (passkey/0049 excluded); gaps = wrong answers
  queries_validation.json   fixed 64 query positions per validation window
  queries_test.json         fixed 64 query positions per test window
  passkey_results.json      all passkey examples: key, depth, Qwen's answer, correct, saved
  passkey_report.json       per depth: total, correct, kept
  run_log.txt               output of the pipeline run
  cache/windows.pt          token ids of all windows (used by the scripts)
```

Final counts: **99 train, 50 validation, 50 test, 44 passkey examples.**

Each window file is about 37.8 MB (H: 3 × 2048 × 1024, A: 3 × 2048 × 2048, fp16).

## Manifest status and excluded files

| status | meaning |
|---|---|
| `ok` | usable |
| `skipped_too_short` | middle part of the book too short for a window; no file (2 books) |
| `excluded_nul_text` | `train/0042`: the window is 2048 NUL characters from the source text |
| `excluded_duplicate_book` | `passkey/0049`: second window from the same book as `passkey/0000` |

Excluded files are still on disk. **Always pick files through the manifest** (rows with `status == "ok"`) or with `usable_files()` from `shared/data.py`, never by listing the folder.

## Loading a window

```python
from shared.data import load_queries, load_window, usable_files   # run from the repo root

for path in usable_files("data", "validation"):     # skips excluded rows
    d = load_window(path)                            # torch.load(path, map_location="cpu")
    ...

d = load_window("data/validation/0003.pt")
d["token_ids"]      # LongTensor (2048,)
d["H"][14]          # hidden states, input to layer 14: float16 (2048, 1024)
d["A"][14]          # attention of layer 14, mean of 16 heads: float16 (2048, 2048)
                    #   row = query (current token), column = key (earlier token)
                    #   each row sums to ~1, entries above the diagonal are 0
d["title"], d["url"], d["chunk_start_char"]

queries = load_queries("data", "validation")["0003"]   # 64 positions, all >= 64

# Qwen's top-32 keys for each fixed query
A = d["A"][14].float()
top32 = A[queries].topk(32, dim=-1).indices      # (64, 32)
```

Use `.float()` before doing math on `H` or `A`. Load one file at a time.

Passkey files have the same keys plus `key` (5-digit int), `depth` (10/30/50/70/90), `digit_positions` (positions of the 5 digit tokens), `needle_start` / `needle_end` (token span of the inserted sentence) and `qwen_answer`. The query for passkey evaluation is position 2047, the last token of "…The pass key is".

## How the data was built

1. **Books.** Official PG-19 splits from `emozilla/pg19`. Train: PG-19 train has 23 parquet files (11 GB); 3 of them are chosen at random (seeded: shards 00007, 00009, 00012) and 100 books are sampled from these 3 only. Validation: all 50 books. Test: the 100 test books are shuffled; the first 50 give test windows, the other 50 give passkey filler text. Books whose middle part is too short get `status = skipped_too_short`. One passkey book was too short, so a second window was cut from another passkey book (`passkey/0049`); it is excluded. No title or URL appears in two splits.
2. **Window.** The first and last 25% of each book (characters) are skipped. A random start character in the middle is chosen (for short books the start falls at the 25% mark), `CHUNK_CHARS` characters from there are tokenized with the Qwen tokenizer, the first token is dropped (it may be a partial word), and the next 2048 are kept. The window must end before the 75% mark. To reproduce a window:
   `tok(text[s : s + 24588], add_special_tokens=False)["input_ids"][1:2049]` with `s = chunk_start_char`.
3. **Extraction.** Each window is run once through Qwen3-0.6B (fp32, `attn_implementation="eager"`). For L in {2, 14, 26} we store `hidden_states[L]` (the input to layer L) and the attention of layer L averaged over its 16 heads, both in fp16.
4. **Queries.** For each validation/test window, 64 random positions from 64…2047, fixed for all models.
5. **Passkey.** For each passkey window, the filler is its first 2048 − len(needle) − len(question) tokens. `" The pass key is XXXXX. Remember it."` is inserted at depth 10/30/50/70/90% (10 examples per depth), moved to the nearest token that ends in `.`, `!`, `?` or contains a line break, so it can still fall mid-sentence. The text ends with `"\nWhat is the pass key? The pass key is"`; the filler is cut at a token boundary before it. `chunk_start_char` and the window character fields of a passkey file describe the original window, not the final text. Qwen generates greedily. An answer is correct if its first number equals the key; only correct examples are saved.

   `passkey_report.json` counts examples with a usable manifest row: `total` run, `correct` answered correctly by Qwen, `kept` in the evaluation set. `passkey/0021` was answered correctly but has no file (an earlier answer check rejected it), so 50% has 10 correct and 9 kept.

| depth | total | correct | kept |
|---|---|---|---|
| 10% | 10 | 9 | 9 |
| 30% | 10 | 9 | 9 |
| 50% | 10 | 10 | 9 |
| 70% | 9 | 9 | 9 |
| 90% | 10 | 8 | 8 |

New files written by `extract` and `make_passkey` also store `torch_version`, `transformers_version`, `device`, `dtype` and `attn_implementation`. The existing files were produced on CPU in fp32 and do not have these fields.

## Re-running the pipeline

Run from the repository root, in this order (or use `dataset/pipeline.ipynb`):

```
python -m dataset.select_books --out data   # 1. books, windows, manifest (tokenizer only, no GPU)
python -m dataset.extract      --out data   # 2. Qwen -> H, A   (resumes; skips existing files)
python -m dataset.make_queries --out data   # 3. fixed query lists
python -m dataset.make_passkey --out data   # 4. passkey set    (resumes)
python -m dataset.check_data   --out data   # 5. sanity checks
python -m dataset.make_sample  --out data   # 6. small sample folder (data_sample/) for the team
```

`python -m dataset.make_passkey --out data --report_only` rebuilds the passkey report without Qwen. `python -m dataset.check_data --out data_sample --partial` checks a folder that holds only some of the files.

`select_books` writes a fresh manifest, so the `excluded_*` statuses must be set again after re-running it. Shared settings are in `shared/config.py`; `data` is the default for `--out`.
