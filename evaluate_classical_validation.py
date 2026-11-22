
import csv
import argparse
from pathlib import Path

import torch

from classical.score import load_scorer
from shared.data import (
    load_window,
    load_queries,
    usable_files
)
from shared.metrics import recall_at_k

DATA_DIR = Path("data")

OUTPUT_DIR = Path("results/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["logreg", "svm", "rf"],
    default="rf"
)

parser.add_argument(
    "--layer",
    type=int,
    choices=[2, 14, 26],
    default=14
)

parser.add_argument(
    "--features",
    choices=["pos", "all"],
    default="all"
)

args = parser.parse_args()


model = load_scorer(
    args.model,
    layer=args.layer,
    feature_set=args.features
)


files = usable_files(str(DATA_DIR), "validation")
query_dict = load_queries(str(DATA_DIR), "validation")

print(f"\nModel: {args.model}")
print(f"Layer: {args.layer}")
print(f"Features: {args.features}")
print(f"Validation windows: {len(files)}")

total_recall = 0.0
total_queries = 0

for i, path in enumerate(files, start=1):

    d = load_window(path)
    window_id = Path(path).stem

    queries = torch.tensor(
        query_dict[window_id],
        dtype=torch.long
    )

    H = d["H"][args.layer].float()
    A = d["A"][args.layer].float()

    
    scores = model.score(H, queries)

    assert scores.shape == (
        len(queries), H.shape[0]
    )

    
    recalls = recall_at_k(
        A[queries],
        queries,
        scores,
        k=32
    )

    total_recall += recalls.sum().item()
    total_queries += recalls.numel()

    print(f"Processed {i}/{len(files)}")

mean_recall = total_recall / total_queries

print("\n=== VALIDATION RESULT ===")
print(f"Recall@32: {mean_recall:.6f}")
print(f"Total queries: {total_queries}")


output_file = OUTPUT_DIR / (
    f"validation_{args.model}_"
    f"{args.features}_L{args.layer}.csv"
)

with open(output_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "model",
        "feature_set",
        "layer",
        "recall_at_32"
    ])

    writer.writerow([
        args.model,
        args.features,
        args.layer,
        mean_recall
    ])

print(f"\nSaved: {output_file}")
