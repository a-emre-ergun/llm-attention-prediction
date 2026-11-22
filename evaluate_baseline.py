
from pathlib import Path
import torch

from shared.config import LAYERS, K
from shared.data import load_queries, load_window, usable_files
from shared.metrics import nearest_k_scores, recall_at_k

DATA_DIR = "data"


files = usable_files(DATA_DIR, "validation")
all_queries = load_queries(DATA_DIR, "validation")

print(f"Validation windows: {len(files)}")

if not files:
    raise RuntimeError("No validation windows found!")

total_recall = {L: 0.0 for L in LAYERS}
total_queries = {L: 0 for L in LAYERS}


for i, path in enumerate(files, start=1):

    d = load_window(path)
    window_id = Path(path).stem

    queries = torch.tensor(
        all_queries[window_id], dtype=torch.long
    )

    for L in LAYERS:

        
        A = d["A"][L].float()
        qwen_rows = A[queries]

        
        scores = nearest_k_scores(d["H"][L], queries)

        
        recalls = recall_at_k(
            qwen_rows, queries, scores, k=K
        )

        total_recall[L] += recalls.sum().item()
        total_queries[L] += recalls.numel()

    print(f"Processed {i}/{len(files)}: {window_id}")


print("\n=== VALIDATION BASELINE RESULTS ===")

for L in LAYERS:
    mean_recall = total_recall[L] / total_queries[L]
    print(f"Layer {L}: Recall@32 = {mean_recall:.4f}")



import csv

output_dir = Path("results/evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

with open(output_dir / "baseline_validation.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["layer", "model", "recall_at_32"])

    for L in LAYERS:
        mean = total_recall[L] / total_queries[L]
        writer.writerow([L, "nearest-k", mean])

print("Baseline results saved to results/evaluation/baseline_validation.csv")
