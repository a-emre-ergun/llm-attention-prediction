
import csv
from pathlib import Path

import torch

from evaluation.freeze import require_freeze_confirmed
from shared.config import LAYERS, K
from shared.data import load_window, load_queries, usable_files
from shared.metrics import recall_at_k, nearest_k_scores

DATA_DIR = "data"
OUTPUT_DIR = Path("results/evaluation")



class NearestKModel:
    def score(self, H, query_positions):
        return nearest_k_scores(H, query_positions)


def evaluate_model(model, split):
    if split in ("test", "passkey"):
        require_freeze_confirmed()
    files = usable_files(DATA_DIR, split)
    queries_dict = load_queries(DATA_DIR, split)

    print(f"\nEvaluating {split}: {len(files)} windows")

    totals = {L: 0.0 for L in LAYERS}
    counts = {L: 0 for L in LAYERS}

    for i, path in enumerate(files, start=1):
        d = load_window(path)
        window_id = Path(path).stem

        queries = torch.tensor(
            queries_dict[window_id], dtype=torch.long
        )

        for L in LAYERS:
            H = d["H"][L].float()
            A = d["A"][L].float()

            
            scores = model.score(H, queries)

            
            assert scores.shape == (
                len(queries), H.shape[0]
            ), "Invalid model score shape"

            
            recalls = recall_at_k(
                A[queries], queries, scores, k=K
            )

            totals[L] += recalls.sum().item()
            counts[L] += recalls.numel()

        print(f"Processed {i}/{len(files)}")

    results = {}
    for L in LAYERS:
        results[L] = totals[L] / counts[L]
        print(f"Layer {L}: Recall@32 = {results[L]:.4f}")

    return results


def save_results(results, split, model_name):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_DIR / f"{split}_{model_name}.csv"

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "model", "recall_at_32"])

        for L, value in results.items():
            writer.writerow([L, model_name, value])

    print(f"Saved: {path}")


if __name__ == "__main__":
    model = NearestKModel()

    
    validation = evaluate_model(model, "validation")
    expected = {2: 0.5036, 14: 0.5851, 26: 0.3586}

    for L in LAYERS:
        assert abs(validation[L] - expected[L]) < 0.001

    print("\nValidation check passed!")

    
    require_freeze_confirmed()
    test = evaluate_model(model, "test")
    save_results(test, "test", "nearest_k")
