
from pathlib import Path

import torch

from classical.score import load_scorer
from shared.data import load_window, load_queries
from shared.metrics import recall_at_k


DATA_DIR = Path("data")

LAYER = 14
WINDOW_ID = "0000"


window_path = DATA_DIR / "validation" / f"{WINDOW_ID}.pt"

if not window_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {window_path}"
    )


d = load_window(window_path)


queries_dict = load_queries(str(DATA_DIR), "validation")
queries = torch.tensor(
    queries_dict[WINDOW_ID], dtype=torch.long
)


model = load_scorer(
    "rf",
    layer=LAYER,
    feature_set="all"
)

print("Loaded model:", model)


H = d["H"][LAYER].float()
scores = model.score(H, queries)

print("Score matrix shape:", tuple(scores.shape))


A = d["A"][LAYER].float()


recalls = recall_at_k(
    A[queries],
    queries,
    scores,
    k=32
)

print("\n=== CLASSICAL MODEL TEST ===")
print("Model: Random Forest (All)")
print("Layer:", LAYER)
print("Window:", WINDOW_ID)
print("Queries:", len(queries))
print(f"Recall@32: {recalls.mean().item():.4f}")

print("\nModel scoring successful!")
