
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


BASELINE_FILE = Path(
    "results/evaluation/baseline_validation.csv"
)
CLASSICAL_FILE = Path(
    "results/classical/best_models.csv"
)
NEURAL_FILE = Path(
    "results/neural_indexer/results_kl_val.csv"
)

OUTPUT_DIR = Path("results/evaluation")
LAYERS = [2, 14, 26]

MODEL_ORDER = [
    "Nearest-k",
    "LogReg (Pos)",
    "LogReg (All)",
    "SVM (Pos)",
    "SVM (All)",
    "RF (Pos)",
    "RF (All)",
    "Neural Indexer (KL)",
]

results = {}


with open(BASELINE_FILE, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        layer = int(row["layer"])
        results[(layer, "Nearest-k")] = float(
            row["recall_at_32"]
        )


with open(CLASSICAL_FILE, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):

        if row["model"] == "nearest_k":
            continue

        layer = int(row["layer"])

        model_name = {
            "logreg": "LogReg",
            "svm": "SVM",
            "rf": "RF",
        }[row["model"]]

        feature_set = {
            "pos": "Pos",
            "all": "All",
        }[row["feature_set"]]

        name = f"{model_name} ({feature_set})"

        results[(layer, name)] = float(
            row["val_recall"]
        )


with open(NEURAL_FILE, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        layer = int(row["layer"])

        results[(layer, "Neural Indexer (KL)")] = float(
            row["neural indexer (KL)"]
        )


missing = [
    (layer, model)
    for layer in LAYERS
    for model in MODEL_ORDER
    if (layer, model) not in results
]

if missing:
    raise ValueError(
        f"Missing validation results: {missing}"
    )


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT_DIR / "validation_all_models.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "layer",
        "model",
        "recall_at_32"
    ])

    for layer in LAYERS:
        for model in MODEL_ORDER:
            writer.writerow([
                layer,
                model,
                results[(layer, model)]
            ])


x = np.arange(len(MODEL_ORDER))
width = 0.25

fig, ax = plt.subplots(figsize=(14, 6.5))

for i, layer in enumerate(LAYERS):

    values = [
        results[(layer, model)]
        for model in MODEL_ORDER
    ]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=f"Layer {layer}"
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=2,
        fontsize=7
    )

ax.set_title(
    "Validation Recall@32 - All Available Models"
)
ax.set_xlabel("Model")
ax.set_ylabel("Recall@32")

ax.set_xticks(x)
ax.set_xticklabels(
    MODEL_ORDER,
    rotation=25,
    ha="right"
)

ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

plt.tight_layout()

png_path = OUTPUT_DIR / "validation_all_models.png"
plt.savefig(png_path, dpi=250)


print("\n=== VALIDATION COMPARISON ===")

for layer in LAYERS:

    print(f"\nLayer {layer}")

    for model in MODEL_ORDER:
        value = results[(layer, model)]
        print(f"{model:22s}: {value:.4f}")

    best = max(
        MODEL_ORDER,
        key=lambda model: results[(layer, model)]
    )

    print(
        f"BEST: {best} "
        f"({results[(layer, best)]:.4f})"
    )

print("\nSaved files:")
print(csv_path)
print(png_path)

plt.show()
