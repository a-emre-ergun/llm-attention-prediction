
import csv
from pathlib import Path

REFERENCE = Path("results/classical/best_models.csv")
OUTPUT_DIR = Path("results/evaluation")

checked = 0
max_difference = 0.0

with open(REFERENCE, newline="", encoding="utf-8") as f:
    reference_rows = list(csv.DictReader(f))

for row in reference_rows:

    
    if row["model"] == "nearest_k":
        continue

    model = row["model"]
    layer = int(row["layer"])
    features = row["feature_set"]
    expected = float(row["val_recall"])

    filename = (
        f"validation_{model}_{features}_L{layer}.csv"
    )

    path = OUTPUT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing result: {path}"
        )

    with open(path, newline="", encoding="utf-8") as f:
        results = list(csv.DictReader(f))

    if len(results) != 1:
        raise ValueError(f"Invalid result file: {path}")

    result = results[0]

    assert result["model"] == model
    assert result["feature_set"] == features
    assert int(result["layer"]) == layer

    actual = float(result["recall_at_32"])
    difference = abs(actual - expected)

    max_difference = max(max_difference, difference)
    checked += 1

    status = "PASS" if difference < 1e-5 else "FAIL"

    print(
        f"{status} | {model:6s} | {features:3s} | "
        f"L{layer:2d} | "
        f"ours={actual:.6f} | "
        f"reference={expected:.6f}"
    )

    if difference >= 1e-5:
        raise AssertionError(
            f"Result mismatch: {filename}"
        )

assert checked == 18, (
    f"Expected 18 models, checked {checked}"
)

print("\n=== VERIFICATION SUMMARY ===")
print(f"Models verified: {checked}/18")
print(f"Maximum difference: {max_difference:.8f}")
print("ALL CLASSICAL MODELS VERIFIED!")
