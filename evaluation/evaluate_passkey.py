
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from evaluation.freeze import require_freeze_confirmed
from shared.config import K, LAYERS, PASSKEY_DEPTHS, WINDOW
from shared.data import load_window, usable_files
from shared.metrics import nearest_k_scores

DATA_DIR = Path("data")
OUTPUT_DIR = Path("results/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    require_freeze_confirmed()
    with open(Path(DATA_DIR) / "passkey_report.json") as f:
        qwen_report = json.load(f)


    files = usable_files(DATA_DIR, "passkey")
    print(f"Usable passkey examples: {len(files)}")

    if not files:
        raise RuntimeError("No usable passkey examples found")

    details = []
    groups = defaultdict(list)


    queries = torch.tensor([WINDOW - 1], dtype=torch.long)

    for path in files:
        d = load_window(path)

        depth = int(d["depth"])
        digit_positions = set(map(int, d["digit_positions"]))

        if not digit_positions:
            raise ValueError(f"No digit positions in {path}")

        for L in LAYERS:
            H = d["H"][L]
            A = d["A"][L].float()


            baseline_scores = nearest_k_scores(H, queries)[0]


            qwen_scores = A[WINDOW - 1]

            for model_name, scores in [
                ("nearest_k", baseline_scores),
                ("qwen_attention", qwen_scores),
            ]:
                top32 = set(scores.topk(K).indices.tolist())

                hits = len(digit_positions & top32)
                total = len(digit_positions)

                row = {
                    "example": Path(path).stem,
                    "depth": depth,
                    "layer": L,
                    "model": model_name,
                    "digit_hits": hits,
                    "digit_tokens": total,
                    "digit_recall": hits / total,
                    "any_found": int(hits > 0),
                    "all_found": int(hits == total),
                }

                details.append(row)
                groups[(L, depth, model_name)].append(row)

    print("\n=== PASSKEY RETRIEVAL RESULTS ===")

    summary = []

    for L in LAYERS:
        print(f"\nLayer {L}")

        for depth in PASSKEY_DEPTHS:
            report = qwen_report[f"{depth}%"]

            for model_name in ["nearest_k", "qwen_attention"]:
                rows = groups[(L, depth, model_name)]

                if not rows:
                    continue

                total_hits = sum(r["digit_hits"] for r in rows)
                total_digits = sum(r["digit_tokens"] for r in rows)

                digit_recall = total_hits / total_digits
                any_rate = sum(r["any_found"] for r in rows) / len(rows)
                all_rate = sum(r["all_found"] for r in rows) / len(rows)

                result = {
                    "layer": L,
                    "depth": depth,
                    "model": model_name,
                    "n_examples": len(rows),
                    "digit_recall": digit_recall,
                    "any_found_rate": any_rate,
                    "all_found_rate": all_rate,
                    "qwen_total": report["total"],
                    "qwen_correct": report["correct"],
                    "qwen_kept": report["kept"],
                    "qwen_accuracy": (
                        report["correct"] / report["total"]
                        if report["total"] else 0
                    ),
                }

                summary.append(result)

                print(
                    f"Depth {depth:2d}% | {model_name:15s} | "
                    f"Digit recall: {digit_recall:.4f} | "
                    f"Any: {any_rate:.4f} | All: {all_rate:.4f}"
                )


    def save_csv(path, rows):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)



    save_csv(
        OUTPUT_DIR / "passkey_details.csv",
        details
    )


    save_csv(
        OUTPUT_DIR / "passkey_summary.csv",
        summary
    )

    print("\n=== PASSKEY DATASET REPORT ===")

    total_examples = 0
    total_correct = 0
    total_kept = 0

    for depth in PASSKEY_DEPTHS:
        r = qwen_report[f"{depth}%"]

        total_examples += r["total"]
        total_correct += r["correct"]
        total_kept += r["kept"]

        print(
            f"Depth {depth}%: "
            f"{r['correct']}/{r['total']} correct, "
            f"{r['kept']} kept, "
            f"{r['total'] - r['kept']} dropped"
        )

    print(f"\nTotal examples: {total_examples}")
    print(f"Total correct: {total_correct}")
    print(f"Total kept: {total_kept}")
    print(f"Total dropped: {total_examples - total_kept}")

    print("\nResults saved:")
    print(OUTPUT_DIR / "passkey_details.csv")
    print(OUTPUT_DIR / "passkey_summary.csv")

    print("\nPasskey evaluation completed!")

if __name__ == "__main__":
    main()
