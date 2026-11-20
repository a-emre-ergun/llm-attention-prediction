"""Reading the dataset: manifest, window files and query lists."""

import csv
import json
import os

import torch

from shared.config import DATA_DIR


def read_manifest(data_dir=DATA_DIR):
    with open(os.path.join(data_dir, "manifest.csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def window_path(data_dir, split, idx):
    return os.path.join(data_dir, split, f"{int(idx):04d}.pt")


def usable_files(data_dir=DATA_DIR, split="train"):
    """Paths of the files of a split that should be used.

    Skips manifest rows that are skipped or excluded, and passkey examples
    without a file (Qwen answered wrong).
    """
    paths = []
    for r in read_manifest(data_dir):
        if r["split"] == split and r["status"] == "ok":
            path = window_path(data_dir, split, r["idx"])
            if os.path.exists(path):
                paths.append(path)
    return paths


def load_window(path):
    """Load one window file on CPU. H and A are dicts {layer: fp16 tensor}."""
    return torch.load(path, map_location="cpu")


def load_queries(data_dir=DATA_DIR, split="validation"):
    """Fixed query positions: {"0000": [64 positions], ...} for validation or test."""
    with open(os.path.join(data_dir, f"queries_{split}.json")) as f:
        return json.load(f)
