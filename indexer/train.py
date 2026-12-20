"""Shared data loading, seeding, KL loss, evaluation, and training loop for Indexer."""

import csv
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from indexer.model import Indexer, save_checkpoint
from shared.config import K, MIN_QUERY_POS, SEED, WINDOW
from shared.data import load_window
from shared.metrics import recall_at_k


def seed_everything(seed=SEED):
    """Set seeds for Python, NumPy, and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_train_query_sampler(n_queries=512, seed=SEED):
    """Return a query sampler matching notebooks/indexer.ipynb Cell 21."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _sample(_path):
        return torch.randperm(WINDOW - MIN_QUERY_POS, generator=gen)[:n_queries] + MIN_QUERY_POS

    return _sample


def make_val_query_lookup(val_queries_dict):
    """Return a lookup function for fixed validation query positions."""

    def _lookup(path):
        win_id = os.path.basename(path)[:-3]
        return torch.tensor(val_queries_dict[win_id], dtype=torch.long)

    return _lookup


def load_layer_rows(files, layer, queries_fn):
    """Load one window .pt file at a time on CPU and keep only H[layer] and A[layer][q]."""
    data = []
    for path in files:
        d = load_window(path)
        q = queries_fn(path)
        H_w = d["H"][layer].clone()
        rows = d["A"][layer][q].clone()
        del d
        data.append((H_w, rows, q))
    return data


def kl_loss(scores, target):
    """KL(target || softmax(scores)) averaged over queries."""
    log_q = F.log_softmax(scores, dim=1).masked_fill(target == 0, 0.0)
    return (torch.xlogy(target, target) - target * log_q).sum(dim=1).mean()


def normalize_rows(rows):
    """Normalize attention rows to sum to 1."""
    return rows / rows.sum(dim=1, keepdim=True).clamp(min=1e-12)


def to_device_kl(H_w, rows, q, device):
    rows_f = normalize_rows(rows.to(device=device, dtype=torch.float32))
    return H_w.to(device=device, dtype=torch.float32), rows_f, q.to(device=device, dtype=torch.long)


@torch.no_grad()
def evaluate_kl(model, val_data, device):
    """Compute mean validation KL loss and recall@32 using shared/metrics.py."""
    model.eval()
    kls = []
    total_recall = 0.0
    total_queries = 0
    for H_w, rows, q in val_data:
        H_dev, target, q_dev = to_device_kl(H_w, rows, q, device)
        scores = model(H_dev, q_dev)
        kls.append(kl_loss(scores, target).item())
        rec = recall_at_k(target, q_dev, scores, k=K)
        total_recall += rec.sum().item()
        total_queries += rec.numel()
    return sum(kls) / len(kls), total_recall / total_queries


def write_epoch_log(log_csv, history):
    """Write per-epoch metrics list of dicts to CSV."""
    if not log_csv or not history:
        return
    parent = os.path.dirname(log_csv)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = list(history[0].keys())
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train_kl(
    train_data,
    val_data,
    device,
    epochs=40,
    lr=3e-3,
    weight_decay=0.01,
    n_queries=256,
    n_heads=4,
    d_head=32,
    d_model=None,
    seed=SEED,
    save_path=None,
    metadata=None,
    trial=None,
    log_csv=None,
    verbose=True,
):
    """Train Indexer with KL divergence, selecting best epoch by validation recall@32."""
    seed_everything(seed)
    device = torch.device(device)
    if d_model is None:
        d_model = int(train_data[0][0].shape[1])
    model = Indexer(d_model=d_model, n_heads=n_heads, d_head=d_head).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = []
    best_recall = -1.0
    best_kl = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for idx in torch.randperm(len(train_data)).tolist():
            H_w, target, q = to_device_kl(*train_data[idx], device=device)
            pick = torch.randperm(len(q), device=device)[:n_queries]
            loss = kl_loss(model(H_w, q[pick]), target[pick])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        train_loss = sum(losses) / len(losses)
        val_kl, val_recall = evaluate_kl(model, val_data, device)
        row = {
            "epoch": epoch,
            "train_kl": train_loss,
            "val_kl": val_kl,
            "val_recall": val_recall,
        }
        history.append(row)
        if log_csv:
            write_epoch_log(log_csv, history)

        mark = ""
        if val_recall > best_recall:
            best_recall = val_recall
            best_kl = val_kl
            best_epoch = epoch
            mark = " *"
            if save_path:
                meta = dict(metadata or {})
                meta.update(
                    {
                        "loss": "kl",
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "n_heads": n_heads,
                        "d_head": d_head,
                        "epochs": epochs,
                        "best_epoch": best_epoch,
                        "val_recall": best_recall,
                        "val_kl": best_kl,
                        "seed": seed,
                    }
                )
                save_checkpoint(model, save_path, metadata=meta)

        if verbose:
            print(
                f"epoch {epoch:2d}/{epochs}  train KL {train_loss:.4f}  "
                f"val KL {val_kl:.4f}  val recall@32 {val_recall:.4f}{mark}",
                flush=True,
            )

        if trial is not None:
            import optuna

            trial.report(val_recall, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return {
        "model": model,
        "history": history,
        "best_recall": best_recall,
        "best_kl": best_kl,
        "best_epoch": best_epoch,
    }
