"""Binary cross-entropy (BCE) training and evaluation for the neural indexer."""

import torch
import torch.nn.functional as F

from indexer.model import Indexer, save_checkpoint
from indexer.train import seed_everything, write_epoch_log
from shared.config import K, SEED
from shared.metrics import causal_mask, recall_at_k


def top_k_binary_labels(rows, queries, k=K):
    """Return binary top-k labels (Q, T) and boolean causal mask (Q, T).

    Keys j <= q in Qwen's top-k (using the exact masking and topk tie-handling
    of shared/metrics.py) get 1.0; all other keys j <= q get 0.0.
    Keys j > q have mask == False and must be excluded from the loss.
    """
    mask = causal_mask(queries, rows.shape[1])
    qwen_top = rows.masked_fill(~mask, -1.0).topk(k, dim=1).indices
    labels = torch.zeros_like(mask, dtype=torch.float32)
    labels.scatter_(1, qwen_top, 1.0)
    return labels, mask


def compute_neg_pos_ratio(train_data, k=K):
    """Compute exact (negative / positive) ratio across all valid pairs in train_data."""
    total_valid = 0
    total_pos = 0
    for _H_w, _rows, q in train_data:
        valid_counts = (q.long() + 1).sum().item()
        total_valid += int(valid_counts)
        total_pos += int(len(q) * k)
    total_neg = total_valid - total_pos
    return total_neg / total_pos


def bce_loss_all_keys(scores, labels, mask, pos_weight=1.0):
    """BCEWithLogitsLoss over all causal keys (j <= q) with optional pos_weight."""
    pw = torch.tensor(float(pos_weight), dtype=scores.dtype, device=scores.device)
    return F.binary_cross_entropy_with_logits(scores[mask], labels[mask], pos_weight=pw)


def bce_loss_neg_sampling(scores, labels, mask, neg_per_pos=5, k=K, generator=None):
    """BCEWithLogitsLoss on all k positives and up to neg_per_pos*k random earlier negatives."""
    n_neg = neg_per_pos * k
    is_pos = labels.bool()
    r = torch.rand(mask.shape, generator=generator).to(mask.device)
    r = r.masked_fill(~mask | is_pos, -1.0)
    vals, neg_idx = r.topk(n_neg, dim=1)
    valid_neg = vals >= 0

    sel = is_pos.clone()
    row_idx = torch.arange(mask.shape[0], device=mask.device)[:, None].expand_as(neg_idx)
    sel[row_idx[valid_neg], neg_idx[valid_neg]] = True
    return F.binary_cross_entropy_with_logits(scores[sel], labels[sel])


@torch.no_grad()
def evaluate_bce(model, val_data, device, k=K):
    """Evaluate BCE indexer on validation: unweighted valid-pair BCE and recall@32."""
    model.eval()
    losses = []
    total_recall = 0.0
    total_queries = 0
    for H_w, rows, q in val_data:
        H_dev = H_w.to(device=device, dtype=torch.float32)
        rows_dev = rows.to(device=device, dtype=torch.float32)
        q_dev = q.to(device=device, dtype=torch.long)
        scores = model(H_dev, q_dev)
        labels, mask = top_k_binary_labels(rows_dev, q_dev, k=k)
        losses.append(F.binary_cross_entropy_with_logits(scores[mask], labels[mask]).item())
        rec = recall_at_k(rows_dev, q_dev, scores, k=k)
        total_recall += rec.sum().item()
        total_queries += rec.numel()
    return sum(losses) / len(losses), total_recall / total_queries


def is_collapsed(history, window=5, tol=1e-4):
    """Return True if validation recall stayed essentially constant for `window` consecutive epochs."""
    if len(history) < window:
        return False
    recalls = [h["val_recall"] for h in history]
    for i in range(len(recalls) - window + 1):
        chunk = recalls[i : i + window]
        if max(chunk) - min(chunk) <= tol:
            if max(recalls) - max(chunk) <= 0.01:
                return True
    return False


def train_bce(
    train_data,
    val_data,
    device,
    variant="v1_pos_weight",
    pos_weight=1.0,
    neg_per_pos=5,
    epochs=20,
    lr=3e-3,
    weight_decay=0.01,
    n_queries=256,
    n_heads=4,
    d_head=32,
    d_model=None,
    seed=SEED,
    save_path=None,
    metadata=None,
    log_csv=None,
    verbose=True,
):
    """Train Indexer with binary top-32 labels and BCEWithLogitsLoss."""
    if variant not in ("v1_pos_weight", "v2_neg_sampling"):
        raise ValueError(f"Unknown BCE variant: {variant}")

    seed_everything(seed)
    device = torch.device(device)
    if d_model is None:
        d_model = int(train_data[0][0].shape[1])
    model = Indexer(d_model=d_model, n_heads=n_heads, d_head=d_head).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    resolved_pos_weight = None
    if variant == "v1_pos_weight":
        if pos_weight == "auto":
            resolved_pos_weight = float(compute_neg_pos_ratio(train_data, k=K))
        else:
            resolved_pos_weight = float(pos_weight)

    neg_gen = torch.Generator(device="cpu").manual_seed(seed + 1000) if variant == "v2_neg_sampling" else None

    history = []
    best_recall = -1.0
    best_val_bce = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for idx in torch.randperm(len(train_data)).tolist():
            H_raw, rows_raw, q_raw = train_data[idx]
            H_dev = H_raw.to(device=device, dtype=torch.float32)
            rows_dev = rows_raw.to(device=device, dtype=torch.float32)
            q_dev = q_raw.to(device=device, dtype=torch.long)

            pick = torch.randperm(len(q_dev), device=device)[:n_queries]
            q_batch = q_dev[pick]
            rows_batch = rows_dev[pick]

            scores = model(H_dev, q_batch)
            labels, mask = top_k_binary_labels(rows_batch, q_batch, k=K)

            if variant == "v1_pos_weight":
                loss = bce_loss_all_keys(scores, labels, mask, pos_weight=resolved_pos_weight)
            else:
                loss = bce_loss_neg_sampling(
                    scores, labels, mask, neg_per_pos=neg_per_pos, k=K, generator=neg_gen
                )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        train_loss = sum(losses) / len(losses)
        val_bce, val_recall = evaluate_bce(model, val_data, device, k=K)
        history.append(
            {
                "epoch": epoch,
                "train_bce": train_loss,
                "val_bce": val_bce,
                "val_recall": val_recall,
            }
        )
        if log_csv:
            write_epoch_log(log_csv, history)

        mark = ""
        if val_recall > best_recall:
            best_recall = val_recall
            best_val_bce = val_bce
            best_epoch = epoch
            mark = " *"
            if save_path:
                meta = dict(metadata or {})
                meta.update(
                    {
                        "loss": "bce",
                        "variant": variant,
                        "pos_weight": resolved_pos_weight,
                        "neg_per_pos": neg_per_pos if variant == "v2_neg_sampling" else None,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "n_heads": n_heads,
                        "d_head": d_head,
                        "epochs": epochs,
                        "best_epoch": best_epoch,
                        "val_recall": best_recall,
                        "val_bce": best_val_bce,
                        "seed": seed,
                    }
                )
                save_checkpoint(model, save_path, metadata=meta)

        if verbose:
            print(
                f"epoch {epoch:2d}/{epochs}  train BCE {train_loss:.4f}  "
                f"val BCE {val_bce:.4f}  val recall@32 {val_recall:.4f}{mark}",
                flush=True,
            )

    return {
        "model": model,
        "history": history,
        "best_recall": best_recall,
        "best_val_bce": best_val_bce,
        "best_epoch": best_epoch,
        "pos_weight": resolved_pos_weight,
        "collapsed": is_collapsed(history),
    }
