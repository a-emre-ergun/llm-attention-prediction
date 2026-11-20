import torch

from shared.config import K


def causal_mask(queries, T):
    keys = torch.arange(T, device=queries.device)
    return keys[None, :] <= queries[:, None]


def recall_at_k(rows, queries, scores, k=K):
    """rows: Qwen's attention rows for the queries, (Q, T). scores: a model's scores, (Q, T)."""
    mask = causal_mask(queries, rows.shape[1])
    qwen_top = rows.masked_fill(~mask, -1.0).topk(k, dim=1).indices
    model_top = scores.masked_fill(~mask, float("-inf")).topk(k, dim=1).indices
    in_qwen = torch.zeros_like(mask).scatter_(1, qwen_top, True)
    in_model = torch.zeros_like(mask).scatter_(1, model_top, True)
    return (in_qwen & in_model).sum(dim=1).float() / k


def nearest_k_scores(H, queries):
    keys = torch.arange(H.shape[0], device=queries.device)
    return -(queries[:, None] - keys[None, :]).float()