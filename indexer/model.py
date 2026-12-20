"""Neural indexer architecture and checkpoint helpers."""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

N_BUCKETS = 12


def distance_bucket(distance):
    """Map non-negative token distances to 12 log2 buckets."""
    return torch.log2(distance.clamp(min=0).float() + 1).floor().long()


class Indexer(nn.Module):
    """Lightning-style attention indexer operating on layer hidden states."""

    def __init__(self, d_model=1024, n_heads=4, d_head=32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.w_proj = nn.Linear(d_model, n_heads)
        self.dist_bias = nn.Parameter(torch.zeros(N_BUCKETS))
        self.first_bias = nn.Parameter(torch.zeros(()))

    @property
    def config(self):
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_head": self.d_head,
        }

    def forward(self, H, queries):
        T, Q = H.shape[0], queries.shape[0]
        x = self.norm(H)
        xq = x[queries]

        q = self.q_proj(xq).view(Q, self.n_heads, self.d_head)
        k = self.k_proj(x)
        dots = torch.einsum("qhd,td->qht", q, k) / math.sqrt(self.d_head)
        w = self.w_proj(xq)
        scores = (w[:, :, None] * F.relu(dots)).sum(dim=1)

        keys = torch.arange(T, device=H.device)
        distance = queries[:, None] - keys[None, :]
        scores = scores + self.dist_bias[distance_bucket(distance)]
        scores[:, 0] = scores[:, 0] + self.first_bias
        return scores.masked_fill(distance < 0, float("-inf"))

    @torch.no_grad()
    def score(self, H, query_positions):
        """Return (Q, T) float32 scores for all keys, with -inf for future keys."""
        param_device = self.norm.weight.device
        H_in = torch.as_tensor(H)
        out_device = H_in.device
        H_dev = H_in.to(device=param_device, dtype=torch.float32)
        q_dev = torch.as_tensor(query_positions, dtype=torch.long, device=param_device)
        was_training = self.training
        self.eval()
        try:
            scores = self.forward(H_dev, q_dev)
        finally:
            if was_training:
                self.train()
        return scores.to(out_device)


def infer_indexer_config(state_dict):
    """Infer (d_model, n_heads, d_head) from a raw Indexer state_dict."""
    return {
        "d_model": int(state_dict["norm.weight"].shape[0]),
        "n_heads": int(state_dict["w_proj.weight"].shape[0]),
        "d_head": int(state_dict["k_proj.weight"].shape[0]),
    }


def _plain_meta(obj):
    """Convert metadata recursively to plain Python types safe for torch.load(weights_only=True)."""
    if obj is None or type(obj) in (bool, int, float, str):
        return obj
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, str):
        return str.__str__(obj)
    if isinstance(obj, dict):
        return {str(k): _plain_meta(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain_meta(v) for v in obj]
    return str(obj)


def save_checkpoint(model, path, metadata=None):
    """Save an Indexer checkpoint as a dict containing config and state_dict."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "config": _plain_meta(dict(model.config)),
        "state_dict": model.state_dict(),
    }
    if metadata is not None:
        payload["metadata"] = _plain_meta(dict(metadata))
    torch.save(payload, path)


def load_checkpoint(path, map_location="cpu"):
    """Load either a dict checkpoint ({config, state_dict, ...}) or a raw state_dict."""
    raw = torch.load(path, map_location=map_location)
    if isinstance(raw, dict) and "state_dict" in raw:
        state_dict = raw["state_dict"]
        config = dict(raw.get("config") or infer_indexer_config(state_dict))
        metadata = raw.get("metadata")
    else:
        state_dict = raw
        config = infer_indexer_config(state_dict)
        metadata = None

    model = Indexer(**config)
    model.load_state_dict(state_dict)
    model.eval()
    return model, {"config": config, "metadata": metadata}
