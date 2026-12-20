"""score(H, query_positions) interface for trained neural indexers.

    from indexer.score import load_scorer
    scorer = load_scorer(layer=14, variant="kl")
    scores = scorer.score(d["H"][14], queries)        # (Q, 2048) float32 tensor
    recall = recall_at_k(d["A"][14][queries].float(), queries, scores)

Future keys (key > query) have score -inf, matching classical/score.py and
shared/metrics.recall_at_k.
"""

import os

import torch

from indexer.model import load_checkpoint

MODEL_DIR = os.path.join("models", "neural_indexer")


class IndexerScorer:
    """Wrapper around a trained Indexer exposing score(H, query_positions)."""

    def __init__(self, path, device="cpu", layer=None, variant=None):
        self.path = path
        self.device = torch.device(device)
        self.layer = layer
        self.variant = variant
        model, info = load_checkpoint(path, map_location="cpu")
        self.model = model.to(self.device).eval()
        self.config = info["config"]
        self.metadata = info["metadata"]

    @torch.no_grad()
    def score(self, H, query_positions):
        H_in = torch.as_tensor(H)
        out_device = H_in.device
        H_dev = H_in.to(device=self.device, dtype=torch.float32)
        q_dev = torch.as_tensor(query_positions, dtype=torch.long, device=self.device)
        scores = self.model(H_dev, q_dev)
        return scores.to(out_device)

    def __repr__(self):
        return (
            f"IndexerScorer(variant={self.variant}, layer={self.layer}, "
            f"config={self.config}, device={self.device})"
        )


def load_scorer(layer=None, variant="kl", model_dir=MODEL_DIR, path=None, device="cpu"):
    """Load an IndexerScorer from an explicit path or by (layer, variant)."""
    if path is None:
        if layer is None:
            raise ValueError("Provide either layer or path.")
        path = os.path.join(model_dir, f"indexer_{variant}_L{layer}.pt")
    return IndexerScorer(path, device=device, layer=layer, variant=variant)


def score(model_or_scorer, H, query_positions):
    """Compute (Q, T) key scores for an Indexer or IndexerScorer."""
    return model_or_scorer.score(H, query_positions)
