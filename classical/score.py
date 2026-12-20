"""score(H, query_positions) for the selected classical models.

    from classical.score import load_scorer
    scorer = load_scorer("rf", layer=14, feature_set="all")
    scores = scorer.score(d["H"][14], queries)        # (Q, 2048) float tensor
    recall = recall_at_k(d["A"][14][queries].float(), queries, scores)

scores[i, key] is the model's score for that key of query i (higher = more likely in Qwen's top-32);
future keys (key > query) are -inf, the same convention as the neural indexer, so the output can be
passed straight to shared/metrics.recall_at_k.
"""

import os

import joblib
import torch

from classical.features import FEATURE_SETS, scores_to_matrix, valid_pair_features
from classical.models import GRIDS, model_scores
from shared.config import LAYERS

MODEL_DIR = os.path.join("models", "classical")


class ClassicalScorer:
    def __init__(self, path):
        saved = joblib.load(path)
        self.model = saved["model"]
        self.columns = saved["columns"]
        self.layer = saved["layer"]
        self.feature_set = saved["feature_set"]
        self.model_name = saved["model_name"]
        self.params = saved["params"]

    @torch.no_grad()
    def score(self, H, query_positions):
        queries = torch.as_tensor(query_positions, dtype=torch.long)
        X, mask = valid_pair_features(torch.as_tensor(H).cpu(), queries)
        X = X.numpy()[:, self.columns]
        return scores_to_matrix(model_scores(self.model, X), mask)

    def __repr__(self):
        return f"ClassicalScorer({self.model_name}, layer={self.layer}, features={self.feature_set})"


def load_scorer(model_name=None, layer=None, feature_set="all", model_dir=MODEL_DIR, path=None, prefix=""):
    if path is None:
        path = os.path.join(model_dir, f"{prefix}L{layer}_{feature_set}_{model_name}.joblib")
    return ClassicalScorer(path)


def load_all_scorers(model_dir=MODEL_DIR, feature_sets=("pos", "all")):
    """All 18 baseline selected models, keyed by (model, layer, feature_set)."""
    return {(name, L, fs): load_scorer(name, L, fs, model_dir)
            for name in GRIDS for L in LAYERS for fs in feature_sets}
