"""Hand-designed features of (query, key) pairs, computed with PyTorch matrix operations.

    0 log_distance  log(query - key + 1)
    1 rel_key_pos   key / 2048
    2 is_first      1 if key == 0 else 0
    3 cos_sim       cosine similarity of H[query] and H[key]
    4 key_norm      L2 norm of H[key]
    5 log_key_norm  log(max(L2 norm of H[key], 1e-6))

0-2 are positional, 3-5 come from the hidden states of the layer being studied.
The same code builds the training tables, the validation features and the features inside score().
"""

import torch

from shared.config import WINDOW
from shared.metrics import causal_mask

FEATURE_NAMES = ["log_distance", "rel_key_pos", "is_first", "cos_sim", "key_norm", "log_key_norm"]
FEATURE_SETS = {
    "pos": [0, 1, 2],
    "all": [0, 1, 2, 3, 4],
    "all_lognorm": [0, 1, 2, 3, 5],
}


def pair_features(H, queries):
    """Features of every (query, key) pair of one window.

    H: (T, d) hidden states, queries: (Q,) long tensor on the same device.
    Returns a (Q, T, 6) float32 tensor on H's device. Future keys (key > query) are included;
    drop them with causal_mask(queries, T).
    """
    H = H.float()
    T = H.shape[0]
    Q = queries.shape[0]
    norms = H.norm(dim=1)                                   # (T,)
    H_unit = H / norms.clamp(min=1e-6)[:, None]
    cos = H_unit[queries] @ H_unit.T                        # (Q, T): one matrix product for all pairs

    keys = torch.arange(T, device=H.device)
    distance = (queries[:, None] - keys[None, :]).float()   # (Q, T)

    F = torch.empty(Q, T, 6, device=H.device)
    F[..., 0] = torch.log(distance.clamp(min=0) + 1)
    F[..., 1] = (keys.float() / WINDOW)[None, :]
    F[..., 2] = (keys == 0).float()[None, :]
    F[..., 3] = cos
    F[..., 4] = norms[None, :]
    F[..., 5] = torch.log(norms.clamp(min=1e-6))[None, :]
    return F


def valid_pair_features(H, queries):
    """Features of every valid pair (key <= query), flattened row by row.

    Returns (X, mask): X is (n_valid, 6), mask is the (Q, T) boolean causal mask.
    X[i] belongs to the i-th True entry of mask in row-major order, so scores computed on X
    can be put back into a (Q, T) matrix with scores_to_matrix().
    """
    F = pair_features(H, queries)
    mask = causal_mask(queries, H.shape[0])
    return F[mask], mask


def scores_to_matrix(flat_scores, mask):
    """Inverse of the flattening above: a (Q, T) score matrix with -inf for future keys."""
    full = torch.full(mask.shape, float("-inf"), dtype=torch.float32, device=mask.device)
    full[mask] = torch.as_tensor(flat_scores, dtype=torch.float32, device=mask.device)
    return full


def check_is_first():
    """is_first must be 1 exactly for key 0. Raises AssertionError otherwise."""
    g = torch.Generator().manual_seed(0)
    H = torch.randn(WINDOW, 16, generator=g)
    queries = torch.tensor([64, 500, 2047])
    F = pair_features(H, queries)
    expected = torch.zeros(WINDOW)
    expected[0] = 1
    assert torch.equal(F[:, :, 2], expected.expand(3, WINDOW)), "is_first is not 1 exactly at key 0"
    assert torch.equal(F[:, 0, 1], torch.zeros(3)), "key / 2048 is not 0 at key 0"
    assert (F[:, 1:, 1] > 0).all(), "key / 2048 is 0 somewhere other than key 0"
    return True
