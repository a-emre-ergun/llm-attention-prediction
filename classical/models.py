"""The three classical models, their hyperparameter grids, and how a fitted model scores pairs.

Logistic regression and linear SVM are scikit-learn Pipelines (StandardScaler + model), so the
scaler is fitted on the training rows only and is saved together with the model.
Random forest needs no scaling.
"""

import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from shared.config import SEED

def get_n_jobs(n_jobs=None):
    """Return configured CPU core count from argument, CLASSICAL_N_JOBS env var, or cores - 1."""
    if n_jobs is not None:
        return max(1, int(n_jobs))
    env_val = os.environ.get("CLASSICAL_N_JOBS")
    if env_val is not None and env_val.strip():
        return max(1, int(env_val))
    return max(1, (os.cpu_count() or 2) - 1)


DEFAULT_N_JOBS = get_n_jobs()

GRIDS = {
    "logreg": [{"C": C, "class_weight": cw}
               for C in [0.001, 0.01, 0.1, 1, 10] for cw in [None, "balanced"]],
    "svm": [{"C": C, "class_weight": cw}
            for C in [0.001, 0.01, 0.1, 1] for cw in [None, "balanced"]],
    "rf": [{"n_estimators": n, "max_depth": d, "min_samples_leaf": 20}
           for n in [100, 300] for d in [8, 16, None]],
}

# Memory-safe subset of the wider RF search for ~4 GB free RAM and <=100 MB saved models:
# excludes min_samples_leaf=5 with max_depth=None or n_estimators=500 (which grow ~4-7x
# more nodes and risk OOM/oversized models) and keeps 500-tree runs bounded in depth.
WIDER_RF_GRID = (
    [
        {"n_estimators": 300, "max_depth": d, "min_samples_leaf": 5, "max_features": "sqrt"}
        for d in [16, 24]
    ]
    + [
        {"n_estimators": 300, "max_depth": d, "min_samples_leaf": leaf, "max_features": mf}
        for d in [16, 24, None]
        for leaf in [20, 50]
        for mf in ["sqrt", None]
    ]
    + [
        {"n_estimators": 500, "max_depth": d, "min_samples_leaf": leaf, "max_features": "sqrt"}
        for d in [16, 24]
        for leaf in [20, 50]
    ]
)

# Each forest tree is fit on a bootstrap sample of 25% of the ~900k training rows.
# This keeps training time and model files manageable; set to None to use full-size samples.
RF_MAX_SAMPLES = 0.25


def make_model(name, params, n_jobs=None):
    if name == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=params["C"], class_weight=params["class_weight"],
                                                max_iter=2000, random_state=SEED))
    if name == "svm":
        # LinearSVC (liblinear) with dual=False: fast when there are far more rows than features.
        return make_pipeline(StandardScaler(),
                             LinearSVC(C=params["C"], class_weight=params["class_weight"],
                                       dual=False, max_iter=5000, random_state=SEED))
    if name == "rf":
        jobs = get_n_jobs(n_jobs)
        return RandomForestClassifier(n_estimators=params["n_estimators"],
                                      max_depth=params["max_depth"],
                                      min_samples_leaf=params["min_samples_leaf"],
                                      max_features=params.get("max_features", "sqrt"),
                                      max_samples=RF_MAX_SAMPLES,
                                      class_weight="balanced_subsample",
                                      n_jobs=jobs, random_state=SEED)
    raise ValueError(f"unknown model {name}")


def model_scores(model, X):
    """One score per row of X; higher = more likely in Qwen's top-32.

    logreg / svm: decision_function. rf: probability of class 1.
    A tiny tie-breaker prefers the closer key when two scores are exactly equal
    (forest probabilities have many ties). Column 0 is always log_distance.
    """
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
    else:
        s = model.predict_proba(X)[:, 1]
    return np.asarray(s, dtype=np.float64) - 1e-7 * X[:, 0]
