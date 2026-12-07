"""Calibration, conformal prediction, selective classification and out-of-distribution scores.

Everything here works on arrays of class probabilities or features, so it applies to any classifier.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.metrics import roc_auc_score


# ---- calibration ---------------------------------------------------------------------------
def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar that minimises the negative log-likelihood."""
    nll = lambda t: -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))))


def reliability(probs: np.ndarray, y: np.ndarray, bins: int = 15):
    """Expected calibration error with equal-width confidence bins, and the per-bin values."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = pred == y
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            rows.append({"lo": edges[b], "hi": edges[b + 1], "n": int(m.sum()),
                         "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return float(ece), rows


# ---- conformal prediction ------------------------------------------------------------------
def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest calibration score; infinite if n is too small."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.inf) if k > n else float(np.sort(scores)[k - 1])


def lac_scores(probs, y):
    """Least ambiguous set-valued classifier (Sadinle et al., 2019): score = 1 - p(true class)."""
    return 1.0 - probs[np.arange(len(y)), y]


def lac_sets(probs, q):
    return (1.0 - probs) <= q


def aps_scores(probs, y, u):
    """Adaptive prediction sets (Romano et al., 2020), randomised: the probability mass of classes
    ranked above the true one plus a uniform share of the true class's own probability."""
    order = np.argsort(-probs, 1)
    sp = np.take_along_axis(probs, order, 1)
    cum = np.cumsum(sp, 1)
    rank = np.argmax(order == y[:, None], 1)
    rows = np.arange(len(y))
    return cum[rows, rank] - sp[rows, rank] + u * sp[rows, rank]


def aps_sets(probs, q, u):
    order = np.argsort(-probs, 1)
    sp = np.take_along_axis(probs, order, 1)
    before = np.cumsum(sp, 1) - sp
    keep_sorted = before + u[:, None] * sp <= q
    sets = np.zeros_like(probs, dtype=bool)
    np.put_along_axis(sets, order, keep_sorted, 1)
    return sets


def classwise_quantiles(scores, y, alpha, k):
    """Mondrian (class-conditional) conformal: one quantile per class, so coverage holds within
    every class rather than only on average (Vovk et al., 2005)."""
    return np.array([conformal_quantile(scores[y == c], alpha) for c in range(k)])


def set_metrics(sets: np.ndarray, y: np.ndarray, k: int) -> dict:
    cover = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    per_class = np.array([cover[y == c].mean() for c in range(k)])
    return {"coverage": float(cover.mean()), "size": float(size.mean()), "singleton": float((size == 1).mean()),
            "empty": float((size == 0).mean()), "worst_class_coverage": float(per_class.min()),
            "per_class": per_class.tolist()}


# ---- selective classification --------------------------------------------------------------
def risk_coverage(confidence: np.ndarray, correct: np.ndarray):
    """Error rate among the most confident fraction of inputs, for every fraction."""
    order = np.argsort(-confidence, kind="stable")
    err = np.cumsum(~correct[order]) / np.arange(1, len(order) + 1)
    cov = np.arange(1, len(order) + 1) / len(order)
    return cov, err


def accuracy_at_coverage(confidence, correct, c: float) -> float:
    cov, err = risk_coverage(confidence, correct)
    return float(1 - err[int(np.ceil(c * len(cov))) - 1])


def aurc(confidence, correct) -> float:
    """Area under the risk-coverage curve (Geifman et al., 2019): lower is better."""
    _, err = risk_coverage(confidence, correct)
    return float(err.mean())


# ---- out-of-distribution scores (higher = more in-distribution) ----------------------------
def msp(logits):
    """Maximum softmax probability (Hendrycks and Gimpel, 2017)."""
    return softmax(logits, 1).max(1)


def energy(logits):
    """Negative free energy, logsumexp of the logits (Liu et al., 2020)."""
    return logsumexp(logits, 1)


class Mahalanobis:
    """Class means with one shared covariance, scored by the distance to the nearest mean
    (Lee et al., 2018), computed on the same standardised features the classifier sees."""

    def fit(self, x, y):
        self.classes = np.unique(y)
        self.mu = np.stack([x[y == c].mean(0) for c in self.classes])
        xc = x - self.mu[np.searchsorted(self.classes, y)]
        cov = xc.T @ xc / len(x) + 1e-3 * np.eye(x.shape[1])
        self.prec = np.linalg.inv(cov)
        return self

    def score(self, x):
        d = np.stack([np.einsum("ij,jk,ik->i", x - m, self.prec, x - m) for m in self.mu], 1)
        return -d.min(1)


class KNNDistance:
    """Negative cosine distance to the k-th nearest training feature (Sun et al., 2022)."""

    def __init__(self, k: int = 50):
        self.k = k

    def fit(self, x):
        self.bank = x / np.linalg.norm(x, axis=1, keepdims=True)
        return self

    def score(self, x, chunk: int = 2000):
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        out = []
        for i in range(0, len(x), chunk):
            sim = x[i:i + chunk] @ self.bank.T
            out.append(-(1 - np.partition(sim, -self.k, axis=1)[:, -self.k]))
        return np.concatenate(out)


def ood_metrics(score_id: np.ndarray, score_ood: np.ndarray) -> dict:
    """AUROC (in-distribution as the positive class) and the false-positive rate on OOD inputs
    at the threshold that keeps 95% of in-distribution inputs."""
    labels = np.r_[np.ones(len(score_id)), np.zeros(len(score_ood))]
    thr = np.quantile(score_id, 0.05)
    return {"auroc": float(roc_auc_score(labels, np.r_[score_id, score_ood])),
            "fpr_at_95_tpr": float(np.mean(score_ood >= thr))}
