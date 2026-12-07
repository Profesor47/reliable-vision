import numpy as np
from scipy.special import softmax

from reliable import methods as M
from reliable.data import KNOWN, UNKNOWN, sample_per_class, splits


def _synthetic(n=4000, k=5, seed=0, sharp=2.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    logits = rng.normal(0, 1, (n, k))
    logits[np.arange(n), y] += sharp
    return logits, y


def test_splits_are_disjoint_and_balanced():
    y = np.repeat(np.arange(10), 5000)
    pool, temp, conf = splits(y)
    assert len(pool) == 45000 and len(temp) == 1000 and len(conf) == 4000
    assert not set(pool) & set(temp) and not set(pool) & set(conf) and not set(temp) & set(conf)
    assert np.all(np.bincount(y[np.r_[temp, conf]]) == 500)
    assert sorted(KNOWN + UNKNOWN) == list(range(10))


def test_sample_per_class_exact():
    y = np.repeat(np.arange(3), 20)
    idx = sample_per_class(y, 4, 0)
    assert np.all(np.bincount(y[idx]) == 4)


def test_temperature_recovers_scale():
    logits, y = _synthetic(sharp=3.0)
    t = M.fit_temperature(logits, y)
    assert abs(M.fit_temperature(logits * 3.0, y) / t - 3.0) < 0.05


def test_ece_zero_for_perfect_calibration():
    probs = np.tile([[1.0, 0.0]], (100, 1))
    ece, _ = M.reliability(probs, np.zeros(100, int))
    assert ece == 0.0


def test_conformal_quantile_and_infinite_case():
    s = np.arange(1, 101) / 100
    assert M.conformal_quantile(s, 0.1) == s[int(np.ceil(101 * 0.9)) - 1]
    assert M.conformal_quantile(s[:5], 0.05) == np.inf


def test_lac_aps_and_classwise_reach_coverage():
    logits, y = _synthetic(n=20000)
    p = softmax(logits, 1)
    rng = np.random.default_rng(1)
    c, e = np.arange(5000), np.arange(5000, 20000)
    for alpha in (0.05, 0.1):
        q = M.conformal_quantile(M.lac_scores(p[c], y[c]), alpha)
        assert M.set_metrics(M.lac_sets(p[e], q), y[e], 5)["coverage"] >= 1 - alpha - 0.01
        u_c, u_e = rng.random(len(c)), rng.random(len(e))
        q = M.conformal_quantile(M.aps_scores(p[c], y[c], u_c), alpha)
        assert M.set_metrics(M.aps_sets(p[e], q, u_e), y[e], 5)["coverage"] >= 1 - alpha - 0.01
        qs = M.classwise_quantiles(M.lac_scores(p[c], y[c]), y[c], alpha, 5)
        m = M.set_metrics((1 - p[e]) <= qs[None, :], y[e], 5)
        assert m["worst_class_coverage"] >= 1 - alpha - 0.02


def test_aps_sets_contain_the_score_rule():
    p = np.array([[0.6, 0.3, 0.1]])
    u = np.array([0.5])
    # cumulative mass before each class: 0, 0.6, 0.9; randomised scores: 0.3, 0.75, 0.95
    assert M.aps_sets(p, 0.8, u).tolist() == [[True, True, False]]
    assert np.isclose(M.aps_scores(p, np.array([1]), u)[0], 0.75)


def test_risk_coverage_and_aurc():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([True, True, False, True])
    cov, err = M.risk_coverage(conf, correct)
    assert np.allclose(err, [0, 0, 1 / 3, 1 / 4])
    assert M.accuracy_at_coverage(conf, correct, 0.5) == 1.0
    assert np.isclose(M.aurc(conf, correct), np.mean([0, 0, 1 / 3, 1 / 4]))


def test_ood_scores_separate_shifted_data():
    rng = np.random.default_rng(0)
    x_id = rng.normal(0, 1, (500, 8))
    y_id = (x_id[:, 0] > 0).astype(int)
    x_ood = rng.normal(4, 1, (300, 8))
    maha = M.Mahalanobis().fit(x_id, y_id)
    assert M.ood_metrics(maha.score(x_id), maha.score(x_ood))["auroc"] > 0.95
    knn = M.KNNDistance(10).fit(x_id + 5)
    assert M.ood_metrics(knn.score(x_id + 5), knn.score(-x_ood))["auroc"] > 0.95
