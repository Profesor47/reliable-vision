"""All experiments.

    python -m reliable.run --features features --out results --figures assets
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import methods as M
from . import plots
from .data import CLASSES, KNOWN, UNKNOWN, load_cifar10, load_features, splits

ALPHAS = (0.01, 0.05, 0.10)


def fit_models(f, y, x_pix, pool):
    strong = make_pipeline(StandardScaler(), LogisticRegression(C=0.005, max_iter=3000))
    strong.fit(f["train"][pool], y["train"][pool])
    weak = make_pipeline(StandardScaler(), PCA(200, random_state=0), LogisticRegression(C=1.0, max_iter=3000))
    weak.fit(x_pix[pool], y["train"][pool])
    return {"DINOv2 + logistic regression": strong, "Pixels + PCA + logistic regression": weak}


def conformal_trials(probs, y, alpha, trials, n_cal, seed=0):
    """Random calibration/evaluation splits of the held-out images."""
    k = probs.shape[1]
    rng = np.random.default_rng(seed)
    out = {"LAC": [], "APS": [], "Class-conditional LAC": []}
    for _ in range(trials):
        perm = rng.permutation(len(y))
        c, e = perm[:n_cal], perm[n_cal:]
        u_c, u_e = rng.random(len(c)), rng.random(len(e))
        q = M.conformal_quantile(M.lac_scores(probs[c], y[c]), alpha)
        out["LAC"].append(M.set_metrics(M.lac_sets(probs[e], q), y[e], k))
        q = M.conformal_quantile(M.aps_scores(probs[c], y[c], u_c), alpha)
        out["APS"].append(M.set_metrics(M.aps_sets(probs[e], q, u_e), y[e], k))
        qs = M.classwise_quantiles(M.lac_scores(probs[c], y[c]), y[c], alpha, k)
        out["Class-conditional LAC"].append(M.set_metrics((1 - probs[e]) <= qs[None, :], y[e], k))
    summary = {}
    for name, rows in out.items():
        s = {}
        for key in ("coverage", "size", "singleton", "empty", "worst_class_coverage"):
            v = np.array([r[key] for r in rows])
            s[key] = {"mean": float(v.mean()), "sd": float(v.std())}
        s["per_class_mean"] = np.mean([r["per_class"] for r in rows], 0).tolist()
        s["coverage_trials"] = [r["coverage"] for r in rows]
        summary[name] = s
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="assets")
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--n-cal", type=int, default=1000)
    a = ap.parse_args()
    out, figs = Path(a.out), Path(a.figures)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    f, y = load_features(a.features)
    (xtr, ytr), (xte, yte) = load_cifar10()
    assert np.array_equal(ytr, y["train"]) and np.array_equal(yte, y["test"])
    pix = lambda x: x.reshape(len(x), -1).astype(np.float32) / 255.0
    pool, temp, confpool = splits(y["train"])

    models = fit_models(f, y, pix(xtr), pool)
    print(f"models fitted ({time.time() - t0:.0f} s)", flush=True)
    inputs = {"DINOv2 + logistic regression": lambda idx, split: f[split][idx],
              "Pixels + PCA + logistic regression": lambda idx, split: pix((xtr if split == "train" else xte)[idx])}
    all_test = np.arange(len(yte))
    res = {"setup": {"pool": len(pool), "temperature_split": len(temp), "conformal_pool": len(confpool) + len(yte),
                     "trials": a.trials, "n_cal": a.n_cal}, "models": {}}
    held_probs = {}
    for name, model in models.items():
        get = inputs[name]
        lg = {"temp": model.decision_function(get(temp, "train")),
              "conf": model.decision_function(get(confpool, "train")),
              "test": model.decision_function(get(all_test, "test"))}
        T = M.fit_temperature(lg["temp"], y["train"][temp])
        p_raw, p_cal = softmax(lg["test"], 1), softmax(lg["test"] / T, 1)
        ece_raw, rel_raw = M.reliability(p_raw, yte)
        ece_cal, rel_cal = M.reliability(p_cal, yte)
        conf = p_cal.max(1)
        correct = p_cal.argmax(1) == yte
        cov, err = M.risk_coverage(conf, correct)
        r = {"accuracy": float(correct.mean()), "temperature": T,
             "nll_raw": M.nll(p_raw, yte), "nll_scaled": M.nll(p_cal, yte),
             "ece_raw": ece_raw, "ece_scaled": ece_cal, "reliability_raw": rel_raw, "reliability_scaled": rel_cal,
             "selective": {f"acc_at_{int(100 * c)}": M.accuracy_at_coverage(conf, correct, c)
                           for c in (1.0, 0.9, 0.8, 0.5)} | {"aurc": M.aurc(conf, correct)},
             "risk_coverage_curve": {"coverage": cov[99::100].tolist(), "error": err[99::100].tolist()}}
        # held-out pool for conformal: 4,000 validation images and the 10,000 test images
        probs = np.vstack([softmax(lg["conf"] / T, 1), p_cal])
        labels = np.r_[y["train"][confpool], yte]
        held_probs[name] = (probs, labels)
        r["conformal"] = {str(al): conformal_trials(probs, labels, al, a.trials, a.n_cal) for al in ALPHAS}
        res["models"][name] = r
        print(f"{name}: acc {r['accuracy']:.3f}  T {T:.2f}  ECE {ece_raw:.3f} -> {ece_cal:.3f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        for al in ALPHAS:
            for meth, s in r["conformal"][str(al)].items():
                print(f"   alpha {al}: {meth:22s} coverage {s['coverage']['mean']:.4f} +- {s['coverage']['sd']:.4f}  "
                      f"size {s['size']['mean']:.2f}  worst class {s['worst_class_coverage']['mean']:.3f}", flush=True)

    # ---- open set: a 6-class model that has never seen cats, deer, dogs or horses -------------
    known = np.isin(y["train"], KNOWN)
    remap = {c: i for i, c in enumerate(KNOWN)}
    tr = pool[known[pool]]
    ytr6 = np.array([remap[c] for c in y["train"][tr]])
    clf6 = make_pipeline(StandardScaler(), LogisticRegression(C=0.005, max_iter=3000)).fit(f["train"][tr], ytr6)
    tmp6 = temp[known[temp]]
    T6 = M.fit_temperature(clf6.decision_function(f["train"][tmp6]), np.array([remap[c] for c in y["train"][tmp6]]))
    id_test = np.flatnonzero(np.isin(yte, KNOWN))
    near = np.flatnonzero(np.isin(yte, UNKNOWN))
    groups = {"in-distribution (6 known classes)": f["test"][id_test], "near OOD (cat, deer, dog, horse)": f["test"][near]}
    if "mnist" in f:
        groups["far OOD (MNIST digits)"] = f["mnist"]
    scaler = clf6[0]
    maha = M.Mahalanobis().fit(scaler.transform(f["train"][tr]), ytr6)
    knn = M.KNNDistance(50).fit(f["train"][tr])
    scorers = {"Max softmax probability": lambda x: M.msp(clf6.decision_function(x) / T6),
               "Energy": lambda x: M.energy(clf6.decision_function(x)),
               "Mahalanobis": lambda x: maha.score(scaler.transform(x)),
               "k-NN distance": lambda x: knn.score(x)}
    names = list(groups)
    scores = {s: {g: fn(x) for g, x in groups.items()} for s, fn in scorers.items()}
    open_set = {"id_accuracy": float(np.mean(clf6.predict(f["test"][id_test]) ==
                                            np.array([remap[c] for c in yte[id_test]]))),
                "temperature": T6, "scores": {}}
    for s in scorers:
        open_set["scores"][s] = {g: M.ood_metrics(scores[s][names[0]], scores[s][g]) for g in names[1:]}
    # what a 95% conformal predictor does with images from classes it has never seen
    cal6 = confpool[known[confpool]]
    p_cal6 = softmax(clf6.decision_function(f["train"][cal6]) / T6, 1)
    q = M.conformal_quantile(M.lac_scores(p_cal6, np.array([remap[c] for c in y["train"][cal6]])), 0.05)
    open_set["conformal_alpha_0.05"] = {}
    for g, x in groups.items():
        size = M.lac_sets(softmax(clf6.decision_function(x) / T6, 1), q).sum(1)
        open_set["conformal_alpha_0.05"][g] = {"singleton": float((size == 1).mean()),
                                               "empty": float((size == 0).mean()),
                                               "mean_size": float(size.mean())}
    res["open_set"] = open_set
    for s, d in open_set["scores"].items():
        print(f"OOD {s:24s} " + "  ".join(f"{g.split(' (')[0]}: AUROC {m['auroc']:.3f} FPR95 {m['fpr_at_95_tpr']:.3f}"
                                         for g, m in d.items()), flush=True)
    print("conformal on OOD:", json.dumps(open_set["conformal_alpha_0.05"]), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))

    # ---- figures -------------------------------------------------------------------------------
    plots.reliability(res, figs / "reliability.png")
    plots.conformal(res, figs / "conformal.png", a.n_cal)
    plots.selective(res, figs / "selective.png")
    plots.ood(scores, names, figs / "ood.png")
    # example sets at 99% coverage (at 95% the DINOv2 model almost never needs two labels)
    strong = "DINOv2 + logistic regression"
    probs, labels = held_probs[strong]
    c = np.random.default_rng(0).permutation(len(labels))[:a.n_cal]
    q10 = M.conformal_quantile(M.lac_scores(probs[c], labels[c]), 0.01)
    sets10 = M.lac_sets(probs[len(confpool):], q10)
    q6 = M.conformal_quantile(M.lac_scores(p_cal6, np.array([remap[c] for c in y["train"][cal6]])), 0.01)
    near_sets = M.lac_sets(softmax(clf6.decision_function(f["test"][near]) / T6, 1), q6)
    plots.examples(xte, yte, sets10, near, near_sets, [CLASSES[c] for c in KNOWN], figs / "examples.png")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
