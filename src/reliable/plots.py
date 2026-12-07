"""Figures for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta, gaussian_kde

from .data import CLASSES

SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
STRONG, WEAK = "DINOv2 + logistic regression", "Pixels + PCA + logistic regression"


def _style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)


def reliability(res, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    for ax, name in zip(axes, (STRONG, WEAK)):
        r = res["models"][name]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        for key, col, lab in (("reliability_raw", SERIES[1], f"as trained (ECE {100 * r['ece_raw']:.1f}%)"),
                              ("reliability_scaled", SERIES[0],
                               f"temperature {r['temperature']:.2f} (ECE {100 * r['ece_scaled']:.1f}%)")):
            rows = [b for b in r[key] if b["n"] >= 20]
            ax.plot([b["confidence"] for b in rows], [b["accuracy"] for b in rows], "-o", color=col, lw=2, ms=5,
                    label=lab)
        ax.set_title(f"{name}\naccuracy {100 * r['accuracy']:.1f}%", fontsize=10, color=INK)
        ax.set_xlabel("confidence (top-class probability)", color=INK2, fontsize=9)
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.01)
        ax.set_aspect("equal")
        _style(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    axes[0].set_ylabel("accuracy", color=INK2, fontsize=9)
    fig.suptitle("Reliability on the 10,000 test images (bins with at least 20 images)", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def conformal(res, out: Path, n_cal: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1, 1.5]})
    alpha = 0.05
    ax = axes[0]
    cov = np.array(res["models"][STRONG]["conformal"][str(alpha)]["LAC"]["coverage_trials"])
    ax.hist(cov, bins=30, density=True, color=SERIES[0], alpha=0.85, edgecolor="white", lw=0.8,
            label=f"{len(cov)} random calibration sets")
    l = int(np.floor((n_cal + 1) * alpha))
    xs = np.linspace(cov.min() - 0.01, cov.max() + 0.01, 300)
    ax.plot(xs, beta.pdf(xs, n_cal + 1 - l, l), color=INK, lw=1.8, label="theory: Beta(n + 1 - l, l)")
    ax.axvline(1 - alpha, color=SERIES[1], lw=1.5, ls="--", label="target 95%")
    ax.set_xlabel("coverage on the remaining held-out images", color=INK2, fontsize=9)
    ax.set_yticks([])
    ax.set_title(f"LAC on DINOv2, n = {n_cal:,} calibration images", fontsize=10, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)

    ax = axes[1]
    c = res["models"][WEAK]["conformal"][str(alpha)]
    x = np.arange(10)
    for i, (meth, col) in enumerate((("LAC", SERIES[0]), ("Class-conditional LAC", SERIES[2]))):
        ax.bar(x + (i - 0.5) * 0.38, np.array(c[meth]["per_class_mean"]) * 100, 0.36, color=col,
               label=f"{meth} (mean set size {c[meth]['size']['mean']:.1f})")
    ax.axhline(95, color=SERIES[1], lw=1.5, ls="--")
    ax.set_xticks(x, CLASSES, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(80, 103)
    ax.set_ylabel("coverage within the class (%)", color=INK2, fontsize=9)
    ax.set_title("Pixel model: the average guarantee hides weak classes", fontsize=10, color=INK)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def selective(res, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for (name, col) in ((STRONG, SERIES[0]), (WEAK, SERIES[1])):
        rc = res["models"][name]["risk_coverage_curve"]
        ax.plot(np.array(rc["coverage"]) * 100, (1 - np.array(rc["error"])) * 100, color=col, lw=2, label=name)
    ax.set_xlabel("share of test images the model answers (most confident first, %)", color=INK2, fontsize=9)
    ax.set_ylabel("accuracy on the answered images (%)", color=INK2, fontsize=9)
    ax.set_ylim(0, 101)
    ax.set_xlim(0, 100)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    ax.set_title("Selective classification: abstaining on the least confident images", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def ood(scores, names, out: Path) -> None:
    show = ["Max softmax probability", "k-NN distance"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
    for ax, s in zip(axes, show):
        allv = np.concatenate([scores[s][g] for g in names])
        lo, hi = np.quantile(allv, [0.002, 0.998])
        xs = np.linspace(lo, hi, 400)
        for g, col in zip(names, SERIES):
            v = np.clip(scores[s][g], lo, hi)
            ax.fill_between(xs, gaussian_kde(v, 0.08)(xs), color=col, alpha=0.25, lw=0)
            ax.plot(xs, gaussian_kde(v, 0.08)(xs), color=col, lw=1.8, label=g)
        ax.set_yticks([])
        ax.set_xlabel(("top-class probability" if s.startswith("Max") else "minus cosine distance to the 50th nearest "
                       "training image") + "  (higher = looks familiar)", color=INK2, fontsize=8.5)
        ax.set_title(s, fontsize=10, color=INK)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.suptitle("Open set: a classifier trained on 6 classes meets images from classes it has never seen",
                 fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def examples(xte, yte, sets, near_idx, near_sets, known_names, out: Path, n: int = 6) -> None:
    size = sets.sum(1)
    single = np.flatnonzero(size == 1)[:n]
    multi = np.flatnonzero(size >= 2)[:n]
    rows = [("one label", single, sets, CLASSES), ("several labels", multi, sets, CLASSES),
            ("unseen class", near_idx[:n], near_sets, known_names)]
    fig, axes = plt.subplots(3, n, figsize=(1.75 * n, 6.6))
    for r, (title, idx, S, names) in enumerate(rows):
        for c in range(n):
            ax = axes[r, c]
            i = idx[c]
            pos = i if S is sets else c
            ax.imshow(xte[i])
            labs = [names[k] for k in np.flatnonzero(S[pos])]
            txt = "{" + ", ".join(labs) + "}" if labs else "{ } (empty)"
            ax.set_title(f"true: {CLASSES[yte[i]]}\n{txt}", fontsize=6.8, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#bdbdbd")
        axes[r, 0].set_ylabel(title, fontsize=9, color=INK)
    fig.suptitle("99% prediction sets (DINOv2 model): the first test images of each kind, in test-set order", fontsize=10,
                 color=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
