"""Figures for the midterm deck (light background, deck palette)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
TEAL, ORANGE, GREY, INK, CYAN = "#16414C", "#E0611A", "#8A9A9D", "#10323B", "#2E7F7C"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#9FB2B0",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})


def learning_curve(tag="sac_s0"):
    df = pd.read_csv(os.path.join(R, tag, "episodes.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    w = 15
    for a, col, lab in ((ax[0], "return_paper", "episode return (paper's reward)"),
                        (ax[1], "final_coverage", "coverage after 12 views")):
        a.plot(df["timesteps"], df[col], color=GREY, alpha=0.35, lw=1, label="per episode")
        a.plot(df["timesteps"], df[col].rolling(w, min_periods=1).mean(), color=TEAL, lw=2.6, label=f"moving avg ({w} ep)")
        a.axvline(240, color=ORANGE, ls="--", lw=1.5)
        a.text(250, a.get_ylim()[0] + 0.04 * (a.get_ylim()[1] - a.get_ylim()[0]), "learning starts", color=ORANGE, fontsize=11)
        a.set_xlabel("environment steps (= views rendered)")
        a.set_ylabel(lab)
        a.legend(frameon=False, loc="lower right", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig_learning_curve.png"), dpi=200)


def coverage_curves(files=("eval_all.json", "eval_stoch.json")):
    res = {}
    for f in files:
        p = os.path.join(R, f)
        if os.path.exists(p):
            res.update(json.load(open(p)))
    fig, ax = plt.subplots(figsize=(8.2, 5))
    style = {"sac_stoch": (ORANGE, "SAC, stochastic policy"), "sac": ("#B9C6C4", "SAC, deterministic (collapsed)"), "orbit": (TEAL, "fixed orbit (VPT-style)"), "random": (GREY, "random views")}
    rows = []
    for m in ("random", "orbit", "sac", "sac_stoch"):
        if m not in res:
            continue
        c = np.array(res[m]["curves"]) * 100
        x = np.arange(c.shape[1])
        mu, sd = c.mean(0), c.std(0)
        ax.plot(x, mu, color=style[m][0], lw=2.8, marker="o", ms=4, label=style[m][1])
        ax.fill_between(x, mu - sd, mu + sd, color=style[m][0], alpha=0.12)
        rows.append((m, mu[3], mu[6], mu[-1], np.mean(res[m]["returns"])))
    ax.axhline(100, color=INK, ls=":", lw=1.2)
    ax.text(0.2, 101.2, "289-view hemisphere scan (VPT) = 100%", fontsize=10.5, color=INK)
    ax.set_xlabel("views after the start view")
    ax.set_ylabel("observable surface covered (%)")
    ax.set_ylim(30, 106)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig_coverage_curves.png"), dpi=200)
    for r in rows:
        print(f"{r[0]:7s} cov@3 {r[1]:.1f}  cov@6 {r[2]:.1f}  cov@12 {r[3]:.1f}  paper_return {r[4]:.1f}")
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("lc", "all"):
        learning_curve()
    if what in ("cov", "all"):
        coverage_curves()
