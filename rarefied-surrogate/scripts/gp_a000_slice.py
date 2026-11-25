#!/usr/bin/env python3
"""Plot a 1D slice through the trained a000 GP: the predictive mean and 95 % band against Re, with the other
11 inputs held fixed. Reads the model saved by scripts/gp_a000.py.

    source env_gp.sh
    srun -p cfarhat -N 1 -c 4 --mem=16G -t 00:15:00 python3 scripts/gp_a000_slice.py

Left: the other inputs at their training medians, with the training stations in grey (each grey point has its
own values of the other 11 inputs, so it does not lie on the slice). Right: the same slice at the 10th, 50th and
90th percentile of n_w/n_inf, the input with the shortest length scale.
"""

import argparse
import os
import sys

import numpy as np
import torch
import gpytorch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gp_a000 as G  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]   # first three categorical slots (blue, orange, aqua)


def load_model(path):
    s = torch.load(path, weights_only=False)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = G.ExactGPModel(s["train_x"], s["train_y"], likelihood)
    model.load_state_dict(s["model"])
    likelihood.load_state_dict(s["likelihood"])
    return s, model, likelihood


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    a = ap.parse_args()
    s, model, likelihood = load_model(a.root + "/gp/a000_gp.pt")
    names = list(s["inputs"])
    jre, jnw = names.index("Re_D"), names.index("n_w_ninf")
    train_x = s["train_x"].numpy()

    # standardised z  <->  physical value (both inputs used here are log10-transformed in gp_a000.py)
    to_phys = lambda z, j: 10 ** (z * s["x_std"][j] + s["x_mean"][j])
    to_z = lambda v, j: (np.log10(v) - s["x_mean"][j]) / s["x_std"][j]
    y_phys = lambda z: z * s["y_std"] + s["y_mean"]

    re_train = to_phys(train_x[:, jre], jre)
    re_grid = np.geomspace(re_train.min() / 3, re_train.max() * 3, 300)   # a little beyond the data on both ends

    def slice_at(base):
        """Predict along re_grid with every other input fixed at base (standardised)."""
        x = np.tile(base, (len(re_grid), 1))
        x[:, jre] = to_z(re_grid, jre)
        with gpytorch.settings.max_cholesky_size(20000):
            mu, sd = G.predict(model, likelihood, torch.as_tensor(x))
        return y_phys(mu), sd * s["y_std"]

    median = np.median(train_x, axis=0)   # the transforms are monotone, so this is the physical median too

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)

    # left: median slice over the data
    ax1.scatter(re_train, y_phys(s["train_y"].numpy()), s=4, color=MUTED, alpha=0.25, lw=0,
                label="training stations (other inputs vary)")
    mu, sd = slice_at(median)
    ax1.fill_between(re_grid, mu - 1.96 * sd, mu + 1.96 * sd, color=SERIES[0], alpha=0.2, lw=0,
                     label="95 % interval")
    ax1.plot(re_grid, mu, color=SERIES[0], lw=2, label="GP mean, other inputs at median")
    ax1.set_title("a000 vs Re, other inputs at their training median", loc="left")

    # right: slices at three levels of n_w/n_inf
    for q, color in zip([10, 50, 90], SERIES):
        base = median.copy()
        base[jnw] = np.percentile(train_x[:, jnw], q)
        mu, sd = slice_at(base)
        ax2.fill_between(re_grid, mu - 1.96 * sd, mu + 1.96 * sd, color=color, alpha=0.15, lw=0)
        ax2.plot(re_grid, mu, color=color, lw=2,
                 label="n_w/n_inf = %.3g (%dth pct)" % (to_phys(base[jnw], jnw), q))
    ax2.set_title("same slice at three wall densities (bands: 95 %)", loc="left")

    lo, hi = re_train.min(), re_train.max()
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xlabel("Re (freestream)")
        ax.axvspan(re_grid[0], lo, color=GRID, alpha=0.5, lw=0)   # shaded: outside the training range
        ax.axvspan(hi, re_grid[-1], color=GRID, alpha=0.5, lw=0)
        ax.plot(np.unique(re_train), np.full(len(np.unique(re_train)), 0), "|", color=MUTED, ms=6,
                transform=ax.get_xaxis_transform())                 # rug: the Re of each training case
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax1.set_ylabel("a000  (B incoming, v1_K4)")
    fig.text(0.01, 0.01, "Grey bands: Re outside the training range. Ticks on the axis: Re of each training case.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = a.root + "/gp/a000_slice_Re.png"
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    print("saved", out)


if __name__ == "__main__":
    main()
