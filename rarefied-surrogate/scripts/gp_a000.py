#!/usr/bin/env python3
"""First Gaussian-process surrogate: an exact GPyTorch GP for the Hermite coefficient a000.

    source env_gp.sh
    srun -p cfarhat -N 1 -c 4 --mem=16G -t 00:30:00 python3 scripts/gp_a000.py [--iters 200] [--lr 0.1]

What it does, top to bottom:
  1. load one row per (case, station) from the passing campaign-v2 cases: 12 nondimensional CFD/geometry
     inputs and the DSMC target a000 = B.v1_K4.coef_in_abs[0][0][0] (incoming half, density-absolute; the
     same target as scripts/quick_cv.py, so the R^2 values compare: ridge 0.41, kNN 0.67);
  2. hold out 20 % of the *cases* as a test set (stations of one case are correlated);
  3. transform and standardise the inputs and the target (statistics from the training cases only);
  4. train an exact GP (constant mean, RBF kernel with one length scale per input) by maximising the
     marginal likelihood;
  5. report held-out R^2, RMSE and 95 % interval coverage, the learned length scales, and save the model
     and a parity plot to <root>/gp/.
"""

import argparse
import json
import os
import warnings

import numpy as np
import torch
import gpytorch

from rarefied.features import station_table as ST

# ----------------------------------------------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------------------------------------------
# The 12 inputs (station_table column names) and how each is transformed before standardisation:
#   "log"   log10, for positive quantities spanning decades
#   "asinh" sign-preserving log-like squash, for signed quantities with heavy tails
#   None    used as is
INPUTS = {
    "n_w_ninf":        "log",    # wall gas density n_w/n_inf (windward compression)
    "Re_D":            "log",    # freestream Reynolds number (Kn moves with it)
    "dTdn_L_Tinf":     "asinh",  # wall-normal temperature gradient dT/dn L/T_inf
    "geo_theta_c":     None,     # |angular position| around the body, 0 = facing upstream (flow-aligned)
    "T_gas_Tinf":      None,     # gas temperature at the wall (T_w plus jump) / T_inf
    "geo_kappa_L":     "asinh",  # local curvature kappa L (negative on concave walls)
    "drhodn_L_rhoinf": "asinh",  # wall-normal density gradient drho/dn L/rho_inf
    "Cf_cfd":          "asinh",  # NS wall shear coefficient (flow-aligned)
    "dTds_L_Tinf":     "asinh",  # along-wall temperature gradient dT/ds L/T_inf (flow-aligned)
    "u_slip_U":        None,     # |slip velocity| / U (flow-aligned)
    "geo_r_c_L":       None,     # distance from the body centroid / L
    "M_inf":           None,     # freestream Mach number
}
TARGET_KEY = "v1_K4"     # Hermite basis: variance scale 1, K = 4 terms per axis
MAX_DENSITY_RATIO = 10   # drop near-vacuum lee-side stations (handoff section 4.2)
TEST_FRACTION = 0.2
SEED = 0

torch.set_default_dtype(torch.float64)   # GP linear algebra is much happier in double precision


# ----------------------------------------------------------------------------------------------------------
# 2. Data
# ----------------------------------------------------------------------------------------------------------
def flow_align(r):
    """Station tangents all run the same way around the body, so on one side of stagnation the flow runs
    against them. Make the signed tangential inputs relative to the local flow direction (handoff 4.1)."""
    sign = 1.0 if r["u_slip_U"] >= 0 else -1.0
    r["u_slip_U"] = abs(r["u_slip_U"])
    r["Cf_cfd"] = sign * r["Cf_cfd"]
    r["dTds_L_Tinf"] = sign * r["dTds_L_Tinf"]
    r["geo_theta_c"] = abs(r["geo_theta_c"])   # the two sides of the body mirror each other
    return r


def load_dataset(root):
    """Returns X (N x 12 raw inputs), y (N targets) and case (N case names)."""
    ledger = json.load(open(root + "/ledger.json"))
    X, y, case = [], [], []
    for name, entry in sorted(ledger.items()):
        if entry["status"] != "pass":
            continue
        row = dict(json.load(open(f"{root}/sparta/{name}/case.json"))["row"])
        row.setdefault("Re_D", row["Re_L"])       # the manifest has Re_L only
        L = float(json.load(open(f"{root}/aerof/{name}/case.json"))["ref_length"])
        cfd = json.load(open(f"{root}/aerof/{name}/cfd_stations.json"))
        targets = json.load(open(f"{root}/aerof/{name}/targets.json"))
        by_station = {t["station"]: t for t in targets["stations"]}
        with np.errstate(divide="ignore"):        # case_rows logs density ratios that can be 0
            rows = ST.case_rows(name, row, cfd, targets, L)
        for r in rows:
            coef = by_station[r["station"]]["B"][TARGET_KEY]["coef_in_abs"]
            if coef is None or not r["density_ratio"] < MAX_DENSITY_RATIO:
                continue
            r = flow_align(r)
            X.append([r[k] for k in INPUTS])
            y.append(coef[0][0][0])
            case.append(name)
    X, y, case = np.array(X), np.array(y), np.array(case)

    keep = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    lo, hi = np.percentile(y[keep], [1, 99])      # trim 1 % tails, as quick_cv.py does
    keep &= (y >= lo) & (y <= hi)
    return X[keep], y[keep], case[keep]


def split_by_case(case, rng):
    """Boolean mask: True for stations whose case is in the held-out test set."""
    names = rng.permutation(np.unique(case))
    test_names = names[: int(round(TEST_FRACTION * len(names)))]
    return np.isin(case, test_names)


# ----------------------------------------------------------------------------------------------------------
# 3. Scaling
# ----------------------------------------------------------------------------------------------------------
def transform_inputs(X):
    X = X.copy()
    for j, how in enumerate(INPUTS.values()):
        if how == "log":
            X[:, j] = np.log10(X[:, j])
        elif how == "asinh":
            X[:, j] = np.arcsinh(X[:, j])
    return X


class Standardizer:
    """z = (x - mean) / std, with mean and std from the training data."""
    def __init__(self, x):
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)

    def __call__(self, x):
        return (x - self.mean) / self.std

    def inverse(self, z):
        return z * self.std + self.mean


# ----------------------------------------------------------------------------------------------------------
# 4. The GP model
# ----------------------------------------------------------------------------------------------------------
class ExactGPModel(gpytorch.models.ExactGP):
    """f(x) ~ GP(m, k):  m(x) = constant,  k(x, x') = s^2 exp(-1/2 sum_d (x_d - x'_d)^2 / l_d^2).

    One length scale l_d per input (ARD, "automatic relevance determination"): an input the target barely
    depends on ends up with a long l_d. ScaleKernel adds the output scale s^2. The likelihood (passed in) adds
    the observation noise: y = f(x) + eps, eps ~ N(0, sigma^2)."""

    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=train_x.shape[1]))

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def train(model, likelihood, train_x, train_y, iters, lr):
    """Fit the hyperparameters (mean, output scale, length scales, noise) by maximising the exact
    log marginal likelihood log p(y | X, hyperparameters) with Adam."""
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)   # model.parameters() includes the likelihood's
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    for i in range(iters):
        optimizer.zero_grad()
        loss = -mll(model(train_x), train_y)   # negative MLL, divided by N
        loss.backward()
        optimizer.step()
        if i % 20 == 0 or i == iters - 1:
            print("  iter %4d  loss %8.4f  noise %.4f  outputscale %.3f"
                  % (i, loss.item(), likelihood.noise.item(), model.covar_module.outputscale.item()))


def predict(model, likelihood, x):
    """Predictive mean and standard deviation of y (noise included), in standardised units."""
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = likelihood(model(x))
    return pred.mean.cpu().numpy(), pred.stddev.cpu().numpy()


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


# ----------------------------------------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. it50 -> a000_it50_gp.pt")
    a = ap.parse_args()
    torch.manual_seed(SEED)

    X, y, case = load_dataset(a.root)
    test = split_by_case(case, np.random.default_rng(SEED))
    print("%d cases, %d stations: %d train (%d cases), %d test (%d cases)"
          % (len(np.unique(case)), len(y), (~test).sum(), len(np.unique(case[~test])),
             test.sum(), len(np.unique(case[test]))))

    Xt = transform_inputs(X)
    x_scale, y_scale = Standardizer(Xt[~test]), Standardizer(y[~test])
    to_torch = lambda v: torch.as_tensor(v, device=a.device)
    train_x, train_y = to_torch(x_scale(Xt[~test])), to_torch(y_scale(y[~test]))
    test_x = to_torch(x_scale(Xt[test]))

    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(a.device)
    model = ExactGPModel(train_x, train_y, likelihood).to(a.device)

    # By default GPyTorch switches to iterative solvers (conjugate gradients) above 800 points; at a few
    # thousand points a Cholesky factorisation is still cheap, so keep the computation exact.
    with gpytorch.settings.max_cholesky_size(20000):
        print("training (%d iterations, lr %g)" % (a.iters, a.lr))
        train(model, likelihood, train_x, train_y, a.iters, a.lr)
        with warnings.catch_warnings():   # GPyTorch warns when asked to predict at the training inputs
            warnings.simplefilter("ignore", gpytorch.utils.warnings.GPInputWarning)
            mu_tr, _ = predict(model, likelihood, train_x)
        mu_te, sd_te = predict(model, likelihood, test_x)

    # back to physical units
    mu_tr = y_scale.inverse(mu_tr)
    mu_te, sd_te = y_scale.inverse(mu_te), sd_te * y_scale.std
    y_te = y[test]
    inside = np.abs(y_te - mu_te) <= 1.96 * sd_te
    print("\nresults (a000)")
    print("  train R^2         %.3f" % r2(y[~test], mu_tr))
    print("  test  R^2         %.3f   (quick_cv 5-fold: ridge 0.41, kNN 0.67)" % r2(y_te, mu_te))
    print("  test  RMSE        %.4f  (target std %.4f)" % (np.sqrt(np.mean((y_te - mu_te) ** 2)), y_te.std()))
    print("  95%% interval coverage %.1f %%" % (100 * inside.mean()))

    lengthscale = model.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()
    print("\nlearned length scales (standardised inputs; shorter = target more sensitive to that input)")
    for j in np.argsort(lengthscale):
        print("  %-16s %8.3f" % (list(INPUTS)[j], lengthscale[j]))

    # save everything needed to rebuild the model and predict at new inputs
    out = a.root + "/gp"
    stem = "a000_" + a.tag + "_" if a.tag else "a000_"
    os.makedirs(out, exist_ok=True)
    torch.save({"model": model.state_dict(), "likelihood": likelihood.state_dict(),
                "inputs": INPUTS, "target": "B.%s.coef_in_abs[0][0][0]" % TARGET_KEY,
                "train_x": train_x.cpu(), "train_y": train_y.cpu(),
                "x_mean": x_scale.mean, "x_std": x_scale.std, "y_mean": y_scale.mean, "y_std": y_scale.std,
                "test_cases": sorted(np.unique(case[test]))}, out + "/" + stem + "gp.pt")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.errorbar(y_te, mu_te, yerr=2 * sd_te, fmt="o", ms=2, lw=0.5, alpha=0.4)
    lim = [min(y_te.min(), mu_te.min()), max(y_te.max(), mu_te.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("DSMC a000")
    ax.set_ylabel("GP a000 (mean $\\pm 2\\sigma$)")
    ax.set_title("held-out cases, R$^2$ = %.3f" % r2(y_te, mu_te))
    fig.tight_layout()
    fig.savefig(out + "/" + stem + "parity.png", dpi=150)
    print("\nsaved %s/%sgp.pt and %sparity.png" % (out, stem, stem))


if __name__ == "__main__":
    main()
