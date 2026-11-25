#!/usr/bin/env python3
"""Train one exact GPyTorch GP per target (factored form) and report the ARD input relevance.

    source env_gp.sh
    sbatch -p cfarhat -N 1 -c 12 --mem=32G -t 03:00:00 --wrap "python3 scripts/gp_train.py"
    ... --families ellipse,fourier_blob,superellipse,c_blob   # train on a subset of geometry families

Targets (DECISIONS M11 factored form; B incoming half, v1_K4, shape coefficients `coef_in`):
  log_density_ratio   log(rho_dsmc / rho_cfd)
  theta_r             (T_rot,in - T_cfd) / T_cfd, the rotational target (q_rot is rebuilt from it)
  a000                shape a000 = w_in, the incoming fraction
  a100, a110          odd in the tangential index -> flow-aligned, x sign(u_slip)
  a200, a210, a010, a020, a030, a002, a012
The ten coefficients are exactly those that enter Cp, Cf and Ch (moment tables of moments.half_range);
the other 54 of K = 4 contribute nothing to the wall fluxes. scripts/gp_fluxes.py rebuilds the fluxes.
All targets share one input list (INPUTS below): one representative per redundancy group of the 27
station_table inputs (|Spearman| >= 0.9 groups), with the signed tangential inputs flow-aligned.

Validation: about 20 % of cases are held out, chosen by a hash of the case name, so the split does not move
when new cases finish, and a case held out of one family set is held out of every family set.
Training guards against the noise collapse seen in gp_a000.py with a noise floor (NOISE_FLOOR, standardised).

Outputs in <root>/gp/<tag>/: <target>_gp.pt (model + scaling, enough to predict), test_predictions.npz,
summary.json. Figures: scripts/figures/fig_gp_parity.py (parity), after scripts/gp_fluxes.py
scripts/figures/fig_gp_surface_fluxes.py (Cp, Cf, Ch on the upper and lower surfaces).
"""

import argparse
import json
import os
import warnings
import zlib

import numpy as np
import torch
import gpytorch

from rarefied.features import station_table as ST

# ----------------------------------------------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------------------------------------------
# Inputs and their transform before standardisation: "log" = log10 (positive, spans decades),
# "asinh" = sign-preserving squash (signed, heavy tails), None = as is.
INPUTS = {
    # windward loading group (alpha, nx, p_w, p_probe, Cp are near-duplicates of this one)
    "n_w_ninf":        "log",    # wall gas density n_w/n_inf
    # freestream
    "Re_D":            "log",    # Reynolds number (Kn_inf is a near-duplicate, rho = -0.99)
    "M_inf":           None,     # Mach number
    # thermal (T_w/T_inf is a near-duplicate of T_gas)
    "T_gas_Tinf":      None,     # gas temperature at the wall / T_inf
    "T_jump_Tinf":     None,     # temperature jump / T_inf
    "dTdn_L_Tinf":     "asinh",  # wall-normal temperature gradient
    "Ch_cfd":          "asinh",  # NS wall heat-flux coefficient
    # geometry
    "geo_kappa_L":     "asinh",  # local curvature (negative on concave walls)
    "geo_theta_c":     None,     # |angle about the centroid|, 0 = facing upstream
    "geo_r_c_L":       None,     # distance from the centroid / L
    # rarefaction
    "lam_w_L":         "log",    # wall mean free path / L
    "Kn_GLL":          "log",    # gradient-length local Knudsen number
    # normal gradients
    "drhodn_L_rhoinf": "asinh",  # wall-normal density gradient
    # tangential flow (flow-aligned)
    "u_slip_U":        None,     # |slip velocity| / U
    "Cf_cfd":          "asinh",  # NS wall shear coefficient
    "dutdn_L_U":       "asinh",  # wall-normal gradient of tangential velocity
    "dpds_L_rhoU2":    "asinh",  # along-wall pressure gradient
    "dTds_L_Tinf":     "asinh",  # along-wall temperature gradient
}
# Signed tangential inputs, multiplied by sign(u_slip) so that + means "in the local flow direction"
SIGNED = {"u_slip_U", "Cf_cfd", "dutdn_L_U", "dpds_L_rhoU2", "dTds_L_Tinf"}

# Targets: Hermite index (tangential, normal, spanwise) into coef_in, or None for a station_table scalar.
TARGETS = {"log_density_ratio": None, "theta_r": None,
           "a000": (0, 0, 0), "a100": (1, 0, 0), "a110": (1, 1, 0), "a200": (2, 0, 0), "a210": (2, 1, 0),
           "a010": (0, 1, 0), "a020": (0, 2, 0), "a030": (0, 3, 0), "a002": (0, 0, 2), "a012": (0, 1, 2)}
KEY = "v1_K4"            # Hermite basis: variance scale 1, K = 4 terms per axis
MAX_DENSITY_RATIO = 10   # drop near-vacuum lee-side stations (handoff section 4.2)
TEST_MODULUS = 5         # a case is held out when crc32(name) % 5 == 0 (about 20 %)
NOISE_FLOOR = 1e-2       # minimum noise variance, in standardised target units
SEED = 0

torch.set_default_dtype(torch.float64)


# ----------------------------------------------------------------------------------------------------------
# 2. Data
# ----------------------------------------------------------------------------------------------------------
def load_dataset(root, families=None):
    """One row per (case, station). Returns X (N x n_inputs, raw but flow-aligned), Y {target: N values,
    NaN where undefined}, and the case name, station id and family (N each)."""
    ledger = json.load(open(root + "/ledger.json"))
    X, Y, case, station, family = [], {t: [] for t in TARGETS}, [], [], []
    for name, entry in sorted(ledger.items()):
        if entry["status"] != "pass":
            continue
        row = dict(json.load(open(f"{root}/sparta/{name}/case.json"))["row"])
        if families and row["family"] not in families:
            continue
        row.setdefault("Re_D", row["Re_L"])       # the manifest has Re_L only
        L = float(json.load(open(f"{root}/aerof/{name}/case.json"))["ref_length"])
        cfd = json.load(open(f"{root}/aerof/{name}/cfd_stations.json"))
        targets = json.load(open(f"{root}/aerof/{name}/targets.json"))
        by_station = {t["station"]: t for t in targets["stations"]}
        with np.errstate(divide="ignore"):        # case_rows logs density ratios that can be 0
            rows = ST.case_rows(name, row, cfd, targets, L)
        for r in rows:
            coef = by_station[r["station"]]["B"][KEY]["coef_in"]
            if coef is None or not 0 < r["density_ratio"] < MAX_DENSITY_RATIO:
                continue
            sign = 1.0 if r["u_slip_U"] >= 0 else -1.0
            x = {k: (sign * r[k] if k in SIGNED else r[k]) for k in INPUTS}
            x["geo_theta_c"] = abs(x["geo_theta_c"])   # the two sides of the body mirror each other
            X.append([x[k] for k in INPUTS])
            for t, idx in TARGETS.items():
                if idx is None:                       # scalar targets: log_density_ratio, theta_r
                    Y[t].append(r[t])
                else:
                    i, j, k = idx
                    Y[t].append((sign if i % 2 else 1.0) * coef[i][j][k])   # odd tangential index flips
            case.append(name)
            station.append(r["station"])
            family.append(row["family"])
    X = np.array(X)
    ok = np.all(np.isfinite(X), axis=1)
    return (X[ok], {t: np.array(v)[ok] for t, v in Y.items()}, np.array(case)[ok], np.array(station)[ok],
            np.array(family)[ok])


def is_test_case(case):
    """Held-out cases, fixed by name: the split never changes as new cases are added."""
    return np.array([zlib.crc32(c.encode()) % TEST_MODULUS == 0 for c in case])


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
# 3. Model, training, prediction (as in gp_a000.py, plus the noise floor)
# ----------------------------------------------------------------------------------------------------------
class ExactGPModel(gpytorch.models.ExactGP):
    """Constant mean + scaled RBF kernel with one length scale per input (ARD)."""

    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=train_x.shape[1]))

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def make_likelihood():
    # the noise variance may not fall below NOISE_FLOOR: at least sqrt(1e-2) = 10 % of the target std is
    # treated as unexplained by the inputs, so the GP cannot thread through every training station
    return gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(NOISE_FLOOR))


def train(model, likelihood, train_x, train_y, iters, lr):
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    for i in range(iters):
        optimizer.zero_grad()
        loss = -mll(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        if i % 25 == 0 or i == iters - 1:
            print("    iter %4d  loss %8.4f  noise %.4f  outputscale %.3f"
                  % (i, loss.item(), likelihood.noise.item(), model.covar_module.outputscale.item()), flush=True)


def predict(model, likelihood, x):
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(), warnings.catch_warnings():
        warnings.simplefilter("ignore", gpytorch.utils.warnings.GPInputWarning)   # predicting at train_x
        pred = likelihood(model(x))
    return pred.mean.cpu().numpy(), pred.stddev.cpu().numpy()


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


# ----------------------------------------------------------------------------------------------------------
# 4. One target, end to end
# ----------------------------------------------------------------------------------------------------------
def fit_target(name, X, y, test, a):
    """Scale, train, evaluate. The 1 % target tails are trimmed from the TRAINING stations only, so that a
    few outliers do not set the hyperparameters; every held-out station is predicted and scored (the flux
    reconstruction needs all of them). Returns metrics, test predictions and the saved state."""
    m = np.isfinite(y)
    lo, hi = np.percentile(y[m & ~test], [1, 99])
    tr = m & ~test & (y >= lo) & (y <= hi)
    te = m & test

    Xt = transform_inputs(X)
    xs, ys = Standardizer(Xt[tr]), Standardizer(y[tr])
    T = lambda v: torch.as_tensor(v, device=a.device)
    train_x, train_y, test_x = T(xs(Xt[tr])), T(ys(y[tr])), T(xs(Xt[te]))

    torch.manual_seed(SEED)
    likelihood = make_likelihood().to(a.device)
    model = ExactGPModel(train_x, train_y, likelihood).to(a.device)
    print("  %s: %d train, %d test stations" % (name, tr.sum(), te.sum()), flush=True)
    with gpytorch.settings.max_cholesky_size(20000):   # keep the solves exact (Cholesky) at this size
        train(model, likelihood, train_x, train_y, a.iters, a.lr)
        mu_tr, _ = predict(model, likelihood, train_x)
        mu, sd = predict(model, likelihood, test_x)
    mu_tr, mu, sd = ys.inverse(mu_tr), ys.inverse(mu), sd * ys.std
    yt = y[te]
    metrics = {"n_train": int(tr.sum()), "n_test": int(te.sum()),
               "train_r2": r2(y[tr], mu_tr), "test_r2": r2(yt, mu),
               "test_rmse": float(np.sqrt(np.mean((yt - mu) ** 2))), "test_std": float(yt.std()),
               "coverage95": float(np.mean(np.abs(yt - mu) <= 1.96 * sd)),
               "noise": likelihood.noise.item(), "outputscale": model.covar_module.outputscale.item(),
               "lengthscale": model.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel().tolist()}
    state = {"model": model.state_dict(), "likelihood": likelihood.state_dict(), "inputs": INPUTS,
             "signed": sorted(SIGNED), "target": name, "noise_floor": NOISE_FLOOR,
             "train_x": train_x.cpu(), "train_y": train_y.cpu(),
             "x_mean": xs.mean, "x_std": xs.std, "y_mean": ys.mean, "y_std": ys.std}
    return metrics, {"index": np.where(te)[0], "y": yt, "mu": mu, "sd": sd}, state


# ----------------------------------------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.expandvars("$SCRATCH/air_campaign_v2"))
    ap.add_argument("--families", default="", help="comma-separated geometry families; empty = all")
    ap.add_argument("--targets", default=",".join(TARGETS), help="comma-separated subset of TARGETS")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--tag", default="", help="output subdirectory name (default: all, or the families)")
    a = ap.parse_args()
    families = [f for f in a.families.split(",") if f]
    tag = a.tag or ("_".join(families) if families else "all")
    out = os.path.join(a.root, "gp", tag)
    os.makedirs(out, exist_ok=True)

    X, Y, case, station, family = load_dataset(a.root, families)
    test = is_test_case(case)
    print("families: %s" % (", ".join(sorted(set(family)))))
    print("%d cases, %d stations; held out %d cases (%d stations)"
          % (len(set(case)), len(case), len(set(case[test])), test.sum()), flush=True)

    results, preds = {}, {}
    for name in a.targets.split(","):
        metrics, pred, state = fit_target(name, X, Y[name], test, a)
        results[name], preds[name] = metrics, pred
        torch.save(state, os.path.join(out, name + "_gp.pt"))

    # ---- report: accuracy per target
    names = list(results)
    print("\nheld-out accuracy")
    print("  %-18s %7s %7s %8s %8s %8s %8s" % ("target", "train", "test", "RMSE", "std", "cov95", "noise"))
    for t in names:
        r = results[t]
        print("  %-18s %7.3f %7.3f %8.4f %8.4f %7.1f%% %8.4f" % (t, r["train_r2"], r["test_r2"], r["test_rmse"],
                                                              r["test_std"], 100 * r["coverage95"], r["noise"]))
    print("\nheld-out R^2 by family")
    fams = sorted(set(family[test]))
    print("  %-18s " % "target" + " ".join("%13s" % f[:13] for f in fams))
    for t in names:
        p = preds[t]
        fam_te = family[p["index"]]
        print("  %-18s " % t + " ".join("%13.3f" % r2(p["y"][fam_te == f], p["mu"][fam_te == f]) for f in fams))

    # ---- report: ARD relevance. Short length scale (standardised inputs) = target sensitive to that input.
    # Inputs ordered by their mean rank across targets (rank 1 = shortest length scale).
    ls = np.array([results[t]["lengthscale"] for t in names])            # targets x inputs
    ranks = ls.argsort(axis=1).argsort(axis=1) + 1
    order = np.argsort(ranks.mean(axis=0))
    print("\nARD length scales (rank in brackets), inputs ordered by mean rank")
    print("  %-16s %6s " % ("input", "mean") + " ".join("%14s" % t[:14] for t in names))
    for j in order:
        print("  %-16s %6.1f " % (list(INPUTS)[j], ranks[:, j].mean())
              + " ".join("%9.2f (%2d)" % (ls[i, j], ranks[i, j]) for i in range(len(names))))

    # ---- save the report and the test predictions
    json.dump({"tag": tag, "families": sorted(set(family)), "inputs": list(INPUTS), "noise_floor": NOISE_FLOOR,
               "iters": a.iters, "lr": a.lr, "n_cases": len(set(case)), "results": results,
               "mean_rank": {list(INPUTS)[j]: float(ranks[:, j].mean()) for j in range(len(INPUTS))}},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    arrays = {}
    for t, p in preds.items():
        arrays[t + "_case"], arrays[t + "_family"] = case[p["index"]], family[p["index"]]
        arrays[t + "_station"] = station[p["index"]]
        arrays[t + "_y"], arrays[t + "_mu"], arrays[t + "_sd"] = p["y"], p["mu"], p["sd"]
    np.savez_compressed(os.path.join(out, "test_predictions.npz"), **arrays)

    print("\nsaved to", out)


if __name__ == "__main__":
    main()
