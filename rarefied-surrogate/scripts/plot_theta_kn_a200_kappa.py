import json, os
import matplotlib.pyplot as plt

R = os.path.expandvars("$SCRATCH/air_campaign_v2")
ledger = json.load(open(R + "/ledger.json"))
kn, theta, kappa, a200 = [], [], [], []
for case, entry in ledger.items():
    if entry["status"] != "pass":
        continue
    k = float(json.load(open(f"{R}/sparta/{case}/case.json"))["row"]["kn"])
    geo = {s["station"]: s for s in json.load(open(f"{R}/aerof/{case}/cfd_stations.json"))["stations"]}
    for st in json.load(open(f"{R}/aerof/{case}/targets.json"))["stations"]:
        c = st["B"]["v1_K4"]["coef_in_abs"]
        if c is None or st["density_ratio"] >= 10:
            continue
        kn.append(k)
        theta.append(st["rot"]["theta_r"])
        kappa.append(max(abs(geo[st["station"]]["geo_kappa_L"]), 1e-3))   # |curvature| x body length; flat at 1e-3
        a200.append(c[2][0][0])

plt.scatter(kn, theta, s=4)
plt.xscale("log")
plt.xlabel("Kn")
plt.ylabel("theta_r = (T_rot,in - T_cfd) / T_cfd")
plt.savefig(R + "/figures/theta_r_vs_kn.svg")

plt.figure()
plt.scatter(kappa, a200, s=4)
plt.xscale("log")
plt.xlabel("|curvature| x body length (1e-3 = flat)")
plt.ylabel("a_200")
plt.savefig(R + "/figures/a200_vs_kappaL.svg")
