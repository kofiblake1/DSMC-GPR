import json, os
import numpy as np
import matplotlib.pyplot as plt

R = os.path.expandvars("$SCRATCH/air_campaign_v2")
ledger = json.load(open(R + "/ledger.json"))
angle, radius, a100 = [], [], []
for case, entry in ledger.items():
    if entry["status"] != "pass":
        continue
    geo = {s["station"]: s for s in json.load(open(f"{R}/aerof/{case}/cfd_stations.json"))["stations"]}
    for st in json.load(open(f"{R}/aerof/{case}/targets.json"))["stations"]:
        c = st["B"]["v1_K4"]["coef_in_abs"]
        if c is not None and st["density_ratio"] < 10:
            g = geo[st["station"]]
            angle.append(-np.degrees(g["geo_theta_c"]))   # 0 = facing the flow (stagnation), +-180 = base
            kL = abs(g["geo_kappa_L"])                     # curvature x body length
            radius.append(min(1 / kL, 1e3) if kL > 0 else 1e3)   # radius of curvature / body length; flat faces at 1e3
            a100.append(c[1][0][0])

plt.scatter(angle, a100, s=4)
plt.xlabel("angle about centroid [deg] (0 = facing the flow)")
plt.ylabel("a_100")
plt.savefig(R + "/figures/a100_vs_angle.svg")

plt.figure()
plt.scatter(radius, a100, s=4)
plt.xscale("log")
plt.xlabel("local radius of curvature / body length (1e3 = flat)")
plt.ylabel("a_100")
plt.savefig(R + "/figures/a100_vs_radius.svg")
