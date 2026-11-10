import json, os
import numpy as np
import matplotlib.pyplot as plt

R = os.path.expandvars("$SCRATCH/air_campaign_v2")
ledger = json.load(open(R + "/ledger.json"))
kn, angle, a300 = [], [], []
for case, entry in ledger.items():
    if entry["status"] != "pass":
        continue
    k = float(json.load(open(f"{R}/sparta/{case}/case.json"))["row"]["kn"])
    theta = {s["station"]: s["geo_theta_c"] for s in json.load(open(f"{R}/aerof/{case}/cfd_stations.json"))["stations"]}
    for st in json.load(open(f"{R}/aerof/{case}/targets.json"))["stations"]:
        c = st["B"]["v1_K4"]["coef_in_abs"]
        if c is not None and st["density_ratio"] < 10:
            kn.append(k)
            angle.append(-np.degrees(theta[st["station"]]))   # 0 = facing the flow (stagnation), +-180 = base
            a300.append(c[3][0][0])

plt.scatter(kn, a300, s=4)
plt.xscale("log")
plt.xlabel("Kn")
plt.ylabel("a_300")
plt.savefig(R + "/figures/a300_vs_kn.svg")

plt.figure()
plt.scatter(angle, a300, s=4)
plt.xlabel("angle about centroid [deg] (0 = facing the flow)")
plt.ylabel("a_300")
plt.savefig(R + "/figures/a300_vs_angle.svg")
