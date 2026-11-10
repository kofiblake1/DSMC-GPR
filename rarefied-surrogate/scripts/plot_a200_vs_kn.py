import json, os
import matplotlib.pyplot as plt

R = os.path.expandvars("$SCRATCH/air_campaign_v2")
ledger = json.load(open(R + "/ledger.json"))
kn, a200 = [], []
for case, entry in ledger.items():
    if entry["status"] != "pass":
        continue
    k = float(json.load(open(f"{R}/sparta/{case}/case.json"))["row"]["kn"])
    for st in json.load(open(f"{R}/aerof/{case}/targets.json"))["stations"]:
        c = st["B"]["v1_K4"]["coef_in_abs"]
        if c is not None and st["density_ratio"] < 10:
            kn.append(k)
            a200.append(c[2][0][0])

plt.scatter(kn, a200, s=4)
plt.xscale("log")
plt.xlabel("Kn")
plt.ylabel("a_200")
plt.savefig(R + "/figures/a200_vs_kn.svg")
