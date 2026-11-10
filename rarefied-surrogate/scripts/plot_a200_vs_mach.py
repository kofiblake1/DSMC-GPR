import json, os
import matplotlib.pyplot as plt

R = os.path.expandvars("$SCRATCH/air_campaign_v2")
ledger = json.load(open(R + "/ledger.json"))
mach, a200 = [], []
for case, entry in ledger.items():
    if entry["status"] != "pass":
        continue
    m = float(json.load(open(f"{R}/sparta/{case}/case.json"))["row"]["mach"])
    for st in json.load(open(f"{R}/aerof/{case}/targets.json"))["stations"]:
        c = st["B"]["v1_K4"]["coef_in_abs"]
        if c is not None and st["density_ratio"] < 10:
            mach.append(m)
            a200.append(c[2][0][0])

plt.scatter(mach, a200, s=4)
plt.xlabel("Mach number")
plt.ylabel("a_200")
plt.savefig(R + "/figures/a200_vs_mach.svg")
