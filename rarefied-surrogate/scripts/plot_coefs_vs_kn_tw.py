import json, os
import matplotlib.pyplot as plt

R = os.path.expandvars("$SCRATCH/air_campaign_v2")
ledger = json.load(open(R + "/ledger.json"))
coefs = {"a000": (0, 0, 0), "a100": (1, 0, 0), "a020": (0, 2, 0)}
xs = {"kn": "Kn", "T_wall_K": "wall T [K]"}

data = {x: [] for x in xs}
vals = {c: [] for c in coefs}
for case, entry in ledger.items():
    if entry["status"] != "pass":
        continue
    row = json.load(open(f"{R}/sparta/{case}/case.json"))["row"]
    for st in json.load(open(f"{R}/aerof/{case}/targets.json"))["stations"]:
        c = st["B"]["v1_K4"]["coef_in_abs"]
        if c is not None and st["density_ratio"] < 10:
            for x in xs:
                data[x].append(float(row[x]))
            for name, (i, j, k) in coefs.items():
                vals[name].append(c[i][j][k])

for name in coefs:
    for x, label in xs.items():
        plt.figure()
        plt.scatter(data[x], vals[name], s=4)
        if x == "kn":
            plt.xscale("log")
        plt.xlabel(label)
        plt.ylabel(name)
        plt.savefig(f"{R}/figures/{name}_vs_{x}.svg")
        plt.close()
