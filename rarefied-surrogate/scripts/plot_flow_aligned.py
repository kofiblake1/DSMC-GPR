import json, os
import numpy as np
import matplotlib.pyplot as plt

R = os.path.expandvars("$SCRATCH/air_campaign_v2")
ledger = json.load(open(R + "/ledger.json"))
d = {k: [] for k in ("angle", "radius", "kn", "mach", "altitude", "a100", "a300", "a020")}
for case, entry in ledger.items():
    if entry["status"] != "pass":
        continue
    row = json.load(open(f"{R}/sparta/{case}/case.json"))["row"]
    geo = {s["station"]: s for s in json.load(open(f"{R}/aerof/{case}/cfd_stations.json"))["stations"]}
    for st in json.load(open(f"{R}/aerof/{case}/targets.json"))["stations"]:
        c = st["B"]["v1_K4"]["coef_in_abs"]
        if c is None or st["density_ratio"] >= 10:
            continue
        g = geo[st["station"]]
        # flow-aligned sign: +1 where the CFD slip velocity runs along the station tangent, -1 against it;
        # coefficients odd in the tangential index (a100, a300) flip with it, even ones (a020) do not
        sign = 1.0 if st["ref"]["u_slip"] >= 0 else -1.0
        kL = abs(g["geo_kappa_L"])
        d["angle"].append(-np.degrees(g["geo_theta_c"]))
        d["radius"].append(min(1 / kL, 1e3) if kL > 0 else 1e3)
        d["kn"].append(float(row["kn"]))
        d["mach"].append(float(row["mach"]))
        d["altitude"].append(float(row["altitude_km"]))
        d["a100"].append(sign * c[1][0][0])
        d["a300"].append(sign * c[3][0][0])
        d["a020"].append(c[0][2][0])

plots = [("a100", "angle"), ("a100", "radius"), ("a100", "kn"), ("a100", "altitude"),
         ("a300", "angle"), ("a300", "kn"),
         ("a020", "mach"), ("a020", "kn")]
xlabel = {"angle": "angle about centroid [deg] (0 = facing the flow)",
          "radius": "local radius of curvature / body length (1e3 = flat)", "kn": "Kn", "mach": "Mach number",
          "altitude": "altitude [km]"}
for y, x in plots:
    plt.figure()
    plt.scatter(d[x], d[y], s=4)
    if x in ("kn", "radius"):
        plt.xscale("log")
    plt.xlabel(xlabel[x])
    plt.ylabel(y + (" (flow-aligned)" if y != "a020" else ""))
    name = y + ("_aligned" if y != "a020" else "") + "_vs_" + x
    plt.savefig(f"{R}/figures/{name}.svg")
    plt.close()
