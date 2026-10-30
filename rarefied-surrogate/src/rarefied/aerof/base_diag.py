"""Shared pieces for the base-region diagnostics of the AERO-F cylinder runs
(docs/handoffs/aerof_base_drain_next_experiments.md, tests J/K/L).

Base region: r in [D/2, 2D], |phi| <= 45 deg from the downstream +x axis
(cylinder centred at the origin, freestream along +x).
"""

import json
import os

import numpy as np

from rarefied.aerof import stations as CS

BASE_R = (0.5, 2.0)          # in D
BASE_PHI_DEG = 45.0


def case_info(root):
    """case.json of an AERO-F case built by scripts/prep_argon_aerof.py."""
    c = json.load(open(os.path.join(root, "case.json")))
    return c, c["flow"]


def plane(root, sim):
    """z = 0 plane: node ids into the full node list, xy, triangles, wall ids. The plane group is
    SlipFixed_3, or Symmetry_3 in cases whose z planes were retagged (round-3 test N)."""
    top = os.path.join(root, "sources", sim + ".top")
    with open(top) as f:
        groups = [ln.split()[1] for ln in f if ln.startswith("Elements ")]
    pg = "Symmetry_3" if "Symmetry_3" in groups else "SlipFixed_3"
    return CS.read_plane(top, plane_group=pg)


def full_nodes(root, sim):
    X = []
    with open(os.path.join(root, "sources", sim + ".top")) as f:
        f.readline()
        for line in f:
            w = line.split()
            if w[0] == "Elements":
                break
            X.append(w[1:4])
    return np.array(X, float)


def state(pp, ids, step=-1, fields=("Density", "Temperature", "Velocity")):
    """One output step of the merged xpost fields on the plane nodes."""
    out = {}
    for f in fields:
        a = CS.read_xpost_last(os.path.join(pp, f + ".xpost"), step)[ids]
        if a.ndim == 2:
            out["ux"], out["uy"], out["uz"] = a[:, 0], a[:, 1], a[:, 2]
        else:
            out[{"Density": "rho", "Temperature": "T", "Pressure": "p"}.get(f, f)] = a
    return out


def polar(xy, D):
    return np.hypot(xy[:, 0], xy[:, 1]) / D, np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))


def base_mask(xy, D):
    r, ph = polar(xy, D)
    return (r >= BASE_R[0]) & (r <= BASE_R[1]) & (np.abs(ph) <= BASE_PHI_DEG)


def tri_areas(xy, tris):
    a, b, c = (xy[tris[:, i]] for i in range(3))
    return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def node_edge_length(xy, tris):
    """Mean length of the edges incident on each node."""
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    L = np.linalg.norm(xy[e[:, 0]] - xy[e[:, 1]], axis=1)
    s = np.bincount(e.ravel(), weights=np.repeat(L, 2), minlength=len(xy))
    n = np.bincount(e.ravel(), minlength=len(xy))
    return s / np.maximum(n, 1)


def other_plane_diff(root, sim, ids, pp, step, base):
    """Max relative difference of rho and |u| between the z = 0 plane nodes and
    their partners (same xy) on the other z plane, over the base region."""
    from scipy.spatial import cKDTree
    X = full_nodes(root, sim)
    z0 = X[ids, 2].min()
    other = np.where(np.abs(X[:, 2] - z0) > 1e-12)[0]
    d, j = cKDTree(X[other, :2]).query(X[ids, :2])
    partner = other[j]
    rho = CS.read_xpost_last(os.path.join(pp, "Density.xpost"), step)
    V = CS.read_xpost_last(os.path.join(pp, "Velocity.xpost"), step)
    m = base & (d < 1e-9)
    dr = np.abs(rho[ids][m] - rho[partner][m]) / np.maximum(rho[ids][m], 1e-300)
    u0, u1 = np.linalg.norm(V[ids][m, :2], axis=1), np.linalg.norm(V[partner][m, :2], axis=1)
    du = np.abs(u0 - u1) / np.maximum(np.maximum(u0, u1), 1e-12)
    return {"nodes_compared": int(m.sum()), "max_rel_drho": float(dr.max()), "max_rel_du": float(du.max())}
