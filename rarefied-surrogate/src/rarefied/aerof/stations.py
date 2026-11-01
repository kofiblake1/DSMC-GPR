"""Stage [4c]: CFD base state and features at wall nodes and in DSMC stations.

The AERO-F mesh is a one-layer extrusion of the 2D domain; the flow is planar,
so everything is done on the z = 0 plane: its boundary triangles (group
`plane_group`) with the nodal P1 fields from `sower -merge` (Mode = Dimensional,
SI). Gradients are post-processed: P1 per triangle, area-averaged to nodes.

Two blocks of output (Contract D):

* per WALL NODE -- what a deployed model sees at any fluid-mesh wall node:
    wall state of the no-slip solve (rho, p, T = T_wall), the first-order
    Maxwell velocity slip and Smoluchowski temperature jump (decision M3,
    full accommodation by default),
        u_s     = (2 - s_v)/s_v * lam * du_t/dn
        T_jump  = (2 - s_T)/s_T * 2 gamma/(gamma + 1) * lam/Pr * dT/dn,
    so the base Maxwellian is (n_w, u_t = u_s, u_n = 0, T_w + T_jump); the base
    uses the bounded form (the CFD solution AT the slip / jump distance, equal
    to the linear form to first order in lam), the linear values are kept;
    wall-normal and tangential gradients (dT/dn, du_t/dn, drho/dn, dp/ds,
    dT/ds), lam_w (VHS, as SPARTA), the gradient-length-local Knudsen number
        Kn_GLL = lam_w * max(|grad rho|/rho, |grad T|/T, |grad u|/max(|u|, a)),
    the NS wall shear tau_w = mu du_t/dn and heat flux q_w = k dT/dn (into the
    wall positive), and the local geometry of rarefied.geometry.local over a
    window of +-`window_half` arc length around the node.
* per STATION (training) -- the node features averaged (length-weighted) over
    the station's wall nodes, the station's own geometry, plus diagnostic
    station-AREA averages of the interpolated fields (needs the DSMC delta, so
    not a deploy feature).

All velocities are in the local frame: t clockwise along the wall, n outward.
"""

import json
import os

import numpy as np
from matplotlib.tri import Triangulation

from rarefied.flow import gas as GAS
from rarefied.geometry import local as G
from rarefied.sparta import stations as S_

K_B = 1.380649e-23


def read_plane(top, plane_group="SlipFixed_3", wall_group="StickMoving_1"):
    """z = 0 plane triangulation of an AERO-F .top: node ids (0-based, into the
    full node list), their xy, triangles (local indices), and the wall node ids."""
    X, tris, wall, sec = [], [], [], None
    for line in open(top):
        w = line.split()
        if not w:
            continue
        if w[0] in ("Nodes", "Elements"):
            sec = w[1]
            continue
        if sec == "FluidNodes":
            X.append(w[1:4])
        elif sec == plane_group:
            tris.append(w[2:5])
        elif sec == wall_group:
            wall.extend(w[2:5])
    X = np.array(X, float)
    tris = np.array(tris, int) - 1
    ids = np.unique(tris)
    loc = -np.ones(len(X), int)
    loc[ids] = np.arange(len(ids))
    wall = np.unique(np.array(wall, int) - 1)
    wall = wall[np.isin(wall, ids)]                          # wall nodes on this plane
    return ids, X[ids, :2], loc[tris], wall


def read_xpost_last(path, step=-1):
    """One time step (default the last) of an ASCII xpost file -> (N,) or (N, 3)."""
    lines = open(path).read().splitlines()
    n = int(lines[1])
    starts = list(range(2, len(lines), n + 1))
    a = np.array([l.split() for l in lines[starts[step] + 1: starts[step] + 1 + n]], float)
    return a[:, 0] if a.shape[1] == 1 else a


def iter_xpost(path):
    """Stream an ASCII xpost file one time step at a time -> yields (N,) or (N, 3)
    arrays without holding the whole file in memory."""
    with open(path) as f:
        f.readline()
        n = int(f.readline())
        while f.readline():
            a = np.loadtxt([f.readline() for _ in range(n)], ndmin=2)
            yield a[:, 0] if a.shape[1] == 1 else a


class PlaneField:
    """P1 fields on the plane: interpolation, per-triangle and nodal gradients."""

    def __init__(self, xy, tris, fields):
        self.xy, self.tris = xy, tris
        self.tri = Triangulation(xy[:, 0], xy[:, 1], tris)
        self.finder = self.tri.get_trifinder()
        self.f = fields                                       # name -> (N,) nodal
        a, b, c = (xy[tris[:, i]] for i in range(3))
        self.area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        M = np.stack([b - a, c - a], axis=1)                  # (T, 2, 2)
        self.Minv = np.linalg.inv(M)
        self._g = {}

    def tri_grad(self, name):
        if name not in self._g:
            f = self.f[name][self.tris]
            self._g[name] = np.einsum("tij,tj->ti", self.Minv, f[:, 1:] - f[:, :1])   # (T, 2)
        return self._g[name]

    def node_grad(self, name):
        g = self.tri_grad(name)
        num = np.zeros((len(self.xy), 2)); den = np.zeros(len(self.xy))
        for k in range(3):
            np.add.at(num, self.tris[:, k], g * self.area[:, None])
            np.add.at(den, self.tris[:, k], self.area)
        return num / den[:, None]

    def interp(self, pts, names):
        t = self.finder(pts[:, 0], pts[:, 1])
        ok = t >= 0
        out = {}
        for nm in names:
            v = np.full(len(pts), np.nan)
            if ok.any():
                a = self.xy[self.tris[t[ok], 0]]
                # x - a = M^T (l_b, l_c), M rows = edge vectors -> barycentric (l_b, l_c) = M^-T (x - a)
                lam = np.einsum("tji,tj->ti", self.Minv[t[ok]], pts[ok] - a)
                fv = self.f[nm][self.tris[t[ok]]]
                v[ok] = fv[:, 0] * (1 - lam.sum(1)) + fv[:, 1] * lam[:, 0] + fv[:, 2] * lam[:, 1]
            out[nm] = v
        return out


def sutherland(T, mu0, T0):
    return mu0 * T ** 1.5 / (T + T0)


def wall_node_features(P, pf, wall_ids_plane, flow, D, U_dir=(1.0, 0.0), window_half=None,
                       sigma_v=1.0, sigma_T=1.0, dn=None, gas=None):
    """Deploy-consistent features at every wall node (in the order of P).

    Wall pressure: p_w is the wall-node pressure, the NS normal traction (tau_nn
    = 0 at a no-slip wall). It is ~5 % below the value one wall mean free path
    out (Kn 0.01 stagnation line: 164 Pa at the wall rising smoothly to 172.5 Pa
    by 50 um, = pitot further out): in NS, p - tau_nn is what stays constant
    across the layer. p_probe (10 first-cell heights out) is kept as a
    feature/diagnostic; rho_w = p_w / (R T_wall)."""
    n = len(P)
    xy = pf.xy
    # wall nodes of the plane matched to the polyline points
    from scipy.spatial import cKDTree
    tree = cKDTree(xy[wall_ids_plane])
    d, j = tree.query(P)
    if d.max() > 1e-9:
        raise ValueError("wall polyline and CFD wall nodes differ (max %.3g m)" % d.max())
    node = wall_ids_plane[j]                                  # plane-local index of wall point i
    # node normals / tangents: average of the two adjacent segment normals
    ns = G.outward_normals(P)
    nn = ns + np.roll(ns, 1, axis=0)
    nn /= np.linalg.norm(nn, axis=1)[:, None]
    tt = np.column_stack((nn[:, 1], -nn[:, 0]))               # clockwise along the wall
    gT, grho, gp = pf.node_grad("T")[node], pf.node_grad("rho")[node], pf.node_grad("p")[node]
    gux, guy = pf.node_grad("ux")[node], pf.node_grad("uy")[node]
    rho_node, p, T = pf.f["rho"][node], pf.f["p"][node], pf.f["T"][node]
    h = 10.0 * (dn if dn else 1e-4 * D)
    p_probe = pf.interp(P + h * nn, ("p",))["p"]
    rho = p / (flow["gas_constant"] * T)
    # wall-adjacent gradients are one-sided P1 by construction (only fluid triangles touch the wall)
    dTdn = (gT * nn).sum(1); dTds = (gT * tt).sum(1)
    drdn = (grho * nn).sum(1); dpds = (gp * tt).sum(1)
    # du_t/dn: velocity component along t, differentiated along n
    dutdn = tt[:, 0] * (gux * nn).sum(1) + tt[:, 1] * (guy * nn).sum(1)
    mu = sutherland(T, flow["sutherland_constant"], flow["sutherland_reference_temperature"])
    cp = flow["gamma"] * flow["gas_constant"] / (flow["gamma"] - 1)
    kcond = cp * mu / flow["prandtl"]
    gs = GAS.get(gas or flow.get("gas", "argon"))
    lam = gs.mfp(rho, T)                                      # gas.py: argon VHS; air = SPARTA's lambda
    g = flow["gamma"]
    # first-order (linear) Maxwell slip / Smoluchowski jump, decision M3 ...
    xi = (2 - sigma_v) / sigma_v * lam                                    # slip length
    zeta = (2 - sigma_T) / sigma_T * 2 * g / (g + 1) * lam / flow["prandtl"]  # jump length
    u_slip_lin, T_jump_lin = xi * dutdn, zeta * dTdn
    # ... and its bounded form used for the base Maxwellian: the CFD solution
    # itself at the slip/jump distance (identical to first order in lam; bounded by
    # the CFD values where lam is large, e.g. the near-vacuum wake, where the
    # linear form diverges). Probe distance capped at h_cap.
    h_cap = 0.25 * D
    pu = pf.interp(P + np.minimum(xi, h_cap)[:, None] * nn, ("ux", "uy"))
    pt_ = pf.interp(P + np.minimum(zeta, h_cap)[:, None] * nn, ("T",))
    u_slip = np.where(np.isfinite(pu["ux"]), pu["ux"] * tt[:, 0] + pu["uy"] * tt[:, 1], u_slip_lin)
    T_jump = np.where(np.isfinite(pt_["T"]), pt_["T"] - T, T_jump_lin)
    a_s = np.sqrt(g * flow["gas_constant"] * T)
    gu = np.sqrt((gux ** 2).sum(1) + (guy ** 2).sum(1))
    kn_gll = lam * np.max(np.vstack((np.linalg.norm(grho, axis=1) / rho, np.linalg.norm(gT, axis=1) / T,
                                     gu / a_s)), axis=0)
    seglen = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    wh = window_half if window_half is not None else 5 * seglen.mean()
    geo = [G.local_features(P, G.window_segments(P, i, wh), D, U_dir) for i in range(n)]
    out = {"x": P[:, 0], "y": P[:, 1], "nx": nn[:, 0], "ny": nn[:, 1],
           "rho_w": rho, "n_w": rho / gs.m_mean, "p_w": p, "p_probe": p_probe, "rho_wnode": rho_node,
           "T_w": T, "lam_w": lam,
           "dTdn": dTdn, "dTds": dTds, "drhodn": drdn, "dpds": dpds, "dutdn": dutdn,
           "u_slip": u_slip, "T_jump": T_jump, "T_gas": T + T_jump,
           "u_slip_lin": u_slip_lin, "T_jump_lin": T_jump_lin, "slip_len": xi, "jump_len": zeta,
           "tau_w": mu * dutdn, "q_w": kcond * dTdn, "Kn_GLL": kn_gll, "mu_w": mu}
    for key in ("kappa", "kappa_L", "alpha", "theta_c", "r_c_L", "s_frac"):
        out["geo_" + key] = np.array([g_[key] for g_ in geo])
    return out


def station_features(P, nodef, manifest, pf, D, n_mc=4000, seed=0, U_dir=(1.0, 0.0)):
    """Per station: node features averaged over the station's wall nodes, the
    station's geometry, and diagnostic station-area averages of the fields."""
    meta = json.load(open(manifest["json"]))
    geo = {g["index"]: g for g in S_.read_station_file(manifest["txt"])}
    seglen = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    rng = np.random.default_rng(seed)
    from matplotlib.path import Path
    body = Path(P)
    rows = []
    for sm in meta["stations"]:
        k = sm["station"]
        segs = S_.station_segments(sm, len(P))                   # wrap-aware (L8)
        nodes = np.unique(np.r_[segs, (segs[-1] + 1) % len(P)])
        # length weights of the nodes along the station's arc (trapezoid)
        w = np.zeros(len(P))
        w[segs] += 0.5 * seglen[segs]; w[(segs + 1) % len(P)] += 0.5 * seglen[segs]
        wn = w[nodes] / w[nodes].sum()
        row = {"station": k, "wall_segments": [int(segs[0]), int(segs[-1])], "segs": segs.tolist(),
               "corner": bool(sm.get("corner", False))}
        for key, v in nodef.items():
            if key in ("x", "y"):
                continue
            row[key] = float((v[nodes] * wn).sum())
        gf = G.local_features(P, segs, D, U_dir)
        for key in ("kappa", "kappa_L", "alpha", "theta_c", "r_c_L", "s_frac"):
            row["geo_" + key] = gf[key]
        # station-area averages (diagnostic: depend on the DSMC delta)
        pts = []
        for part in geo[k]["parts"]:
            poly = S_.polygon(part, n_arc=720)
            if len(poly) < 3:
                continue
            tri = [(poly[0], poly[j], poly[j + 1]) for j in range(1, len(poly) - 1)]
            ta = np.array([S_._shoelace(np.array(t)) for t in tri])
            m = max(16, int(n_mc * ta.sum() / max(S_.gas_area(geo[k], P), 1e-300)))
            pick = rng.choice(len(tri), m, p=ta / ta.sum())
            u, v = rng.random(m), rng.random(m)
            f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
            a0 = np.array([t[0] for t in tri])[pick]; a1 = np.array([t[1] for t in tri])[pick]
            a2 = np.array([t[2] for t in tri])[pick]
            pts.append(a0 + u[:, None] * (a1 - a0) + v[:, None] * (a2 - a0))
        pts = np.vstack(pts)
        pts = pts[~body.contains_points(pts)]
        iv = pf.interp(pts, ("rho", "p", "T", "ux", "uy"))
        nh, th = np.array(sm["normal"]), np.array(sm["tangent"])
        ok = np.isfinite(iv["rho"])
        row["area_rho"] = float(np.mean(iv["rho"][ok])); row["area_T"] = float(np.mean(iv["T"][ok]))
        row["area_p"] = float(np.mean(iv["p"][ok]))
        row["area_ut"] = float(np.mean(iv["ux"][ok] * th[0] + iv["uy"][ok] * th[1]))
        row["area_un"] = float(np.mean(iv["ux"][ok] * nh[0] + iv["uy"][ok] * nh[1]))
        row["area_points"] = int(ok.sum())
        rows.append(row)
    return rows


def extract(aerof_root, sim, sparta_case, station_set="stage3_00_thin", U_dir=(1.0, 0.0), D=None,
            postpro=None, out_tag=""):
    """Everything for one (AERO-F case, SPARTA case) pair; writes cfd_stations.{json,npz}.
    D = the reference length L (default: the AERO-F case's `ref_length`; argon cylinder 0.3048 m)."""
    case = json.load(open(os.path.join(aerof_root, "case.json")))
    if D is None:
        D = float(case.get("ref_length", 0.3048))
    flow = case["flow"]
    top = os.path.join(aerof_root, "sources", sim + ".top")
    pp = postpro or os.path.join(aerof_root, "simulations", sim, "postpro")
    ids, xy, tris, wall = read_plane(top)
    vel = read_xpost_last(os.path.join(pp, "Velocity.xpost"))[ids]
    fields = {"rho": read_xpost_last(os.path.join(pp, "Density.xpost"))[ids],
              "p": read_xpost_last(os.path.join(pp, "Pressure.xpost"))[ids],
              "T": read_xpost_last(os.path.join(pp, "Temperature.xpost"))[ids],
              "ux": vel[:, 0], "uy": vel[:, 1]}
    pf = PlaneField(xy, tris, fields)
    loc = -np.ones(ids.max() + 1, int); loc[ids] = np.arange(len(ids))
    wall_local = loc[wall]
    from rarefied.sparta import stage2
    cg = json.load(open(os.path.join(sparta_case, "case_gas.json")))
    P = stage2.read_surf(os.path.join(sparta_case, cg["surf"]))
    nodef = wall_node_features(P, pf, wall_local, flow, D, U_dir, dn=case.get("dn_m"))
    out_dir = os.path.join(sparta_case, "out", station_set)
    man = {"json": os.path.join(out_dir, "stations.json"), "txt": os.path.join(out_dir, "stations.txt")}
    rows = station_features(P, nodef, man, pf, D, U_dir=U_dir)
    res = {"aerof_root": aerof_root, "sim": sim, "sparta_case": sparta_case, "station_set": station_set,
           "flow": flow, "stations": rows}
    with open(os.path.join(aerof_root, "cfd_stations%s.json" % out_tag), "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(os.path.join(aerof_root, "cfd_wall_nodes%s.npz" % out_tag), **nodef)
    return res, nodef
