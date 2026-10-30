"""Wall heat flux and full tangential skin friction from AERO-F xpost output.

These are generalised copies of the two scripts that sit beside the run24 case
($SCRATCH/rs_argon_run24/pp_heat_flux.py and pp_skin_friction.py). The maths is
unchanged; three things differ:

  * every path comes from arguments instead of being hard-coded;
  * the gas and freestream constants are parsed from the AERO-F deck
    (FluidFileABL2 by default), so they cannot drift from the run;
  * wall nodes are taken from the StickMoving element set in the .top file,
    not from "SkinFriction is nonzero somewhere", which misses any wall node
    where the friction happens to be exactly zero.

Per wall triangle, the attached tet supplies a constant gradient (P1), and the
transport properties are evaluated at the tet-centroid temperature:

  heat flux     q_n = -kappa grad(T) . n   (n points out of the fluid, so
                q_n > 0 is heat into the wall); this is PostFcnNS::computeHeatPower.
                Written as  Ch = q_n / (1/2 rho_inf U_inf^3).
  skin friction t = -tau . n,  as in PostFcnNS::computeViscousForce.
                Written as  Cf = 2 |t_tan| / (rho_inf U_inf^2), signed by t_x.
                AERO-F's own SkinFriction keeps only 2 t_x / (rho U^2).

Face values go to nodes by area-weighted averaging, as AERO-F does. Each output
is checked against AERO-F's own output: HFpUS for the heat flux, the x
component of SkinFriction for the friction.
"""

import os
import re

import numpy as np


def parse_deck(path):
    """Gas model and Inlet constants from an AERO-F deck (comments stripped)."""
    txt = open(path).read()
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"//[^\n]*", "", txt)

    def num(key, block=None):
        src = txt
        if block:
            m = re.search(r"under\s+%s\s*\{(.*?)\}" % block, txt, flags=re.S)
            src = m.group(1)
        m = re.search(r"\b%s\s*=\s*([-+0-9.eE]+)\s*;" % key, src)
        if not m:
            raise KeyError("%s not found in %s" % (key, path))
        return float(m.group(1))

    c = {
        "gamma": num("SpecificHeatRatio"), "R": num("IdealGasConstant"),
        "prandtl": num("Prandtl"), "C1": num("SutherlandConstant"),
        "S": num("SutherlandReferenceTemperature"),
        "mach": num("Mach", "Inlet"), "rho_inf": num("Density", "Inlet"),
        "p_inf": num("Pressure", "Inlet"),
    }
    c["cp"] = c["gamma"] * c["R"] / (c["gamma"] - 1)
    c["u_inf"] = c["mach"] * np.sqrt(c["gamma"] * c["p_inf"] / c["rho_inf"])
    return c


def read_top(fn, wall_prefix="StickMoving"):
    """Node coordinates, tets (0-based) and the wall node mask from a .top."""
    nodes, tets, wall, section = [], [], [], None
    for line in open(fn):
        w = line.split()
        if not w:
            continue
        if w[0] in ("Nodes", "Elements"):
            section = w[1]
        elif section == "FluidNodes":
            nodes.append(w[1:4])
        elif section == "FluidMesh":
            tets.append(w[2:6])
        elif section is not None and section.startswith(wall_prefix):
            wall.extend(w[2:5])
    X = np.array(nodes, float)
    mask = np.zeros(len(X), bool)
    mask[np.array(wall, int) - 1] = True
    return X, np.array(tets, int) - 1, mask


def read_xpost(fn):
    """List of (time line, values array) for every step in an xpost file."""
    lines = open(fn).read().splitlines()
    n = int(lines[1])
    return [(lines[i], np.array([l.split() for l in lines[i + 1:i + 1 + n]], float))
            for i in range(2, len(lines), n + 1)]


class WallFaces:
    """Wall triangles with their attached tets, normals and P1 gradient operator."""

    def __init__(self, X, tets, wall):
        self.X, self.wall = X, wall
        t = tets[wall[tets].sum(1) == 3]
        t = np.array([np.r_[r[wall[r]], r[~wall[r]]] for r in t])
        a, b, c, d = (X[t[:, i]] for i in range(4))
        n = 0.5 * np.cross(b - a, c - a)
        n *= np.sign(np.einsum("ij,ij->i", n, a - d))[:, None]   # out of the fluid
        self.tets = t
        self.area = np.linalg.norm(n, axis=1)
        self.nh = n / self.area[:, None]
        self.D = np.stack([b - a, c - a, d - a], axis=1)

    def grad(self, f):
        """P1 gradient per face of a nodal field f (N,) or (N, k) -> (F, 3[, k])."""
        ft = f[self.tets]
        return np.linalg.solve(self.D, ft[:, 1:] - ft[:, :1])

    def to_nodes(self, q):
        X = self.X
        num, den = np.zeros(len(X)), np.zeros(len(X))
        np.add.at(num, self.tets[:, :3], (self.area * q)[:, None])
        np.add.at(den, self.tets[:, :3], self.area[:, None])
        return np.divide(num, den, out=np.zeros(len(X)), where=den > 0)


def _mu(c, T):
    return c["C1"] * T**1.5 / (T + c["S"])


def heat_flux(top, postpro, deck, out_dir=None, out_name="PPHeatFlux"):
    c = parse_deck(deck)
    X, tets, wall = read_top(top)
    wf = WallFaces(X, tets, wall)
    q_ref = 0.5 * c["rho_inf"] * c["u_inf"]**3
    temp = read_xpost(os.path.join(postpro, "Temperature.xpost"))
    hf_path = os.path.join(postpro, "HFpUS.xpost")
    hf = read_xpost(hf_path) if os.path.exists(hf_path) else [None] * len(temp)
    out_path = os.path.join(out_dir or postpro, out_name + ".xpost")
    with open(out_path, "w") as out:
        out.write("Scalar %s under load for FluidNodes\n%d\n" % (out_name, len(X)))
        for (tline, T), ref in zip(temp, hf):
            Tc = T[wf.tets, 0].mean(1)
            kappa = c["cp"] * _mu(c, Tc) / c["prandtl"]
            gT = wf.grad(T[:, 0])
            qn = wf.to_nodes(-kappa * np.einsum("fi,fi->f", gT, wf.nh))
            if ref is not None:
                r = ref[1][:, 0]
                err = np.abs(qn - r)[wall].max() / max(np.abs(r).max(), 1e-300)
                print("time %-12s max |q_n - AERO-F HFpUS| / max = %.2e"
                      % (tline.strip(), err))
            out.write(tline + "\n")
            out.writelines("% .4E\n" % v for v in qn / q_ref)
    return out_path


def skin_friction(top, postpro, deck, out_dir=None, out_name="PPSkinFriction"):
    c = parse_deck(deck)
    X, tets, wall = read_top(top)
    wf = WallFaces(X, tets, wall)
    rho_u2 = c["gamma"] * c["p_inf"] * c["mach"]**2
    vel = read_xpost(os.path.join(postpro, "Velocity.xpost"))
    temp = read_xpost(os.path.join(postpro, "Temperature.xpost"))
    cf_path = os.path.join(postpro, "SkinFriction.xpost")
    cfr = read_xpost(cf_path) if os.path.exists(cf_path) else [None] * len(vel)
    out_path = os.path.join(out_dir or postpro, out_name + ".xpost")
    nh = wf.nh
    with open(out_path, "w") as out:
        out.write("Scalar %s under load for FluidNodes\n%d\n" % (out_name, len(X)))
        for (tline, u), (_, T), ref in zip(vel, temp, cfr):
            G = wf.grad(u)                                 # G[f, k, i] = du_i/dx_k
            mu = _mu(c, T[wf.tets, 0].mean(1))
            div = np.trace(G, axis1=1, axis2=2)
            tau = mu[:, None, None] * (G + G.transpose(0, 2, 1)
                                       - 2 / 3 * div[:, None, None] * np.eye(3))
            t = -np.einsum("fij,fj->fi", tau, nh)
            t_tan = t - np.einsum("fi,fi->f", t, nh)[:, None] * nh
            cf = 2 * np.linalg.norm(t_tan, axis=1) / rho_u2 * np.sign(t_tan[:, 0])
            if ref is not None:
                cfx = wf.to_nodes(2 * t[:, 0] / rho_u2)
                r = ref[1][:, 0]
                err = np.abs(cfx - r)[wall].max() / max(np.abs(r).max(), 1e-300)
                print("time %-12s max |Cf_x - AERO-F SkinFriction| / max = %.2e"
                      % (tline.strip(), err))
            out.write(tline + "\n")
            out.writelines("% .4E\n" % v for v in wf.to_nodes(cf))
    return out_path
