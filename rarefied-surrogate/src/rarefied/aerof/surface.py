"""Wall surface quantities from an AERO-F solution: C_P, C_F, C_H vs Phi.

Handoff section 8.1. Stage [4b] post-processing.

WHY A RECONSTRUCTION IS NEEDED AT ALL. C_P and C_H come straight out of AERO-F
(nodal `Pressure`, and `HeatFluxPerUnitSurface` which TsOutput.C:126 scales by
power/length^2, i.e. already per unit area). C_F does not:

  * `SkinFrictionCoefficient` hardcodes `Vec3D t(1.0, 0.0, 0.0)`
    (PostFcn.C:1246) and returns 2*F_x/|n| -- the x-component of the viscous
    traction. On a cylinder the surface tangent rotates through 360 degrees and
    F_x = F_n cos(th) - F_t sin(th) mixes the normal and tangential parts
    irrecoverably.
  * There is no distributed/nodal force output; `Force` is integrated only.

So the tangential traction is rebuilt here from the attached tetrahedron's P1
shape-function gradients -- which is *bit-for-bit the operator AERO-F uses
internally* before it contracts with the face normal (PostFcn.C:1256 for
viscous traction, :1834 for heat flux). This is a strict subset of Contract D:
traction only, no slip correction, no Kn_local, no station manifest.

PHI CONVENTION. With Alpha = Beta = 0 the freestream is along +x
(DistTimeState.C:321-323), so the flow strikes the body on its -x side and the
front stagnation point is at (-R, 0). Station 0 is anchored at (+R, 0) by M13,
i.e. 180 degrees away. Phi is therefore measured from the UPSTREAM stagnation
point, 0 at the front and 180 at the rear, matching the handoff section 7.
`extract` asserts that C_P actually peaks near Phi = 0 rather than assuming it.
"""

import numpy as np


def read_xpost(path):
    """Read an ASCII xpost scalar or vector field written by `sower -merge`.

    Format: a header line, the node count, a timestamp, then one record per
    node (1 value for a scalar, 3 for a vector).
    """
    with open(path) as f:
        header = f.readline()
        n = int(f.readline())
        f.readline()                                  # timestamp
        rows = [f.readline().split() for _ in range(n)]
    arr = np.array([[float(v) for v in r] for r in rows])
    return (arr[:, 0] if arr.shape[1] == 1 else arr), header.strip()


def read_deck_freestream(path):
    """Mach / Density / Pressure / wall Temperature from a FluidFile.

    Parses the Inlet and Wall blocks only. Needed because the deck is what
    actually ran: solver exploration is done by hand-editing it, so it can
    disagree with the case config it was generated from.
    """
    import re
    txt = open(path).read()

    def block(name):
        m = re.search(r"under\s+%s\s*\{(.*?)\n\s*\}" % name, txt, re.S)
        return m.group(1) if m else ""

    def num(src, key):
        m = re.search(r"\b%s\s*=\s*([-\d.eE+]+)\s*;" % key, src)
        return float(m.group(1)) if m else None

    inlet, wall = block("Inlet"), block("Wall")
    return {"mach": num(inlet, "Mach"), "density": num(inlet, "Density"),
            "pressure": num(inlet, "Pressure"),
            "alpha": num(inlet, "Alpha"), "beta": num(inlet, "Beta"),
            "wall_temperature": num(wall, "Temperature")}


def reconcile_flow_with_deck(flow, deck_path, rtol=1e-6):
    """Return `flow` with normalisers recomputed from the deck if it differs.

    Coefficients must be normalised by the freestream that actually ran. When
    the deck disagrees with the config, this recomputes u_inf / q_inf / q3_inf
    from the deck, prints what changed, and sets `deck_differs` so the caller
    can suppress a target comparison that no longer applies.
    """
    import numpy as _np
    d = read_deck_freestream(deck_path)
    out = dict(flow)
    diffs = []
    for k in ("mach", "density", "pressure", "wall_temperature"):
        if d.get(k) is None:
            continue
        ref = float(flow.get(k, float("nan")))
        if not _np.isfinite(ref) or abs(d[k] - ref) > rtol * max(abs(ref), 1e-30):
            diffs.append((k, ref, d[k]))
            out[k] = d[k]
    if not diffs:
        out["deck_differs"] = False
        return out

    g = float(out["specific_heat_ratio"])
    R = float(out["ideal_gas_constant"])
    T = float(out["pressure"]) / (float(out["density"]) * R)
    u = float(out["mach"]) * _np.sqrt(g * R * T)
    out.update(temperature=T, u_inf=u,
               q_inf=0.5 * float(out["density"]) * u ** 2,
               q3_inf=0.5 * float(out["density"]) * u ** 3,
               deck_differs=True)

    print("** the deck differs from the case config; normalising with the DECK:")
    for k, a, b in diffs:
        print("     %-18s config %-14.6g deck %-14.6g" % (k, a, b))
    print("     recomputed: T_inf %.1f K  u_inf %.1f m/s  q_inf %.4g Pa  "
          "q3_inf %.4g" % (T, u, out["q_inf"], out["q3_inf"]))
    T_stag = T * (1.0 + 0.5 * (g - 1.0) * float(out["mach"]) ** 2)
    print("     T_stag %.0f K vs T_wall %.0f K -> wall heat flux should be %s"
          % (T_stag, float(out["wall_temperature"]),
             "POSITIVE (gas heats wall)" if T_stag > float(out["wall_temperature"])
             else "NEGATIVE (wall heats gas)"))
    return out


def p1_gradients(nodes, tets):
    """Gradients of the P1 shape functions for each tet: (T, 4, 3).

    Same construction as Elem::computeGradientP1Function. For a tet with
    vertices x0..x3, grad(phi_i) is the i-th row of the inverse of the Jacobian
    augmented with the partition-of-unity row, so sum_i grad(phi_i) = 0.
    Returns (grads, volumes).
    """
    p = nodes[tets]                                   # (T, 4, 3)
    # Build [[1,x0],[1,x1],[1,x2],[1,x3]] and invert: the gradient of phi_i is
    # columns 1..3 of row i of the inverse.
    m = np.concatenate([np.ones((len(tets), 4, 1)), p], axis=2)   # (T,4,4)
    inv = np.linalg.inv(m)                                        # (T,4,4)
    grads = np.transpose(inv[:, 1:4, :], (0, 2, 1))               # (T,4,3)
    v1 = p[:, 1] - p[:, 0]
    v2 = p[:, 2] - p[:, 0]
    v3 = p[:, 3] - p[:, 0]
    vol = np.einsum("ij,ij->i", v3, np.cross(v1, v2)) / 6.0
    return grads, vol


def _face_to_tet_map(tets, faces):
    """For each face, the index of a tet containing all three of its nodes."""
    owner = {}
    for ti, t in enumerate(tets):
        for combo in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            owner.setdefault(tuple(sorted(t[list(combo)])), ti)
    out = np.full(len(faces), -1, dtype=np.int64)
    for fi, f in enumerate(faces):
        out[fi] = owner.get(tuple(sorted(f)), -1)
    return out


def sutherland(T, mu0, T0):
    return mu0 * T ** 1.5 / (T + T0)


def wall_traction(mesh, wall_faces, velocity, temperature, mu0, T0,
                  bulk_ratio=-2.0 / 3.0):
    """Viscous traction vector on each wall face, and its outward normal.

    Rebuilds tau = mu*(grad u + grad u^T) + lambda*div(u)*I from the attached
    tet's P1 gradients and contracts with the outward unit normal, mirroring
    PostFcnNS::computeViscousForce. `bulk_ratio` is lambda/mu; -2/3 is Stokes'
    hypothesis, which is exact for a monatomic gas.

    Returns (traction (F,3), normal (F,3), area (F,)).
    """
    owner = _face_to_tet_map(mesh.tets, wall_faces)
    if (owner < 0).any():
        raise ValueError("%d wall faces have no owning tet -- mesh/face "
                         "mismatch" % int((owner < 0).sum()))
    grads, _vol = p1_gradients(mesh.nodes, mesh.tets[owner])
    tn = mesh.tets[owner]                                     # (F,4)

    u = velocity[tn]                                          # (F,4,3)
    # grad u [f, i, j] = d u_i / d x_j = sum_k u[f,k,i] * grads[f,k,j]
    du = np.einsum("fki,fkj->fij", u, grads)
    div = np.einsum("fii->f", du)
    T_cg = temperature[tn].mean(axis=1)
    mu = sutherland(T_cg, mu0, T0)
    lam = bulk_ratio * mu

    tau = mu[:, None, None] * (du + np.transpose(du, (0, 2, 1)))
    tau += (lam * div)[:, None, None] * np.eye(3)[None, :, :]

    # Body-outward unit normal, i.e. pointing from the wall INTO the fluid.
    # That is the convention the force integral needs: the force on the body is
    # integral of (-p*n + tau.n) dA with n pointing away from the body.
    #
    # The owning tet's fourth (off-face) vertex is by construction in the fluid,
    # so the correct normal has a POSITIVE dot with (that vertex - centroid).
    # Getting this backwards silently flips the sign of the drag, so it is
    # asserted against the radial direction in the tests.
    p = mesh.nodes[wall_faces]
    nvec = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = 0.5 * np.linalg.norm(nvec, axis=1)
    nhat = nvec / np.linalg.norm(nvec, axis=1)[:, None]
    centroid = p.mean(axis=1)
    opposite = np.array([
        [x for x in tn[f] if x not in set(wall_faces[f])][0]
        for f in range(len(wall_faces))])
    to_fluid = mesh.nodes[opposite] - centroid
    flip = np.einsum("fj,fj->f", nhat, to_fluid) < 0.0
    nhat[flip] *= -1.0

    traction = np.einsum("fij,fj->fi", tau, nhat)
    return traction, nhat, area


def extract(mesh, curve, resolved, fields, flow, group_wall="StickMoving_1"):
    """Per-wall-face C_P, C_F, C_H vs Phi, plus the integrated quantities.

    `fields` maps name -> nodal array: needs Pressure, Temperature, Velocity,
    and (optionally) HeatFluxPerUnitSurface. `flow` is the case config's flow
    section.
    """
    ax = list(resolved.get("plane_axes", (0, 1)))
    faces = mesh.tris_of(group_wall)
    p = mesh.nodes[faces]
    cent = p.mean(axis=1)

    q_inf = float(flow["q_inf"])
    q3_inf = float(flow["q3_inf"])
    p_inf = float(flow["pressure"])

    # -- Phi: 0 at the UPSTREAM stagnation point ---------------------------
    # Freestream is along +x (Alpha = Beta = 0), so the flow hits the -x side.
    th = np.degrees(np.arctan2(cent[:, ax[1]], cent[:, ax[0]]))
    phi = 180.0 - np.abs(th)

    # -- C_P ----------------------------------------------------------------
    pw = fields["Pressure"][faces].mean(axis=1)
    cp = (pw - p_inf) / q_inf

    # -- C_F: tangential traction, reconstructed ---------------------------
    trac, nhat, area = wall_traction(
        mesh, faces, fields["Velocity"], fields["Temperature"],
        float(flow["sutherland_constant"]),
        float(flow["sutherland_reference_temperature"]))
    t_n = np.einsum("fj,fj->f", trac, nhat)
    t_tan = trac - t_n[:, None] * nhat
    # Signed by the in-plane tangent, so C_F changes sign across stagnation.
    tang = np.zeros_like(nhat)
    tang[:, ax[0]] = -nhat[:, ax[1]]
    tang[:, ax[1]] = nhat[:, ax[0]]
    cf = np.einsum("fj,fj->f", t_tan, tang) / q_inf

    out = {"phi": phi, "cp": cp, "cf": cf, "area": area,
           "centroid": cent, "normal": nhat,
           "tangential_traction": np.linalg.norm(t_tan, axis=1)}

    # -- C_H ----------------------------------------------------------------
    if "HeatFluxPerUnitSurface" in fields:
        qw = fields["HeatFluxPerUnitSurface"][faces].mean(axis=1)
        out["q_wall"] = qw
        out["ch"] = qw / q3_inf

    # -- integrated: drag per unit length ----------------------------------
    # Pressure acts along -n; viscous traction is already a force per area.
    force = (-(pw - p_inf)[:, None] * nhat + trac) * area[:, None]
    total = force.sum(axis=0)
    thickness = resolved["thickness"]
    out["force_total"] = total
    out["drag_per_length"] = float(total[ax[0]] / thickness)
    out["lift_per_length"] = float(total[ax[1]] / thickness)
    out["spanwise_force"] = float(total[resolved.get("extrude_axis_index", 2)])

    # -- peak heating: averaged within 1 degree of stagnation --------------
    if "ch" in out:
        near = phi <= 1.0
        out["peak_heat_n_faces"] = int(near.sum())
        out["peak_heat"] = (float(np.average(out["q_wall"][near],
                                             weights=area[near]))
                            if near.any() else float("nan"))

    # -- sanity checks that do not need Lofthouse --------------------------
    checks = {}
    i_max = int(np.argmax(cp))
    checks["cp_max"] = float(cp[i_max])
    checks["cp_max_phi"] = float(phi[i_max])
    checks["cp_peaks_at_stagnation"] = bool(phi[i_max] < 5.0)
    # top/bottom symmetry: the body and flow are symmetric about y = 0
    upper = cent[:, ax[1]] > 0
    if upper.any() and (~upper).any():
        b = np.linspace(0, 180, 37)
        iu = np.digitize(phi[upper], b)
        il = np.digitize(phi[~upper], b)
        du = np.array([cp[upper][iu == k].mean() if (iu == k).any() else np.nan
                       for k in range(1, len(b))])
        dl = np.array([cp[~upper][il == k].mean() if (il == k).any() else np.nan
                       for k in range(1, len(b))])
        m = np.isfinite(du) & np.isfinite(dl)
        checks["cp_symmetry_max_abs_diff"] = float(np.abs(du[m] - dl[m]).max())
    out["checks"] = checks
    return out


def report(res, flow, targets=None):
    """Human-readable section 8.1 / section 9 summary. Interprets, not diffs."""
    L = []
    a = L.append
    c = res["checks"]
    a("wall faces %d" % len(res["phi"]))
    a("")
    a("C_P max %.4f at Phi = %.2f deg   (stagnation C_P should be ~1)"
      % (c["cp_max"], c["cp_max_phi"]))
    if not c["cp_peaks_at_stagnation"]:
        a("  ** C_P does not peak near Phi=0: the Phi convention or the flow")
        a("     direction is wrong, not the solution.")
    if "cp_symmetry_max_abs_diff" in c:
        a("top/bottom C_P symmetry: max |diff| = %.3e  (asymmetry means a mesh"
          % c["cp_symmetry_max_abs_diff"])
        a("  or convergence problem, per the handoff section 9 checklist)")
    a("")
    a("drag per unit length  %12.4f N/m" % res["drag_per_length"])
    a("lift per unit length  %12.4e N/m  (should be ~0 by symmetry)"
      % res["lift_per_length"])
    a("spanwise force        %12.4e N    (should be ~0: nothing crosses the"
      % res["spanwise_force"])
    a("                                    side planes when Alpha=0)")
    if "peak_heat" in res:
        a("peak heating          %12.1f W/m^2  (averaged over %d faces within"
          % (res["peak_heat"], res["peak_heat_n_faces"]))
        a("                                    1 deg of stagnation)")

    if targets and flow.get("deck_differs"):
        a("")
        a("-- target comparison SUPPRESSED --")
        a("The deck ran a different freestream (Mach %g) than the case config's"
          % float(flow["mach"]))
        a("targets were computed for, so the section-9 numbers do not apply.")
        a("Coefficients above use the DECK's freestream and are self-consistent.")
    elif targets:
        a("")
        a("-- vs Lofthouse (handoff section 9). INTERPRET, do not diff. --")
        d_cfd = targets.get("drag_per_length_cfd")
        if d_cfd:
            rel = 100 * (res["drag_per_length"] - d_cfd) / d_cfd
            a("drag/len %.4f vs CFD %.4f  (%+.2f%%)  target: within 1-2%%"
              % (res["drag_per_length"], d_cfd, rel))
        h_cfd = targets.get("peak_heat_cfd")
        h_exp = targets.get("peak_heat_expected_aerof")
        if "peak_heat" in res and h_cfd and h_exp:
            a("peak heat %.0f  vs CFD %.0f  vs expected AERO-F %.0f"
              % (res["peak_heat"], h_cfd, h_exp))
            r_cfd = res["peak_heat"] / h_cfd
            if r_cfd > 0.99:
                a("  ** lands ON the Lofthouse CFD value, not ~0.94x it.")
                a("     Suspect the wrong (higher-T) viscosity: the fitted")
                a("     Sutherland should run ~6%% low at post-shock T.")
            elif r_cfd < 0.85:
                a("  ** far below the expected value (%.2fx CFD)." % r_cfd)
                a("     Suspect under-resolved near-wall spacing: refine dn.")
            else:
                a("  consistent with the expected fitted-Sutherland offset")
                a("  (%.2fx the CFD value; ~0.94 is the documented artefact)."
                  % r_cfd)
    return "\n".join(L)
