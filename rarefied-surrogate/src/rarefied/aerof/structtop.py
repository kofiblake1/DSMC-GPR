"""Coarse structural .top of the body, for AERO-F's TriangleSet inputs.

AERO-F-2's `ArtificialBoundaryLayer[i].TriangleSet.SurfaceGeometry` (and the
other TriangleSet consumers) read a sower-style .top and turn every element
into a CGAL `Triangle_3` (GeometricQuery.C:609-627). The wall distance is the
unsigned *3D* point-to-nearest-triangle distance -- nothing projects onto the
shape plane. A flat cross-section triangulation would therefore only be exact
for fluid nodes in its own plane; our slab has nodes on both z = 0 and z = t.
What is built here is instead the wall contour extruded across the slab: an
open strip, 2 triangles per wall segment, which gives the exact in-plane wall
distance at every spanwise position. It need not be closed: the boundary
layer only uses distance / closest point / direction, never `isinside`.

Chain:  gmsh .geo -> .msh (inspectable) -> AERO-S deck -> `aeros -t` -> .top

The structural vertices are a subset of the fluid wall nodes, phased so that
the leading-edge node (most upstream along the freestream) is always one of
them; its coordinates are the natural `X0/Y0/Z0` for the boundary layer.

AERO-F's reader (FSI/DynamicNodalTransfer.cpp:432-577) ignores the element
type column, takes the face id from the text after the last '_' of the
Elements name (hence "ABLWall_1"), and would parse the trailing
"Pattern default using ..." line that `aeros -t` always writes as a duplicate
of the last triangle -- so that line is stripped.
"""

import os
import subprocess

import numpy as np

from rarefied.aerof import geo as _geo
from rarefied.aerof import mshio as _mshio

_HERE = os.path.dirname(os.path.abspath(__file__))
AEROS_WRAPPER = os.path.join(_HERE, "aeros_env.sh")
# Read by the wrapper; recorded here so the record shows which binary ran.
AEROS = os.environ.get("AEROS", "/home/users/kofib/aero-s/bin/aeros")

NODE_SET = "ABLNodes"
ELEM_SET = "ABLWall_1"           # AERO-F face id = text after the last '_'
LE_GROUP = "LeadingEdge"
TOPO_TYPE = 15                   # 3-node shell; only the topology is used
CONTROL_NAME = "abl_struct"      # aeros -t output prefix; <= 31 chars


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def flow_direction(alpha_deg=0.0, beta_deg=0.0):
    """AERO-F freestream unit vector (DistTimeState.C:321-323; degrees,
    converted at IoDataCore.C:7626)."""
    a, b = np.radians(alpha_deg), np.radians(beta_deg)
    return np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])


def to_xyz(curve, plane_axes, offset=0.0, extrude_index=None):
    """(N,2) plane curve -> (N,3), with the extrusion coordinate = offset."""
    curve = np.asarray(curve, dtype=float)
    out = np.zeros((len(curve), 3))
    out[:, plane_axes[0]] = curve[:, 0]
    out[:, plane_axes[1]] = curve[:, 1]
    if extrude_index is not None:
        out[:, extrude_index] = offset
    return out


def leading_edge(curve, plane_axes, flow_dir):
    """Index of the wall node furthest upstream along `flow_dir`."""
    proj = to_xyz(curve, plane_axes) @ np.asarray(flow_dir, dtype=float)
    return int(np.argmin(proj))


def resolve_n_wall(n_surf, n_wall):
    """Nearest divisor of n_surf to the requested n_wall (ties -> coarser),
    so the structural vertices are every k-th fluid wall node exactly.
    `n_wall <= 0` (the default) means every wall node.

    Every wall node is the safe choice for ArtificialBoundaryLayer: with the
    Hybrid/LogLinear profiles a wall node a chord sagitta s off the strip
    starts with velocity fraction xi(s/delta), e.g. 0.6 of the inlet for the
    argon cylinder at 64 segments, which crashed the implicit start."""
    if n_wall <= 0 or n_wall >= n_surf:
        return n_surf
    divs = [d for d in range(3, n_surf + 1) if n_surf % d == 0]
    return min(divs, key=lambda d: (abs(d - n_wall), d))


def select_wall_nodes(n_surf, n_wall, le_index):
    """Every k-th wall index, phased to include `le_index`, in curve order."""
    k = n_surf // n_wall
    return np.sort((le_index + k * np.arange(n_wall)) % n_surf)


def _segment_distance(P, A, B):
    """|P - segment AB| for P (M,1,d) against segments A,B (1,S,d) -> (M,S)."""
    AB = B - A
    L2 = np.einsum("...k,...k->...", AB, AB)
    t = np.einsum("...k,...k->...", P - A, AB) / np.where(L2 > 0, L2, 1.0)
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(P - (A + t[..., None] * AB), axis=-1)


def chord_sagitta(curve, sel):
    """Max distance from the fine wall curve to the coarse closed polygon."""
    poly = np.asarray(curve)[sel]
    A, B = poly[None, :, :], np.roll(poly, -1, axis=0)[None, :, :]
    return float(_segment_distance(np.asarray(curve)[:, None, :], A, B)
                 .min(axis=1).max())


def point_triangle_distance(P, tri_xyz, chunk=2048):
    """Exact unsigned 3D distance from each point to the nearest triangle.

    Same quantity as AERO-F's `TriangleSet::distance`: the minimum over the
    in-face projection (when it lands inside) and the three edges.
    """
    P = np.asarray(P, dtype=float)
    a, b, c = (tri_xyz[None, :, i, :] for i in range(3))
    n = np.cross(b - a, c - a)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    v0, v1 = b - a, c - a
    d00 = np.einsum("...k,...k->...", v0, v0)
    d01 = np.einsum("...k,...k->...", v0, v1)
    d11 = np.einsum("...k,...k->...", v1, v1)
    den = d00 * d11 - d01 * d01
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk, None, :]
        h = np.einsum("...k,...k->...", p - a, n)
        q = p - h[..., None] * n - a
        d20 = np.einsum("...k,...k->...", q, v0)
        d21 = np.einsum("...k,...k->...", q, v1)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        face = np.where(inside, np.abs(h), np.inf)
        edge = np.minimum(np.minimum(_segment_distance(p, a, b),
                                     _segment_distance(p, b, c)),
                          _segment_distance(p, c, a))
        out[s:s + chunk] = np.minimum(face, edge).min(axis=1)
    return out


# --------------------------------------------------------------------------
# gmsh
# --------------------------------------------------------------------------

def write_struct_geo(path, pts_xyz, le_pos, extrude_index, span):
    """Strip .geo: one Line per coarse segment, extruded one layer.

    `pts_xyz` is the low ring (already at the low spanwise coordinate), in
    curve order; `le_pos` is the leading-edge row; `span` the extrusion length.
    """
    n = len(pts_xyz)
    ext = [0.0, 0.0, 0.0]
    ext[extrude_index] = span
    L = []
    a = L.append
    a("// Structural strip for AERO-F TriangleSet -- generated by rarefied.aerof.structtop")
    a("// Do not edit by hand; regenerate from the curve instead.")
    a("SetFactory(\"Built-in\");")
    a("")
    for i, p in enumerate(pts_xyz):
        a("Point(%d) = {%.17g, %.17g, %.17g};" % ((i + 1,) + tuple(p)))
    a("")
    for i in range(n):
        a("Line(%d) = {%d, %d};" % (i + 1, i + 1, (i + 1) % n + 1))
    # One element per segment: the vertices stay exactly the chosen wall nodes.
    a("Transfinite Curve {1:%d} = 2;" % n)
    a("")
    # No Recombine, so each extruded quad splits into 2 triangles.
    a("out[] = Extrude {%.17g, %.17g, %.17g} { Curve{1:%d}; Layers{1}; };"
      % (tuple(ext) + (n,)))
    a("")
    tag = ELEM_SET.rsplit("_", 1)[1]
    a("Physical Surface(\"%s\", %s) = Surface{:};" % (ELEM_SET, tag))
    a("Physical Point(\"%s\", 2) = {%d};" % (LE_GROUP, le_pos + 1))
    a("Mesh.ElementOrder = 1;")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return path


# --------------------------------------------------------------------------
# AERO-S
# --------------------------------------------------------------------------

def write_deck(path, control_name, nodes, tris):
    """Minimal AERO-S deck for `-t`: CONTROL + NODE + TOPO. MATERIAL/ATTR are
    not needed -- Top mode gives unattributed elements a dummy property
    (aero-s Driver.d/GeoSourceCore.C:1116-1146)."""
    L = ["CONTROL", '"%s"' % control_name, "1", '"%s"' % NODE_SET,
         '"%s"' % ELEM_SET, "NODE"]
    L += ["%d %.17g %.17g %.17g" % ((i + 1,) + tuple(p)) for i, p in enumerate(nodes)]
    L += ["*", "TOPO"]
    L += ["%d %d %d %d %d" % ((e + 1, TOPO_TYPE) + tuple(t + 1))
          for e, t in enumerate(tris)]
    L += ["*", "END"]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return path


def run_aeros_top(deck_path, control_name, log_path=None, timeout=600):
    """`aeros -t deck` in the deck's directory; returns the cleaned .top path."""
    workdir = os.path.dirname(os.path.abspath(deck_path)) or "."
    cmd = [AEROS_WRAPPER, "-t", os.path.basename(deck_path)]
    proc = subprocess.run(cmd, cwd=workdir, text=True, timeout=timeout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log_path:
        with open(log_path, "w") as f:
            f.write("%s   (cwd %s, AEROS=%s)\n\n%s"
                    % (" ".join(cmd), workdir, AEROS, proc.stdout))
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.strip().splitlines()[-25:])
        raise RuntimeError("aeros -t failed (exit %d):\n%s" % (proc.returncode, tail))
    top_path = os.path.join(workdir, control_name + ".top")
    if not os.path.exists(top_path):
        raise RuntimeError("aeros -t wrote no %s" % top_path)

    with open(top_path) as f:
        lines = f.readlines()
    kept = [ln for ln in lines if not ln.lstrip().startswith("Pattern")]
    with open(top_path, "w") as f:
        f.writelines(kept)
    return top_path


def read_struct_top(path):
    """Parse the strip .top back. Anything but the two expected blocks is an
    error, since AERO-F would read stray rows as elements."""
    headers, ids, xyz, eids, conn = [], [], [], [], []
    block = None
    with open(path) as f:
        for ln in f:
            p = ln.split()
            if not p:
                continue
            if p[0] in ("Nodes", "Elements"):
                headers.append(ln.strip())
                block = p[0]
            elif block == "Nodes":
                ids.append(int(p[0]))
                xyz.append([float(v) for v in p[1:4]])
            elif block == "Elements":
                eids.append(int(p[0]))
                conn.append([int(v) for v in p[2:]])
            else:
                raise ValueError("unexpected line in %s: %r" % (path, ln))
    return {"headers": headers, "node_ids": np.asarray(ids),
            "nodes": np.asarray(xyz), "elem_ids": np.asarray(eids),
            "conn": conn}


# --------------------------------------------------------------------------
# stage driver
# --------------------------------------------------------------------------

def write_scaled_top(src, dst, ref_length):
    """Copy of the strip .top with coordinates divided by `ref_length`.

    AERO-F divides the fluid mesh (and X0, Thickness, MinimumThickness) by
    `ReferenceState.Length`, but reads TriangleSet files unscaled
    (DistIcData.C:65 passes XScale = 1.0). This is the file to point
    `SurfaceGeometry` at whenever that length is not 1.
    """
    block = None
    with open(src) as f, open(dst, "w") as g:
        for ln in f:
            p = ln.split()
            if p and p[0] in ("Nodes", "Elements"):
                block = p[0]
                g.write(ln)
            elif block == "Nodes" and p:
                g.write("%s\t% .17e\t% .17e\t% .17e\n"
                        % ((p[0],) + tuple(float(v) / ref_length for v in p[1:4])))
            else:
                g.write(ln)
    return dst


def run(stem, name, curve, resolved, wall_xyz, n_wall=0, z_margin_factor=0.0,
        flow_dir=None, make_vtu=True, ref_length=1.0):
    """Build, convert and verify the strip. Returns (info, files, problems, notes).

    `ref_length` is AERO-F's `ReferenceState.Length`; when it is not 1 a
    nondimensional copy `<stem>_struct_nd.top` is written as well, and that is
    the one AERO-F needs.

    `wall_xyz` are the fluid mesh wall-node coordinates, used to check that
    the strip covers them and sits within the chord sagitta of every one.
    """
    problems, notes, files = [], [], {}
    n_surf = len(curve)
    plane_axes = tuple(resolved["plane_axes"])
    ext_idx = int(resolved["extrude_axis_index"])
    t = float(resolved["thickness"])
    margin = z_margin_factor * t
    flow_dir = flow_direction() if flow_dir is None else np.asarray(flow_dir, float)

    n_res = resolve_n_wall(n_surf, n_wall)
    if 0 < n_wall < n_surf and n_res != n_wall:
        notes.append("struct_top: n_wall %d does not divide n_surf %d; using %d"
                     % (n_wall, n_surf, n_res))
    le_idx = leading_edge(curve, plane_axes, flow_dir)
    sel = select_wall_nodes(n_surf, n_res, le_idx)
    le_pos = int(np.flatnonzero(sel == le_idx)[0])
    sag = chord_sagitta(curve, sel)

    # -- gmsh --
    low = to_xyz(np.asarray(curve)[sel], plane_axes, -margin, ext_idx)
    files["struct_geo"] = write_struct_geo(stem + "_struct.geo", low, le_pos,
                                           ext_idx, t + 2 * margin)
    gm = _geo.run_gmsh(stem + "_struct.geo", stem + "_struct.msh",
                       stem + "_struct.gmsh.log", dim=2)
    files["struct_msh"] = stem + "_struct.msh"
    mesh = _mshio.read_msh22(stem + "_struct.msh")
    tris_g = mesh.tris_of(ELEM_SET)
    used = np.unique(tris_g.ravel())
    remap = np.full(len(mesh.nodes), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes, tris = mesh.nodes[used], remap[tris_g]

    # -- AERO-S --
    # AERO-S cuts CONTROL strings to 31 characters (GeoSourceCore.C:3774),
    # which would silently rename the output for long case names; use a short
    # fixed name and move the result into place.
    files["struct_deck"] = write_deck(stem + "_struct.aeros", CONTROL_NAME, nodes, tris)
    raw = run_aeros_top(files["struct_deck"], CONTROL_NAME, stem + ".aeros.log")
    files["struct_top"] = stem + "_struct.top"
    os.replace(raw, files["struct_top"])

    # -- verify the file AERO-F will actually read --
    top = read_struct_top(files["struct_top"])
    want = ["Nodes %s" % NODE_SET, "Elements %s using %s" % (ELEM_SET, NODE_SET)]
    if top["headers"] != want:
        problems.append("struct_top headers %s, expected %s" % (top["headers"], want))
    if not np.array_equal(top["node_ids"], np.arange(1, len(nodes) + 1)):
        problems.append("struct_top node ids are not 1..%d" % len(nodes))
    if len(top["conn"]) != len(tris) or any(len(c) != 3 for c in top["conn"]):
        problems.append("struct_top has %d elements (want %d triangles)"
                        % (len(top["conn"]), len(tris)))
    if len(top["nodes"]) == len(nodes):
        # aeros -t writes %.10f
        err = float(np.abs(top["nodes"] - nodes).max())
        if err > 1e-9 * max(1.0, float(np.abs(nodes).max())):
            problems.append("struct_top coordinates differ from the deck by %.3g" % err)
    if len(tris) != 2 * n_res:
        problems.append("strip has %d triangles, expected %d" % (len(tris), 2 * n_res))

    span = (float(top["nodes"][:, ext_idx].min()), float(top["nodes"][:, ext_idx].max()))
    w_lo, w_hi = float(wall_xyz[:, ext_idx].min()), float(wall_xyz[:, ext_idx].max())
    tol = 1e-9 * max(1.0, t)
    if w_lo < span[0] - tol or w_hi > span[1] + tol:
        problems.append("strip spans [%.6g, %.6g] but fluid wall nodes span "
                        "[%.6g, %.6g]" % (span + (w_lo, w_hi)))
    tri_xyz = top["nodes"][np.asarray(top["conn"]) - 1]
    d_wall = float(point_triangle_distance(wall_xyz, tri_xyz).max())
    if d_wall > sag * (1 + 1e-6) + 1e-9:
        problems.append("fluid wall node %.3g from strip, beyond sagitta %.3g"
                        % (d_wall, sag))

    if make_vtu:
        files["struct_vtu"] = stem + "_struct_surface.vtu"
        _mshio.write_vtu(files["struct_vtu"], top["nodes"], np.asarray(top["conn"]) - 1)

    le_xyz = low[le_pos]
    le_node = int(np.flatnonzero(np.all(np.isclose(top["nodes"], le_xyz,
                                                   atol=1e-9, rtol=0), axis=1))[0] + 1)
    le = {"struct_node_id": le_node, "fluid_wall_index": le_idx,
          "xyz": top["nodes"][le_node - 1].tolist(), "flow_dir": flow_dir.tolist()}
    files["leading_edge"] = write_leading_edge(stem + ".leading_edge.txt", name, le)

    if ref_length != 1.0:
        files["struct_top_nd"] = write_scaled_top(files["struct_top"],
                                                  stem + "_struct_nd.top", ref_length)
        nd = read_struct_top(files["struct_top_nd"])
        err = float(np.abs(nd["nodes"] * ref_length - top["nodes"]).max())
        if nd["headers"] != top["headers"] or nd["conn"] != top["conn"] or \
                err > 1e-12 * max(1.0, float(np.abs(top["nodes"]).max())):
            problems.append("struct_nd.top does not match struct.top / %g "
                            "(max err %.3g)" % (ref_length, err))

    info = {"n_wall": n_res, "n_nodes": int(len(nodes)), "n_tris": int(len(tris)),
            "span_range": list(span), "thickness": t, "margin": margin,
            "sagitta": sag, "max_wall_node_distance": d_wall,
            "wall_indices": sel.tolist(), "gmsh_warnings": gm["warnings"],
            "aeros": AEROS, "ref_length": ref_length, "leading_edge": le}
    return info, files, problems, notes


def write_leading_edge(path, name, le):
    x, y, z = (v + 0.0 for v in le["xyz"])     # + 0.0 drops "-0"
    u = le["flow_dir"]
    with open(path, "w") as f:
        f.write("# %s leading edge: most upstream wall node along the freestream "
                "(%.6g %.6g %.6g)\n" % ((name,) + tuple(u)))
        f.write("# AERO-F ArtificialBoundaryLayer: X0 Y0 Z0 = x y z; "
                "X1 Y1 Z1 = %.17g %.17g %.17g\n" % tuple(u))
        f.write("# struct_node_id fluid_wall_index x y z\n")
        f.write("%d %d %.17g %.17g %.17g\n"
                % (le["struct_node_id"], le["fluid_wall_index"], x, y, z))
    return path
