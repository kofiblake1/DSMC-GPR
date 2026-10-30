"""Hybrid boundary-layer mesh for arbitrary smooth 2D shapes.

Use this topology (`MeshParams.farfield_topology = "extrude"`) for non-circular
bodies. The O-grid is exact only for a circle: it joins wall point i to
farfield point i radially, so it skews badly on any other shape. The isotropic
"circle" topology cannot make a wall-normal spacing finer than the tangential
one, so it has no boundary layer at all.

What it builds:

  1. a STRUCTURED boundary-layer block, made by extruding the wall curve
     outward one layer at a time:
       * layer k has height  h_k = dn * g**k,  with a small growth ratio g;
       * points move along vertex normals recomputed on the current layer;
       * the normals get light Laplacian smoothing that grows with distance
         from the wall, so cells stay orthogonal at the wall and offsets cannot
         cross further out;
       * every layer has the same node count as the wall (n_surf).
  2. an UNSTRUCTURED isotropic outer region, meshed by gmsh between the last
     BL layer and a circular farfield:
       * the last layer's points are pinned exactly, as geo.write_geo pins the
         wall (Transfinite Curve = 2 per segment), so the two blocks are
         conformal by construction;
       * a Distance + Threshold size field keeps the shock layer refined out to
         `refine_dist_factor * D`, then grades to `size_max`.
  3. a single z-extrusion of the merged 2D mesh, done here in numpy rather
     than by gmsh, because the BL block never exists as gmsh geometry:
       * each triangular prism becomes 3 tets;
       * the split uses the global node ids, so a shared quad face always gets
         the same diagonal from both sides (the mesh is conformal).
     The physical groups, MSH 2.2 format and element types (2 and 4 only) match
     geo.write_geo exactly, so quality.check, gmsh2top, structtop, mpmetis and
     sower all run unchanged downstream.

Node numbering: in the 2D mesh, wall node i is node i (layer 0) and BL layer k
starts at k * n_surf. The lower plane z = 0 takes the 2D ids and the upper
plane adds n_2d.
"""

import os

import numpy as np
from scipy.spatial import cKDTree

from rarefied.geometry import curves as _curves
from rarefied.aerof import geo as _geo

PHYS_INNER, PHYS_FAR, PHYS_SURF = 1, 2, 100      # tags in the outer 2D .geo


# --------------------------------------------------------------------------
# boundary-layer block
# --------------------------------------------------------------------------

def _vertex_normals(P):
    """Outward unit vertex normals of a clockwise closed polyline."""
    e = np.roll(P, -1, axis=0) - P                    # edge i: P[i] -> P[i+1]
    en = np.column_stack((-e[:, 1], e[:, 0]))         # left normal = outward (CW)
    en /= np.linalg.norm(en, axis=1)[:, None]
    vn = en + np.roll(en, 1, axis=0)                  # edges i-1 and i
    return vn / np.linalg.norm(vn, axis=1)[:, None]


def _smooth(nrm, iters, w=0.5):
    for _ in range(iters):
        nb = 0.5 * (np.roll(nrm, 1, axis=0) + np.roll(nrm, -1, axis=0))
        nrm = (1.0 - w) * nrm + w * nb
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    return nrm


# First BL cell height scaled with the laminar boundary-layer thickness,
# dn = C * L / sqrt(Re_L). C is fixed by the hand-tuned run24 case (argon,
# Mach 10, L = 0.3048 m, Re_L = 1379.4, dn = 9.3305e-6 m), so every case keeps
# run24's resolution of the boundary layer instead of run24's absolute height.
DN_COEF = 1.137e-3


def first_cell_for(L, Re_L, coef=DN_COEF):
    """First BL cell height [m] for body length L [m] and Reynolds number Re_L."""
    return float(coef * L / np.sqrt(Re_L))


def n_layers_for(thickness, dn, growth):
    if growth == 1.0:
        return int(np.ceil(thickness / dn))
    return int(np.ceil(np.log(1.0 + thickness * (growth - 1.0) / dn) / np.log(growth)))


def march(curve, dn, growth, n_layers, smooth_max=8, smooth_ramp=6):
    """Offset the clockwise wall `curve` outward. Returns (n_layers+1, n, 2).

    Normals are recomputed on each new layer, so the offset follows the local
    shape. Smoothing passes = min(smooth_max, k // smooth_ramp): none in the
    first layers, which keeps the wall cells orthogonal.
    """
    if _curves.signed_area(curve) >= 0.0:
        raise ValueError("blmesh.march expects a clockwise curve (M13)")
    layers = [np.asarray(curve, dtype=float)]
    for k in range(n_layers):
        P = layers[-1]
        nrm = _smooth(_vertex_normals(P), min(smooth_max, k // smooth_ramp))
        layers.append(P + dn * growth ** k * nrm)
    return np.stack(layers)


def check_layers(L):
    """Positive-area quads everywhere, and no self-intersecting layer."""
    problems = []
    a, b = L[:-1], np.roll(L[:-1], -1, axis=1)
    c, d = np.roll(L[1:], -1, axis=1), L[1:]

    def tri_area(p, q, r):
        return 0.5 * ((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                      - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    # A clockwise wall offset along its outward normal gives counter-clockwise
    # quads (a, b, c, d): the wall edge runs one way and the offset edge sits
    # to its left. So all four corner triangles must have strictly positive
    # area, which also rules out non-convex (bow-tie or dart) quads.
    a1, a2 = tri_area(a, b, c), tri_area(a, c, d)
    a3, a4 = tri_area(a, b, d), tri_area(b, c, d)
    bad = (a1 <= 0) | (a2 <= 0) | (a3 <= 0) | (a4 <= 0)
    if bad.any():
        k, i = np.argwhere(bad)[0]
        problems.append("%d BL quads are inverted or non-convex (first at layer "
                        "%d, wall index %d)" % (int(bad.sum()), k, i))
    n_l = len(L) - 1
    for k in sorted(set(list(range(10, n_l + 1, 10)) + [n_l])):
        if _curves.self_intersects(L[k]):
            problems.append("BL layer %d self-intersects" % k)
            break
    return problems


def bl_triangles(n, n_layers):
    """Split each structured quad on its shorter diagonal (decided by caller)."""
    k, i = np.meshgrid(np.arange(n_layers), np.arange(n), indexing="ij")
    k, i = k.ravel(), i.ravel()
    a = k * n + i
    b = k * n + (i + 1) % n
    c = (k + 1) * n + (i + 1) % n
    d = (k + 1) * n + i
    return a, b, c, d


# --------------------------------------------------------------------------
# outer region (gmsh)
# --------------------------------------------------------------------------

def write_outer_geo(path, outer, R, size_near, size_max, dist_min, dist_max,
                    algorithm=6, optimize=True, nthreads=1, refine_box=None):
    """2D .geo between the last BL layer `outer` (clockwise) and a circle R.

    refine_box = (x0, x1, y0, y1, f) in metres (f = size factor inside the box, e.g. 0.5): the size field
    becomes min(F2, f*F2 inside the box) via MathEval(f*F2), Box(0 inside, huge outside), Max, Min.
    With 8 entries (x0, x1, y0, y1, f, h0, r0, s) the in-box target is f*(h0 + s*(r - r0)) instead of f*F2
    (h0, r0 in metres, s dimensionless): use it where the actual size is set by the boundary-extended spacing
    rather than by F2 (beyond ~1 D of the Kn 1 cylinder, where f*F2 is still larger than the actual size)."""
    ring = outer[::-1]                        # CCW for gmsh, like geo.write_geo
    n = len(ring)
    L = []
    a = L.append
    a("// Outer region of the hybrid BL mesh -- generated by rarefied.aerof.blmesh")
    a("SetFactory(\"Built-in\");")
    a("General.NumThreads = %d;" % nthreads)
    for i, (x, y) in enumerate(ring):
        a("Point(%d) = {%.17g, %.17g, 0};" % (i + 1, x, y))
    for i in range(n):
        a("Line(%d) = {%d, %d};" % (i + 1, i + 1, (i + 1) % n + 1))
    a("Transfinite Curve {1:%d} = 2;  // pin the BL edge nodes exactly" % n)
    a("Curve Loop(1) = {1:%d};" % n)
    pc, pf = n + 1, [n + 2, n + 3, n + 4, n + 5]
    a("Point(%d) = {0, 0, 0};" % pc)
    for j, (x, y) in enumerate([(R, 0), (0, R), (-R, 0), (0, -R)]):
        a("Point(%d) = {%.17g, %.17g, 0};" % (pf[j], x, y))
    lf = [n + 1, n + 2, n + 3, n + 4]
    for j in range(4):
        a("Circle(%d) = {%d, %d, %d};" % (lf[j], pf[j], pc, pf[(j + 1) % 4]))
    a("Curve Loop(2) = {%d, %d, %d, %d};" % tuple(lf))
    a("Plane Surface(1) = {2, 1};")
    a("")
    a("Field[1] = Distance;")
    a("Field[1].CurvesList = {1:%d};" % n)
    a("Field[1].Sampling = 4;")
    a("Field[2] = Threshold;")
    a("Field[2].InField = 1;")
    a("Field[2].SizeMin = %.17g;" % size_near)
    a("Field[2].SizeMax = %.17g;" % size_max)
    a("Field[2].DistMin = %.17g;" % dist_min)
    a("Field[2].DistMax = %.17g;" % dist_max)
    if refine_box:
        x0, x1, y0, y1, fac = refine_box[:5]
        a("Field[3] = MathEval;")
        if len(refine_box) == 8:
            h0, r0, sl = refine_box[5:]
            a("Field[3].F = \"%.17g*(%.17g + %.17g*(Sqrt(x*x + y*y) - %.17g))\";" % (fac, h0, sl, r0))
        else:
            a("Field[3].F = \"%.17g*F2\";" % fac)
        a("Field[4] = Box;")
        a("Field[4].VIn = 0;")
        a("Field[4].VOut = 1e22;")
        a("Field[4].XMin = %.17g; Field[4].XMax = %.17g;" % (x0, x1))
        a("Field[4].YMin = %.17g; Field[4].YMax = %.17g;" % (y0, y1))
        a("Field[4].ZMin = -1; Field[4].ZMax = 1;")
        a("Field[5] = Max;")
        a("Field[5].FieldsList = {3, 4};          // f*F2 inside the box, huge outside")
        a("Field[6] = Min;")
        a("Field[6].FieldsList = {2, 5};")
        a("Background Field = 6;")
    else:
        a("Background Field = 2;")
    a("// The pinned BL-edge spacing (finer around tight convex corners) is")
    a("// carried into the interior; the field caps the size everywhere else.")
    a("Mesh.MeshSizeExtendFromBoundary = 1;")
    a("Mesh.MeshSizeFromPoints = 0;")
    a("Mesh.MeshSizeFromCurvature = 0;")
    a("Mesh.Algorithm = %d;" % algorithm)
    a("Mesh.Optimize = %d;" % (1 if optimize else 0))
    a("Mesh.ElementOrder = 1;")
    a("Mesh.MshFileVersion = 2.2;")
    a("Physical Curve(\"bl_edge\", %d) = {1:%d};" % (PHYS_INNER, n))
    a("Physical Curve(\"farfield\", %d) = {%d:%d};" % (PHYS_FAR, lf[0], lf[-1]))
    a("Physical Surface(\"outer\", %d) = {1};" % PHYS_SURF)
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return path


def read_msh22_2d(path):
    """Nodes (x, y), triangles, and farfield line elements from a 2D MSH 2.2."""
    with open(path) as f:
        txt = f.read().split("\n")
    i = txt.index("$Nodes")
    nn = int(txt[i + 1])
    raw = np.loadtxt(txt[i + 2:i + 2 + nn])
    ids = raw[:, 0].astype(np.int64)
    lookup = np.full(ids.max() + 1, -1, dtype=np.int64)
    lookup[ids] = np.arange(nn)
    xy = raw[:, 1:3]
    j = txt.index("$Elements")
    ne = int(txt[j + 1])
    tris, far = [], []
    for ln in txt[j + 2:j + 2 + ne]:
        p = ln.split()
        et, nt = int(p[1]), int(p[2])
        phys = int(p[3])
        conn = [int(x) for x in p[3 + nt:]]
        if et == 2:
            tris.append(conn)
        elif et == 1 and phys == PHYS_FAR:
            far.append(conn)
    return xy, lookup[np.asarray(tris)], lookup[np.asarray(far)]


# --------------------------------------------------------------------------
# extrusion + MSH 2.2 output
# --------------------------------------------------------------------------

def extrude(xy, tris, wall_edges, far_edges, t):
    """One-layer z extrusion. Returns (nodes3, tets, {phys: boundary tris})."""
    n2 = len(xy)
    nodes = np.vstack((np.column_stack((xy, np.zeros(n2))),
                       np.column_stack((xy, np.full(n2, t)))))
    s = np.sort(tris, axis=1)
    a, b, c = s[:, 0], s[:, 1], s[:, 2]
    A, B, C = a + n2, b + n2, c + n2
    # Quad face between bottom ids i < j always gets the diagonal i -> j',
    # whichever prism it is seen from, so neighbours are conformal.
    tets = np.concatenate([np.column_stack((a, b, c, C)),
                           np.column_stack((a, b, B, C)),
                           np.column_stack((a, A, B, C))])
    p = nodes[tets]
    vol = np.einsum("ij,ij->i", p[:, 3] - p[:, 0],
                    np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    neg = vol < 0
    tets[neg] = tets[neg][:, [1, 0, 2, 3]]

    def lateral(edges):
        e = np.sort(edges, axis=1)
        lo, hi = e[:, 0], e[:, 1]
        return np.concatenate([np.column_stack((lo, hi, hi + n2)),
                               np.column_stack((lo, hi + n2, lo + n2))])

    bnd = {
        _geo.GROUP_WALL[1]: lateral(wall_edges),
        _geo.GROUP_FARFIELD[1]: lateral(far_edges),
        _geo.GROUP_SIDE_LO[1]: tris.copy(),
        _geo.GROUP_SIDE_HI[1]: tris + n2,
    }
    return nodes, tets, bnd


def write_msh22(path, nodes, tets, bnd):
    groups = list(_geo.SURFACE_GROUPS)
    with open(path, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write("$PhysicalNames\n%d\n" % (len(groups) + 1))
        for nm, tag in groups:
            f.write('2 %d "%s"\n' % (tag, nm))
        f.write('3 %d "%s"\n' % (_geo.GROUP_VOLUME[1], _geo.GROUP_VOLUME[0]))
        f.write("$EndPhysicalNames\n$Nodes\n%d\n" % len(nodes))
        np.savetxt(f, np.column_stack((np.arange(1, len(nodes) + 1), nodes)),
                   fmt=["%d", "%.17g", "%.17g", "%.17g"])
        f.write("$EndNodes\n")
        n_b = sum(len(v) for v in bnd.values())
        f.write("$Elements\n%d\n" % (n_b + len(tets)))
        eid = 1
        for _nm, tag in groups:
            tri = bnd[tag] + 1
            m = len(tri)
            blk = np.column_stack((np.arange(eid, eid + m), np.full(m, 2),
                                   np.full(m, 2), np.full(m, tag), np.full(m, tag), tri))
            np.savetxt(f, blk, fmt="%d")
            eid += m
        m = len(tets)
        vt = _geo.GROUP_VOLUME[1]
        blk = np.column_stack((np.arange(eid, eid + m), np.full(m, 4), np.full(m, 2),
                               np.full(m, vt), np.full(m, vt), tets + 1))
        np.savetxt(f, blk, fmt="%d")
        f.write("$EndElements\n")
    return path


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def build(stem, curve, params, min_concave_radius=None, nthreads=1):
    """Mesh `curve` (clockwise) into `<stem>.msh`. Returns the resolved dict.

    The dict carries the keys quality.check and quicklook expect, plus a
    "bl" block describing the boundary layer.
    """
    if params.extrude_axis != "z":
        raise ValueError("blmesh supports extrude_axis='z' only")
    g = params.resolve(curve)
    D = g["characteristic_diameter"]
    n = g["n_surf"]
    dn = params.dn if params.dn > 0 else 3.0e-5 * D
    growth = params.growth if params.growth > 0 else 1.05

    T = params.bl_thickness_factor * D
    capped_by = None
    if min_concave_radius is not None and np.isfinite(min_concave_radius) \
            and T > 0.5 * min_concave_radius:
        T = 0.5 * min_concave_radius
        capped_by = "0.5 x min concave radius (%.4g m)" % min_concave_radius
    n_layers = n_layers_for(T, dn, growth)
    L = march(curve, dn, growth, n_layers, smooth_max=params.bl_smooth_max)
    problems = check_layers(L)
    if problems:
        raise RuntimeError("boundary-layer extrusion failed: " + "; ".join(problems))

    outer = L[-1]
    edge = np.linalg.norm(np.roll(outer, -1, axis=0) - outer, axis=1)
    h_last = dn * growth ** (n_layers - 1)
    size_near = params.outer_size_factor * D if params.outer_size_factor > 0 \
        else float(np.median(edge))
    size_max = g["size_max"]
    dist_min = params.refine_dist_factor * D
    dist_max = dist_min + max(size_max - size_near, 0.0) / params.growth_rate
    R = g["farfield_radius"]
    if np.linalg.norm(outer, axis=1).max() > 0.8 * R:
        raise ValueError("BL edge reaches %.3g m but the farfield is at %.3g m"
                         % (np.linalg.norm(outer, axis=1).max(), R))

    geo_path = stem + "_outer.geo"
    msh2d = stem + "_outer.msh"
    rb = None
    if getattr(params, "refine_box", ()):
        rb = params.refine_box
        x0, x1, y0, y1, fac = rb[:5]
        law = () if len(rb) == 5 else (rb[5] * D, rb[6] * D, rb[7])      # h0, r0 given in D; slope as is
        rb = (x0 * D, x1 * D, y0 * D, y1 * D, fac) + law
    write_outer_geo(geo_path, outer, R, size_near, size_max, dist_min, dist_max,
                    algorithm=params.algorithm, optimize=params.optimize,
                    nthreads=nthreads, refine_box=rb)
    gm = _geo.run_gmsh(geo_path, msh2d, stem + ".gmsh.log", dim=2)
    xy_o, tri_o, far_o = read_msh22_2d(msh2d)

    # -- merge: BL block nodes first (wall = 0..n-1), then outer interior ----
    bl_xy = L.reshape(-1, 2)
    n_bl = len(bl_xy)
    tree = cKDTree(outer)
    dist, idx = tree.query(xy_o)
    tol = 1e-9 * D
    on_edge = dist < tol
    if on_edge.sum() != n:
        raise RuntimeError("outer mesh has %d nodes on the BL edge, expected %d"
                           % (on_edge.sum(), n))
    remap = np.empty(len(xy_o), dtype=np.int64)
    remap[on_edge] = (n_layers * n) + idx[on_edge]
    rest = np.flatnonzero(~on_edge)
    remap[rest] = n_bl + np.arange(len(rest))
    xy = np.vstack((bl_xy, xy_o[rest]))

    a, b, c, d = bl_triangles(n, n_layers)
    ac = np.linalg.norm(bl_xy[a] - bl_xy[c], axis=1)
    bd = np.linalg.norm(bl_xy[b] - bl_xy[d], axis=1)
    use_ac = ac <= bd
    t1 = np.where(use_ac[:, None], np.column_stack((a, b, c)), np.column_stack((a, b, d)))
    t2 = np.where(use_ac[:, None], np.column_stack((a, c, d)), np.column_stack((b, c, d)))
    tris = np.vstack((t1, t2, remap[tri_o]))
    # consistent CCW orientation in the plane (cosmetic; AERO-F reorients)
    p = xy[tris]
    sa = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - \
         (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    if (np.abs(sa) <= 0).any():
        raise RuntimeError("%d degenerate triangles in the 2D mesh" % (sa == 0).sum())
    tris[sa < 0] = tris[sa < 0][:, [0, 2, 1]]

    wall_edges = np.column_stack((np.arange(n), (np.arange(n) + 1) % n))
    far_edges = remap[far_o]
    nodes, tets, bnd = extrude(xy, tris, wall_edges, far_edges, g["thickness"])
    write_msh22(stem + ".msh", nodes, tets, bnd)

    tang = _curves.segment_lengths(curve)
    g.update({
        "size_min": dn,
        "size_min_source": "BL first-cell height dn",
        "dist_max": dist_max,
        "implied_growth_rate": params.growth_rate,
        "geo_file": geo_path,
        "outer_msh_2d": msh2d,
        "gmsh_point_order": "outer .geo ring reversed to CCW; BL built on the "
                            "clockwise input",
        "gmsh_warnings": gm["warnings"],
        "params": params.__dict__.copy(),
        "bl": {
            "dn": dn, "growth": growth, "n_layers": n_layers,
            "thickness": float(dn * (growth ** n_layers - 1) / (growth - 1))
            if growth != 1.0 else dn * n_layers,
            "thickness_requested": params.bl_thickness_factor * D,
            "thickness_capped_by": capped_by,
            "last_layer_height": h_last,
            "wall_spacing_min": float(tang.min()),
            "wall_spacing_max": float(tang.max()),
            "edge_spacing_min": float(edge.min()),
            "edge_spacing_max": float(edge.max()),
            "edge_aspect_median": float(np.median(edge) / h_last),
            "outer_size_near": size_near,
            "refine_dist": dist_min,
            "n_nodes_2d": int(len(xy)),
            "n_tris_2d": int(len(tris)),
            "n_tris_bl": int(2 * n * n_layers),
        },
    })
    return g
