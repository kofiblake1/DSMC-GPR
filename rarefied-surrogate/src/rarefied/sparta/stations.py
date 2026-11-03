"""Near-wall sampling stations as thin slabs on the wall polyline (prototype).

SPARTA's wall IS the polyline in the .surf file, so a slab built on a wall
segment -- the intersection of four half-planes: the segment line, a parallel
line delta outward, and two end caps -- sits exactly flush with the surface the
particles see. A station is a union of such slabs over an arc of the wall:

  * delta_i = min(c * lambda_wall_i, cap): lambda_wall from the near-wall cells
    of a time-averaged SPARTA grid dump (stage 2 in production; any dump with
    the deck_air column layout works), smoothed along the wall;
  * consecutive segments are merged into one slab while the merged chord stays
    within `sag_frac * delta` of the wall points it replaces, delta varies by
    less than `d_ratio` across it (the slab takes the smallest delta), and no
    segment turns more than `max_turn_deg` from the chord (so a slab never
    spans a sharp vertex or a tight nose);
  * convex vertices: the wedge gap between two slabs' outer faces is filled
    EXACTLY (circle of radius delta at the vertex intersected with the two end
    caps); at a station boundary it is split on the angle bisector; concave
    boundaries meet on the bisector -- no gaps, no overlap between stations;
  * every sharp vertex (|turn| > sharp_deg) is its own corner station; the rest
    of the wall is split by arc length into the remaining stations, shifted by
    `offset` (a fraction of one station) between stage-3 repeats.

`validate` checks, by Monte-Carlo points with the same half-plane/circle
geometry SPARTA uses: slab area inside the body, the furthest sampled point
from the wall in units of the local delta, gaps along the wall, and overlap
with other stations.
"""

import numpy as np
from matplotlib.path import Path
from scipy.spatial import cKDTree


def outward_normals(P):
    """Unit outward normals of the segments P[i] -> P[i+1] of a CLOCKWISE loop
    (SPARTA's convention: outward = z x (p2 - p1))."""
    e = np.roll(P, -1, axis=0) - P
    n = np.column_stack((-e[:, 1], e[:, 0]))
    return n / np.linalg.norm(n, axis=1)[:, None]


def wall_lambda(P, dump, h_band, k=6, smooth=9):
    """lambda at each segment midpoint: median of the k nearest gas cells within
    h_band of the wall, then a circular running median of width `smooth`."""
    from rarefied.sparta.stage2 import wall_distance
    lo, hi = P.min(0) - h_band, P.max(0) + h_band
    sel = (dump["nrho"] > 0) & (dump["lam"] < 1e19) & (dump["xc"] > lo[0]) & (dump["xc"] < hi[0]) \
        & (dump["yc"] > lo[1]) & (dump["yc"] < hi[1])
    idx0 = np.flatnonzero(sel)
    sel[idx0[wall_distance(dump["xc"][idx0], dump["yc"][idx0], P) > h_band]] = False
    tree = cKDTree(np.column_stack((dump["xc"][sel], dump["yc"][sel])))
    mid = 0.5 * (P + np.roll(P, -1, axis=0))
    _, idx = tree.query(mid, k=k)
    lam = np.median(dump["lam"][sel][idx], axis=1)
    n, w = len(lam), smooth // 2
    ext = np.r_[lam[-w:], lam, lam[:w]]
    return np.array([np.median(ext[i:i + smooth]) for i in range(n)])


def _merge(P, seg, delta, sag_frac, d_ratio=1.15, max_turn_deg=5.0, concave_sag_frac=0.02):
    """Greedy merge of consecutive segments seg[a..b] into chords. A wall bowing OUT of the gas side
    of the chord (concave: interior vertices behind the slab's wall face) leaves a sliver of gas between
    chord and wall that no station covers and pushes the slab's outer face beyond delta, so concave
    sag is limited to concave_sag_frac * delta (convex sag, which only puts slab area inside the body,
    to sag_frac * delta). Readiness: v00 c_blob, concave stations covered 92-96 % at 1.06-1.09 delta."""
    groups, a = [], 0
    while a < len(seg):
        b = a
        while b + 1 < len(seg):
            i0, i1 = seg[a], seg[b + 1]
            A, B = P[i0], P[(i1 + 1) % len(P)]
            pts = P[[(seg[j] + 1) % len(P) for j in range(a, b + 1)]]   # interior vertices
            t = (B - A) / np.linalg.norm(B - A)
            off = (pts - A) @ np.array([-t[1], t[0]])          # + gas side (the slab normal), - body side
            dmin, dmax = delta[seg[a:b + 2]].min(), delta[seg[a:b + 2]].max()
            if off.max() > sag_frac * dmin or -off.min() > concave_sag_frac * dmin or dmax > d_ratio * dmin:
                break                                          # (last: keep delta ~uniform per slab)
            # no slab may span more than max_turn_deg of wall turning (never merge
            # across a sharp vertex, however short its neighbouring segments are)
            e = P[(seg[a:b + 2] + 1) % len(P)] - P[seg[a:b + 2]]
            e /= np.linalg.norm(e, axis=1)[:, None]
            if np.degrees(np.arccos(np.clip(e @ t, -1, 1))).max() > max_turn_deg:
                break
            b += 1
        groups.append(seg[a:b + 1])
        a = b + 1
    return groups


def _turns(P):
    """Signed turn [deg] at each vertex i (between segments i-1 and i); for a CW
    loop a convex vertex has a negative turn."""
    e = np.roll(P, -1, axis=0) - P
    e /= np.linalg.norm(e, axis=1)[:, None]
    ein = np.roll(e, 1, axis=0)
    return np.degrees(np.arctan2(ein[:, 0] * e[:, 1] - ein[:, 1] * e[:, 0], (ein * e).sum(1)))


def _split_turning(out, P, delta, max_turn_deg):
    """Split every non-corner station whose wall turns by more than max_turn_deg (sum of |turn| at its
    interior vertices) into k = ceil(turn / max_turn_deg) pieces of equal turning, k limited so each
    piece is >= delta long and >= 1 segment. A rounded small-radius nose (no single vertex past
    sharp_deg) otherwise lands in one equal-arc station whose wall normal swings by up to ~180 deg, and
    its histogram, in one frame, mixes two faces (v03 biconvex: 149 deg in one station; readiness L23)."""
    if not max_turn_deg:
        return out
    n = len(P)
    turn = np.abs(_turns(P))
    seg_len = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    res = []
    for seg, corner in out:
        tv = turn[seg[1:] % n] if len(seg) > 1 else np.zeros(0)        # interior vertices
        tot = float(tv.sum())
        if corner or tot <= max_turn_deg or len(seg) < 2:
            res.append((seg, corner))
            continue
        arc = float(seg_len[seg].sum())
        k = int(min(np.ceil(tot / max_turn_deg), max(1, np.floor(arc / max(float(np.median(delta[seg])), 1e-300))),
                    len(seg)))
        if k <= 1:
            res.append((seg, corner))
            continue
        cum = np.r_[0.0, np.cumsum(tv)]                    # turning reached at the start of segment i
        cuts = [0] + [int(np.searchsorted(cum, tot * j / k)) for j in range(1, k)] + [len(seg)]
        cuts = np.unique(np.clip(cuts, 0, len(seg)))
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            if c1 > c0:
                res.append((seg[c0:c1], False))
    return res


def _partition(P, delta, n_stations, offset, sharp_deg, corner_len, max_turn_deg=20.0):
    """Station segment lists. Each sharp vertex (|turn| > sharp_deg) gets its own
    station spanning >= corner_len * delta (and >= 1 segment) on each side; the
    other stations split the remaining arcs by arc length, shifted by `offset`; stations whose wall
    turns by more than max_turn_deg are then split by turning (_split_turning)."""
    n = len(P)
    seg_len = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    sharp = np.flatnonzero(np.abs(_turns(P)) > sharp_deg)
    if len(sharp) == 0:
        s = np.r_[0, np.cumsum(seg_len)]
        per = s[-1]
        # cut points on the arc length; the tolerance keeps equal segments from
        # landing one segment late on round-off (300 / 30 -> exactly 10 each)
        vert = np.searchsorted(s, ((np.arange(n_stations + 1) + offset) / n_stations * per) % per - 1e-9 * per)
        out = []
        for j in range(n_stations):
            v0, v1 = vert[j] % n, vert[j + 1] % n
            seg = np.arange(v0, v1 if v1 > v0 else v1 + n) % n
            if len(seg):
                out.append((seg, False))
        return _split_turning(out, P, delta, max_turn_deg)
    corners = []                                   # (first seg, last seg) of each corner station
    for v in sharp:
        lo, acc = v, 0.0
        while True:
            lo -= 1; acc += seg_len[lo % n]
            if acc >= corner_len * delta[lo % n] or v - lo >= n // 8:
                break
        hi, acc = v, 0.0
        while True:
            acc += seg_len[hi % n]
            if acc >= corner_len * delta[hi % n] or hi - v >= n // 8:
                break
            hi += 1
        corners.append((lo, hi))
    corners.sort()
    out, arcs = [], []
    for k, (lo, hi) in enumerate(corners):
        out.append((np.arange(lo, hi + 1) % n, True))
        nlo = corners[(k + 1) % len(corners)][0] + (n if k + 1 == len(corners) else 0)
        if nlo > hi + 1:
            arcs.append(np.arange(hi + 1, nlo) % n)
    n_rest = max(len(arcs), n_stations - len(corners))
    lens = np.array([seg_len[a].sum() for a in arcs])
    share = np.maximum(1, np.round(n_rest * lens / lens.sum()).astype(int)) if len(arcs) else []
    for a, m in zip(arcs, share):
        s = np.r_[0, np.cumsum(seg_len[a])]
        cuts = np.searchsorted(s, (np.arange(m + 1) + (offset % 1)) / m * s[-1] - 1e-9 * s[-1])
        cuts = np.unique(np.clip(cuts, 0, len(a)))
        cuts[0], cuts[-1] = 0, len(a)
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            if c1 > c0:
                out.append((a[c0:c1], False))
    out = _split_turning(out, P, delta, max_turn_deg)
    order = np.argsort([seg[0] for seg, _ in out])
    return [out[i] for i in order]


def _unit(v):
    return v / np.linalg.norm(v)


def build(P, delta, n_stations=30, offset=0.0, sag_frac=0.1, fill_deg=0.5,
          sharp_deg=30.0, corner_len=2.0, max_turn_deg=20.0):
    """Stations as unions of convex parts. A part is a list of half-planes
    (point, inward normal) plus an optional circle (centre, radius):

      * slab  : wall line, outer line at delta, two end caps;
      * wedge : circle(v, delta) between the two slabs meeting at a convex vertex
                v -- exactly the gap their outer faces leave. Inside a station it
                belongs to that station; at a station boundary it is split at the
                angle bisector between the two neighbours;
      * concave station boundary: both slabs' end caps become the bisector line,
        so neighbouring stations meet without overlap or gap.
    Each sharp vertex (|turn| > sharp_deg) is its own station (corner station)."""
    n = len(P)
    parts_by_station, slabs_seq = [], []           # slabs_seq: (station, slab dict) in wall order
    for j, (seg, is_corner) in enumerate(_partition(P, delta, n_stations, offset, sharp_deg, corner_len,
                                                    max_turn_deg)):
        parts_by_station.append({"index": j, "segs": seg, "corner": is_corner, "parts": []})
        for g in _merge(P, seg, delta, sag_frac):
            A, B = P[g[0]], P[(g[-1] + 1) % n]
            t = _unit(B - A)
            nrm = np.array([-t[1], t[0]])
            d = float(delta[g].min())
            sl = {"kind": "slab", "segs": g, "A": A, "B": B, "t": t, "n": nrm, "delta": d,
                  "start": (A, t), "end": (B, -t)}
            slabs_seq.append((j, sl))
    for k, (j0, s0) in enumerate(slabs_seq):        # vertex between consecutive slabs
        j1, s1 = slabs_seq[(k + 1) % len(slabs_seq)]
        v = s1["A"]
        turn = np.degrees(np.arctan2(s0["t"][0] * s1["t"][1] - s0["t"][1] * s1["t"][0], s0["t"] @ s1["t"]))
        tav = _unit(s0["t"] + s1["t"])
        r = min(s0["delta"], s1["delta"])
        wedge = [(v, s0["t"]), (v, -s1["t"])]
        if turn < -fill_deg:                       # convex: fill the wedge
            if j0 == j1:
                parts_by_station[j0]["parts"].append({"kind": "wedge", "planes": wedge, "circle": (v, r)})
            else:
                parts_by_station[j0]["parts"].append({"kind": "wedge", "planes": wedge + [(v, -tav)], "circle": (v, r)})
                parts_by_station[j1]["parts"].append({"kind": "wedge", "planes": wedge + [(v, tav)], "circle": (v, r)})
        elif turn > fill_deg and j0 != j1:         # concave boundary: meet on the bisector
            s0["end"], s1["start"] = (v, -tav), (v, tav)
    for j, sl in slabs_seq:
        planes = [(sl["A"], sl["n"]), (sl["A"] + sl["delta"] * sl["n"], -sl["n"]), sl["start"], sl["end"]]
        parts_by_station[j]["parts"].append({"kind": "slab", "planes": planes, "circle": None,
                                             "segs": sl["segs"], "delta": sl["delta"]})
    return parts_by_station


def _contains(part, X):
    ok = np.ones(len(X), bool)
    for p, nv in part["planes"]:
        ok &= (X - p) @ nv >= 0
    if part["circle"] is not None:
        c, r = part["circle"]
        ok &= np.hypot(*(X - c).T) <= r
    return ok


def polygon(part, n_arc=96):
    """Part outline for plotting: clip a base polygon by its half-planes."""
    if part["circle"] is not None:
        c, r = part["circle"]
        a = np.linspace(0, 2 * np.pi, n_arc, endpoint=False)
        poly = c + r * np.column_stack((np.cos(a), np.sin(a)))
    else:
        pts = np.array([p for p, _ in part["planes"]])
        lo, hi = pts.min(0), pts.max(0)
        w = 4 * (hi - lo).max() + 1e-12
        poly = np.array([[lo[0] - w, lo[1] - w], [hi[0] + w, lo[1] - w], [hi[0] + w, hi[1] + w], [lo[0] - w, hi[1] + w]])
    for p, nv in part["planes"]:                   # Sutherland-Hodgman
        if len(poly) == 0:
            break
        f = (poly - p) @ nv
        new = []
        for i in range(len(poly)):
            a, b, fa, fb = poly[i], poly[(i + 1) % len(poly)], f[i], f[(i + 1) % len(poly)]
            if fa >= 0:
                new.append(a)
            if (fa >= 0) != (fb >= 0):
                new.append(a + (b - a) * fa / (fa - fb))
        poly = np.array(new)
    return poly


def sparta_regions(stations, prefix="st"):
    """SPARTA region commands. plane = the half-space its normal points into;
    circles are 2D spheres; each part is an intersect, each station a union."""
    out = []
    for st in stations:
        tags = []
        single = len(st["parts"]) == 1           # SPARTA's union needs >= 2 regions
        for k, part in enumerate(st["parts"]):
            tag = ("%s%d" % (prefix, st["index"])) if single else "%s%d_%s%d" % (prefix, st["index"], part["kind"][0], k)
            subs = []
            for m, (p, nv) in enumerate(part["planes"]):
                out.append("region %s_p%d plane %.10g %.10g 0 %.10g %.10g 0" % (tag, m, p[0], p[1], nv[0], nv[1]))
                subs.append("%s_p%d" % (tag, m))
            if part["circle"] is not None:
                (cx, cy), r = part["circle"]
                out.append("region %s_c sphere %.10g %.10g 0 %.10g" % (tag, cx, cy, r))
                subs.append("%s_c" % tag)
            out.append("region %s intersect %d %s" % (tag, len(subs), " ".join(subs)))
            tags.append(tag)
        if not single:
            out.append("region %s%d union %d %s" % (prefix, st["index"], len(tags), " ".join(tags)))
    return out


def _inside_station(st, X):
    ins = np.zeros(len(X), bool)
    for part in st["parts"]:
        ins |= _contains(part, X)
    return ins


def validate(P, delta, stations, n_mc=4000, seed=0):
    """Per station: fraction of its area inside the body, max wall distance of a
    sampled point / built delta, and the fraction of the near-wall band
    (distance <= 0.9 built delta along its arc) that the station covers."""
    from rarefied.sparta.stage2 import wall_distance
    rng = np.random.default_rng(seed)
    body = Path(P)
    A, AB = P, np.roll(P, -1, axis=0) - P
    L2 = (AB ** 2).sum(1)

    def nearest_seg(X):
        t = np.clip(((X[:, None, :] - A) * AB).sum(2) / L2, 0, 1)
        return np.linalg.norm(X[:, None, :] - (A + t[..., None] * AB), axis=2).argmin(1)

    # thickness actually built per wall segment: a slab uses the smallest delta of its segments, so
    # judging it against a larger local delta flags a deliberately thinner station as "uncovered"
    # (v04 ellipse, delta varying 53 mm - 1.6 m along the wall)
    built = np.asarray(delta, float).copy()
    for st in stations:
        for pt in st["parts"]:
            if pt["kind"] == "slab":
                built[np.asarray(pt["segs"]) % len(P)] = pt["delta"]
    rows = []
    for st in stations:
        pts = np.vstack([polygon(pt) for pt in st["parts"] if len(polygon(pt))])
        lo, hi = pts.min(0), pts.max(0)
        X = lo + rng.random((n_mc, 2)) * (hi - lo)
        ins = _inside_station(st, X)
        in_slab = np.zeros(len(X), bool)
        for pt in st["parts"]:
            if pt["kind"] == "slab":
                in_slab |= _contains(pt, X)
        others = np.zeros(len(X), bool)
        for o in stations:
            if o["index"] != st["index"]:
                others |= _inside_station(o, X)
        inbody = body.contains_points(X)
        dist = wall_distance(X[:, 0], X[:, 1], P)
        seg = nearest_seg(X)
        dloc = built[seg]                    # the thickness each slab was BUILT with (min delta over its segs)
        gas_in = ins & ~inbody
        own = np.isin(seg, st["segs"])
        band = own & ~inbody & (dist <= 0.9 * dloc)
        rows.append({
            "station": st["index"], "corner": bool(st["corner"]),
            "slabs": sum(p["kind"] == "slab" for p in st["parts"]),
            "wedges": sum(p["kind"] == "wedge" for p in st["parts"]),
            "frac_overlap_other_stations": float((ins & others & ~inbody).sum() / max((ins & ~inbody).sum(), 1)),
            # fills are centred on wall vertices, so half of each is inside the body
            # by construction (no particles there); this counts the slabs only
            "frac_slab_area_in_body": float((in_slab & inbody).sum() / max(in_slab.sum(), 1)),
            "max_dist_over_delta": float((dist[gas_in] / dloc[gas_in]).max()) if gas_in.any() else 0.0,
            "band_coverage": float((band & ins).sum() / max(band.sum(), 1)),
        })
    return rows


def write_station_file(stations, frames, path):
    """Station file for SPARTA's `fix ave/histo_stations` (format in
    fix_ave_histo_stations.h): per station its frame (outward n, tangent t), a
    bounding box (of its part outlines) and its convex parts. Same half-plane /
    circle geometry as `_contains`, so the Python validator is the reference."""
    with open(path, "w") as f:
        f.write("nstations %d\n" % len(stations))
        for st, (n, t) in zip(stations, frames):
            pts = np.vstack([polygon(p) for p in st["parts"] if len(polygon(p))])
            lo, hi = pts.min(0), pts.max(0)
            pad = 1e-9 * max(1.0, np.abs(pts).max())
            f.write("station %d nparts %d frame %.17g %.17g %.17g %.17g bbox %.17g %.17g %.17g %.17g\n"
                    % (st["index"], len(st["parts"]), n[0], n[1], t[0], t[1],
                       lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad))
            for part in st["parts"]:
                if part["circle"] is not None:
                    (cx, cy), r = part["circle"]
                    f.write("part nplanes %d circle 1 %.17g %.17g %.17g\n" % (len(part["planes"]), cx, cy, r))
                else:
                    f.write("part nplanes %d circle 0\n" % len(part["planes"]))
                for p, nv in part["planes"]:
                    f.write("plane %.17g %.17g %.17g %.17g\n" % (p[0], p[1], nv[0], nv[1]))
    return path


def read_station_file(path):
    """Inverse of write_station_file: list of {index, normal, tangent, parts}."""
    out, tok = [], open(path).read().split()
    i = 2                                          # "nstations N"
    while i < len(tok):
        assert tok[i] == "station"
        idx, npart = int(tok[i + 1]), int(tok[i + 3])
        fr = [float(x) for x in tok[i + 5:i + 9]]
        i += 14                                    # ... bbox xlo xhi ylo yhi
        parts = []
        for _ in range(npart):
            npl, circ = int(tok[i + 2]), int(tok[i + 4])
            i += 5
            circle = None
            if circ:
                circle = (np.array([float(tok[i]), float(tok[i + 1])]), float(tok[i + 2]))
                i += 3
            planes = []
            for _ in range(npl):
                v = [float(x) for x in tok[i + 1:i + 5]]
                planes.append((np.array(v[:2]), np.array(v[2:])))
                i += 5
            parts.append({"planes": planes, "circle": circle})
        out.append({"index": idx, "normal": np.array(fr[:2]), "tangent": np.array(fr[2:]), "parts": parts})
    return out


def _shoelace(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def gas_area(station, P, n_mc=20000, seed=0, n_arc=720):
    """Gas-side area of a station [m^2 per m of depth]: each convex part's exact
    polygon area (circle arcs at n_arc points), less its fraction inside the
    body, estimated from n_mc points sampled uniformly IN the part (so thin
    parts are resolved; the 4000-point bounding-box estimate was ~10 % noisy
    for 0.1 mm stations)."""
    from matplotlib.path import Path
    body = Path(P)
    rng = np.random.default_rng(seed)
    total = 0.0
    for part in station["parts"]:
        poly = polygon(part, n_arc=n_arc)
        if len(poly) < 3:
            continue
        A = _shoelace(poly)
        tri = [(poly[0], poly[k], poly[k + 1]) for k in range(1, len(poly) - 1)]   # convex: fan
        ta = np.array([_shoelace(np.array(t)) for t in tri])
        pick = rng.choice(len(tri), n_mc, p=ta / ta.sum())
        u, v = rng.random(n_mc), rng.random(n_mc)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        a0 = np.array([t[0] for t in tri])[pick]; a1 = np.array([t[1] for t in tri])[pick]
        a2 = np.array([t[2] for t in tri])[pick]
        X = a0 + u[:, None] * (a1 - a0) + v[:, None] * (a2 - a0)
        total += A * (1.0 - body.contains_points(X).mean())
    return total


# ---- station metadata helpers (stations.json rows; any body shape; readiness L8, L11) ----

def station_segments(sm, n_seg):
    """Wall segment indices of a stations.json row, in wall order. Uses the full list
    `segs` (written since 2026-10-29); older files store only [first, last] in
    `wall_segments`, read wrap-aware (a station across index 0 has last < first)."""
    if "segs" in sm:
        return np.asarray(sm["segs"], int)
    i0, i1 = sm["wall_segments"]
    if i1 < i0:
        i1 += n_seg
    return np.arange(i0, i1 + 1) % n_seg


def station_angle_deg(P, segs, U_dir=(1.0, 0.0)):
    """Diagnostic abscissa Phi [deg]: angle of the station midpoint about the body
    centroid, 0 facing upstream; = -theta_c of geometry.local (the sign matches the
    former cylinder convention (k + 1/2) 360/N - 180 exactly)."""
    from rarefied.geometry.local import local_features
    return -float(np.degrees(local_features(P, segs, 1.0, U_dir)["theta_c"]))


def windward(sm, U_dir=(1.0, 0.0)):
    """The station's wall faces the flow (outward normal against the freestream,
    sin alpha_loc >= 0, inclusive so a tangent-to-flow shoulder counts, as |Phi| <= 90 did
    on the cylinder)."""
    U = np.asarray(U_dir, float)
    return float(np.dot(sm["normal"], U / np.linalg.norm(U))) <= 1e-9


def stagnation_segments(P, U_dir=(1.0, 0.0), max_angle_deg=5.0):
    """Segments whose outward normal is within max_angle_deg of facing straight
    upstream: where a pitot (normal-shock) wall pressure applies. Empty for a sharp
    leading edge (attached shock), where no pitot check is meaningful."""
    U = np.asarray(U_dir, float) / np.linalg.norm(U_dir)
    return np.flatnonzero(-(outward_normals(P) @ U) >= np.cos(np.radians(max_angle_deg)))


def wall_curvature(P, sharp_deg=30.0, smooth=2):
    """|curvature| [1/m] per wall segment from the polyline: at vertex v, |turn_v| / (half the two
    adjacent segment lengths); a segment takes the larger of its two vertices, then the running max over
    +-smooth segments. Sharp vertices (|turn| > sharp_deg, corner stations) contribute 0: a true corner
    has no finite radius and is handled by its corner station, not by a curvature limit."""
    n = len(P)
    L = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    t = np.abs(_turns(P))
    kv = np.where(t > sharp_deg, 0.0, np.radians(t) / (0.5 * (np.roll(L, 1) + L)))   # vertex v between segs v-1, v
    ks = np.maximum(kv, np.roll(kv, -1))                                             # segment i: vertices i, i+1
    return np.max([np.roll(ks, j) for j in range(-smooth, smooth + 1)], axis=0)
