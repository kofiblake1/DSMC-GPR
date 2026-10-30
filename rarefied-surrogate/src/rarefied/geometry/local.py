"""Local geometric features of a 2D wall, for a station or for one wall node.

Every feature is computed from a set of wall segments of the clockwise wall
polyline P (segment i = P[i] -> P[i+1]): a training station's segments, or at
deployment a window of segments around a single wall node. Same definitions in
both cases, so a model trained on stations is evaluated node by node.

Features (`local_features`):
  kappa      signed curvature 1/R from a Taubin circle fit to the window's
             points; > 0 convex (centre inside the body), < 0 concave
  kappa_L    kappa * L (L: reference length, e.g. the largest body extent)
  alpha      local angle of attack, asin(-U_hat . n): +90 deg facing the flow,
             0 grazing, -90 deg facing downstream (cylinder: 90 deg - |Phi|)
  normal     length-weighted outward unit normal (nx, ny)
  theta_c    angle of (window midpoint - body centroid), measured from the
             upstream direction -U_hat, signed counter-clockwise (cylinder: Phi)
  r_c_L      |midpoint - centroid| / L
  s_frac     arc position of the midpoint / perimeter, from P[0]
  aoa_legacy pi - atan2(ny, nx), the convention of geometry.regions (U along +x)
"""

import numpy as np


def outward_normals(P):
    """Unit outward normals of the segments of a CLOCKWISE loop (SPARTA's convention)."""
    e = np.roll(P, -1, axis=0) - P
    n = np.column_stack((-e[:, 1], e[:, 0]))
    return n / np.linalg.norm(n, axis=1)[:, None]


def centroid(P):
    """Area centroid of the closed polygon P."""
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    A = 0.5 * c.sum()
    return np.array([((x + x1) * c).sum(), ((y + y1) * c).sum()]) / (6.0 * A)


def taubin_circle(X):
    """Taubin (SVD) algebraic circle fit. Returns (xc, yc, R)."""
    X = np.asarray(X, float)
    m = X.mean(0)
    u = X - m
    z = (u ** 2).sum(1)
    zm = z.mean()
    z0 = (z - zm) / (2.0 * np.sqrt(zm))
    _, _, Vt = np.linalg.svd(np.column_stack((z0, u)), full_matrices=False)
    a = Vt[2]
    a0 = a[0] / (2.0 * np.sqrt(zm))
    A = np.array([a0, a[1], a[2], -zm * a0])
    xc, yc = -A[1] / (2 * A[0]), -A[2] / (2 * A[0])
    R = np.sqrt(A[1] ** 2 + A[2] ** 2 - 4 * A[0] * A[3]) / abs(2 * A[0])
    return xc + m[0], yc + m[1], R


def window_segments(P, node, half_len):
    """Segments within arc length `half_len` of wall node `node` on either side
    (deployment window; e.g. half a training station's length)."""
    n = len(P)
    L = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    segs, acc = [node % n], 0.0
    i = node
    while acc < half_len and len(segs) < n:          # forward
        acc += L[i % n]; i += 1
        if acc < half_len:
            segs.append(i % n)
    i, acc = node - 1, 0.0
    while acc < half_len and len(segs) < n:          # backward
        acc += L[i % n]
        if acc <= half_len or len(segs) < 2:
            segs.insert(0, i % n)
        i -= 1
    return np.array(segs)


def local_features(P, segs, L_ref, U_dir=(1.0, 0.0)):
    """Geometric features of the wall segments `segs` (indices into P)."""
    P = np.asarray(P, float)
    n = len(P)
    segs = np.asarray(segs) % n
    A, B = P[segs], P[(segs + 1) % n]
    ln = np.linalg.norm(B - A, axis=1)
    mid = ((0.5 * (A + B)) * ln[:, None]).sum(0) / ln.sum()
    nrm = (outward_normals(P)[segs] * ln[:, None]).sum(0)
    nrm /= np.linalg.norm(nrm)
    U = np.asarray(U_dir, float) / np.linalg.norm(U_dir)
    pts = np.vstack((A, B[-1:]))
    if len(pts) >= 3:
        xc, yc, R = taubin_circle(pts)
        # convex if the fitted centre lies on the inner side (against the outward normal)
        sign = 1.0 if np.dot(np.array([xc, yc]) - mid, nrm) < 0 else -1.0
        kappa = sign / R if np.isfinite(R) and R > 0 else 0.0
    else:
        kappa = 0.0
    c = centroid(P)
    r = mid - c
    up = -U
    theta_c = float(np.arctan2(up[0] * r[1] - up[1] * r[0], up @ r))
    seglen = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    s0 = np.r_[0.0, np.cumsum(seglen)]
    # arc position of the length-weighted midpoint, along the window's own segments
    j = len(segs) // 2
    s_mid = s0[segs[0]] + 0.5 * ln.sum() if segs[-1] >= segs[0] else (s0[segs[j]] + 0.5 * ln[j])
    return {"kappa": float(kappa), "kappa_L": float(kappa * L_ref),
            "alpha": float(np.arcsin(np.clip(-U @ nrm, -1, 1))),
            "normal": nrm.tolist(), "theta_c": theta_c, "r_c_L": float(np.linalg.norm(r) / L_ref),
            "s_frac": float((s_mid % s0[-1]) / s0[-1]),
            "aoa_legacy": float(np.pi - np.arctan2(nrm[1], nrm[0])),
            "midpoint": mid.tolist(), "length": float(ln.sum())}
