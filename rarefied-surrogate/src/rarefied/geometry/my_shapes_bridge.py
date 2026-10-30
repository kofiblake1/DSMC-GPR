"""Rebuild a `scripts/my_shapes` dataset shape as a pipeline curve.

`my_shapes.py` (the G2-rounded airfoil / blob families) lives outside this
subtree at $MY_SHAPES_DIR (default ~/DSMC-GPR/scripts/my_shapes) and is loaded
by path, never vendored -- the same arrangement as aerof/shapes_bridge.py for
the older Bezier package.

The dataset's `manifest.csv` is the source of truth: every row records the
family, the unit-chord parameters, the nose radius and the rotation, and
`my_shapes.make` is deterministic in those. So a shape is rebuilt exactly from
its row rather than from the (absent) mesh files. Only the size differs on
purpose: shapes are scaled so their largest extent is `size` (default the
0.3048 m argon-cylinder diameter), so the tuned run24 solver constants carry
over unchanged.

The wall spacing is my_shapes' own curvature-graded resampling (finalize),
which is what resolves the small G2 nose radii; pass the result to
`curves.prepare(..., resample=False)` so the equal-arc-length resampler does
not throw that grading away.
"""

import csv
import importlib.util
import json
import os
import subprocess

import numpy as np


def my_shapes_dir():
    return os.environ.get("MY_SHAPES_DIR",
                          os.path.expanduser("~/DSMC-GPR/scripts/my_shapes"))


def default_manifest():
    return os.path.join(my_shapes_dir(), "dataset", "manifest.csv")


def _load(modname):
    path = os.path.join(my_shapes_dir(), modname + ".py")
    if not os.path.isfile(path):
        raise FileNotFoundError("%s not found; set MY_SHAPES_DIR" % path)
    spec = importlib.util.spec_from_file_location("_ms_" + modname, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_my_shapes():
    return _load("my_shapes")


def my_shapes_commit():
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%h", "--", "."],
                             cwd=my_shapes_dir(), text=True, timeout=30,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return out.stdout.strip() or None
    except Exception:                              # noqa: BLE001
        return None


def read_manifest_row(name, manifest=None):
    manifest = manifest or default_manifest()
    with open(manifest, newline="") as f:
        for row in csv.DictReader(f):
            if row["name"] == name:
                return row
    raise KeyError("shape %r not in %s" % (name, manifest))


def scale_to_size(X, target):
    """Same as make_dataset.scale_to_size: bbox-centred, max extent = target."""
    center = 0.5 * (X.max(0) + X.min(0))
    scale = target / np.ptp(X, axis=0).max()
    return (X - center) * scale, float(scale)


def rotate(X, deg):
    """Same as make_dataset.rotate: positive deg is clockwise (nose-up AoA)."""
    a = np.radians(-deg)
    c, s = np.cos(a), np.sin(a)
    return X @ np.array([[c, s], [-s, c]])


def build(family, params, r_nose, rotation_deg, size=0.3048, n_out=512,
          curv_weight=0.5, r_ridge=0.05):
    """my_shapes.make with an explicit n_out / curv_weight, then size + rotate.

    Returns (X, info). X is (n_out, 2), counter-clockwise as my_shapes emits
    it; orientation is fixed by curves.prepare downstream.
    """
    ms = load_my_shapes()
    kw = dict(params)
    for k, v in list(kw.items()):          # JSON lists back to tuples
        if isinstance(v, list):
            kw[k] = tuple(v)
    if family in getattr(ms, "SHARP_FAMILIES", ()):
        # corners kept exactly sharp: polygon resample, no blend, no spline
        # (r_nose, r_ridge and curv_weight do not apply)
        X, tck = ms.make(family, n_out=n_out, **kw)
    else:
        if family == "c_blob":
            out = ms.bend(ms.ellipse(t=kw["t"]), kw["theta"])
        else:
            theta = kw.pop("theta", 0.0)
            out = ms.bend(getattr(ms, family)(**kw), theta)
        P = ms.assemble(*out, r_nose=r_nose, r_ridge=r_ridge)
        X, tck = ms.finalize(P, n_out=n_out, curv_weight=curv_weight,
                             normalize=family in ("c_blob", "fourier_blob"))
    rep = ms.qa(X, tck)
    X, scale = scale_to_size(X, size)
    X = rotate(X, rotation_deg)
    seg = np.linalg.norm(np.diff(np.vstack((X, X[:1])), axis=0), axis=1)
    info = {
        "family": family, "params": params, "r_nose_unit": r_nose,
        "rotation_deg": rotation_deg, "size_m": size, "scale": scale,
        "n_out": n_out, "curv_weight": curv_weight,
        "r_nose_m": r_nose * scale,
        "convex": rep["convex"], "self_intersection": rep["self_intersection"],
        "min_concave_radius_m": (rep["min_concave_radius"] * scale
                                 if np.isfinite(rep["min_concave_radius"])
                                 else float("inf")),
        "kappa_max_per_m": rep["kappa_max"] / scale,
        "wall_spacing_min_m": float(seg.min()),
        "wall_spacing_max_m": float(seg.max()),
        "my_shapes_dir": my_shapes_dir(), "my_shapes_commit": my_shapes_commit(),
    }
    return X, info


def from_manifest(name, manifest=None, size=0.3048, n_out=512, curv_weight=0.5):
    """Rebuild dataset shape `name` (e.g. 'naca4_14') at `size` metres."""
    row = read_manifest_row(name, manifest)
    X, info = build(row["family"], json.loads(row["params_json"]),
                    float(row["r_nose_unit"]), float(row["rotation_deg"]),
                    size=size, n_out=n_out, curv_weight=curv_weight)
    info["name"] = name
    info["manifest"] = manifest or default_manifest()
    info["dataset_size_m"] = float(row["size_m"])
    return X, info
