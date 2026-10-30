"""Checks for the hybrid boundary-layer mesher (aerof/blmesh.py).

For a circle and a 3:1 ellipse:

  * every tet has positive volume;
  * every interior triangular face is shared by exactly 2 tets, and every
    boundary face by 1 (the prism split is conformal);
  * the boundary faces with a single owner are exactly the four physical
    groups;
  * the wall holds 2 x n_surf nodes, and the first BL layer sits at dn;
  * quality.check passes.

Cluster-only (needs the gmsh CLI). Run:

    source env.sh
    python3 tests/test_blmesh.py
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from rarefied.aerof import blmesh, geo, mshio, quality   # noqa: E402
from rarefied.geometry import curves                     # noqa: E402


def _faces(tets):
    f = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]],
                        tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    return np.sort(f, axis=1)


def check_shape(name, curve, tmp):
    curve, _ = curves.prepare(curve, len(curve), resample_curve=False)
    p = geo.MeshParams(farfield_topology="extrude", farfield_factor=3.0,
                       reference_diameter=1.0, dn=1e-4, growth=1.1,
                       bl_thickness_factor=0.03, size_max_factor=0.2,
                       growth_rate=0.2, refine_dist_factor=0.1)
    stem = os.path.join(tmp, name)
    res = blmesh.build(stem, curve, p)
    m = mshio.read_msh22(stem + ".msh")

    vol = m.tet_volumes()
    assert (vol > 0).all(), "%s: %d non-positive tets" % (name, (vol <= 0).sum())

    f = _faces(m.tets)
    uniq, cnt = np.unique(f, axis=0, return_counts=True)
    assert cnt.max() == 2, "%s: a face is shared by %d tets" % (name, cnt.max())
    bnd = {tuple(r) for r in uniq[cnt == 1]}
    tri = {tuple(r) for r in np.sort(m.tris, axis=1)}
    assert bnd == tri, ("%s: %d single-owner faces vs %d boundary tris (non-conformal "
                        "split or missing group)" % (name, len(bnd), len(tri)))

    ok, problems, _notes, rep = quality.check(m, curve, res)
    assert ok, "%s: %s" % (name, problems)
    assert rep["wall"]["n_nodes"] == 2 * len(curve)
    assert abs(rep["bl"]["first_layer_distance_median"] - 1e-4) < 2e-6
    print("%-8s ok  %d nodes  %d tets  %d BL layers" % (
        name, len(m.nodes), len(m.tets), res["bl"]["n_layers"]))


def main():
    th = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    with tempfile.TemporaryDirectory(dir=os.environ.get("SCRATCH")) as tmp:
        check_shape("circle", 0.5 * np.column_stack((np.cos(th), np.sin(th))), tmp)
        # cosine spacing clusters points at the ellipse tips, like my_shapes
        t = th + 0.3 * np.sin(2 * th)
        check_shape("ellipse", np.column_stack((0.5 * np.cos(t), 0.5 / 3 * np.sin(t))), tmp)
    print("test_blmesh: all passed")


if __name__ == "__main__":
    main()
