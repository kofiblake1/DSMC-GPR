"""Verify the wall-traction reconstruction against fields with known answers.

This is the operator that stands in for AERO-F's missing distributed shear
output (see surface.py's docstring), so it needs checking independently of any
solution. Three analytic cases, all exact:

  1. P1 gradients on a linear velocity field -- must reproduce the coefficient
     matrix to machine precision on ANY non-degenerate tet. This is the claim
     that makes M4's amended mesh clause valid.
  2. Traction on a pure-shear field, against the closed form.
  3. Normal orientation, against the radial direction. Getting this backwards
     silently flips the sign of the drag, so it is asserted rather than assumed
     (it WAS backwards on first writing).

Cluster-only: needs a generated mesh. Run after scripts/gen_mesh.py.

    source env.sh
    python3 tests/test_surface_reconstruction.py [path/to/mesh.msh]
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from rarefied.aerof import mshio, surface   # noqa: E402

MU0, T0 = 2.235e-6, 275.0
DEFAULT_MSH = os.path.join(os.environ.get("MESH_RUN_ROOT", "/tmp"),
                           "argon_cylinder_kn0p002",
                           "argon_cylinder_kn0p002.msh")


def test_p1_gradient_exact_on_linear_field(mesh, n_tets=4000):
    """grad of a linear field is exact on any tet -- the basis of M4's amendment."""
    rng = np.random.default_rng(0)
    A = rng.uniform(-2.0, 2.0, size=(3, 3))
    b = rng.uniform(-1.0, 1.0, size=3)
    u = mesh.nodes @ A.T + b
    sub = mesh.tets[:n_tets]
    grads, vol = surface.p1_gradients(mesh.nodes, sub)
    du = np.einsum("fki,fkj->fij", u[sub], grads)

    err = np.abs(du - A[None]).max()
    pou = np.abs(grads.sum(axis=1)).max()
    scale = np.abs(A).max()
    assert err / scale < 1e-8, "grad u error %.3e (scale %.3g)" % (err, scale)
    assert pou < 1e-8, "sum_i grad(phi_i) = %.3e, should vanish" % pou
    assert (vol > 0).all(), "%d non-positive tets" % int((vol <= 0).sum())
    return "grad u err %.2e (rel %.2e), partition-of-unity %.2e" % (
        err, err / scale, pou)


def test_traction_on_pure_shear(mesh, group="StickMoving_1", k=3.5, t_wall=500.0):
    """u = (k*y, 0, 0) gives tau_xy = mu*k, so traction = mu*k*(n_y, n_x, 0)."""
    u = np.zeros_like(mesh.nodes)
    u[:, 0] = k * mesh.nodes[:, 1]
    T = np.full(len(mesh.nodes), t_wall)
    faces = mesh.tris_of(group)

    trac, nhat, area = surface.wall_traction(mesh, faces, u, T, MU0, T0)
    mu = surface.sutherland(t_wall, MU0, T0)
    want = mu * k * np.stack([nhat[:, 1], nhat[:, 0],
                              np.zeros(len(nhat))], axis=1)

    rel = np.abs(trac - want).max() / (mu * k)
    assert rel < 1e-8, "traction rel err %.3e" % rel
    return "traction rel err %.2e (mu(%.0f) = %.4e)" % (rel, t_wall, mu)


def test_normals_point_into_the_fluid(mesh, group="StickMoving_1"):
    """Body-outward normal: for a cylinder that is radially outward, n.r_hat=+1.

    This caught a real sign error on first writing -- the flip test used the
    wrong inequality, so every normal pointed into the solid and the drag would
    have come out negated.
    """
    faces = mesh.tris_of(group)
    u = np.zeros_like(mesh.nodes)
    T = np.full(len(mesh.nodes), 500.0)
    _trac, nhat, area = surface.wall_traction(mesh, faces, u, T, MU0, T0)

    cen = mesh.nodes[faces].mean(axis=1)
    rhat = cen[:, :2] / np.linalg.norm(cen[:, :2], axis=1)[:, None]
    dot = np.einsum("fj,fj->f", nhat[:, :2], rhat)
    assert dot.min() > 0.99, \
        "normals point into the body (n.r_hat min %.6f); drag sign would flip" \
        % dot.min()
    return "n.r_hat in [%.6f, %.6f]; wall area %.6f" % (
        dot.min(), dot.max(), area.sum())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MSH
    if not os.path.exists(path):
        sys.exit("no mesh at %s -- run scripts/gen_mesh.py first" % path)
    mesh = mshio.read_msh22(path)
    print("mesh: %s" % path)
    print("      %d nodes, %d tets" % (len(mesh.nodes), len(mesh.tets)))
    print()
    failures = 0
    for fn in (test_p1_gradient_exact_on_linear_field,
               test_traction_on_pure_shear,
               test_normals_point_into_the_fluid):
        try:
            print("PASS  %-44s %s" % (fn.__name__, fn(mesh)))
        except AssertionError as exc:
            print("FAIL  %-44s %s" % (fn.__name__, exc))
            failures += 1
    print()
    print("%d failure(s)" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
