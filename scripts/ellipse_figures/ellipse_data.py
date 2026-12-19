"""Reduce the summer 2026 SPARTA + AERO-S shock-driven-ellipse runs to small CSVs.

Sources (extracted from ~/archives/DSMC_FEM_VALIDATION_P1_inputs_2026-11-04.tar.gz into SRC; the scratch originals
were purged):
  Kn = 1   : ELLIPSE/KN_1.0, job 42724796, 0.2 x 0.2 m box, t_end 4e-3 s, completed.
  Kn = 0.1 : ELLIPSE/KN_0.1/run_42725991_box0.2, job 42725991, same box, stopped at t = 3.28e-3 s when the body
             left through xhi.
Forces: EXAMPLE/lift_drag.dat (SPARTA surface force summed over the ellipse, averaged over each 1e-5 s coupling
window; N per 1 m span). Trajectory and rotation: least-squares rigid fit (2-D Kabsch) of the AERO-S nodal
displacements results_ellipse/gdisplac, using the 846 nodes of the type-73 triangles, about the area centroid
(= mass centre, uniform density 1 kg/m^3).
  Kn = 1 nonlinear (tag 1_nl): $SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL, NONLINEAR AERO-S (2026-12-14),
             gdisplac every 1e-5 s, plus dsmcforx/y -> dsmcfem_kn1_nl_loads.csv (t_s,fx_N,fy_N,mz_Nm).
Writes ~/DSMC-GPR/docs/figures/ellipse/data/dsmcfem_kn<Kn>.csv (t_s,fx_N,fy_N,xc_m,yc_m,theta_deg on the 1e-5 s
force grid, trajectory interpolated) and dsmcfem_kn<Kn>_rigid.csv (the raw rigid fit at the 1e-4 s gdisplac output).

    source ~/DSMC-GPR/rarefied-surrogate/env.sh
    python3 ~/DSMC-GPR/scripts/ellipse_figures/ellipse_data.py
"""
import os

import numpy as np

SRC = os.path.expandvars('$SCRATCH/ellipse_audit_1214/DSMC_FEM_VALIDATION_P1/ELLIPSE')
OUT = os.path.expanduser('~/DSMC-GPR/docs/figures/ellipse/data')
# tag -> run directory (relative to SRC, or absolute)
RUNS = {'1': 'KN_1.0', '0.1': 'KN_0.1/run_42725991_box0.2',
        '1_nl': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL'),
        # 2026-12-14 tests and reruns (nonlinear AERO-S): REPRO = KN_1.0_NL on the rebuilt library; TC = + wall
        # velocity (translate/custom) + inflow on xlo/ylo/yhi; BF = TC + translating body frame
        '1_repro': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL_REPRO'),
        '1_tc': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL_TC'),
        '1_bf': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL_BF'),
        # BF with the box offset by (0.37, 0.61) cells (body not centred on a grid vertex)
        '1_bfoff': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL_BF_OFF'),
        # seed replicates (seed 1111 / 7777; base runs use 2345) to size run-to-run scatter
        **{'1_%s_s%d' % (t.lower(), sd): os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL_%s_s%d' % (t, sd))
           for t in ('TC', 'BF') for sd in (1111, 7777)},
        '0.1_tc': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_0.1_NL_TC_3ms'),
        '0.1_bf': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_0.1_NL_BF'),
        # 2026-12-15 sensitivity tests on 0.1_bf (0-7 ms): coupling step halved (5e-6 s); true VSS argon (alpha 1.4)
        '0.1_half': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_0.1_NL_BF_HALFDT'),
        '0.1_vss': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_0.1_NL_BF_VSS'),
        # 2026-12-16 coupling-step study: Kn = 1 at 5e-6 s (50 steps) and 1e-6 s (10 steps) on 1_bfoff (1e-5 s);
        # Kn = 0.1 at 1e-6 s (50 steps), 0-13 ms, on 0.1_bf (1e-5 s) and 0.1_half (5e-6 s)
        '1_c50': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL_BF_OFF_C50'),
        '1_c10': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_NL_BF_OFF_C10'),
        '0.1_c50': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_0.1_NL_BF_C50'),
        # 2026-12-16 fix AERO_S "remove inside" (only particles enclosed by the moved surface are deleted):
        # Kn = 1 body frame at 1e-5 / 5e-6 / 1e-6 s, a grid/check run, and a "remove all" regression run
        **{'1_ri%s' % c: os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_RI_C%s' % c)
           for c in ('100', '50', '10', '10_CHECK')},
        '1_ra100': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_RA_C100'),
        # 2026-12-16 Stage 2 "remove collide" (swept particles get a wall collision, default): body frame at three
        # coupling steps + grid/check; inertial frame (collide and inside); body frame without the box offset
        **{'1_rc%s' % c: os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_RC_C%s' % c)
           for c in ('100', '50', '10', '10_CHECK')},
        '1_tcrc': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_TC_RC_C100'),
        '1_tcri': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_TC_RI_C100'),
        '1_bf0rc': os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_1.0_BF0_RC_C100'),
        # 2026-12-16 final Kn = 0.1 set on the Stage 2 code, 0-13 ms, coupling every 500 / 250 / 50 steps
        **{'0.1_rc%s' % c: os.path.expandvars('$SCRATCH/DSMC_FEM_VALIDATION_P1/ELLIPSE/KN_0.1_RC_C%s' % c)
           for c in ('500', '250', '50')}}
MESH = 'KN_1.0'  # circle_beam.top / ELLIPSE_aero_struct.txt are identical in both cases


def read_mesh():
    X = []
    for line in open(os.path.join(SRC, MESH, 'circle_beam.top')).read().split('\n')[1:]:
        p = line.split()
        if len(p) < 3 or not p[0].isdigit():
            break
        X.append([float(p[1]), float(p[2])])
    X = np.array(X)
    A = open(os.path.join(SRC, MESH, 'ELLIPSE_aero_struct.txt')).read().split('\n')
    i = A.index('TOPO') + 1
    tri = []
    while A[i].strip() != '*':
        p = A[i].split()
        tri.append([int(p[2]) - 1, int(p[3]) - 1, int(p[4]) - 1])
        i += 1
    tri = np.array(tri)
    P = X[tri]
    area = 0.5 * np.abs(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]))
    cm = (P.mean(1) * area[:, None]).sum(0) / area.sum()
    # polar moment of area about cm (per unit thickness); times density 1 kg/m^3 -> I_z in kg m^2 per m span
    r2 = np.zeros(len(tri))
    for a in range(3):
        for b in range(a, 3):
            r2 += ((P[:, a] - cm) * (P[:, b] - cm)).sum(1)
    Iz = (area * r2 / 6.0).sum()
    print('mesh: area %.5e m^2 (ellipse 1.5708e-04), I_z %.4e kg m^2/m (ellipse 4.9087e-09)' % (area.sum(), Iz))
    return X, np.unique(tri), cm


def read_nodal(fn, ncol):
    """AERO-S nodal output (header, node count, then per output step: time line + one line per node)."""
    L = open(fn).read().split('\n')
    n = int(L[1])
    i, ts, vals = 2, [], []
    while i + n < len(L):
        try:
            t = float(L[i])
        except ValueError:
            break
        ts.append(t)
        vals.append([[float(v) for v in L[j].split()[:ncol]] for j in range(i + 1, i + 1 + n)])
        i += n + 1
    return np.array(ts), np.array(vals)


def rigid_fit(gd, X, used, cm):
    ts, D = read_nodal(gd, 2)
    assert D.shape[1] == len(X)
    a = X[used] - cm
    rows = []
    for t, d in zip(ts, D):
        b = X[used] + d[used]
        H = a.T @ (b - b.mean(0))
        th = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        c = (b - a @ R.T).mean(0) - cm
        rows.append((t, c[0], c[1], np.degrees(th)))
    return np.array(rows)


def nodal_loads(run, X, traj, cm):
    """Total Fx, Fy and the torque about the current mass centre from AERO-S dsmcforx/dsmcfory (the nodal SPARTA
    forces AERO-S applied), at the gdisplac output times. traj = rigid_fit() rows on the same times."""
    ts, D = read_nodal(os.path.join(run, 'results_ellipse/gdisplac'), 2)
    tf, FX = read_nodal(os.path.join(run, 'results_ellipse/dsmcforx'), 1)
    _, FY = read_nodal(os.path.join(run, 'results_ellipse/dsmcfory'), 1)
    m = min(len(ts), len(tf), len(traj))
    rows = []
    for k in range(m):
        r = X + D[k] - (cm + traj[k, 1:3])
        fx, fy = FX[k, :, 0], FY[k, :, 0]
        rows.append((tf[k], fx.sum(), fy.sum(), (r[:, 0] * fy - r[:, 1] * fx).sum()))
    return np.array(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    X, used, cm = read_mesh()
    for kn, d in RUNS.items():
        run = d if os.path.isabs(d) else os.path.join(SRC, d)
        if not os.path.exists(os.path.join(run, 'results_ellipse/gdisplac')):
            print('skip %s: no results in %s' % (kn, run))
            continue
        traj = rigid_fit(os.path.join(run, 'results_ellipse/gdisplac'), X, used, cm)
        dtg = traj[1, 0] - traj[0, 0]
        f = np.loadtxt(os.path.join(run, 'EXAMPLE/lift_drag.dat'), skiprows=1)
        t = f[:, 1]
        cols = [np.interp(t, traj[:, 0], traj[:, k]) for k in (1, 2, 3)]
        out = np.column_stack([t, f[:, 2], f[:, 3]] + cols)
        np.savetxt(os.path.join(OUT, 'dsmcfem_kn%s_rigid.csv' % kn), traj, delimiter=',', fmt='%.8e',
                   header='rigid fit of AERO-S gdisplac (every %.0e s), Kn=%s (%s)\nt_s,xc_m,yc_m,theta_deg' % (dtg, kn, d))
        fn = os.path.join(OUT, 'dsmcfem_kn%s.csv' % kn)
        np.savetxt(fn, out, delimiter=',', fmt='%.6e',
                   header='SPARTA+AERO-S shock-driven ellipse, Kn=%s (%s)\nt_s,fx_N,fy_N,xc_m,yc_m,theta_deg' % (kn, d))
        print('%s: %d rows, t_end %.3e, x_c %.4f, y_c %.4f, theta %.1f deg' % (fn, len(out), *out[-1, [0, 3, 4, 5]]))
        if os.path.exists(os.path.join(run, 'results_ellipse/dsmcforx')):
            ld = nodal_loads(run, X, traj, cm)
            fn = os.path.join(OUT, 'dsmcfem_kn%s_loads.csv' % kn)
            np.savetxt(fn, ld, delimiter=',', fmt='%.8e',
                       header='AERO-S applied SPARTA loads (dsmcforx/y), torque about current mass centre, Kn=%s\n'
                              't_s,fx_N,fy_N,mz_Nm' % kn)
            print('%s: %d rows, mean Fx %.4f, Mz first/last %.3e / %.3e' % (fn, len(ld), ld[1:, 1].mean(), ld[1, 3], ld[-1, 3]))


if __name__ == '__main__':
    main()
