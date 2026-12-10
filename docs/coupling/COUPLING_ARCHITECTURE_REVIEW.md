> **Snapshot note (added 2026-12-10):** written 2026-07-16, before the 1D-beam coupling path existed
> (AERO-S `DSMCBEAM` / `Hetero.d/SpartaBeamExchanger`, SPARTA `fix AERO_S_beam`). For that path see
> `notebooks/mesh_pipeline/BEAM_COUPLING_EXAMPLE/README.md`. Paths below refer to `~/sparta-20Jan2025`;
> the version-controlled SPARTA is github.com/kofiblake1/sparta-for-aerof.

# AERO-S ↔ SPARTA Coupling: Architecture Review

**Scope.** This document reviews the current implementation of the coupling between AERO-S (FEM
structural/thermal solver, repo root `aero-s/`) and SPARTA (DSMC gas-dynamics solver, repo root
`sparta-20Jan2025/`), plus the launcher/utility code in `SpartaAeroInterface/`. It is a read-only
architecture review — no source was modified while producing it. All claims are tagged as
**Confirmed** (verified by reading the actual code/build artifacts), **Inferred** (a reasonable
conclusion from code that wasn't traced end-to-end), or listed as an **open question** in §9.

---

## 1. High-level architecture

### Repository responsibilities

| Repo | Role |
|---|---|
| `aero-s/` | FEM structural + thermal solver. Owns the interface mesh (nodes/elements), the Dirichlet BCs, and the time integrators (`Driver.d/Dynam.C` for structural dynamics, `Driver.d/TempDynam.C` for thermal). Hosts the AERO-S-side coupling class `Hetero.d/SpartaExchanger`. |
| `sparta-20Jan2025/` | DSMC solver. Owns the SPARTA surface mesh (2-node lines in 2D / triangles in 3D) and per-surf-element computes/fixes that produce heat flux and pressure. Hosts the SPARTA-side coupling fix `src/fix_AERO_S.{h,cpp}` (current) and the older `src/fix_aero_temp.{h,cpp}` (thermal-only predecessor). |
| `SpartaAeroInterface/` | A thin MPMD launcher that runs SPARTA as an embedded library (`sparta_open`/`sparta_command`/`sparta_file`) inside a multi-code `MPI_COMM_WORLD`, and a couple of small file-generation helpers. It contains no coupling *physics* — just process bootstrap and config plumbing. |

### Execution model: MPMD with per-quantity intercommunicators

Both AERO-S and SPARTA are launched as ranks of one `MPI_COMM_WORLD` (an MPMD job — e.g. via
`mpirun -n P1 aeros : -n P2 sparta_aero`, or via `SpartaAeroInterface`, which embeds SPARTA as a
library inside its own ranks and mirrors AERO-S's own bootstrap). Both sides use an **identical,
independently-implemented** leader-election + intercommunicator scheme keyed by a fixed
"code ID" enum:

```
MAX_CODES = 6 :  FLUID_ID=0  STRUC_ID=1  HEAT_ID=2  EMBED_ID=3  HYGRO_ID=4  SPARTA_ID=5
```

- **AERO-S side (confirmed):** `Communicator::split()` in `Comm.d/CommunicatorCore.C:177-217` —
  every rank calls `MPI_Comm_split` on its own code's color, elects a local rank-0 "leader",
  `MPI_Allreduce`s all leaders' global ranks to every other code, then calls
  `MPI_Intercomm_create` for every other active code, keyed by a symmetric tag
  `maxcolor*(min+1)+(max+1)`. `main.C:733-779` calls this once at startup and assigns the
  resulting intercommunicators to file-scope globals `structCom`, `heatStructCom`, `hygroStructCom`,
  `fluidCom`, and — the one this review cares about — `spartaCom` (declared `main.C:145`, assigned
  from `allCom[SPARTA_ID]` at `main.C:738/744/750/755` depending on which flags are active).
- **SPARTA side (confirmed):** `FixAERO_S::setup_aero_comm()` (`fix_AERO_S.cpp:1117-1216`)
  re-implements the *same* leader-election/tag scheme independently (reading leader ranks from a
  SPARTA input-script variable called `newleaders` rather than via `MPI_Allreduce`, since the value
  was already broadcast by the launcher — see `SpartaAeroInterface/main.cpp:104-158`), and creates
  **two separate intercommunicators**: `AERO_S_heat_comm` (with AERO-S's `HEAT_ID` leader) and
  `AERO_S_struct_comm` (with AERO-S's `STRUC_ID` leader).
- **Launcher side (confirmed):** `SpartaAeroInterface/main.cpp:84-158` performs the same
  `MPI_Comm_split` + `MPI_Allreduce` leader election a third time, purely to compute `AERO_LEAD`
  and the `newleaders` string it hands to SPARTA as an input-script variable before calling
  `sparta_open()`/`sparta_file()`.

**Confirmed:** there is no `MPI_Open_port`, `MPI_Comm_connect`, `MPI_Comm_accept`, or
`MPI_Comm_spawn` anywhere in either tree — AERO-S and SPARTA are never dynamically connected at
runtime. They must be launched together from the start as a single joint `MPI_COMM_WORLD` MPMD
job (e.g. a multi-executable `mpirun`/`srun` line, or `SpartaAeroInterface` embedding SPARTA as a
library inside its own share of that same world); the "connection" is entirely a matter of
`MPI_Comm_split` + `MPI_Intercomm_create` against ranks that were already part of one world at
`MPI_Init` time.

So there are **three independent copies of the same MPMD bootstrap logic** (AERO-S's
`Communicator::split`, SPARTA's `FixAERO_S::setup_aero_comm`, and the launcher's `main.cpp`) — see
§6 for why this is a maintenance risk.

Note there are **two distinct SPARTA-side intercommunicators** (`AERO_S_heat_comm`,
`AERO_S_struct_comm`) but AERO-S uses a **single** intercommunicator (`spartaCom`) for both
thermal and structural exchanges (`SpartaExchanger.C:24`, `SPARTA_comm(*spartaCom->getCommunicator())`).
This is consistent as long as AERO-S is only ever coupled to *one* of {heat, struct} at a time in a
given run (confirmed by `Domain::spartaPreProcess`, §3), or if AERO-S is coupled to both, both use
the same `spartaCom` — this appears intentional based on the flag logic in `main.C:735-756`, which
routes both heat and struct SPARTA coupling through the same `allCom[SPARTA_ID]`.

### Where MPI communication happens

All coupling-quantity traffic is collective and rank-0-anchored:
- AERO-S rank 0 is the **only** rank that participates as `MPI_ROOT`/root in every
  `MPI_Gatherv`/`MPI_Scatterv`/`MPI_Bcast`/`MPI_Gather` call in `SpartaExchanger.C`; all other
  AERO-S ranks pass `MPI_PROC_NULL`. (**Confirmed** by the `root_flag = (localrank==0) ? MPI_ROOT : MPI_PROC_NULL` pattern at `SpartaExchanger.C:131,262`, and unconditional root-rank calls elsewhere.)
- All SPARTA ranks participate in the matching collective with `AERO_S_heat_comm`/`AERO_S_struct_comm`,
  scattering/gathering their own owned-surface-element slice (`surf->nown` elements per rank).
- Two point-to-point one-time handshake messages per coupling type (`MPI_Send`/`MPI_Recv` of
  `dim`, subcycle frequency, and `dt`) happen once, at `init()`/`setup_aero_comm()` time, to let
  each side sanity-check that its time step and dimensionality agree with the other side
  (`fix_AERO_S.cpp:1182-1210`, `SpartaExchanger.C:137-149,268-284`).

### Overall data flow per coupling type

- **Thermal:** SPARTA computes/fixes → SPARTA gathers per-surf heat flux to AERO-S root
  (`Gatherv`) → AERO-S root distributes flux to global temperature-DOF vector via a
  precomputed map → AERO-S solves → AERO-S root scatters new element temperatures back to SPARTA
  ranks (`Scatterv`).
- **Structural:** SPARTA computes/fixes → SPARTA gathers per-surf pressure/force to AERO-S root
  (`Gatherv`) → AERO-S root distributes force to global displacement-DOF vector → AERO-S solves →
  AERO-S root **broadcasts** (not scatters) the full displacement vector to *all* SPARTA ranks
  (`Bcast`), because every SPARTA rank needs to know the new position of every surface element
  (not just its own) in order to keep neighboring/shared vertices consistent (see `connect_2d_pre/post`
  in §3).

---

## 2. Communication pipeline (per exchanged quantity)

### 2.1 Heat flux (SPARTA → AERO-S)

- **Generated:** `FixAERO_S::update_heat_flux()` (`fix_AERO_S.cpp:703-746`) pulls a per-surf-owned
  vector or array column from a user-specified SPARTA `compute` or `fix` (`arg[5]` of the `fix
  AERO_S` command, e.g. `c_surfCalcs[1]`) into `qw_buf`.
- **Packed:** `qw_buf` is already laid out one double per owned surface element (`surf->nown`);
  no further packing.
- **MPI:** `FixAERO_S::send_heat_flux()` (`fix_AERO_S.cpp:514-519`) → `MPI_Gatherv(qw_buf, nsown, ..., root=0, AERO_S_heat_comm)`.
  AERO-S side: `SpartaExchanger::recv_heat_flux()` (`SpartaExchanger.C:459-473`) →
  `MPI_Gatherv(nullptr, ..., heatFluxSPARTA_, temprecvcounts_, tempdispls_, ..., MPI_ROOT, SPARTA_comm)`.
- **Unpacked/mapped:** the flat `heatFluxSPARTA_` buffer is indexed by *receive order*
  (round-robin across SPARTA ranks, see §4), then distributed into the AERO-S global load vector
  via `rcvdElementToGlobalTempDOFMap_[recvIndex]`, a precomputed list of `(globalDOF, weight)`
  pairs built once in `init_fluid_thermal()` (`SpartaExchanger.C:194-227`).
- **Consumed:** `Domain`'s thermal driver, `Driver.d/TempDynam.C:570-595` (inside the function that
  assembles the thermal RHS `f`), adds the received flux into the flux vector `f` with a midpoint
  (`0.5,0.5`) blend against the previous step's flux for time-accuracy, guarded by
  `sinfo.SPARTAheatFlag >= 0`.

### 2.2 Temperature (AERO-S → SPARTA)

- **Generated:** the current AERO-S temperature DOF vector `d_n` (nodal temperature solution),
  available in `Driver.d/TempDynam.C`.
- **Packed:** `SpartaExchanger::send_temp()` (`SpartaExchanger.C:518-533`) loops over every
  boundary element, looks up its 2 coupled AERO nodes via `sToACouplingMap_`, and **averages** the
  two nodal temperatures (dividing by `numNodes`, i.e. simple mean) into `tempSPARTA_[i]`, indexed
  in *SPARTA receive order* via `spartaElemRecvToOrdered_`.
- **MPI:** `MPI_Scatterv(tempSPARTA_, temprecvcounts_, tempdispls_, ..., MPI_ROOT, SPARTA_comm)`.
  SPARTA side: `FixAERO_S::recv_temp()` (`fix_AERO_S.cpp:528-533`) →
  `MPI_Scatterv(nullptr,..., t_buf, nsown, ..., 0, AERO_S_heat_comm)`.
- **Unpacked/mapped:** `FixAERO_S::update_temp()` (`fix_AERO_S.cpp:604-639`) copies `t_buf[i]`
  straight into the SPARTA per-surf custom temperature attribute `t_act[i]` for surface elements
  whose mask matches the fix's group, using an index remap (`m = me + i*nprocs` for non-distributed
  surfaces) to go from local-owned index to global surf index.
- **Consumed:** the per-surf custom temperature attribute is read by whatever SPARTA
  surface-collision model uses wall temperature (e.g. `surf_collide diffuse <Twall> ...`), and by
  the `id_qw`/`id_px`/`id_py` computes if they reference it.

### 2.3 Pressure/force (SPARTA → AERO-S) — "pressure and shear loads"

- **Generated:** `FixAERO_S::update_force()` (`fix_AERO_S.cpp:748-833`) reads two user-specified
  per-surf compute/fix channels (`arg[6]`=px source, `arg[7]`=py source) into `px_buf`/`py_buf`,
  then interleaves them into `p_buf` as `[px0,py0, px1,py1, ...]`. **Inferred:** the coupling code
  itself has no separate "shear" channel — whether shear traction is included is entirely a
  function of which SPARTA compute the user points `arg[6]`/`arg[7]` at (SPARTA's built-in
  `compute surf` can report force components that already combine normal pressure and tangential
  shear, e.g. `fx`,`fy`). The task description's "pressure loads" and "shear loads" are therefore
  **not two distinct wires** in this implementation — they collapse into one generic 2-component
  force-per-element vector.
- **Packed:** `p_buf`, `dim` doubles per owned element.
- **MPI:** `FixAERO_S::send_force()` (`fix_AERO_S.cpp:521-526`) → `MPI_Gatherv(p_buf, nsown*dim, ..., 0, AERO_S_struct_comm)`.
  AERO-S: `SpartaExchanger::recv_force()` (`SpartaExchanger.C:499-516`) →
  `MPI_Gatherv(nullptr,..., forceRcvdFromSPARTA_, structrecvcounts_, structdispls_, ..., MPI_ROOT, SPARTA_comm)`.
- **Unpacked/mapped:** distributed into the AERO-S force vector via
  `rcvdElementToGlobalDispDOFMap_[recvIndex]` (weights precomputed in `init_fluid_structural()`,
  `SpartaExchanger.C:339-408`), built the same way as the thermal map but per-DOF (x and y
  separately) rather than per-node.
- **Consumed:** `Domain::buildSPARTAForce()` (`Driver.d/Dynam.C:389-416`), called from the
  structural Newmark/HHT time-integration loop, blends the newly received force with the previous
  step's force using a generalized-alpha-style interpolation (`alphaf`, `gamma`) before adding it
  to the total aerodynamic force vector `aero_f` used in the structural equations of motion.

### 2.4 Displacement (AERO-S → SPARTA)

- **Generated:** the structural solution vector `d_n` (nodal displacements) in `Dynam.C`.
- **Packed:** `SpartaExchanger::send_disp()` (`SpartaExchanger.C:573-597`) walks a **precomputed**
  flat list `globalDispDOFToBroadcastMap_` (one entry per element × per coupled node × per spatial
  dimension, built once in `init_fluid_structural()`, `SpartaExchanger.C:410-439`), each entry
  either a Dirichlet-constrained placeholder value or a live index into `d_n`.
- **MPI:** `MPI_Bcast(dispSPARTA_, numDispDOFsToSend_, MPI_DOUBLE, MPI_ROOT, SPARTA_comm)` — every
  SPARTA rank receives the *entire* displacement array, not just its own slice.
  SPARTA: `FixAERO_S::recv_disp()` (`fix_AERO_S.cpp:535-566`) →
  `MPI_Bcast(disp_buf_sparta, numDOF, ..., 0, AERO_S_struct_comm)` where
  `numDOF = surf->nsurf * dim * 2` (2 endpoints per line element, all elements, all ranks).
- **Unpacked/mapped:** `FixAERO_S::update_pos()` → `move_lines()` → `translate_2d()`
  (`fix_AERO_S.cpp:858-909`) adds the received displacement to each element's **original**
  position `p_t0` (captured once at `init()` time, `fix_AERO_S.cpp:466-484`) — i.e. displacements
  are interpreted as *total displacement from the initial configuration*, not incremental.
- **Consumed:** after moving surface points, SPARTA re-derives line normals
  (`surf->compute_line_normal`), re-bins surfaces into grid cells (`grid->surf2grid`), and removes
  particles that ended up inside the (now moved) solid boundary (`remove_particles()`,
  `fix_AERO_S.cpp:964-1029`).

### 2.5 Velocity — declared, not wired up

`FixAERO_S::recv_vel()` (`fix_AERO_S.cpp:597-602`) and `update_vel()` (`fix_AERO_S.cpp:699-701`,
empty body) exist and a `vel_buf` is allocated in `init()`, but **Confirmed:** neither is called
from `do_structural_update()`, `end_of_step()`, or anywhere else in `fix_AERO_S.cpp`. Velocity
exchange is currently dead/unused code.

### 2.6 Scalar DOFs and rigid-body translation

These are the two in-development features called out by the user; see §8 for a full writeup. In
brief: SPARTA has code that *tries* to gather arbitrary compute/fix scalars and send them to
AERO-S, but AERO-S has no receiving logic (`recv_scalar_dofs()` is an empty stub, never called),
and the SPARTA-side code itself currently doesn't compile as written (see §8). Rigid translation
is the mirror image: SPARTA can *apply* a rigid translation to a surface group
(`translate_2d_rigid()`), but nothing currently sends one from AERO-S (`send_rigid_translation()`
is an empty stub), and SPARTA's own receive stub (`recv_rigid_translation()`) is empty too.

---

## 3. Code path walkthroughs

### 3.1 Thermal coupling cycle

**AERO-S side**
1. `Domain::spartaPreProcess()` — **Confirmed** actually defined in `Driver.d/TempDynam.C:777-795`
   (a `Domain::` method physically implemented in the `TempDynam.C` translation unit, not
   `Domain.C` — a citation to double-check if you go looking for it by filename intuition alone).
   Guarded by `sinfo.SPARTAheatFlag >= 0`; constructs
   `spartaExchanger = new SpartaExchanger(c_dsa, sinfo.SPARTA_AERO_connectivity)` (reads the
   connectivity file, `SpartaExchanger.C:51-117`), calls `init_fluid_thermal()` (handshake +
   map-build, `SpartaExchanger.C:119-246`), then sends an initial temperature (`send_temp`).
   `spartaPreProcess()` itself runs once, pre-time-loop, called from
   `Problems.d/TempDescr.C:389-391` (`SingleDomainTemp::spartaPreProcess`), reached from
   `Driver.d/TempProbType.C:50` inside `TempSolver::solve()`, guarded by
   `probDesc->getSPARTAheatFlag() >= 0`.
2. Every thermal time step: the Newmark-type thermal loop (`Driver.d/TempProbType.C:165-225`,
   no Newton iteration — thermal is linear here) calls
   `probDesc->computeExtForce(ext_f, t+dt/2.0, n, prev_f)` (`TempProbType.C:177`) →
   `SingleDomainTemp::computeExtForce` (`Problems.d/TempDescr.C:214-225`) →
   `Domain::computeExtForce` (`Driver.d/TempDynam.C:468...`), which calls
   `spartaExchanger->recv_heat_flux(tmpF)` at `TempDynam.C:576`, blended 0.5/0.5 with the previous
   step's flux into the thermal RHS.
3. Immediately after solving, the loop calls
   `postProcessor->tempdynamOutput(n, dynOps, ext_f, curState)` (`TempProbType.C:223`) →
   `Domain::tempdynamOutput` → `spartaExchanger->send_temp(d_n)` at `TempDynam.C:304`, guarded by
   `sinfo.SPARTAheatFlag >= 0 && tIndex != 0`.

**SPARTA side**
1. `fix_AERO_S.cpp:423-498` `FixAERO_S::init()` — one-time: `setup_aero_comm()`, buffer allocation, and (if `AERO_HEAT_RANK >= 0`) `recv_temp()` + `update_temp()`.
2. `fix_AERO_S.cpp:1099-1114` `end_of_step()` — every `nevery_thermal` SPARTA steps, calls `do_thermal_update()`.
3. `fix_AERO_S.cpp:500-505` `do_thermal_update()` → `update_heat_flux()` → `send_heat_flux()` → `recv_temp()` → `update_temp()`.

### 3.2 Structural coupling cycle

**AERO-S side**
1. The `else if (sinfo.SPARTAstrucFlag >= 0)` branch of the same `Domain::spartaPreProcess()`
   (`Driver.d/TempDynam.C:789-793`, see §3.1 item 1 for the file-location caveat) — constructs
   `SpartaExchanger`, calls `init_fluid_structural()` (`SpartaExchanger.C:248-442`).
   For **linear** structural dynamics, this is reached via
   `Problems.d/DynamDescr.C:1061-1063` (`SingleDomainDynamic::spartaPreProcess`), called from
   `Driver.d/DynamProbType.C:359,371`. For **nonlinear** dynamics (Newton time-stepping), it's
   called directly: `Problems.d/NonLinDynam.C:201-202`,
   `if(domain->solInfo().SPARTAstrucFlag >= 0) domain->spartaPreProcess(...)`.
2. **Linear** path: `SingleDomainDynamic::computeExtForce2` (`Problems.d/DynamDescr.C:559-663`)
   calls `domain->buildSPARTAForce(ext_f, *prevFrc, tIndex, t, gamma, alphaf)` at
   `DynamDescr.C:663` (guarded by `sinfo.SPARTAstrucFlag >= 0 && tIndex >= 0`) →
   `Domain::buildSPARTAForce()` (`Driver.d/Dynam.C:389-416`) calls `recv_force()`.
   **Nonlinear** path: `NonLinDynamic::getExternalForce` (`Problems.d/NonLinDynam.C:745-813`)
   calls the same `domain->buildSPARTAForce(...)` at `NonLinDynam.C:805`, once per outer time step
   — **before** the Newton/equilibrium iteration loop begins, not inside it (confirmed by the
   surrounding "Constraint enforcement iteration loop" structure in `Driver.d/NLDynamProbType.C:264`).
   So in both the linear and nonlinear structural solvers, `recv_force()` fires exactly once per
   outer time step, never per-Newton-iteration.
3. `send_disp(d_n)` fires from `Domain::dynamOutput` (`Driver.d/Dynam.C:539-546`), the per-step
   output routine, guarded by `sinfo.SPARTAstrucFlag >= 0 && tIndex != 0` — in both linear and
   nonlinear paths this is the same shared output routine.

**Confirmed gap: multi-domain (FETI/parallel) descriptors do not implement SPARTA coupling at
all.** `Paral.d/MDModal.h:123` and `Paral.d/MDDynam.h:284-285` implement
`getSPARTAstrucFlag()`/`spartaPreProcess()` as no-ops (`return -1;` / empty body), and
`Paral.d/MDTemp.C:309-311` prints `*** WARNING: MultiDomainTemp::spartaPreProcess is not implemented`
if ever reached. SPARTA coupling is therefore wired up **only for AERO-S's single-domain (serial)
solvers** — see §5.

**SPARTA side**
1. `fix_AERO_S.cpp:458-497` `init()` — if `AERO_STRUCT_RANK >= 0`: one-time init of per-surf temperature custom attribute, capture of `p_t0` original geometry, zeroing of `disp_buf_sparta`, then an initial `update_force()`+`send_force()` (and, if `scalarFlag`, an initial scalar send — see §8).
2. `end_of_step()` — every `nevery_structural` steps, calls `do_structural_update()`.
3. `do_structural_update()` (`fix_AERO_S.cpp:507-512`) → `update_force()` → `send_force()` → `recv_disp()` → `update_pos()`.
4. `update_pos()` (`fix_AERO_S.cpp:641-697`) → `move_lines()` (`fix_AERO_S.cpp:835-856`) →
   `connect_2d_pre()` (hash the moved group's endpoints) → `translate_2d()` or
   `translate_2d_rigid()` → `connect_2d_post()` (snap unmoved-group endpoints that coincide with
   moved points onto their new location, so a shared vertex between a "moving" surf-group element
   and a "static" one doesn't tear) → `surf->compute_line_normal()` → `surf->check_point_inside()`
   → grid re-binning (`grid->unset_neighbors/remove_ghosts/clear_surf/surf2grid/setup_owned/...`)
   → `remove_particles()` (deletes particles trapped inside the moved solid or in cells the moved
   surface now occupies).

### 3.3 Process bootstrap (both sides, once at startup)

1. Launcher (`SpartaAeroInterface/main.cpp:95-158`, or the AERO-S+SPARTA MPMD launch command used
   directly) splits `MPI_COMM_WORLD`, elects per-code leaders via `MPI_Allreduce`, and (for the
   `SpartaAeroInterface` launcher specifically) passes the leader-rank table into SPARTA as the
   input-script variable `newleaders` before handing control to the SPARTA input script via
   `sparta_file()`.
2. AERO-S: `main.C:733-779` — `Communicator::split()` (`Comm.d/CommunicatorCore.C:177-217`) builds
   all cross-code intercommunicators including `spartaCom`, based on which `SPARTA*Flag`s are set.
3. SPARTA: the `fix AERO_S ...` command in the SPARTA input script triggers `FixAERO_S`'s
   constructor (arg parsing) at `read_surf`/fix-creation time, then `FixAERO_S::init()` calls
   `setup_aero_comm()` (`fix_AERO_S.cpp:1117-1216`), which independently re-derives the same
   intercommunicators from the `newleaders` variable.

---

## 4. Data structures

### 4.1 Connectivity file (`SPARTA_AERO_connectivity`, read by `SpartaExchanger::read_connectivity()`)

A plain-text file with three fixed-format sections, each preceded by a header/comment line that is
read and discarded (**Confirmed** from the reader; no live example file was found anywhere in the
workspace — see open question in §9):

1. **Legacy SPARTA-node ↔ AERO-node pairs** — `numBoundaryElements_` lines of `(sparta_tag, aero_tag)`
   1-based pairs, stored 0-based in `SPARTATags`/`AEROTags` (`SpartaExchanger.C:61-82`). The
   in-code comment explicitly calls this "legacy from old coupling approach, may not be needed
   anymore" (`SpartaExchanger.C:60`), and indeed neither vector is read anywhere else in the class.
2. **SPARTA element → AERO node connectivity** — `numBoundaryElements_` lines of
   `(elem, spartaNode1, spartaNode2, aeroNode1, aeroNode2)`. Builds
   `sToACouplingMap_[elem-1] = {{aeroNode1-1, 0.5}, {aeroNode2-1, 0.5}}` — i.e. **every SPARTA
   element is hardcoded to interpolate from exactly 2 AERO nodes with a fixed 0.5/0.5 weight**
   (`SpartaExchanger.C:89-98`).
3. **AERO node → SPARTA element connectivity** — mirror image, `aToSCouplingMap_[node-1] =
   {{spartaElem1-1, 0.5}, {spartaElem2-1, 0.5}}` (`SpartaExchanger.C:106-114`). **Confirmed this
   map is populated but never read anywhere else in `SpartaExchanger.C`** — it's dead data once
   built (see §6).

### 4.2 In-memory coupling maps (AERO-S side, `SpartaExchanger.h`)

- `SToACouplingEntry{aero_node, weight}` / `AToSCouplingEntry{sparta_element, weight}` — the raw
  connectivity-file-derived interpolation entries (§4.1).
- `spartaElemRecvToOrdered_: recvIndex → spartaElementIndex` — the critical reindexing map (see
  §4.3) built once in `init_fluid_thermal()`/`init_fluid_structural()`.
- `rcvdElementToGlobalDispDOFMap_` / `rcvdElementToGlobalTempDOFMap_`:
  `recvIndex → [{globalAeroDOF, weight}, ...]` — precomputed once, used every step in
  `recv_force()`/`recv_heat_flux()` to scatter-add received SPARTA values straight into the AERO-S
  global load vector without any per-step lookup into the connectivity structures. This is the
  "compiled" form of the mapping; §4.1's maps are only used at init time to build this.
  `rcvdElementToGlobalDOF{index, weight}` is the entry type (note: name mismatches semantics —
  `index` is actually a *global DOF location*, not a generic index; see §6).
- `globalDispDOFToBroadcastMap_: std::vector<DofInfo>` — the flattened, ordered list used by
  `send_disp()`; `DofInfo{constrained, loc, value}` holds either a live global-DOF index or a
  frozen Dirichlet value, resolved once at init time by walking the domain's Dirichlet BC list
  (`dbc_`, `domain->getDBC()`).

### 4.3 Ordering / indexing convention: SPARTA's round-robin element distribution

**Confirmed, and the single most important invariant in this codebase:** SPARTA distributes
surface elements across its ranks round-robin by *global element ID modulo rank count*, not
contiguous blocks. AERO-S's gather buffers arrive in **rank-major, then local-index-minor** order
(rank 0's owned elements first, then rank 1's, etc. — this is simply what `MPI_Gatherv` with
per-rank counts/displacements produces), but the corresponding *global* SPARTA element ID for the
`localElem`-th element owned by SPARTA rank `proc` is:

```
globalElem = localElem * numReceivers_ + proc
```

(`SpartaExchanger.C:204`, `:355`; `numReceivers_` = number of SPARTA ranks, obtained via
`MPI_Comm_remote_size` on the intercommunicator). This formula is baked into both
`init_fluid_thermal()` and `init_fluid_structural()` and is what lets
`spartaElemRecvToOrdered_`/the DOF maps correctly associate a flat position in the
`MPI_Gatherv`/`MPI_Scatterv` buffer with the right AERO node(s). **This is an assumption about
SPARTA's internal partitioning strategy for owned surface elements**, not something negotiated
between the two codes at runtime — if SPARTA's ownership assignment algorithm ever changed, this
formula would silently produce wrong node/element associations with no runtime check to catch it.

### 4.4 Ownership / lifetime

- AERO-S: `Domain` owns the single `spartaExchanger` pointer (`Domain.h:407`); it is allocated in
  `spartaPreProcess()` and deleted in `~Domain()` (`Domain.C:3647`). All coupling buffers are
  private `double*` members of `SpartaExchanger`, `new[]`'d in the two `init_fluid_*` methods and
  `delete[]`'d in `~SpartaExchanger()` — but **note the destructor's cleanup is itself gated on
  the same flags** (`if (domain->solInfo().SPARTAheatFlag >= 0) { delete[] ... }`), so if a
  buffer was allocated under one flag combination and the flag check in the destructor doesn't
  match (e.g. thermo/scalar variants), it would leak; in the two flags actually wired up
  (heat/struct) this is consistent.
- SPARTA: `FixAERO_S` owns all its buffers as private members, freed in `~FixAERO_S()`
  (`fix_AERO_S.cpp:376-410`).

### 4.5 Indexing conventions

- Connectivity file uses **1-based** node/element tags; every read immediately subtracts 1
  (`SpartaExchanger.C:80-113`).
- AERO-S DOF locations come from `DofSetArray::locate(node, dofType)`, returning `-1` for a
  constrained (Dirichlet) DOF, a non-negative unconstrained-DOF index otherwise — this convention
  is checked everywhere coupling weights are computed (`SpartaExchanger.C:213,390,419`).
- SPARTA per-rank "owned" indexing (`surf->nown`) vs. global surf index: converted via
  `m = me + i*nprocs` for non-distributed-surf mode (`fix_AERO_S.cpp:628`,`:707`) — this itself
  assumes SPARTA's default (non-`surf->distributed`) round-robin ownership, the same assumption
  underlying §4.3.

---

## 5. Current assumptions and limitations

- **One-to-one interface mesh mapping.** The entire coupling assumes the SPARTA surface mesh and
  the AERO-S interface mesh were generated together so that each SPARTA boundary element maps to
  exactly 2 AERO nodes with fixed 0.5/0.5 weights (§4.1) — i.e. matching, conforming discretizations
  along the fluid-structure interface, not a general non-conforming mortar/RBF-type mapping.
- **2D only for structural motion.** `FixAERO_S::update_pos()` explicitly calls
  `error->all(FLERR,"Cannot yet support AERO-S with three dimensions")` for `dim == 3`
  (`fix_AERO_S.cpp:653-657`). The class does allocate/reference `Surf::Tri` in a few places
  (constructor, `lasttris`), suggesting 3D was scaffolded but never finished.
- **AERO-S rank-0-centric MPI, and SPARTA coupling is unavailable for parallel (FETI/multi-domain)
  AERO-S runs.** Every coupling collective is anchored at AERO-S rank 0
  (`MPI_ROOT`/root patterns throughout `SpartaExchanger.C`), consistent with the code comment at
  `SpartaExchanger.C:151` ("Think this will need to be modified for parallel AERO runs"). This is
  now **Confirmed**, not just inferred from that comment: the multi-domain problem descriptors
  explicitly stub the feature out — `Paral.d/MDModal.h:123` and `Paral.d/MDDynam.h:284-285`
  implement `getSPARTAstrucFlag()`/`spartaPreProcess()` as a no-op (`return -1;`/empty body), and
  `Paral.d/MDTemp.C:309-311` prints `*** WARNING: MultiDomainTemp::spartaPreProcess is not implemented`
  if the thermal multi-domain path is ever asked to do it. SPARTA coupling is therefore reachable
  **only** through AERO-S's single-domain (serial) solvers.
- **Only one SPARTA-side flag path is followed at a time.** `Domain::spartaPreProcess()`
  (`Driver.d/TempDynam.C:777-795`, see §3.1/§3.2) uses
  `if (SPARTAheatFlag>=0) {...} else if (SPARTAstrucFlag>=0) {...}` — an
  `else if`, so **a single AERO-S run can only initialize the thermal or the structural
  `SpartaExchanger` path, never both**, even though the class and the SPARTA-side fix both support
  simultaneous heat+struct coupling in principle (two separate intercomms exist on the SPARTA
  side). Confirm whether combined thermal+structural coupling is actually exercised anywhere — see
  §9.
- **The subcycle frequencies/time steps exchanged at init time are checked, but not actually used
  to gate anything on the AERO-S side.** `subcycleThermal`/`subcycleStruct` (and `dt_thermal`/
  `dt_struct`) are received once from SPARTA during `init_fluid_thermal()`/`init_fluid_structural()`
  and stored, but — confirmed by grep — **never read again anywhere else in `SpartaExchanger.C`**.
  AERO-S's own driver-side subcycle guard for aeroelastic coupling in general is a *different*,
  unrelated field (`sinfo.subcycle`, used at `Problems.d/DynamDescr.C:650`), and the SPARTA-coupled
  `buildSPARTAForce` call inside the nonlinear time-stepping loop
  (`Problems.d/NonLinDynam.C:803-805`) has **no modulus/subcycle guard at all** — it runs every
  AERO-S time step unconditionally. In practice this means all of the subcycling that governs how
  often data is actually exchanged happens **only on the SPARTA side** (via `nevery_thermal`/
  `nevery_structural` in `end_of_step()`), and AERO-S's own time step is implicitly expected to
  already equal SPARTA's *subcycled* effective `dt_thermal`/`dt_struct` — which is exactly what the
  mismatch warning at init time is checking for, but only as a warning, not an enforced invariant.
- **Time-step/subcycle agreement is checked but not enforced.** Both `init_fluid_thermal()`/
  `init_fluid_structural()` (AERO-S) compare received `dt_thermal`/`dt_struct` against the local
  time step and only `fprintf` a warning on mismatch (`SpartaExchanger.C:147-149,282-284`) — a
  runtime mismatch does not abort the run.
- **Synchronization is purely SPMD-collective, not asynchronous.** All exchanges are blocking
  collectives; there is no overlap/latency-hiding and no provision for the two codes running at
  different wall-clock rates beyond the fixed `nevery_thermal`/`nevery_structural` subcycle
  counters (SPARTA) matched implicitly against every AERO-S step (`SpartaExchanger` has no
  subcycling of its own — every AERO-S `TempDynam`/`Dynam` step sends/receives).
- **Displacements are absolute-from-initial, not incremental.** `send_disp`/`translate_2d` both
  work in terms of total displacement added to the frozen `p_t0` initial geometry — if AERO-S ever
  needs to represent large rotations or re-basing, this convention needs to be preserved by any
  new code touching this path.
- **The AERO-S input-deck keywords are still named after the coupling's original "DSMC" branding,
  not "SPARTA."** **Confirmed** via `Parser.d/lexer.l:1921-1924`: the actual input-file tokens are
  `dsmcheat`/`DSMCHEAT`, `dsmcstruc`/`DSMCSTRUC`, `dsmcthermo`/`DSMCTHERMO`, and `rigid`/`RIGID` —
  it's only the C++ token/flag *names* (`SPARTAHEAT`, `SPARTAheatFlag`, etc.) that were renamed at
  some point. Syntax (from the grammar, `Parser.d/p.y:6772-6810`): `DSMCHEAT <connectivity-file>`;
  `DSMCSTRUC <connectivity-file>` optionally followed by a BC-data block (enables the scalar-DOF
  flag) and/or a `RIGID` sub-block with its own BC-data block; `DSMCTHERMO` (no filename). A
  standalone, older `DSMC` keyword also still parses (`p.y:6765-6770`) but its handler body is
  entirely commented out — it is silently accepted and does nothing.
- **`fix AERO_S`'s hard-coded argument layout.** The command takes a fixed 11-argument prefix
  (group, 2 subcycle counts, 3 compute/fix sources, 2 custom-attribute names, 1 rigid flag) followed
  by a variadic list of scalar compute/fix sources (§8) — there is no keyword-based (`key value`)
  argument style, so argument order is a strict, undocumented (no example found in this workspace)
  contract between the SPARTA input deck author and this C++ code.

---

## 6. Redundancies and technical debt

1. **Triple-duplicated MPMD bootstrap logic.** The leader-election + `MPI_Intercomm_create` tag
   scheme is implemented independently three times: AERO-S's `Communicator::split()`
   (`Comm.d/CommunicatorCore.C:177-217`), SPARTA's `FixAERO_S::setup_aero_comm()`
   (`fix_AERO_S.cpp:1117-1216`), and `SpartaAeroInterface/main.cpp:95-124`. All three hard-code the
   same `MAX_CODES=6` / code-ID constants and the same tag formula. **Why it's a problem:** any
   future change to the code-ID scheme (e.g. adding a 7th code) requires synchronized edits across
   three separate C/C++ codebases with no shared header — a classic "the contract lives only in
   people's heads (and in matching magic numbers)" risk.
2. **Multiple dead/orphaned SolverInfo flags.** `SPARTAscalarFlag` and `SPARTAthermoFlag` are set
   by the parser grammar (`Parser.d/p.y:6790,6801,6808`) but **Confirmed** to have zero readers
   anywhere outside the parser itself — no code branches on them. `SPARTArigidFlag` has a setter
   (`SolverInfo.h:969-970`) that is **Confirmed never called from anywhere**, including the
   grammar rule that consumes the `SPARTARIGID` token (`Parser.d/p.y:6792-6801` parses the keyword
   but never records it into any flag). **Why it's a problem:** the input-deck grammar advertises
   functionality (rigid coupling, combined thermal coupling, scalar BC lists) that has no effect at
   runtime — a user writing `SPARTARIGID` in their AERO-S input file gets silently no behavior
   change from the AERO-S side.
3. **Dead coupling stubs never called.** `SpartaExchanger::recv_scalar_dofs()` and
   `send_rigid_translation()` are defined (`SpartaExchanger.C:535-541`) but **Confirmed** never
   invoked from any AERO-S driver file. Symmetrically, SPARTA's `recv_vel()`/`update_vel()` are
   defined but never called from `end_of_step()`/`do_structural_update()`. **Why it's a problem:**
   dead code that looks like a working feature (it has a plausible name and a real implementation
   shape) is exactly the kind of thing a future developer wastes time debugging before realizing
   it's simply never reached.
4. **`AToSCouplingEntry`/`aToSCouplingMap_` is built but never read.** `read_connectivity()`
   parses an entire file section into `aToSCouplingMap_` (`SpartaExchanger.C:101-114`) that is
   never referenced again anywhere in the class. Likewise the legacy `SPARTATags`/`AEROTags`
   node-node pairs (§4.1 item 1) are parsed and stored but never used. **Why it's a problem:**
   dead parsing code adds no functional bugs but doubles the surface area anyone must read to
   understand the connectivity file format, and risks silently masking file-format errors in
   sections that don't actually affect behavior.
5. **Large blocks of commented-out alternate implementations left in place.** `SpartaExchanger.C`
   contains three superseded versions of `recv_heat_flux()`/`send_temp()` (`:444-457`, `:475-497`,
   `:544-571`) preserved as comments alongside the live version. **Why it's a problem:** it's not
   obvious to a reader which version is authoritative without diffing timestamps or asking someone;
   this is a common source of "which one do I edit?" confusion and merge conflicts.
6. **Triplicated per-axis parsing blocks in `FixAERO_S`'s constructor.** The heat-flux source
   (`arg[5]`), x-pressure source (`arg[6]`), and y-pressure source (`arg[7]`) parsing blocks
   (`fix_AERO_S.cpp:57-240`, ~180 lines total) are near-identical copy-paste of the same
   compute-or-fix-with-optional-array-index logic, differing only in variable names. **Why it's a
   problem:** any future bug fix or feature (e.g. supporting a 3rd spatial dimension's pressure
   source) has to be replicated by hand three (or more) times, and already has — this same pattern
   also appears verbatim in the older `fix_aero_temp.cpp` constructor.
7. **In-development scalar-DOF code has confirmed name/type errors and predates the last
   successful build.** In `FixAERO_S`'s constructor (`fix_AERO_S.cpp:301-371`):
   - Line 306 assigns to `scalarComputeFixIndices_`, a name that **does not appear anywhere in
     `fix_AERO_S.h`** (the header declares `scalarComputeIndices_` and `scalarFixIndices_`
     separately, `fix_AERO_S.h:126-127`).
   - Lines 317-318 assign `new class Compute*[numScalarComputes_]` / `new class Fix*[numScalarFixes_]`
     (arrays of pointers) to `scalarComputes_`/`scalarFixes_`, which the header declares as single
     pointers (`class Compute *scalarComputes_;`, `fix_AERO_S.h:129,131`) — a type mismatch.
   - Corroborating evidence this is genuinely broken, not just unusual-but-valid C++: the source
     file `fix_AERO_S.cpp` (mtime Jul 15) is newer than the most recent build artifacts
     `Obj_mpi/fix_AERO_S.o`/`Obj_shared_mpi/fix_AERO_S.o` (mtime Jun 12) — this file has not been
     rebuilt since these lines were added, i.e. this exact code has, at best, never been verified
     to compile. **Why it's a problem:** flagged explicitly per the task instructions as
     in-development, but worth being very clear that it is currently in a **non-functional,
     likely non-compiling** state, not just "untested."
8. **Off-by-one argument-count guard in `FixAERO_S`'s constructor.** The constructor checks
   `if (narg < 10) error->all(...)` (`fix_AERO_S.cpp:37`) but then unconditionally reads
   `arg[10]` for `rigidFlag` (`fix_AERO_S.cpp:298`) and declares `requiredArgs = 11`
   immediately afterward (`fix_AERO_S.cpp:301`). A `fix AERO_S` command with exactly the arguments
   needed to pass the `narg < 10` check but omitting the rigid-flag argument would read `arg[10]`
   out of bounds. **Why it's a problem:** an input-deck typo that should be a clean, early
   "illegal fix AERO_S command" error instead risks undefined behavior.
9. **Two generations of thermal-only coupling coexist.** `fix_aero_temp.{h,cpp}` (older,
   thermal-only, single intercommunicator) and `FixAERO_S` (current, thermal+structural, two
   intercommunicators) both exist in the tree; at least one input file in this workspace
   (`SA_TEMPLATE/in.ablation.2d:57`) still uses the older `fix aero/temp` command. **Why it's a
   problem:** two independent implementations of overlapping functionality is a double
   maintenance burden and a trap for a new developer who finds and edits the wrong one.
10. **A separate, unrelated legacy fluid-structure coupling path (`FlExchange`/`DistFlExchange`,
    ~2,757 combined lines in `Hetero.d/`) lives in the same directory and is called from the same
    driver files** (`TempDynam.C`'s `flExchanger->sendStrucTemp/sendStrucConc`, guarded by
    `sinfo.hygrocFlag`/other flags unrelated to SPARTA). This is not dead code — it is a confirmed
    still-live path for a different external CFD code (`FlExchanger`/`DistFlExchanger` are
    constructed from over a dozen call sites across `Driver.d`, `Paral.d`; driven by
    `aeroFlag`/`aeroheatFlag`/`thermohFlag`/`hygrocFlag`, entirely disjoint from the
    `SPARTAheatFlag`/`SPARTAstrucFlag` flags) — but its presence right next to `SpartaExchanger` in
    the same directory and the interleaving of both in `TempDynam.C`/`Dynam.C` make it easy to
    conflate the two when reading the driver files. **Why it's a problem:** cognitive overhead when
    tracing "the" fluid-structure coupling — a reader has to check which flag guards which block on
    every read.
11. **A dead, commented-out early prototype of `SpartaExchanger` still lives inside that same
    legacy file, `Hetero.d/FlExchange.h:129-146`** — a `SpartaExchanger(int numDOFs)` sketch with
    `receiveSpartaFlux`/`sendSpartaTemperature` methods, predating and structurally different from
    the real `Hetero.d/SpartaExchanger.h`/`.C` used today (SPARTA coupling was evidently first
    prototyped inline inside `FlExchange.h` before being split into its own class/files). **Why
    it's a problem:** purely historical clutter — it's dead, unreferenced, and sits in a file a
    reader would not expect to check for SPARTA-coupling-relevant code, making it easy to miss or
    (worse) mistake for a second live implementation.

---

## 7. Opportunities for improvement

**Low-risk (mechanical cleanup, no behavior change intended):**
- Delete the three commented-out alternate `recv_heat_flux`/`send_temp` implementations in
  `SpartaExchanger.C` (item 5 above) — the live version is unambiguous; the history is in version
  control already.
- Delete the dead `AToSCouplingEntry`/`aToSCouplingMap_` parsing and the legacy
  `SPARTATags`/`AEROTags` node-node section if truly unused (confirm with the connectivity-file
  generator first, since removing the *parser* would change the expected file format — see §9).
- Remove or wire up the orphaned `SPARTAscalarFlag`/`SPARTAthermoFlag`/`SPARTArigidFlag` — either
  make the grammar actually record `SPARTARIGID`, or remove the token/setter so the input-deck
  grammar doesn't advertise a no-op.
- Fix the `narg < 10` vs. `requiredArgs = 11` off-by-one guard (item 8).

**Medium-term:**
- Factor the triplicated compute-or-fix-with-optional-column parsing (heat flux / px / py, and the
  scalar-DOF loop) in `FixAERO_S`'s constructor into a single helper that takes an `arg` string and
  returns a resolved `(source_type, compute_or_fix_ptr, column_index)` — this pattern also exists
  in the older `fix_aero_temp.cpp` and could be shared between both fixes.
- Decide the fate of `fix_aero_temp` vs. `FixAERO_S`: either formally deprecate/delete the older
  fix (updating the one input file that still uses it) or document why both are intentionally kept.
- Finish or remove the scalar-DOF code path (§8) — right now it's dead weight that doesn't even
  build cleanly; either fix the header/`.cpp` mismatch and wire up `recv_scalar_dofs()`, or delete
  it until it's ready.
- Give the connectivity file a version/format header line that's actually checked (today the first
  line of each section is read and unconditionally discarded — a truncated or reordered file would
  silently misparse rather than error).

**Long-term / architectural:**
- Replace the fixed 0.5/0.5 two-node linear interpolation with a general shape-function-based
  mapping if/when interface meshes stop being generated as strictly matching one-to-one pairs (this
  is explicitly called out as the current model in the task background, so likely already on the
  roadmap given the "additional capabilities" being developed).
- Extract the MPMD bootstrap (leader election + intercomm creation, item 1 in §6) into a small
  shared library or a single well-specified protocol document that both AERO-S and SPARTA build
  against, instead of three independent hand-copied implementations of the same tag arithmetic.
- If/when parallel (multi-rank) AERO-S coupling is needed, the rank-0-centric design of every
  method in `SpartaExchanger` will need real load-distribution, not just a "gather everything to
  root" pattern — worth designing deliberately rather than patching incrementally, given how
  pervasive the `MPI_ROOT`/rank-0 assumption currently is.

---

## 8. In-development functionality

### 8.1 Scalar quantity transfer (SPARTA → AERO-S)

**What exists (SPARTA side):**
- `fix AERO_S` accepts a variadic tail of compute/fix references after the required 11 arguments
  (`fix_AERO_S.cpp:301-371`) intended to let a user list arbitrary scalar quantities (e.g. total
  aerodynamic force/moment on a body) to be sent to AERO-S each step.
- `update_scalar_dofs()` (`fix_AERO_S.cpp:1218-1232`) copies each listed compute's/fix's `->scalar`
  member into `scalarDOFBuffer_`.
- `send_scalar_dofs()` (`fix_AERO_S.cpp:1234-1242`) sends the buffer with a single point-to-point
  `MPI_Send` (tag `SCALAR_DOF_INT`) from SPARTA global rank 0 to AERO-S rank 0 over
  `AERO_S_struct_comm` — note this is **not** a collective gather; it assumes the scalar quantity
  is already global (e.g. a compute that itself does an internal `MPI_Allreduce`, which is the
  normal SPARTA convention for a `->scalar`-producing compute), so no per-rank gathering is needed.
- Both `update_scalar_dofs()`/`send_scalar_dofs()` are called once at `init()` time
  (`fix_AERO_S.cpp:489-495`) if `scalarFlag` is set, but **not** from `do_structural_update()` or
  `end_of_step()` — so even if the code worked, scalars would only ever be sent once, at startup.
- **Confirmed broken as written** (§6 item 7): a member-name mismatch
  (`scalarComputeFixIndices_` vs. header's `scalarComputeIndices_`/`scalarFixIndices_`) and a
  pointer/pointer-array type mismatch for `scalarComputes_`/`scalarFixes_`, plus build-artifact
  timestamps showing this file hasn't been successfully rebuilt since these lines were added.

**What exists (AERO-S side):**
- `SpartaExchanger::recv_scalar_dofs()` is declared and defined but the body is **completely
  empty** (`SpartaExchanger.C:535-537`), and it is never called from any driver file. There is a
  `scalarDOFBuffer_` member and a `scalarFlag` member declared in `SpartaExchanger.h:121-123` but
  neither is initialized or used anywhere in `SpartaExchanger.C`.
- The parser grammar can parse a `BCDataList` after `SPARTASTRUC <file>` and set
  `SPARTAscalarFlag` (`Parser.d/p.y:6786-6791`), presumably intended to declare *which* AERO-S DOFs
  the incoming scalars should be written to — but nothing downstream reads `SPARTAscalarFlag`.

**Net assessment:** this feature has a plausible skeleton on both sides (argument parsing, a
send call, a place to receive) but no working end-to-end path — the AERO-S receive is a no-op, the
SPARTA send code doesn't currently compile, and even if both were fixed, the send only happens once
at init.

### 8.2 Rigid-body / point-particle coupling

**What exists (SPARTA side):**
- `fix AERO_S`'s 11th required argument is `rigidFlag` (`fix_AERO_S.cpp:298`,
  `rigidFlag = atoi(arg[10])`), stored as a fix-level flag (not per-particle/per-body).
- `translate_2d_rigid()` (`fix_AERO_S.cpp:911-962`) is a real, working implementation: it applies a
  single uniform translation vector `rigidTranslation_[0..1]` to every point in the fix's surface
  group, as opposed to `translate_2d()`'s per-point independent displacement. It's already wired
  into `move_lines()` (`fix_AERO_S.cpp:840-842`, `if (rigidFlag) translate_2d_rigid(); else translate_2d();`).
- `rigidTranslation_` is allocated (`fix_AERO_S.cpp:299`, `new double[2]`) but **Confirmed never
  written to anywhere in the file** — `recv_rigid_translation()` (`fix_AERO_S.cpp:1244-1246`) and
  `move_surf_rigid_translation()` (`fix_AERO_S.cpp:1248-1250`) both have empty bodies and are never
  called from `end_of_step()`/`do_structural_update()`. So today, if `rigidFlag` were set, every
  rigid-group surface element would be translated by whatever garbage/zero value happens to be in
  an unwritten `double[2]` (likely all-zero from `new`'s no default-init caveat — **this is
  actually undefined-value memory, not guaranteed zero**, since `new double[2]` without `()` does
  not zero-initialize).

**What exists (AERO-S side):**
- `SpartaExchanger::send_rigid_translation()` is declared and defined, body **completely empty**
  (`SpartaExchanger.C:539-541`), never called from any driver file. There's a `rigidFlag` member
  declared in `SpartaExchanger.h:121` but never set or read in `SpartaExchanger.C`.
- The parser can consume a `SPARTARIGID` token inside a `SPARTASTRUC` block
  (`Parser.d/p.y:6792-6801`) but — per §6 item 2 — never records this into `SPARTArigidFlag` or
  any other flag, so there is currently no way for an AERO-S input deck to actually turn this on
  from the AERO-S side.

**Net assessment:** SPARTA has a working *consumer* of a rigid translation (and a real use case —
representing an immersed rigid point-particle body by translating its whole associated surface
group uniformly) but the value it consumes is never populated by anything, and AERO-S has no
producer at all (empty stub, unreachable input-deck path). This is earlier-stage than the scalar
feature: there, the send exists (if broken); here, neither side's actual data-transfer logic
exists yet — only the "shape" of where it would plug in.

---

## 9. Questions and uncertainties

Confirmed-vs-inferred distinctions are noted inline above; this section lists things I could not
resolve from the code alone.

1. **No live example of the connectivity file exists in this workspace.** I fully traced the
   reader (`read_connectivity()`), but a targeted search across `SA_TEMPLATE/`, `toSherlockSparta/`,
   `SpartaDistributionGenerator/`, and `SpartaAeroInterface/` for anything resembling the expected
   3-section format turned up nothing. The format documented in §4.1 is inferred purely from the
   parser code; I could not cross-check it against a real generated file, so I can't confirm
   whether some upstream mesh-generation tool (not present in this workspace, or not yet grep-able
   under a name I tried) still produces exactly this format.
2. **No live example of the `fix AERO_S` SPARTA input-script command was found either.** Every
   `in.*`-style input file discovered in this workspace (`SA_TEMPLATE/in.ablation.2d`,
   `toSherlockSparta/in.ablation.2d`, `SpartaAeroInterface/coupled_sparta_input`,
   `SpartaAeroInterface/modified_from_dist_gen`) uses the older `fix aero/temp` command, not
   `fix AERO_S`. **Partially resolved:** the AERO-S-*side* input keywords that select SPARTA
   coupling (`DSMCHEAT`/`DSMCSTRUC`/`DSMCTHERMO`/`RIGID`) are now confirmed from the parser
   grammar/lexer directly (§5), but the SPARTA-*side* `fix AERO_S ...` command's full 11+ argument
   order (§3/§5) is still only reconstructed from the constructor's parsing order — I found no
   real usage example to confirm it against, nor confirmation that its argument list and the
   AERO-S-side `DSMCSTRUC`/`RIGID` grammar are actually meant to be used together in one validated
   run.
3. **Whether combined thermal + structural SPARTA coupling is ever actually exercised.**
   `Domain::spartaPreProcess()`'s `if/else if` on `SPARTAheatFlag`/`SPARTAstrucFlag` (§5) means a
   single AERO-S run's `spartaExchanger` is initialized for only one of the two, even though the
   SPARTA-side fix supports both concurrently (two separate intercomms). I could not determine
   from the code whether this is an intentional restriction (e.g. thermal and structural runs are
   always launched as separate AERO-S processes/executables in practice) or an oversight relative
   to the SPARTA side's capability.
4. **Whether AERO-S is ever actually run with more than one rank in a coupled configuration.**
   It's now **Confirmed** that the multi-domain/FETI descriptors don't implement SPARTA coupling
   at all (§3.2, §5) — so parallel AERO-S + SPARTA coupling is not just unoptimized, it's
   unreachable through that path. What remains open is whether AERO-S is ever run coupled to
   SPARTA with more than one rank via some *other* multi-rank-but-single-domain configuration I
   haven't identified, or whether every validated coupled run to date has simply used a single
   AERO-S rank.
5. **Whether `rigidTranslation_`'s uninitialized-memory issue (§8.2) has caused observed bugs.**
   I can confirm the memory is allocated without zero-initialization and never written before
   `translate_2d_rigid()` could read it, but I have no way to know from static reading whether this
   path has ever actually executed in a real run (it requires `rigidFlag` to be set via the 11th
   `fix AERO_S` argument, which — per open question 2 — I found no example of).
6. **The exact intended semantics of `numTempDOFsToSend_`** (`SpartaExchanger.h:108`) — this member
   is declared but I did not find it read or written anywhere in `SpartaExchanger.C` (a similarly-named
   `numDispDOFsToSend_` **is** actively used). Possibly vestigial from an earlier refactor; I'm
   flagging rather than assuming.
7. **Whether `FlExchange`/`DistFlExchange` (§6 item 10) share any runtime state or invariants with
   `SpartaExchanger`** beyond both being called from the same driver files under different flags. I
   traced enough to confirm they're structurally independent classes with independent
   intercommunicators, but did not fully read either 1,200+/1,500+-line file, so I can't rule out
   subtler shared assumptions (e.g. both relying on the same global DOF numbering conventions in a
   way that could interact if both were ever active simultaneously).
