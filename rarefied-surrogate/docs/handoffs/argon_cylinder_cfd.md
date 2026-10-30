# Argon-cylinder CFD — superseded

**This file is superseded by `argon_cylinder.md`**, which is the real handoff
(locked physical parameters, transport provenance, coefficient definitions,
target table, run sequencing). Use that one.

This skeleton was written on 2026-09-12 to resolve `CLEANUP_TODO.md` CONFIRM #7
(`README.md` referenced a handoff that did not exist) before the actual document
was available. It is kept only to record one claim it got **wrong**, so the
error is not rediscovered:

> **Incorrect:** it stated that an isothermal wall requires a
> `SurfaceData[N] { Type = Isothermal; ... }` block, and that the physical group
> name therefore needs a trailing `_N` surface id for that purpose.
>
> **Correct:** the *global* `BoundaryConditions.Wall { Type = Isothermal;
> Temperature = ...; }` block is sufficient. `DomainCore.C:704-708` builds a
> `facemap` that remaps **every** adiabatic wall face (±3) to isothermal (±1)
> and applies it in `setFaceType`, *before* per-surface `SurfaceData` is applied
> in `setNodeType`. `SurfaceData` is only for per-surface control — a different
> wall temperature on different surfaces, or per-surface force/heat-flux
> output.
>
> The trailing `_N` in the physical group names is still worth keeping: sower
> reads the surface id from the text after the last underscore
> (`FluidDomain.C:202-217`), so without it the id is 0 and per-surface control
> is impossible should it ever be wanted. It is just not required for a
> uniformly isothermal wall.
