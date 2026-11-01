# Internal energy (rotation, vibration) in the DSMC → CFD corrector: issues found, current plan, open questions

*Written 2026-10-30, for a separate discussion session on the theory. It is self-contained: no repository
access is assumed. Numbers come from the first air case run end to end (validation case v08).*

---

## 1. Project context (what the corrector is)

**Goal.** A machine-learned **corrector** makes a cheap Navier–Stokes (NS) solution of hypersonic,
high-altitude flow over 2D bodies reproduce the wall loads of a kinetic (DSMC) solution:
- pressure coefficient Cp;
- skin friction Cf;
- heat transfer Ch.

**Training data.** For each body and condition:
- **DSMC:** SPARTA, a particle code. It is the ground truth.
- **NS:** AERO-F, a perfect-gas laminar finite-volume code with an isothermal no-slip wall. Slip and
  temperature jump are applied in post-processing.

**What is learned: Hermite targets.**
- **Stations.** Near the wall, thin regions called *stations* are defined: 30 per body, each
  δ = min(0.25 λ_wall, 0.01 L) thick (λ = mean free path, L = body size).
- **Sampling.** In each station DSMC records the **3D translational velocity histogram** of molecules in
  the wall frame (v_t, v_n, v_z). It covers ±8000 m/s with 160 bins per axis.
- **Expansion.** The model learns Hermite coefficients of that distribution about a *base Maxwellian*
  built from the CFD solution at the station: CFD density, slip velocity, and the temperature-jump
  temperature T_cfd.
- **Fluxes from coefficients.** The wall fluxes (momentum, energy) are moments of the distribution, so they
  follow from the coefficients.
- **Two modalities are being compared:**
  - **(A) one full-range Hermite expansion** about the CFD Maxwellian;
  - **(B) half-range:** incoming molecules (v_n < 0) expanded about the CFD Maxwellian restricted to
    v_n < 0; outgoing molecules (v_n > 0) expanded about the wall Maxwellian at T_w.
- **Density contract.** The deployed model sees only the CFD density. So it learns density-absolute
  coefficients, i.e. shape coefficients times ρ_dsmc/ρ_cfd, in factored form: the log density ratio plus the
  shape.

**Gas and wall.**
- **Gas:** non-reacting N2/O2 air, mole fractions 0.79/0.21.
- **Velocity distribution of a mixture:** mass-weighted. Each species' histogram is weighted by its
  molecular mass, so momentum and energy fluxes come out with the mass density ρ.
- **Wall:** isothermal, T_w from 500 to 2500 K, fully diffuse (accommodation 1).
- **Flow:** Mach 5–10, altitude 80–120 km, Knudsen number 0.01–5.

**The decision now in question.** An earlier decision ("M18, decision 3") said:

> wall energy flux and Ch are **translational only**; rotational and vibrational contributions are neglected
> at these low densities.

The first air case contradicts it (§3).

---

## 2. How each code models internal energy today

### 2.1 SPARTA (DSMC)

**Species** (SPARTA's stock `air.species`):

| species | mass (kg) | rot. dof | rotrel | vib. dof | vibrel | θ_vib (K) |
|---|---|---|---|---|---|---|
| N2 | 4.65e-26 | 2 | 0.2 | 2 | 1.9e-5 | 3371 |
| O2 | 5.31e-26 | 2 | 0.2 | 2 | 5.6e-5 | 2256 |

**Collisions:** `collide vss air air.vss` with `collide_modify vremax 1000 yes rotate smooth vibrate no`.
- **Rotation:** active. Larsen–Borgnakke exchange with a **continuous** (`smooth`) rotational energy per
  particle.
- **Relaxation rate:** the default relaxation flag is `constant`, so the rotational exchange probability is
  `rotrel` = 0.2, i.e. Z_rot = 5.
  - `air.vss` also carries Parker-type variable-Z parameters (N2: Z∞ 18.1, T* 91.5 K; O2: 16.5, 113.5 K).
  - These are **not used** unless `collide_modify ... relax variable` is set. Worth a decision.
- **Vibration:** **off** (`vibrate no`). Particles carry evib = 0.
- **Chemistry:** none.

**Wall:** `surf_collide wall diffuse T_w 1.0`. Fully diffuse: on re-emission, every particle's velocity
*and* its internal energies (erot, evib) are resampled at T_w. In the code: `p->erot = particle->erot(ispecies,
tsurf, …)`, and the same for `evib`. **The wall fully accommodates rotational energy.**

**Per-particle state:** position, velocity (vx, vy, vz), species, and two scalars, `erot` and `evib`
(energies). **There is no angular velocity or orientation.** In DSMC a diatomic's two rotational degrees of
freedom are one energy reservoir. With discrete vibration, a quantum level per mode is also stored (not used
here).

### 2.2 AERO-F (NS base solution)

**Gas:** perfect gas, **γ = 1.4** and R = k/m̄ = 288.3 J/(kg·K).
- γ = 1.4 means c_p = 7/2 R: three translational plus two rotational degrees of freedom, **in equilibrium
  with translation (one temperature)**.

**Transport:**
- **Viscosity:** a two-constant Sutherland law fitted per case to the DSMC gas's viscosity (VSS first
  Chapman–Enskog, Wilke mixing).
- **Conduction:** k = c_p μ / Pr with Pr = 0.72.
- So the NS heat flux **q_w = k ∂T/∂n is the total (translational + rotational) conductive flux.**
- By an Eucken split, the translational part is about 77% of k for γ = 1.4.

**What it does not have:** no rotational or vibrational non-equilibrium (single temperature), and no
vibration. This is consistent with SPARTA's `vibrate no`.

**Slip and jump (post-processing):** first-order Maxwell slip and Smoluchowski jump,
T_jump = (2 − σ_T)/σ_T · 2γ/(γ+1) · λ/Pr · ∂T/∂n. Because γ and Pr are those of the diatomic gas, this
implicitly includes internal modes.

---

## 3. What was found (v08: Mach 5, T_w = 2500 K, Kn 0.063, L = 0.49 m)

This is an extreme corner of the design: the wall (2500 K) is **hotter than the stagnation temperature**
(T₀ ≈ 1124 K), so heat flows from the wall into the gas and Ch < 0.

### 3.1 Rotational energy is about a third of the wall energy flux

SPARTA's surface compute reports, per wall element, the net energy flux into the surface:
- `ke`: translational;
- `erot`: rotational;
- `evib`: vibrational;
- `etot` = their sum.

So `etot − ke` is the rotational flux. Along the wall:

| Φ (deg, 0 = facing the flow) | Ch_trans (ke) | Ch_rot | rot / trans | Ch_total (etot) | NS q_w | NS / total |
|---|---|---|---|---|---|---|
| −103 | −0.043 | −0.025 | 0.58 | −0.067 | −0.249 | 3.70 |
| −63 | −0.117 | −0.067 | 0.57 | −0.183 | −0.339 | 1.85 |
| −26 | −0.221 | −0.116 | 0.52 | −0.337 | −0.453 | 1.35 |
| +5 (peak) | −0.305 | −0.160 | 0.53 | −0.465 | −0.624 | 1.34 |
| +38 | −0.175 | −0.093 | 0.53 | −0.269 | −0.376 | 1.40 |
| +77 | −0.093 | −0.055 | 0.59 | −0.148 | −0.307 | 2.07 |

Ch is normalized by ½ρ∞U∞³; negative means energy leaves the wall.

- **Integrated over the windward side:** rotational / translational = **0.54**, so rotation is **about 35% of
  the total**.
- **Equilibrium kinetic-theory expectation:** for a gas at temperature T crossing a plane, the flux-weighted
  mean energy per molecule is 2kT (translational) and (ζ_rot/2)·kT = kT (rotational, ζ_rot = 2).
  - The rotational energy is independent of speed at equilibrium, so its flux-weighted mean is just its mean.
  - With full accommodation of both, the ratio of net fluxes is ≈ (kT_rot,in − kT_w) / (2kT_eff,in − 2kT_w)
    ≈ **0.5** when T_rot ≈ T_trans.
  - The observed 0.52–0.59 says rotation is close to equilibrium with translation at Kn 0.06: Z_rot = 5,
    with many collisions in the shock layer.

### 3.2 The consistency issue that exposed it

The first figures compared four energy quantities:

| curve | quantity | energy content |
|---|---|---|
| DSMC surface | `ke` | translational only |
| station histogram | translational | translational only |
| Hermite reconstructions | translational | translational only |
| NS q_w | conduction | **translational + rotational** |

So NS appeared to be about 2× too high. With the consistent truth (`etot`), NS is **1.34× at the peak and
1.50× integrated over the windward side**. That is a real low-Reynolds (Re_L ≈ 120) no-slip error, which the
corrector should learn. NS Cf is 1.84× at the peak.

### 3.3 What the translational targets achieve

Against `ke` (translational), the station histogram reproduces the DSMC surface to Cp 1.0%, Cf 3.2% and
Ch 2.9% of peak. Hermite (B) at K ≥ 4 per axis with the CFD density does the same: the truncation adds
nothing. Against `etot`, the same targets miss Ch by about 32% at the peak, which is exactly the rotational
share. **The velocity histograms cannot see rotational energy.**

### 3.4 Related findings that matter for any energy target

- **The outgoing half drifts within the station.** With stations that were too thick (14.5 mm, about 0.7
  λ_wall), molecules re-emitted at 2500 K collided before being counted: momentum exchange plus
  rotational–translational exchange. The two-half energy flux then missed the wall value by 33%.
  - After thinning the stations to 4.95 mm (and shrinking the DSMC time step so that molecules still take 3
    steps to cross one), the **two-half** energy flux is still up to 13% off.
  - The **diffuse-wall closure** is good to 3%: incoming translational energy flux − 2kT_w × incoming
    number flux.
  - **Lesson:** for energy, build the wall flux from the *incoming* half plus the known wall re-emission
    law. Do not measure the outgoing half at a finite distance from the wall.
- **Station density.** The DSMC density in a station comes from the histogram fix's own counts: the sum
  over samples of each particle's weight (real molecules represented), divided by the samples and the
  station's gas area.
  - It is consistent with the distribution and more accurate than grid-cell averages when stations are
    thinner than a cell.
  - The incident number flux matches SPARTA's surface value to 2.2%.
- **CFD output precision.** The tool that merges AERO-F fields wrote 5 significant figures by default. At
  2500 K that quantized ∂T/∂n into steps of about 15% of q_w. It is fixed (10 digits), but older cases need
  re-merging.

---

## 4. Proposed solution (what is being implemented now)

### 4.1 Target definition

**Ch = total wall energy flux** (translational + rotational; vibration when enabled). It is energy-consistent
with NS at γ = 1.4 and with SPARTA's `etot`. With a fully diffuse wall:

    q_w = q_trans + q_rot,
    q_trans = E_in,trans − 2kT_w · Γ_in        (from the Hermite (B) incoming half; already validated to ~3 %)
    q_rot   = Γ_in · ( ⟨e_rot⟩_in,flux − (ζ_rot/2) k T_w ) = Γ_in · k (T_rot,in − T_w)   for ζ_rot = 2

Definitions:
- Γ_in: incoming number flux.
- ⟨e_rot⟩_in,flux: flux-weighted mean rotational energy of incoming molecules.
- T_rot,in: that energy expressed as a temperature.

The outgoing half's rotational energy is known exactly (kT_w per molecule) for a diffuse wall, so **only the
incoming half needs measuring**.

### 4.2 What the model would learn for rotation

One extra scalar per station. Natural choices (open, see §6):
- T_rot,in / T_cfd;
- (T_rot,in − T_cfd) / T_cfd;
- q_rot directly, normalized.

The CFD base supplies T_cfd (equilibrium), so in near-equilibrium cases the learned departure is small.

### 4.3 What DSMC must record per station (two extensions of the custom histogram fix)

- **Option 1 (needed for the target): flux-weighted rotational moments.** For incoming particles
  (v_n < 0), accumulate:
  - Σ w |v_n|
  - Σ w |v_n| e_rot
  - Σ w e_rot (density-weighted, for the station's rotational temperature)
  - optionally Σ w |v_n| e_rot².

  Also accumulate the same for the outgoing half as a diagnostic of the wall-emitted state. These give
  Γ_in, ⟨e_rot⟩_in,flux, the station's mean rotational energy and the spread. The direct check is
  Σ(q_rot) vs SPARTA's surface `erot`.
- **Option 2 (diagnostic): a 1D e_rot histogram per station, split by half (incoming / outgoing).**
  - About 100 bins on e_rot/kT_ref, from 0 to ~15.
  - At equilibrium with ζ_rot = 2, f(ε) = exp(−ε/kT_rot)/kT_rot: exponential.
  - Departures show as a non-exponential shape. A typical one is a mixture of cool incoming and hot
    wall-emitted molecules in the same station.
  - The question it answers: is one temperature enough, or does rotation need a richer representation
    (moments, a 2-temperature mixture, a Laguerre expansion)?
- **Not proposed now: a joint velocity × e_rot distribution.** It would capture correlations (e.g. fast
  incoming molecules being rotationally hot), but it adds a fourth dimension to a grid that already uses
  ~3 GB per process.

---

## 5. What is accessible in SPARTA

**Per particle** (C++, inside a fix such as the project's custom `fix ave/histo_stations`): `x`, `v[3]`,
`ispecies`, `weight`, `erot`, `evib`, and the discrete vibrational level per mode when `vibrate discrete`.

**Per grid cell:** `compute grid ... erot evib` gives per-cell averages. The rotational and vibrational
temperature computes give T_rot and T_vib. `compute thermal/grid` gives the translational temperature.
`compute lambda/grid` gives λ and τ.

**Per surface element:** `compute surf ... ke erot evib etot` gives net energy fluxes, and `nflux_incident`
the incident number flux. `compute boundary` gives the same at domain boundaries.

**Control knobs:**

| knob | options |
|---|---|
| `collide_modify rotate` | none / smooth / discrete |
| `collide_modify vibrate` | none / smooth / discrete |
| `collide_modify relax` | constant / variable (Parker-type Z_rot(T); Millikan–White-type Z_vib(T)) |
| species file | rotdof, rotrel, vibdof, vibrel, vibtemp |
| `surf_collide` | `diffuse T acc` (full diffuse re-emission of all modes) or CLL, with separate normal, tangential, rotational and vibrational accommodation coefficients |

**What is not available:** angular velocity, molecular orientation or rotational quantum states with smooth
rotation. "Distribution of rotational energy" means a distribution of the scalar e_rot.

---

## 6. Open questions for the theory discussion

**1. Is "Ch = total" right for the corrector?** It matches NS at γ = 1.4 and the physical heat load.

**2. Representing incoming rotational energy.**
- Is one flux-weighted temperature T_rot,in adequate for Ch? q_rot depends only on that one moment for a
  diffuse wall, and on more if the wall model changes.
- When does the shape of the e_rot distribution matter: partial accommodation, CLL walls, rarefied wakes?

**3. Non-equilibrium in the base solution.** NS is one-temperature.
- In the high-Kn limit, rotation freezes. With few collisions T_rot lags T_trans in the shock layer and the
  rot/trans flux ratio departs from 0.5.
- Should the base CFD gain a rotational relaxation equation (a two-temperature model), or should the
  corrector absorb the departure?
- Which CFD-computable features predict it at deployment (local Kn, Z_rot·λ/L, ∂T/∂n)?

**4. Z_rot model.** SPARTA uses a constant Z_rot = 5. Parker's variable Z_rot(T) gives Z_rot ~ 10–15 in hot
gas. Which is more physical for N2/O2 in 500–7500 K shock layers? Switching changes the DSMC truth and the
size of the rotational non-equilibrium.

**5. Wall models.** Fully diffuse (accommodation 1 for every mode) is assumed everywhere. Real surfaces have
partial and mode-dependent accommodation. With CLL, the outgoing rotational state is no longer at T_w, and
the outgoing half needs a model (or learned corrections).

**6. Vibration, in the future.**
- When does it matter? θ_vib is 3371 K for N2 and 2256 K for O2, and vibrational relaxation is slow at low
  density.
- Shock-layer temperatures reach about 7500 K at Mach 10, but collisions are few at 80–120 km.
- Enabling it needs `vibrate discrete` plus a Z_vib model in DSMC, a two-temperature (or vibrational-energy)
  CFD, and the same flux bookkeeping as rotation (q_vib = Γ_in(⟨e_vib⟩_in − e_vib(T_w))).
- Discrete levels make "distribution" a distribution over quantum levels.

**7. Chemistry (O2 dissociation above ~3000–4000 K)** is out of scope now (non-reacting), but it would add
chemical energy flux and catalytic walls. How should the target framework extend: species-resolved fluxes,
or energy channels?

**8. Station measurement physics.**
- Thin stations (δ ≤ 0.25 λ) plus incoming-half-only energy measurement are used to avoid rotational–
  translational exchange contaminating the sample.
- Is there a principled thickness bound for internal-energy moments, which relax over Z_rot collisions
  rather than one?

**9. Normalization and learnability.**
- Best non-dimensional target for q_rot across Mach 5–10, T_w 500–2500 K and both heating directions
  (Ch can change sign).
- The interaction with the density contract (all fluxes use ρ_cfd times learned corrections).

---

## 7. Status (2026-10-30)

- **Translational pipeline:** validated on v08. It reproduces SPARTA's `ke`, pressure and shear to about 3%.
- **Rotational moments (§4.3, options 1 and 2):** implemented. On v08:
  - **Check against the wall:** station q_rot matches SPARTA's surface `etot − ke` to 4.8% of the rotational
    peak (windward-integrated ratio 1.031).
  - **Total Ch:** Hermite B K≥4 + q_rot is within 3.6% of `etot`.
  - **Incoming rotational temperature:** T_rot,in/T_cfd is 0.83–0.87 windward and about 0.5 in the base
    (T_rot,in ≈ 1200 K against T_cfd ≈ 2200 K: strong non-equilibrium).
  - **Outgoing half:** T_rot ≈ 2450 K, close to T_w = 2500 K, and nearly exponential (⟨e²⟩/⟨e⟩² = 2.03).
  - **Incoming half:** ⟨e²⟩/⟨e⟩² = 2.16–2.32, a mixture of shock-layer gas and hot molecules returning
    from the wall, about 11% of peak from a single-temperature exponential.
- **Decision M18-3:** revised to Ch = total (translational + rotational).
- **Vibration and chemistry:** remain off.
