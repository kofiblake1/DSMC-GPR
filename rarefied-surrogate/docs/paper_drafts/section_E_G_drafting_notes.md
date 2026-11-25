# Drafting notes: Sections III.E–G of `AIAA_SciTech_2027_v1.pdf` (half-range form, gas–surface interaction, rotation)

Prepared on 2026-11-14 for a later session that will draft these subsections. Mathematical Preliminaries
Sections III.C–D stay as they are, as the general (full-range) case. The new subsections place the formulation
**actually implemented** after them, presented as a natural specialisation, not as a correction.

---

## 1. What III.C–D say, and how that differs from the code

**What D does.** It expands the **whole** wall distribution (incident and reflected) in one full-range Hermite series:
- about a Maxwellian at rest in the wall frame (u₀ = 0);
- with probabilists' ψ_α and the a_α/α! normalisation;
- with indices ordered (1, 2, 3 = normal).

Wall loads then depend exactly on |α| ≤ 3. Impermeability gives a₀₀₁ = 0, leaving **7 coefficients**:
a₀₀₀, a₀₀₂, a₁₀₁, a₀₁₁, a₂₀₁, a₀₂₁, a₀₀₃. In 2D a₀₁₁ = 0, so 6.

**The math is correct.** Eqs. (15)–(16) were re-derived and check out, and so does the sign check t_w = −p n for a gas
at rest. Small fixes:
- define n₀ and T₀;
- "Sec. ??";
- the "Maxwellilan" typo;
- the nomenclature carries leftovers (waypoint, trailing edge).

**What the code does** (modality B, DECISIONS M15):

| | D (paper) | implemented |
|---|---|---|
| expanded | whole wall f | **incident half only** (v_n < 0) |
| reflected half | inside the series | **diffuse gas–surface closure** at T_w, not learned |
| reference | u₀ = 0, unspecified n₀, T₀ | the CFD state: drift u_slip, T_cfd = T_w + T_jump, ρ_cfd = m p_w/(k T_cfd) |
| normal basis | Hermite on (−∞, ∞) | orthonormal half-range polynomials q_l on [0, ∞), half-normal weight |
| tangential and spanwise basis | ψ_k | orthonormal He_k/√k! |
| density | a₀ = n/n₀ | factored: log(ρ_DSMC/ρ_CFD) × shape coefficients (shape a₀₀₀ = w_in, the incident fraction) |
| index order | (1, 2, 3 = n) | (tangential, normal, spanwise) |
| Hermite coefficients needed | 7 (6 in 2D) | **10** |

**How moments are computed.** Not from reconstructed distributions. Every wall flux is an exact linear functional of
the coefficients:

M_{p,q,r} = Σ_klm a_klm A_k^(p) B_l^(q) A_m^(r)

The 1D tables (A for full-range Hermite, B for half-range) are computed once by Gaussian quadrature, exact to
round-off; see `src/rarefied/moments/half_range.py` (`_full_table`, `_half_table`, `half_moment`). The 101³ grid
reconstructions in `reconstruct/flux.py` are legacy code and unused.

**Verified:**
- the stored B moments equal the histogram moments to round-off;
- the 10 coefficients reproduce all 64 (K = 4) to 6e-14.

## 2. Bridge from D to E

The general projection argument holds, but at a wall:
1. **The reflected population is not unknown.** The gas–surface model fixes it, given T_w and the incident flux.
2. **Learning it would bury T_w inside the coefficients.** T_w is the coupling variable of Eq. (9), and it changes
   as the structure heats. Learning the reflected half amounts to relearning the wall model.
3. **So split f at v_n = 0.** Learn the incident half; close the reflected half analytically. The projection
   argument of D carries over half by half. Only the normal-direction basis and the reference state change, and
   together they set the coefficient count.

Supporting points:
- **The wall f is discontinuous at v_n = 0.** Incident and reflected molecules have different T and drift. A smooth
  full-range series handles the jump poorly; a half-range basis is the classical remedy.
  - Cite half-range moment methods: Gross, Jackson & Ziering (1957).
  - **Verify the exact reference before citing.**
- **Measured motivation (optional footnote; readiness L20, `docs/handoffs/data_generation_readiness.md`).**
  - The sampling station sits a fraction of λ above the wall, and its outgoing half has already exchanged
    rotational and translational energy through collisions.
  - On a 2500 K wall, the full two-half energy flux missed the SPARTA wall value by up to **13 %**. The incident
    half plus the diffuse closure gave **3.1 % (max) / 1.0 % (rms)** of peak.
  - Same test: Γ_in 2.2 / 0.6, Cp 0.96 / 0.26, Cf 3.2 / 1.1 (% of peak, max / rms).
- **Closing sentence to add at the end of D:** "At an impermeable wall, however, part of f is known a priori;
  Sec. E exploits this."
- **Optionally** label D as the "full-range" form in its title or opening line.

## 3. Proposed structure

### E. Half-Range Representation at an Impermeable Wall
Other titles: "Specialisation to the Wall: Half-Range Expansion and Gas–Surface Closure", or "Incident and
Reflected Populations".

1. **Split:** f = f⁻ + f⁺, with v_n < 0 incident and v_n > 0 reflected (n points into the gas).

2. **Gas–surface interaction:** Maxwell's diffuse model with full accommodation (as in SPARTA,
   `surf_collide diffuse T_w 1.0`).
   - Reflected molecules are resampled from a half-Maxwellian at rest at T_w:
     f⁺(v) = n_w (m / 2π k T_w)^{3/2} exp(−m|v|² / 2 k T_w), for v_n > 0.
   - n_w is set by zero net mass flux, Γ⁺ = Γ⁻.
   - Remark: partial accommodation and CLL kernels fit the same slot (future work).

3. **Incident half**, expanded about the CFD state restricted to v_n < 0:
   - tangential: ξ = (v_t − u_slip)/s;
   - spanwise: ζ = v_z/s;
   - normal: x = |v_n|/s;
   - with s = √(k T_cfd / m).

   f⁻ = n_CFD r · φ(ξ) ω(x) φ(ζ) / s³ · Σ_klm c_klm p_k(ξ) q_l(x) p_m(ζ), where
   - φ is the standard normal and ω(x) = √(2/π) e^{−x²/2} the half-normal weight;
   - p_k = He_k/√k! are orthonormal Hermite polynomials;
   - q_l are orthonormal on [0, ∞) against ω, built by a three-term recurrence;
   - r = ρ_DSMC/ρ_CFD;
   - c are fraction-weighted shape coefficients, so c₀₀₀ = w_in.

   The coefficients are projections of the data, the analogue of Eq. (14):
   c_klm = w_in · E_{f⁻}[p_k(ξ) q_l(x) p_m(ζ)].

   Write a = r · c for the density-absolute coefficients.

4. **Exactness carries over.** A monomial v_n^q on the half-line is a combination of q₀…q_q only, so the tables are
   triangular: A_k^(p) = 0 for k > p, and B_l^(q) = 0 for l > q. Degree-q moments are exact once the normal index
   reaches q, the analogue of |α| ≤ 3; Ch (degree 3 in v_n) needs **K ≥ 4**. State the four incident fluxes
   (taken in the wall frame, so slip work is included automatically, mirroring D's last sentence):
   - Γ⁻ = −n_CFD M₀₁₀ (number flux);
   - p_n⁻ = m n_CFD M₀₂₀;
   - p_t⁻ = m n_CFD M₁₁₀;
   - e⁻ = −½ m n_CFD (M₂₁₀ + M₀₃₀ + M₀₁₂).

5. **Closed-form wall loads** (incident fluxes plus diffuse re-emission):
   - p_n = p_n⁻ + Γ⁻ m √(π k T_w / 2m) (normal momentum of the re-emitted molecules);
   - τ_w = p_t⁻ (diffuse reflection carries no mean tangential momentum);
   - q_trans = e⁻ − 2 k T_w Γ⁻ (each re-emitted molecule carries 2 k T_w of translational energy);
   - in coefficient form:
     - Cp = (p_n − p∞)/q∞;
     - Cf = τ_w/q∞;
     - Ch = (q_trans + q_rot)/e∞, with q_rot from Sec. F.

6. **The coefficient count.** Two things add lower-order terms:
   - the drifting reference: v_t = u_slip + s ξ contains p₀ and p₁;
   - the half-line basis has no parity: v_n³ needs q₀…q₃, where the full range needs only ψ₁ and ψ₃.

   Impermeability is applied through the closure (Γ⁺ = Γ⁻), not as a₀₀₁ = 0. Spanwise-odd terms vanish because
   μ_z = 0.

   | flux (incident half) | coefficients used, (t, n, z) order |
   |---|---|
   | Γ⁻ | c₀₀₀, c₀₁₀ |
   | p_n⁻ (Cp) | c₀₀₀, c₀₁₀, c₀₂₀ |
   | p_t⁻ (Cf) | c₀₀₀, c₀₁₀, c₁₀₀, c₁₁₀ |
   | e⁻ (Ch) | c₀₀₀, c₀₁₀, c₁₀₀, c₁₁₀, c₂₀₀, c₂₁₀, c₀₂₀, c₀₃₀, c₀₀₂, c₀₁₂ |
   | **all fluxes** | **10** |

   The other 54 coefficients of K = 4 contribute exactly zero to the fluxes.

7. **Density (CFD-density contract, DECISIONS M11).** The surrogate only sees ρ_CFD, so the density ratio is learned
   separately as log(ρ_DSMC/ρ_CFD), with O(1) shape coefficients alongside it. This generalises D's a₀ = n/n₀ and
   keeps scale and shape separate. On the lee side the NS base density collapses (ratios up to about 10⁵), so the
   log form matters.

### F. Internal Energy: Rotational Contribution to the Wall Heat Flux
1. **Air** (N₂/O₂, non-reacting) has ζ_rot = 2 rotational degrees of freedom; vibration is off in SPARTA.
   - Eq. (7) gains ε_rot, with f = f(v, ε_rot).
   - **Size:** on the v08 test case, rotation was about 35 % of the wall energy flux. SPARTA's surface data gave
     rotational/translational = 0.53, against 0.5 from equilibrium kinetic theory (kT vs 2kT per molecule).
   - NS with γ = 1.4 conducts translational and rotational energy together, so Ch must be the total.

2. **DSMC data.** The velocity histogram has no internal-energy information, so the station fix also records
   flux-weighted rotational moments per half (`erot` option):
   - Γ⁻ = ∫_{v_n<0} |v_n| f;
   - E_rot⁻ = ∫∫_{v_n<0} |v_n| ε_rot f.

3. **Incident rotational temperature:** T_rot⁻ = E_rot⁻ / ((ζ_rot/2) k Γ⁻). It is flux-weighted, number-weighted
   (not mass-weighted), and summed over species.

4. **Diffuse closure:** with full accommodation, re-emitted molecules carry (ζ_rot/2) k T_w each, with Γ⁺ = Γ⁻:
   - q_rot = Γ⁻ (ζ_rot/2) k (T_rot⁻ − T_w);
   - q_w = q_trans + q_rot.

5. **Learned scalar:** θ_r = (T_rot⁻ − T_cfd)/T_cfd. It is zero at the CFD base state, like the shape corrections.
   - At deployment: q_rot = Γ⁻ k (T_cfd(1 + θ_r) − T_w) for ζ_rot = 2 (`reconstruct.flux.q_rot_from_theta`).
   - Γ⁻ is the model's own incident flux from Sec. E, so the translational and rotational parts share it.
   - q_rot is never learned directly.

6. **Why flux-weighted and incident only.** Wall impacts are weighted by |v_n|. A station or cell rotational
   temperature mixes in molecules just re-emitted at T_w, which biases it.

7. **Scope:**
   - vibration excluded;
   - for a diffuse wall only the mean ε_rot matters, even though the incident ε_rot distribution is not exponential
     (⟨ε²⟩/⟨ε⟩² = 2.16–2.32, against 2). Its shape would matter for partial accommodation or a CLL wall model.

8. **Evidence (optional, could go in Results):**

   | | value |
   |---|---|
   | v08, deployed q_rot vs SPARTA surface erot | 1.7 % of peak \|Ch_total\| |
   | v08, total q_w vs SPARTA surface etot | 3.6 % of peak \|Ch_total\| |
   | v08, θ_r on the windward side | −0.17 to −0.13 |
   | campaign v2, typical θ_r | −0.25 to −0.85, drifting down with Kn |
   | GP held-out R² for θ_r (smooth families) | 0.957 |

   - **Physics:** rotation lags translation, because rotational relaxation needs several collisions.
   - **Hot walls:** rotation can oppose translation and nearly cancel the total Ch.

### G. Summary: What the Surrogate Learns
A small table to answer the reader's "why 12?" and lead into data generation:

| quantity | learned? | enters |
|---|---|---|
| log(ρ_DSMC/ρ_CFD) | yes | every flux (scale) |
| c₀₀₀, c₀₁₀ | yes | Γ⁻, hence Cp, Cf, Ch and q_rot |
| c₀₂₀ | yes | Cp, Ch |
| c₁₀₀, c₁₁₀ | yes, flow-aligned (× sign u_slip) | Cf, Ch |
| c₂₀₀, c₂₁₀, c₀₃₀, c₀₀₂, c₀₁₂ | yes | Ch |
| θ_r | yes | Ch (rotation) |
| T_w (from the structure) | **no**, closure only | Cp, Ch |
| reflected half | **no**, diffuse closure | Cp, Ch |

Total: **12 GP targets** (10 shape coefficients + density + rotation).

## 4. Figure suggestion
A sketch of f along v_n at the wall:
- the incident half (v_n < 0), shaped by the gas and drifting at u_slip;
- the reflected half-Maxwellian at T_w (v_n > 0);
- the jump at v_n = 0;
- labels for which part is learned (incident) and which is closed (reflected, via T_w).

This makes Sec. E's motivation obvious at a glance.

## 5. Notation cautions for the drafting session
- **Index order:** D uses normal = 3rd index; the code and this note use (t, n, z), with normal in the middle.
  Either convert everything to D's order in the paper, or state the change explicitly.
- **Normalisation:** D uses a_α/α! with unnormalised ψ; the implementation uses orthonormal p_k and q_l with
  fraction-weighted c. Coefficient values differ by √k! factors. Pick one convention for E and say so.
- **Signs:** n points into the gas, so incident means v_n < 0. Γ⁻ > 0 and q_w > 0 are into the wall, consistent
  with Eqs. (6)–(7).
- **Flow-aligned sign:** coefficients odd in the tangential index (c₁₀₀, c₁₁₀) flip across the stagnation point and
  are learned × sign(u_slip). This probably belongs in the Training section, not here.

## 6. Source pointers
- **Decisions:** `docs/decisions/DECISIONS.md`
  - M2: exact projections;
  - M11: density contract;
  - M15: two modalities;
  - M18: air, rotation, Ch total.
- **Handoffs:**
  - `docs/handoffs/rotational_target_handoff.md`, `rotational_target_results.md`;
  - `docs/handoffs/data_generation_readiness.md`: L20 (thin stations, energy closure), L21 (rotation is 35 %).
- **Code:**
  - `src/rarefied/moments/half_range.py` (basis, projections, moment tables, `half_fluxes`);
  - `src/rarefied/moments/targets.py` (reference state, density ratio, θ_r);
  - `src/rarefied/reconstruct/flux.py` (`q_rot_from_theta`);
  - `scripts/gp_fluxes.py` (`wall_fluxes`: the deployed closure written out);
  - `scripts/rot_check.py`, `scripts/base_only_check.py`.
- **Latest results:**
  - `$SCRATCH/air_campaign_v2/gp/smooth4_12/fluxes/summary.json`;
  - on held-out smooth cases, the GP median error is 0.6 / 1.4 / 1.6 % of peak for Cp / Cf / Ch;
  - NS is 5.7 / 67 / 35 %;
  - the oracle (true coefficients through the closure) is ≤ 0.1 %.
