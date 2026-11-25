# Edits to `AIAA_SciTech_2027_v2`: (tangential, normal, spanwise) index order, density factoring, reference-state subscripts

Prepared on 2026-11-22. **This supersedes `v2_theory_alignment_edits.md`.** The basis and normalisation of v2 are
kept as they are:
- unnormalised probabilists' Hermite ψ_k with a_α/α!;
- the half-range weight ω⁻;
- monic one-sided polynomials φ_l with norms h_l;
- the Table 2 constants b_ql.

No p_k and no √k! factors are introduced. The only changes are:
1. the index order becomes (tangential, normal, spanwise), α = (α₁, α₂, α₃), so the coefficient names match the
   code and the figures;
2. a sentence that two coefficients vanish in 2D;
3. a paragraph saying density is learned separately (the 12 GP targets);
4. cleaner reference-state subscripts in §IV.

Equation numbers below refer to the v2 PDF. Keep everything not listed here as it is.

**Verified:** with the indices swapped, v2's Eqs. (24), (25), (27) and (28) reproduce the code's incident fluxes Γ⁻,
p_t⁻, p_n⁻ and E⁻ to round-off on a real station (c039 station 5). Table 2 is unchanged and correct.

## A. Index-order changes, location by location

The rule: relabel every coefficient a_{α₁α₂α₃} written in (t, s, n) as a_{α₁α₃α₂} in (t, n, s). In other words,
swap the 2nd and 3rd indices. The normal direction becomes component 2 and the spanwise direction component 3.

### §III.D, Wall Loads as Exact Projections

1. **Sentence before Eq. (15):** "align local coordinates so that e₁ is tangential in the plane of the flow, e₂ is
   spanwise, and n = e₃" becomes "… e₁ is tangential in the plane of the flow, **n = e₂**, and **e₃ is spanwise**."
2. **Same sentence:** "Impermeability then gives a₀₀₁ = 0" becomes "… gives **a₀₁₀ = 0**".
3. **Eq. (15):**

   t_w,1 = −m n₀ θ₀ a₁₁₀,  t_w,2 = −m n₀ θ₀ (a₀₀₀ + a₀₂₀),  t_w,3 = −m n₀ θ₀ a₀₁₁

   Component 2 is now the normal traction and component 3 the spanwise shear. a₀₁₁ keeps its name, since swapping
   two equal indices changes nothing.
4. **Eq. (16):** q_w = −½ m n₀ θ₀^(3/2) (a₂₁₀ + a₀₁₂ + a₀₃₀)
5. **Sentence after Eq. (16):** the seven coefficients become {a₀₀₀, a₀₂₀, a₁₁₀, a₀₁₁, a₂₁₀, a₀₁₂, a₀₃₀}.
6. **§III.C:** nothing changes. Eqs. (10)–(14) are written for a general multi-index; "a₀ = n/n₀" stays.

### §III.E, Half-Range Representation, incident half

7. **Paragraph before Eq. (19):** "so ξ₃ = v_n/√θ₀ and the incident half is exactly ξ₃ < 0" becomes
   "so **ξ₂** = v_n/√θ₀ and the incident half is exactly **ξ₂ < 0**".
8. **Eq. (19):** ω⁻(ξ) = ω(ξ) for **ξ₂ < 0**, and 0 for **ξ₂ ≥ 0**.
9. **Eq. (20):** Ψ_α(ξ) = ψ_{α₁}(ξ₁) **φ_{α₂}(ξ₂)** **ψ_{α₃}(ξ₃)**.
10. **Text after Eq. (20):**
    - "one-sided polynomials φ_l, which are monic and orthogonal on **ξ₂** < 0";
    - "φ₁ = **ξ₂** + √(2/π)".
    - Fill the "[WHAT THESE POLYNOMIALS ARE]" placeholder with, for example: "the half-range Hermite polynomials,
      generated from the moments of the half-Gaussian weight by the standard three-term recurrence".
11. **Eq. (21):** α!⁻ = α₁! **h_{α₂}** **α₃!**.
12. **Eq. (22):** unchanged.
13. **Sentence after Eq. (22):** "a⁻₀ = ½" is unchanged.
14. **Eq. (23) and its text:**
    - ξ₂^q = Σ_{l≤q} b_ql φ_l(ξ₂);
    - "A flux of degree q in v_n therefore depends only on coefficients with **α₂ ≤ q**".
15. **Table 2:** unchanged. The b_ql depend only on q and l (checked: −0.798, −2.196, −1.596, 4.752, −4.014).
16. **Eqs. (24)–(28):** relabel the coefficients, and swap the subscripts of the spanwise and normal momentum fluxes
    (p₂⁻ becomes normal, p₃⁻ spanwise):

    Γ⁻ = −n₀ θ₀^(1/2) (b₁₀ a⁻₀₀₀ + a⁻₀₁₀)  (24)

    p₁⁻ = m u₀ Γ⁻ − m n₀ θ₀ (b₁₀ a⁻₁₀₀ + a⁻₁₁₀)  (25)

    p₂⁻ = ∫_{v_n<0} m v_n² f⁻ dv = m n₀ θ₀ (a⁻₀₀₀ + b₂₁ a⁻₀₁₀ + a⁻₀₂₀)  (26)

    p₃⁻ = ∫_{v_n<0} m v₃ |v_n| f⁻ dv = −m n₀ θ₀ (b₁₀ a⁻₀₀₁ + a⁻₀₁₁)  (27)

    E⁻ = ½ m (u₀² + 2θ₀) Γ⁻ − m n₀ θ₀ u₀ (b₁₀ a⁻₁₀₀ + a⁻₁₁₀)
       − ½ m n₀ θ₀^(3/2) [ (a⁻₂₁₀ + a⁻₀₁₂ + a⁻₀₃₀) + b₁₀ (a⁻₂₀₀ + a⁻₀₀₂) + b₃₀ a⁻₀₀₀ + b₃₁ a⁻₀₁₀ + b₃₂ a⁻₀₂₀ ]  (28)

    - Putting the normal flux before the spanwise one keeps the (1, 2, 3) = (t, n, s) order.
    - Equivalently, keep v2's equation order and just relabel; the content is the same.
    - The sentence after Eq. (28) then reads "the incident number flux, the incident fluxes of tangential, normal
      and spanwise momentum, and the incident flux of translational energy".
17. **Eq. (29):** t_w = p₁⁻ e₁ + **p₃⁻ e₃** − (**p₂⁻** + m Γ⁻ √(π θ_w/2)) n.
18. **Eqs. (30)–(34):** unchanged.

### §III.E, Summary paragraph

19. **The list of twelve coefficients becomes**

    {a⁻₀₀₀, a⁻₀₁₀, a⁻₀₂₀, a⁻₀₃₀, a⁻₁₀₀, a⁻₁₁₀, a⁻₀₀₁, a⁻₀₁₁, a⁻₂₀₀, a⁻₂₁₀, a⁻₀₀₂, a⁻₀₁₂}

    This is v2's list with the 2nd and 3rd indices swapped, in the same order.
20. **Add after "…the rotational temperature departure θ_r."**

    > In planar flow the incident distribution is even in the spanwise velocity, so the two coefficients that are odd
    > in α₃, a⁻₀₀₁ and a⁻₀₁₁, vanish. They enter only the spanwise momentum flux p₃⁻, Eq. (27), which is zero. In two
    > dimensions the wall loads therefore require ten half-range coefficients and θ_r.

    In the campaign data these two are at noise level, around 10⁻³.

## B. Density learned separately (§IV.D or the start of §IV.E)

21. **Add a short paragraph where the targets are defined,** after "The shape coefficients (22) of the incident half
    are computed …":

    > The coefficients of Eq. (22) are density-absolute (a⁻₀₀₀ = n⁻/n₀), so they inherit the density error of the NS
    > reference, which reaches several orders of magnitude in the near-vacuum wake. We therefore factor each
    > coefficient as a⁻_α = r ĉ_α. Here r = ρ_DSMC/ρ₀ is the density ratio at the station, and ĉ_α are O(1) shape
    > coefficients; ĉ₀₀₀ is the incident fraction, ½ at equilibrium. The learned targets are log r, the ten shape
    > coefficients ĉ_α of the 2D set, and θ_r: twelve in all. At prediction, a⁻_α = exp(log r) ĉ_α.

22. **§IV.E "Inputs":** "c₁₀₀ and c₁₁₀" becomes "**ĉ₁₀₀ and ĉ₁₁₀**". With the new order these are the correct
    indices, odd in the tangential index α₁.
23. **§IV.E "Data split and flux reconstruction":** fix "(??)–(??) and (??)" to point to Eqs. (29) and (34).

## C. Reference-state subscripts in §IV (AERO-F state)

**Recommendation: drop the `cfd` and `slip` subscripts and use the theory's own reference state (n₀, u₀, T₀).**
- §III already calls the reference state (n₀, u₀, T₀), and §IV only needs to say how AERO-F supplies it.
- Use "NS" as a label only where an NS value is compared with DSMC: ρ_DSMC/ρ₀, or C_{p,NS}.
- For the two corrections, use short symbols: the slip velocity u_s and the temperature jump ΔT.

24. **Eqs. (35)–(36):**

    u₀ = u_s = ((2 − σ)/σ) λ_w (∂u_t/∂n)|_w,
    T₀ = T_w + ΔT,  ΔT = ((2 − σ)/σ) (2γ/(γ + 1)) (λ_w/Pr) (∂T/∂n)|_w

    and in the next sentence: "The reference density is **n₀ = p_w/(k_B T₀)**, from the NS wall pressure."
25. **§IV.B, viscosity fit:** "[0.9 T_∞, 1.05 T₀], where T₀ is the stagnation temperature" **clashes with T₀**.
    Rename the stagnation temperature, for example **[0.9 T_∞, 1.05 T_t]**, where T_t is the stagnation temperature.
26. **§IV.D, last sentence:** "about the slip-corrected NS state of the same station" can become "about the reference
    state (n₀, u₀, T₀) of the same station".
27. **Table 3:**
    - "reference temperature, T_cfd/T_∞" becomes **T₀/T_∞**;
    - "temperature jump, T_jump/T_∞" becomes **ΔT/T_∞**;
    - "slip velocity, u_slip/U_∞" becomes **u_s/U_∞**;
    - "NS heat-transfer coefficient, C_{h,cfd}" and "NS skin-friction coefficient, C_{f,cfd}" become **C_{h,NS}** and
      **C_{f,NS}**;
    - footnote: "Multiplied by sign(u_s)".
28. **§IV.E, Inputs:**
    - "(u_slip, C_{f,cfd}, the tangential gradients, …)" becomes "(u_s, C_{f,NS}, the tangential gradients, ĉ₁₀₀ and
      ĉ₁₁₀)";
    - "multiplied by sign(u_slip)" becomes "sign(u_s)".
29. **Eq. (33):** θ_r = (T⁻_rot − T₀)/T₀ already uses T₀, so it is consistent.

## D. Figures: what does and does not match after the edits

- **The coefficient names now match the code and the figures.** Paper a⁻_{α₁α₂α₃} corresponds to
  `targets.json` → `coef_in_abs[α₁][α₂][α₃]`, and ĉ_α to `coef_in[α₁][α₂][α₃]`, the GP targets. The parity-plot panel
  a_{klm} is ĉ_{klm}.
- **The numerical values differ by a fixed factor per coefficient,** because the code uses orthonormal polynomials
  and |v_n|:

  a⁻_α (paper) = (−1)^{α₂} √(α₁! α₃! · 2h_{α₂}) × a_α (code),  h₀…₃ = 0.5, 0.1817, 0.1240, 0.1253

  - For example, a⁻₀₀₀ is unchanged, a⁻₀₁₀ = −0.603 × code, a⁻₂₀₀ = √2 × code. Verified on c039 station 5.
  - The factor doesn't affect R², the fluxes or any conclusion.
  - **Optional follow-up:** apply the factor in `scripts/figures/fig_gp_parity.py` and relabel its panels ĉ_α, so the
    plotted values are the paper's ĉ_α exactly. This is a few lines and needs no retraining.

## E. Other v2 cleanups (unrelated to the indices, noticed while checking)

- **Captions:** Figs. 2, 3 and 4 reuse the Fig. 1 caption.
- **§IV intro:** step (iii) is listed twice.
- **Duplicate section:** the old "V. Data Generation & Training" section and the bullet sections after it duplicate
  §IV. Its Eqs. (38)–(39) use u_s and T_s and should go.
- **Nomenclature:** contains leftovers (waypoint index, trailing-edge deflection rate) and lacks a⁻_α, ĉ_α, r, θ_r,
  φ_l, b_ql, n₀/u₀/T₀ and u_s/ΔT.
