# Noise studies on the chemical-EP substrate — findings

- Project: `chemical-reaction-network` (portfolio 05)
- Spec/plan: `docs/superpowers/specs/2026-06-22-noise-studies-chemical-ep-design.md`,
  `docs/superpowers/plans/2026-06-22-noise-studies.md` (pre-registered; thresholds frozen before the runs).
- Status: both pre-registered measurement runs executed (C on AWS, D1 local). **Both returned a
  documented confound rather than a clean PASS/CONFIRMED — honest, valid outcomes** (foreclosure /
  ambiguity is a result, never forced). Machinery (the read-noise hook, the exact Gillespie SSA) is
  built + reviewed and reusable.

> **Observed** = measured numbers only. **Interpretation** = reasoning about them. Kept separate.

---

## Observed

### O-C1. Experiment C — read-noise sweep (energy net; XOR + parity-3; AWS, 32-core parallel)

Frozen `classify_c` verdict (spec §1.5): **XOR = AMBIGUOUS, parity-3 = AMBIGUOUS**. Audit: 100%
physics-local (read noise is a measurement non-ideality). Data:
`docs/superpowers/execution/2026-06-23-noise-read-sweep.json`.

**σ=0 (noiseless) baseline separation, per (task, β)** — the convergence check:

| task | β=0.3 | β=0.1 | β=0.03 |
|---|---|---|---|
| XOR | **+1.28** | −1.15 | −1.76 |
| parity-3 | **+0.96** | −2.26 | −2.54 |

Only **β=0.3 separates at σ=0**; β=0.1 and β=0.03 are negative at *zero noise*.

**β=0.3 slice — separation vs σ** (the only converged baseline):

| task · cond | σ=0 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 |
|---|---|---|---|---|---|---|---|---|
| XOR · independent | +1.28 | +1.28 | +1.28 | +1.92 | +1.88 | +1.31 | +1.91 | **+0.56** |
| XOR · common | +1.28 | +1.27 | +1.91 | +1.86 | +1.90 | +1.89 | +1.91 | **+1.91** |
| parity-3 · independent | +0.96 | +1.10 | +1.71 | +1.14 | +1.80 | +1.14 | +0.37 | **−0.36** |
| parity-3 · common | +0.96 | +0.43 | +0.49 | +1.68 | +1.63 | −0.30 | −0.90 | +1.84 |

(noise floor for "foreclosed" = 3·0.05 = 0.15.) n_seeds = 3.

### O-D1. Experiment D — molecular stochasticity (Gillespie SSA on the driven net; XOR; local)

Frozen `classify_d` verdict (spec §2.4): **FLAT**. Data:
`docs/superpowers/execution/2026-06-23-noise-intrinsic.json` (`noise_intrinsic_results.json`).

- **Driven-net offline fit (deterministic) separation = +0.000** — the offline optimizer (L-BFGS-B on
  the trainable rates via the FD-through-BDF gradient, maxiter=200) **did not separate XOR** on the
  driven net. R10 (the pre-registered precondition) triggered: D1 has **no clean operating point**.
- Ω-sweep separation at those (non-separating) weights, mean ± std over 5 seeds:

| Ω | 10 | 30 | 100 | 300 | 1000 |
|---|---|---|---|---|---|
| sep | −1.24 ± 1.03 | −1.47 ± 0.73 | −1.86 ± 0.80 | −1.33 ± 1.24 | −1.51 ± 1.27 |

All negative, std comparable to the mean — noise around non-separation; no monotone trend.

### O-machinery. Validated (Tasks 1–6, reviewed)
The read-noise hook (σ=0 reproduces the noiseless update bit-for-bit; common-mode cancels ≫ independent)
and the exact Gillespie SSA (mean → deterministic as Ω→∞; fluctuations ∝ 1/√Ω; integer conservation)
each pass their hard tests and were independently reviewed.

---

## Interpretation

### I-C. The C verdict is AMBIGUOUS *because of a convergence confound*, with a salvageable signal

**The confound (a confidence-breaking event).** The spec held the effective lr fixed across the
β-sweep (`η = 0.17·β`) to stop β from confounding *noise exposure* with *learning rate* (risk R4). But
at a **fixed** 250 epochs this traded one confound for another: a smaller β means a smaller *absolute*
η (0.051 / 0.017 / 0.005 for β = 0.3 / 0.1 / 0.03), so the low-β learners take too few effective steps
and **do not converge even at σ=0** (O-C1: β=0.1, 0.03 are negative at zero noise). `classify_c` keys on
the *lowest* β (the most-exposed point) — so it reads non-converged baselines and returns AMBIGUOUS.
**The frozen verdict is an artifact of the confound, not a measurement of the H5 prediction.** Lesson:
holding eff-lr fixed is necessary but not sufficient for a β-sweep; one must also guarantee each β's
baseline converges (scale epochs with β, or gate on σ=0 separation), else low β is untestable.

**The salvageable signal (β=0.3, the one converged slice).** Directionally consistent with the
two-read-subtraction prediction, but pointing to **robustness, not fragility**:
- XOR: independent noise degrades the learner only at the highest σ (+1.28 → **+0.56** at σ=0.1) while
  common-mode stays fully robust (**+1.91** at σ=0.1). Independent is worse than common at high σ — the
  predicted asymmetry — but XOR **never forecloses within the grid** (σ up to 0.1 = 10% of span).
- parity-3 is too noisy to read cleanly (3 seeds; the delayed-transition learner has high
  seed-variance): independent does dip to −0.36 at σ=0.1, but common-mode is erratic (negative at
  σ=0.01–0.03, +1.84 at σ=0.1) — not a clean control.

**Net:** where the rule converges, 05's chemical-EP update **tolerates realistic read noise** —
foreclosure (XOR) needs σ ≈ 10×`σ_realistic` and common-mode cancels it, consistent with the *mechanism*
of `contrastive-update-is-read-noise-fragile` but **leaning EXCEPTION**: 05 looks *more* read-noise
robust than `02` (whose fully-co-located rule foreclosed ~100× *below* realistic read noise). This is a
**partial, confounded** data point for H5 — the full β→0 fragility claim was not testable as
pre-registered. A clean re-run (epochs scaled per β so every baseline converges, re-pre-registered) would
sharpen EXCEPTION vs CONFIRMED; the as-run result does not support CONFIRMED.

### I-D. D1 has no operating point — the weak-learner confound bit, as flagged

The driven mass-action net could not separate XOR even **offline** (sep_det = +0.000) under the
FD-through-BDF fitter — consistent with it being the portfolio's *weak* substrate (the same net gives
EP-alignment ρ = −0.076; the FD gradient through a stiff driven steady state is a poor optimizer). So
the Ω-sweep measures molecular noise around a **non-separating** operating point and is, correctly,
**FLAT** — noise neither helps nor taxes a baseline that is already at zero separation. The
noise-as-resource question (does finite copy number regularize?) is therefore **untested**, not
answered: the chosen substrate (driven net + SSA, the physically-literal route) is confounded by its own
weak deterministic baseline. The cleaner test is the one originally weighed and not taken — **molecular
noise (chemical-Langevin) on the *energy* substrate**, which does separate the tasks — and remains open.
The Gillespie SSA machinery itself is validated (O-machinery) and reusable for any literal CRN.

### I-methodological (for the commons)
- **A "hold X fixed" control can smuggle in a new confound at fixed budget.** Fixing eff-lr across a
  β-sweep made low β under-converge at fixed epochs. Pair any held-constant control with a baseline
  convergence gate (here: σ=0 must separate before a noise verdict is read). Extends
  `[[lessons-ledger#nudge-strength-is-task-scaled]]` and is a sibling of
  `[[lessons-ledger#foreclosure-can-be-a-budget-artifact]]` (a verdict off an under-converged baseline
  is a budget artifact).
- **Test noise-as-resource on a substrate that actually learns the task.** Putting molecular noise on
  the *weak* driven net (chosen for physical literalness) confounded the resource question with the
  substrate's own failure. Pick the strongest learner for the substrate, then add noise.
- **A capped/loose-tol or parallel sweep over stiff relaxations must be failure-tolerant end-to-end and
  fork-explicit.** The C AWS run first fell silently to sequential (a newer AL2023 Python made
  `forkserver` the Linux default, breaking bare `mp.Pool`; a broad `except` mislabeled it). Forcing the
  `fork` context + per-cell failure tolerance fixed it — the same O10 lesson, now on the *parallelism*
  axis. (See `crn-findings.md` O10.)
