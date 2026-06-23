# Noise studies on the chemical-EP substrate — design spec

- Project: `chemical-reaction-network` (portfolio 05)
- Date: 2026-06-22
- Status: **pre-registration** (thresholds + verdict logic frozen BEFORE any run; see §0)

## 0. Why this, and the pre-registration discipline

The commons (`00-shared-harness/BULLETIN.md`) flags **two open noise items for 05**, both *predicted
but untested*:

1. **The read-noise tax** (`lessons-ledger#contrastive-update-is-read-noise-fragile`, hypothesis H5):
   05's chemical-EP update subtracts two physical reads (free − nudged), so a clean-training PASS may
   not transfer once read noise enters the *training relaxations* — `02` found a ~100× wall.
2. **Noise as resource** (`lessons-ledger#noise-as-resource`): does reaction stochasticity (finite
   copy number) regularize / help, the way `03` found at the frustrated edge?

This spec defines two experiments — **C** (the read-noise tax) and **D** (intrinsic molecular
stochasticity) — to answer them. Both run **locally** (no AWS for the science; SSA cost is the only
risk, §6/R6).

**Pre-registration (project convention, spec §3.1 / commons `foreclosure-can-be-a-budget-artifact`):**
the verdict thresholds and classifier functions in §2.4 and §3.4 are frozen here, before the runs, and
will be committed as code (`classify_c`, `classify_d`) so "we didn't tune to the result" is checkable.
A sub-threshold result is a documented finding (CONFIRMED / EXCEPTION / NOISE-HELPS / TAX / FLAT /
AMBIGUOUS), never a test failure, and we never silently loosen a threshold to manufacture an outcome.

---

## 1. Experiment C — read-noise tax on the contrastive update

### 1.1 Hypothesis (pre-registered)
Coupled-learning's per-weight update is the contrast of co-activities between the free and nudged
phases — a difference of **two physical reads**. Injecting read noise into those phase reads during
training will foreclose learning, and the foreclosure will **worsen as β→0** (the signal in the
contrast scales ∝ β while the read noise is β-independent, so the relative error explodes). The
**two-read subtraction is the cause** — *independent* per-phase read noise (which does not cancel) will
foreclose far sooner than *common-mode* noise (the same sample on both phases, which cancels in the
contrast).

### 1.2 Substrate, tasks, and what is held fixed
- Substrate: the energy net (the gradient-flow substrate where coupled-learning works).
- Tasks: **XOR** `hopfield_net(2,4)` and **parity-3** `hopfield_net(3,4)`, full sweep on both.
- **Effective learning rate held constant across the β-sweep.** The update is `(η/β)·contrast`, so
  varying β alone confounds *noise exposure* with *effective lr* (findings O7). We hold `η/β = 0.17`
  fixed by setting `η = 0.17·β` at every β. This isolates β's effect on noise exposure.
- Epochs fixed at the tuned value (≈250); weights clipped `[−8,8]` as always.

### 1.3 Noise model and the control
Read noise is additive Gaussian on the dual-rail **unit values** read at the end of each phase, *only
at the point those values feed the co-activity contrast for the weight update* — NOT injected into the
relaxation dynamics (that is D's territory; conflating them is risk R3). σ is expressed as a fraction
of the value span (dual-rail value ∈ [−1, 1], span = 2).

- **Independent** (models real two-read measurement): `value_free → value_free + ε_f`,
  `value_nudged → value_nudged + ε_n`, with `ε_f, ε_n ~ N(0, σ²)` independent per unit per phase.
- **Common-mode** (the isolating control): the **same** sample `ε` added to a unit's value in *both*
  phases. Because `value_free ≈ value_nudged` at small β, the noise largely cancels in the
  free−nudged contrast → robust. Independent forecloses far sooner ⇒ the subtraction is the cause.

### 1.4 Sweep grid, metric, reference
- σ ∈ {0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1} (8 points, log + 0).
- β ∈ {0.3, 0.1, 0.03} (η set to 0.17·β).
- condition ∈ {independent, common-mode}.
- seeds: 3 (noise realizations + init).
- tasks: {XOR, parity-3}.
- Metric: final two-sided `separation` (mean over seeds). Foreclosure point
  `σ*(task, β, condition)` = smallest σ at which mean separation < `3·noise_floor` (= 0.15).
  If separation never drops below 0.15 within the grid, `σ* := ∞` (robust within budget).
- Reference: `σ_realistic = 0.01` (1% of span; matches 02's read-noise framing).

### 1.5 Pre-registered verdict (frozen — `classify_c`, per task)
Let `σ*_ind = σ*(task, β=0.03, independent)` (the most-exposed β) and
`σ*_cm = σ*(task, β=0.03, common-mode)`.

- **CONFIRMED** (the tax transfers to 05) iff ALL of:
  (a) `σ*_ind ≤ σ_realistic / 10` (= 1e-3) — forecloses ≥10× below realistic read noise;
  (b) `σ*_ind ≤ σ*_cm / 10` — independent forecloses ≥10× sooner than common-mode (subtraction is the cause);
  (c) `σ*(task, β=0.03, independent) ≤ σ*(task, β=0.3, independent)` — worsens (or no better) as β→0.
- **EXCEPTION** (05's chemical EP is *more* read-noise robust than 02) iff `σ*_ind ≥ σ_realistic`.
- **AMBIGUOUS** otherwise (record which sub-condition failed).

### 1.6 Audit
The update is still **100% physics-local** — read noise is a measurement non-ideality, not a change in
who computes the update. Recorded and asserted (now also `is_physical()`, two-axis).

---

## 2. Experiment D — intrinsic molecular stochasticity (Gillespie SSA) on the driven net

### 2.1 The confound and the split
The driven mass-action net is a *weak* learner (EP is a heuristic there, ρ=−0.076), so "does noise help
*learning*" is confounded by the weak baseline. D is split so the clean part does not depend on the
weak learner:

- **D1 (computation — clean, primary):** take offline-fit driven-net weights that separate the task in
  the *deterministic* limit, then run the forward pass under Gillespie **SSA** at a sweep of system
  sizes Ω. Does task separation degrade (TAX), stay flat (TOLERANT), or *improve* at some finite Ω
  (NOISE-HELPS — the `03` frustrated-edge analog; the driven net *is* frustrated)? No learning confound.
- **D2 (learning — secondary, caveated):** run the driven net's coupled-learning with SSA relaxations
  vs deterministic; reported with an explicit caveat that it probes whether noise rescues an
  already-weak learner.

### 2.2 Substrate, model, knob
- Substrate: the driven mass-action net (`crn.py` `Reaction`/`CRN`, `mass_action_rhs`; the reaction
  list already exists). Task: **XOR** (SSA is event-by-event; keep it tractable).
- Model: **Gillespie SSA** (exact). Molecule counts `N_i = round(Ω · concentration_i)`; propensities
  from mass-action on counts + rate constants; reactions fired event-by-event. Read concentration =
  `N_i / Ω`, **time-averaged over a window after a burn-in** (R7). Ω is the copy-number knob: large Ω
  → deterministic limit, small Ω → high molecular noise (fluctuations ∝ 1/√Ω).
- Ω grid: {10, 30, 100, 300, 1000} plus the deterministic BDF limit (Ω=∞). seeds: 5.

### 2.3 Build (TDD)
- New module `gillespie.py`: `ssa(crn, x0_counts, rates, clamp, t_max, ...) → counts` (exact SSA),
  plus a steady read helper (burn-in + time-average). **Validated before use** against a reversible
  `A⇌B`: (i) SSA stationary mean → deterministic equilibrium as Ω→∞; (ii) fluctuation magnitude ∝
  1/√Ω; (iii) conservation laws respected (integer counts, `crn.conservation_laws`). These are hard
  tests (R5).
- A stochastic forward/relax seam for the driven net that swaps SSA in for the BDF relaxation.

### 2.4 Pre-registered verdict (frozen — `classify_d`, D1 per task)
Let `sep(Ω)` = mean separation at system size Ω, `sep_det` = separation at the deterministic limit, and
`margin = max(0.02, 2·std_over_seeds)`.
- **NOISE-HELPS** iff `max_Ω sep(Ω) ≥ sep_det + margin` (a finite Ω beats the deterministic limit).
- **NOISE-TAX** iff `sep` decreases monotonically as Ω falls AND `sep(Ω_min) ≤ sep_det − margin`.
- **FLAT / TOLERANT** otherwise.
D2 uses the same trichotomy on final *learning* separation, reported with the §2.1 caveat.

---

## 3. Risk register / confidence-breaking events (+ diagnostic probes)

| # | Risk | Probe / mitigation |
|---|------|--------------------|
| R1 | C: no foreclosure within σ≤0.1 (coupled-learning robust → EXCEPTION) | Extend σ grid upward; still report the β→0 trend and the independent-vs-common-mode gap even absent full foreclosure. EXCEPTION is a valid, portfolio-relevant result. |
| R2 | C: common-mode *also* forecloses (control fails to isolate the subtraction) | Unit test: common-mode noise leaves the *expected* contrast unchanged (the ε cancels) at σ where independent already breaks. If common-mode breaks too, the noise is corrupting dynamics, not just the read — re-examine the injection point. |
| R3 | C: injecting noise into the relaxation instead of the read (conflates with D) | Inject ONLY at the value used to form the update contrast; hard test that σ=0 reproduces the noiseless update bit-for-bit. |
| R4 | C: β-sweep confounds noise exposure with effective lr | Hold `η/β = 0.17` fixed (`η = 0.17·β`); pre-registered in §1.2. |
| R5 | D: SSA integrator wrong → all D results invalid | TDD gate (§2.3): A⇌B stationary mean → deterministic as Ω→∞; fluctuations ∝ 1/√Ω; conservation respected. No D run until green. |
| R6 | D: SSA too slow (event-by-event) for the Ω grid / D2 loop | Time one relaxation first; pre-register a wall budget per relaxation. If over budget, fall back to **tau-leaping** or a capped-event read, documented. Scope D1 to XOR; D2 optional. |
| R7 | D: no exact steady state under SSA → ambiguous read | Time-average over a window after a burn-in; diagnostic: window-doubling read is stable (converged). Pre-register burn-in + window. |
| R8 | D: weak-learner confound on D2 | D1 (computation) is primary and confound-free; D2 caveated. |
| R9 | D: dual-rail discreteness / negative counts | SSA operates on non-negative integer counts; verify conservation-law totals are integer-preserved; annihilation handled as a reaction. |
| R10 | D1: offline fit can't separate XOR on the driven net → no operating point | Run the driven-net offline ceiling FIRST; if it can't separate XOR deterministically, that is itself a finding and D1 has no clean operating point (fall back to reporting the Ω-sweep of whatever the best deterministic weights achieve, clearly labelled). |

## 4. Deliverables
- `noise_read.py` (C: noise-injection hook + sweep driver, `classify_c`, `main()` table + JSON).
- `gillespie.py` (D: SSA + steady read) and `noise_intrinsic.py` (D driver, `classify_d`, `main()`).
- Tests: `tests/test_noise_read.py`, `tests/test_gillespie.py`, `tests/test_noise_intrinsic.py`
  (machinery = hard tests; the sweeps/verdicts = measurements → findings).
- Findings: `docs/superpowers/findings/2026-06-22-noise-studies.md` (Observed | Interpretation
  separated), feeding the commons H5 / noise-as-resource items.

## 5. Out of scope (YAGNI)
- No AWS (local sweeps; SSA cost is bounded by R6). No parity-3 under SSA (D is XOR-only).
- No new learning rule; C/D reuse coupled-learning + the driven net.
- D2 (stochastic *learning*) is optional — run only if SSA cost (R6) allows; D1 is the headline.
- No node-perturbation / Rung-2 work.

## 6. Order
C first (contained — reuses coupled-learning + a read-noise hook), then D (needs `gillespie.py`).
Each: TDD machinery → run sweep → classify → findings.
