# Chemical Reaction Network — compute + chemistry-native learning: findings

- Project: `chemical-reaction-network` (portfolio 05 of physical-learning-substrates)
- Substrate (primary): energy-based chemical net — a closed detailed-balanced CRN realized as an
  entropic (replicator) gradient flow on a free energy `F(x;w)`.
- Audit question, asked of every weight update: **who computes the update?**
- Status: implementation complete (12 tasks, M0–M4), all per-task reviews + a whole-branch review
  clean. The keystone (the thesis-carrying test) passes. **Both XOR and parity-3 are a PASS at the
  physics-local point** — coupled-learning learns each (XOR to the offline ceiling +1.996; parity-3
  to sep +1.935 at H=4), 100% physics-local; autocatalysis is a BOUNDARY on both (no hidden-layer
  credit assignment). The parity-3 result required a ~free relaxation-horizon fix (O8). The offline
  ceiling was computed on AWS for XOR (+1.996) and — after a harness fix (O10) — **also for parity-3
  (+1.890, REPRESENTABLE)**, which is co-equal with the physics-local learner (+1.935): the chemistry
  learns parity-3 *to its independently-measured representability ceiling*. See O6–O10 / I1–I5.

> **Observed** and **Interpretation** are kept strictly separate (house convention). Observed is
> measured numbers only; interpretation is reasoning about them.

---

## Observed

### O1. Test suite (integrated)

Full suite, all 12 source modules together: **35 passed in 2715 s (45 min)**, exit 0. Includes the
hard keystone (`test_coupled_learning.py::test_keystone_ep_equals_true_gradient_as_beta_shrinks`).
Runtime is dominated by `offline_fit` (finite-difference gradient through stiff BDF relaxations):
`test_baselines` ≈ 10 min, `test_experiment` smoke ≈ 37 min.

### O2. Keystone — EP update vs the true gradient, energy substrate (HARD test)

Alignment of the coupled-learning (equilibrium-propagation) local update `dw` against the negative
finite-difference true gradient `−fd_gradient`, as a function of nudge β. `seed=0`, `w = w0 + 0.2`.
(Full table + the FD-justified sign correction in `findings/2026-06-18-keystone-alignment.md`.)

Regression task `hopfield_net(2,4)`, `regression_data(4)` — AFTER the sign fix:

| β    | rho     | sign_match |
|------|---------|------------|
| 0.30 | +0.9966 | 1.000      |
| 0.10 | +0.9994 | 1.000      |
| 0.03 | +0.9999 | 1.000      |
| 0.02 | +1.0000 | 1.000      |

Parity-3 `hopfield_net(3,4)`, `parity_data(3)` — AFTER the sign fix: rho 0.9533 (β=0.3) →
0.9996 (β=0.02), sign_match = 1.000 at every β. Keystone hard thresholds (sign_match ≥ 0.9,
rho ≥ 0.85 at β=0.02) met, un-loosened. A sign flip `(cn−cf)→(cf−cn)` in
`coupled_learning.local_update` was required and was justified by FD (first run was perfect
anti-alignment, rho ≈ −1.0, sign_match = 0 at every β).

### O3. Driven mass-action comparison net (NOT a gradient flow)

`chemical_mlp(2,4)`, XOR, `k = k0 + 0.3`, β = 0.05. Alignment of the flux-contrast update `dk`
against `−fd_gradient_driven`, single drive point:

| quantity   | value     |
|------------|-----------|
| rho        | −0.076    |
| sign_match | 0.779     |
| cosine     | ≈ −2.8e-13|

This is one drive point (the spec's Rung-1 finding wants a full drive sweep; not yet run). The
`test_driven_alignment_is_measurable` test asserts only finiteness (it is a measurement, not a hard
test).

### O4. Audit provenance (purity)

Per-rule audit fractions, asserted in tests: coupled-learning = 100% `physics-local`;
chemical-comparator autocatalysis = 100% `co-located`; CPU-reward autocatalysis = 100%
`half-co-located`; offline optimizer = 100% `offline`. No provenance leaks (whole-branch review
confirmed no code path records a foreign provenance or updates weights bypassing the audit).

### O5. Offline ceiling separations (machinery checkpoint)

XOR offline ceiling (`offline_fit`, L-BFGS-B, single seed, maxiter=400): separation = **+1.620**
(separates). This is the Task-7 machinery result. The robust headline ceilings and parity-3 are
in O6.

### O6. Offline ceiling (robust, AWS) and the XOR verdict table

The offline ceiling = best two-sided separation over 12 random-restart L-BFGS-B fits (failure-tolerant
objective, per-relaxation 0.6 s wall cap, loose tol rtol=1e-5/t_max=60, maxfun=4000/seed), run on AWS
(c6i.8xlarge on-demand, instance i-0aaf38e15a9847712, 32 cores). The learning-rule cells were run
locally at tuned hyperparameters (see O7); each cell's audit fraction is from its own AuditLog.

XOR (`hopfield_net(2,4)`, n_weights=17):

| cell | rule_score (sep) | ceiling | audit | verdict |
|------|------------------|---------|-------|---------|
| offline_ceiling | +1.996 | +1.996 | 100% offline | n/a (representable) |
| coupled (η=0.05,β=0.3,250 ep) | +1.983 (err 0.007) | +1.996 | 100% physics-local | PASS |
| autocatalysis_chem (η=0.05,150 ep) | −0.000 (err 1.000) | +1.996 | 100% co-located | BOUNDARY |
| autocatalysis_cpu | ≈ 0 | +1.996 | 100% half-co-located | BOUNDARY |

The XOR offline ceiling took ~8 min (23 076 fn-evals across 12 seeds). The parity-3 ceiling at the
same config did NOT finish *at this config*: with `t_max=60` a fraction of relaxations hit the wall cap
and — the real blocker, diagnosed later (O10) — the ceiling's post-fit forward pass crashed the run on
a non-settling fit point. After the O10 harness fix the parity-3 ceiling completed in ~20 min
(**+1.890**, O10); the "intractable" framing below was a *harness* limit, not a fundamental one.

### O7. Hyperparameter sensitivity of coupled-learning (local)

Coupled-learning XOR separation vs (η, β, epochs), `hopfield_net(2,4)`, seed 0:

| η | β | epochs | eff. lr (η/β) | sep | final err |
|------|-----|--------|---------------|--------|-----------|
| 0.05 | 0.3 | 250 | 0.17 | +1.983 | 0.007 |
| 0.05 | 0.1 | 250 | 0.50 | +1.972 | 0.028 |
| 0.10 | 0.1 | 250 | 1.00 | +1.967 | 0.029 |
| 0.05 | 0.1 | 100 | 0.50 | +1.913 | 0.454 |
| 0.30 | 0.05| 60  | 6.00 | −1.385 | (diverged) |

The last row is the original DEFAULT (eff. lr 6) used in the first AWS table: it diverges (weights
slam to the ±8 clip, separation goes negative). At eff. lr ≤ 1 with ~250 epochs, coupled-learning
reaches the offline ceiling.

### O8. parity-3 relaxation non-convergence — diagnosed and fixed (local)

Coupled-learning training on parity-3 first RAISED the steady-state gate at epoch 152
(`not steady, max|residual|=4.06e-05 > 1e-5`). Diagnosed: this is NOT large-weight stiffness —
generic weight vectors up to the ±8 clip relax fine at `t_max=400` (~0.1 s). It is a specific
**marginal transient** (failing state `|w|max=0.72`, small) where 1 of the 8 patterns needs a longer
horizon to settle one slow mode below `1e-5`. At the failing weights: `t_max=400` → 7/8 patterns
converge; **`t_max=2000` → 8/8** (0.47 s vs 0.43 s — BDF strides through already-steady regions, so
the longer horizon is ~free). Fix applied: `solver.py` `relax_ode` default `t_max` 400 → 2000, which
keeps the rigorous `residual_tol=1e-5` gate intact (preferred over loosening the steadiness
criterion). Fast suite incl. the keystone: 30 passed, no regression.

### O9. parity-3 IS learned by coupled-learning (local, after the O8 fix)

With the `t_max` fix, coupled-learning (η=0.05, β=0.3, the tuned eff-lr) on `hopfield_net(3,4)`
(n_weights=21), parity-3, seed 0, 500 epochs:

| epoch | err | sep |
|-------|-------|--------|
| 0 | 1.105 | −2.633 |
| 150 | 0.855 | −1.524 |
| 200 | 1.642 | −2.298 |
| **225** | **0.020** | **+1.836** |
| 300 | 0.007 | +1.899 |
| 500 (final) | **0.003** | **+1.935** |

Audit: **100% physics-local.** The trajectory shows a long plateau (sep negative, err ≈ 1 through
~epoch 200) then a **sharp delayed transition** (~epoch 200–225: sep −2.3 → +1.84, err 1.0 → 0.02) to
a clean solution — grokking-like. H=4 was the first (smallest) width tried and it sufficed, so the
H-sweep early-exited. Autocatalysis on parity-3 was measured separately (η=0.05, chem comparator): it
did NOT learn — error *rose* (1.1 → 2.0, sep → 0) and the run hit a BDF integration failure at ~epoch
100. BOUNDARY (see I4c).

An independent offline ceiling for parity-3 was subsequently computed (O10, +1.890); it was not
*needed* (coupled-learning is itself a physics-local optimizer that found a separating weight set,
constructively proving representability + learnability) but it independently confirms representability
and shows the learner reaches the ceiling.

### O10. parity-3 offline ceiling — computed (robust, AWS), after a harness fix

The parity-3 offline ceiling that did not finish in O6 was obtained on a second targeted AWS run
(c6i.8xlarge on-demand, instance i-0d37bf89d7c00af91, 32 cores): **ceiling separation = +1.890,
separated = True, verdict REPRESENTABLE** at H=4 (n_weights=21), 29 810 fn-evals across the 12
random-restart seeds, ~20 min wall (early-exit at H=4; H=6/8 not needed). Robust 12-seed L-BFGS-B,
failure-tolerant objective. Data: `docs/superpowers/execution/2026-06-22-parity3-offline-ceiling.json`.

Two harness bugs (one root cause) had to be fixed first; the first launch of this run crashed in
minutes and self-terminated:

- **Root cause:** the ceiling's *post-fit* forward passes (computing a seed's separation after its
  L-BFGS-B fit, in `_fit_seed` and `robust_ceiling`) were NOT failure-tolerant, unlike the *in-fit*
  loss (`_safe_loss`). When a fit point's worst-pattern relaxation could not settle below the
  steady-state gate within the horizon, `relax_ode` raised and the unguarded forward propagated it,
  crashing the whole study. (It also mis-surfaced as a spurious `Pool unavailable` — the worker
  exception propagating through `pool.map` was caught by a broad `except` and mislabeled, then the
  sequential fallback hit the same raise uncaught.)
- **Why it could not settle:** `CEIL_TMAX=60` (the ceiling's loose-probe horizon) is too short for
  parity-3's separating region — the *same* slow relaxation mode as O8. At t=60 a fit point's worst
  residual hung at ~1.2e-5, just over the 1e-5 gate. A local probe (`probe_tmax.py`, committed at the
  repo root — `python probe_tmax.py`) measured that raising the horizon is ~free on already-steady
  relaxations (BDF strides: wall time ~flat as t_max grows 33×, ~0.18–0.23 s for 8 patterns) while it
  lets the slow mode settle below the gate.
- **Fix (in `headline_study.py`):** (1) `_safe_forward` guards both post-fit forwards (a non-settling
  seed → failed seed, never a crash — mirroring `_safe_loss`); (2) `CEIL_TMAX` 60 → 2000 (matches
  `solver.relax_ode`'s default; the `residual_tol=1e-5` gate is UNCHANGED — not loosened); (3)
  `RELAX_BUDGET_S` 0.6 → 2.0 s so a slow-but-valid point can settle rather than being false-killed.
- **Validation before re-launch (local, reduced budget H=4):** no crash, all forwards finite,
  separation +1.821 with all 8 signs correct — then the full AWS run gave +1.890.

---

## Interpretation

### I1. EP is rigorous on the energy substrate (the thesis result)

On the closed detailed-balanced energy net — a genuine gradient flow — the chemistry-native
coupled-learning update converges to the negative true gradient as the nudge β → 0 (O2: rho → 1.0000,
sign_match = 1.000, on the smooth regression keystone; rho → 0.9996 on parity-3). The convergence is
monotone in β and the residual at finite β is the expected O(β) truncation of equilibrium
propagation. This is the construction's whole point: because the substrate is a gradient flow, the
local co-activity contrast `Δw ∝ Δ⟨value·value⟩` is not a heuristic — it *is* the gradient, computed
by the chemistry. The single FD-justified sign flip is a convention fix, not a physics surprise (the
magnitude was already converging to 1).

### I2. The energy-vs-driven contrast

The same equilibrium-propagation recipe is rigorous on the energy net (O2, rho = 1.000) and a mere
heuristic on the driven mass-action net (O3, rho = −0.076, essentially uncorrelated). The driven net
has sustained chemostat drive, so it is not a gradient flow and EP carries no guarantee there. This
contrast is the empirical payoff of moving the primary substrate to the energy-based construction:
the gradient-flow structure is what buys the learnability guarantee, and removing it (the driven net)
removes the alignment. (Caveat: O3 is one drive point; a drive sweep would map how alignment degrades
with drive strength.)

### I3. Who computes the update

O4 makes "who computes the update?" a mechanically-checked fact, not a claim. Coupled-learning is
100% physics-local and the chemical-comparator autocatalysis is 100% co-located — the error signal
and the weight update are produced by the chemistry, audited at the source.

### I4. XOR: where on the co-location spectrum learning survives

XOR is representable on the energy net (offline ceiling +1.996, O6) and — with a sane learning rate
(O7) — the two-phase **coupled-learning rule learns it to the ceiling (sep +1.983), 100%
physics-local**: a PASS at the physics-local point of the who-computes-the-update spectrum. The
simplest **co-located rule, autocatalysis, does NOT learn XOR** (sep ≈ 0): a BOUNDARY. This is the
expected ordering (spec §11.2): the three-factor Hebbian autocatalysis has no hidden-layer credit
assignment, so it cannot solve a task that requires it, while the contrastive coupled-learning rule —
which the keystone (I1) proved computes the true gradient — can. So on XOR the audit spectrum has a
genuine internal boundary: learning survives at `physics-local` and fails at the simplest
`co-located` point, and the cause is the rule's credit-assignment power, not the audit purity (both
are 100% pure).

The first AWS table reported coupled XOR as BOUNDARY (sep −1.385); that was a hyperparameter artifact
(effective lr 6 → divergence, O7), not a learnability result — corrected here to PASS.

### I4b. parity-3: PASS at physics-local — the chemistry escapes the parity wall

parity-3 — the portfolio-canonical "escape the parity wall" task — **is learned by the chemistry-native
coupled-learning rule** (sep +1.935, err 0.003, 100% physics-local, at the smallest width tried, H=4;
O9). This is a **PASS at the physics-local point**: the energy net both *represents* parity-3 and the
chemistry *learns* it via local co-activity contrasts, with no CPU computing the update.

The earlier "numerical boundary" (a prior revision of this section) was a diagnosis artifact, now
resolved: the only real obstruction was a single slow relaxation mode at a marginal transient, cleared
by a ~free horizon increase (O8) that leaves the rigorous steady-state gate intact. An independent
offline ceiling for parity-3 is now in hand (O10, **+1.890**, REPRESENTABLE): it was never *needed* — a
physics-local optimizer reaching separation is itself the constructive proof of representability +
learnability — but it strengthens the result. The physics-local learner (+1.935) sits **right at the
offline ceiling** (+1.890; the two are co-equal within optimizer/tolerance noise — the loose-tol,
maxfun-capped ceiling is a conservative lower bound on the true representability separation, so the
learner's +1.935 is fully consistent with it). The CRN's nonlinearity + signed dual-rail encoding mean
the parity wall is escaped *by construction* at the representational level (README); these results
confirm it is also escaped at the **learnability** level by a chemistry-native rule — and that the
learner reaches the independently-confirmed ceiling.

The delayed-transition trajectory (O9: ~200 flat epochs, then a sharp jump to the solution) is a
notable secondary observation — the chemistry-native gradient descent exhibits grokking-like delayed
generalization on parity-3.

### I4c. The spectrum, summarized

Across both tasks the audit spectrum has a clean internal structure, and it is about the *rule's*
power, not audit purity (every cell is 100% pure at its provenance):

| task | offline (CPU) | coupled (physics-local) | autocatalysis (co-located) |
|------|---------------|-------------------------|----------------------------|
| XOR | representable (+1.996) | **PASS** (+1.983) | BOUNDARY (≈0, err stays 1.0) |
| parity-3 | representable (+1.890, O10) | **PASS** (+1.935, at the ceiling) | BOUNDARY (err 1.1→2.0, BDF blow-up ~ep100) |

The two-phase contrastive rule — which the keystone proved computes the true gradient — learns both
tasks physics-locally; the simplest co-located three-factor rule learns neither (no hidden-layer
credit assignment). On parity-3 the autocatalysis run not only failed to learn (error *rose*) but its
un-aligned updates drove the net into a numerically pathological regime (a BDF integration failure ~ep
100) — a direct contrast with coupled-learning's gradient-aligned updates, which stay well-behaved and
converge. Learning survives at `physics-local` and fails at the simplest `co-located` point.

### I5. Reusable methodological notes (for the commons)

- **FD-through-BDF oracle scaling.** Using the finite-difference true gradient as the oracle on a
  stiff substrate costs O(n_weights × stiff-solve) per gradient; viable to ~tens of weights, then it
  becomes the bottleneck before the physics does. The headline run was offloaded to a 32-vCPU
  instance for this reason.
- **DE vs multi-seed on a gradient-flow substrate.** `differential_evolution` is a poor offline
  optimizer here: uniform sampling of the signed weight box visits extreme interaction energies where
  the replicator flow's BDF integration underflows. Multi-seed L-BFGS-B (random restarts from near
  zero, take best) with a failure-tolerant objective is the robust choice — it stays in well-behaved
  regions and still guards against a single-init local minimum.
- **Stiffness is the binding cost, and it scales with task hardness.** Relaxations are ~10–40 ms at
  small/moderate weights but grind for seconds — or fail the steady-state gate — at the large
  interaction energies that separating a hard task requires. A per-relaxation wall cap (Linux SIGALRM;
  scipy BDF is pure Python so the signal fires) + a hard `maxfun` cap make each fit bounded. XOR's
  offline ceiling finished in ~8 min; parity-3's *first* attempt (O6) hit the 2 h watchdog, but the
  binding limit there turned out to be a harness bug (next bullet), not the physics — once fixed, the
  parity-3 ceiling finished in ~20 min on the same 32 cores (O10).
- **A capped/loose-tol probe must be failure-tolerant *end to end*, and its horizon must match the
  substrate's slowest mode.** The ceiling search guarded its *in-fit* loss against a non-settling
  relaxation (return a penalty) but not the *post-fit* forward that scores the converged point — so one
  un-settleable seed crashed the entire study (and mis-surfaced as a bogus `Pool unavailable` when the
  worker exception propagated through `pool.map`). Two lessons: (1) every place a stiff solve can raise
  must degrade to a recorded failure, not just the inner loop; a broad `except` around a worker pool
  conflates "infrastructure failed" with "a task raised". (2) A loose-tolerance probe still needs a
  horizon long enough for the substrate's slow mode — `t_max` tuned on a fast task (XOR) silently
  under-served a slower one (parity-3). Raising the integration horizon is the right lever (BDF strides
  through steady regions, so it is ~free) and leaves the steadiness *gate* untouched — never loosen the
  residual tolerance to paper over a too-short horizon. (Validate the fix locally at reduced budget
  before re-spending on the cloud: a single crashed cloud run costs more than the local check.)
- **Learning-rule effective learning rate (η/β) is the sensitive knob.** The coupled-learning update
  is `(η/β)·contrast`; eff. lr ≳ several diverges into the weight clip (a would-be PASS reads as a
  negative-separation BOUNDARY). Eff. lr ≤ 1 with enough epochs reaches the ceiling. Report the
  effective lr, not η and β separately. (Cross-ref the commons lesson `nudge-strength-is-task-scaled`.)
- **Run the cheap part locally.** Only the offline *ceiling* needed the cloud; the learning rules
  (coupled / autocatalysis) are cheap enough to sweep locally. Splitting the headline run so the
  ceiling goes to AWS and the rule sweeps stay local would have found the η/β artifact before the
  first cloud run.
