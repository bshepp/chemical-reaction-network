# Chemical Reaction Network — compute + chemistry-native learning: findings

- Project: `chemical-reaction-network` (portfolio 05 of physical-learning-substrates)
- Substrate (primary): energy-based chemical net — a closed detailed-balanced CRN realized as an
  entropic (replicator) gradient flow on a free energy `F(x;w)`.
- Audit question, asked of every weight update: **who computes the update?**
- Status: implementation complete (12 tasks, M0–M4), all per-task reviews + a whole-branch review
  clean. The keystone (the thesis-carrying test) passes. XOR is a PASS at the physics-local point
  (coupled-learning learns it to the offline ceiling); autocatalysis is a BOUNDARY on XOR; parity-3
  hits the substrate's numerical limit (unresolved, documented). The offline ceiling was computed on
  AWS (c6i.8xlarge); the learning-rule cells locally. See O6–O8 / I4 / I4b.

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
same config did NOT finish: each of the 12 seeds runs ~maxfun evals and a large fraction hit the
per-relaxation wall cap (the parity-3 weight regime is stiff), so a single seed is ~1.5 h; the run
hit the 2 h watchdog still inside the parity-3 verdict-table ceiling. No parity-3 ceiling value was
obtained.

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

### O8. parity-3 numerical boundary (local)

Coupled-learning training on parity-3 (`hopfield_net(3,4)`, η=0.05, β=0.3) RAISED the steady-state
gate during training: `relax_ode: not steady (max|residual|=4.06e-05 > 1e-5)` — at the weights
parity-3 drives the net to, a relaxation does not converge to the residual tolerance within the
default horizon. A separate autocatalysis parity-3 / XOR run hit `BDF failed: required step size less
than spacing` at a stiff weight config. parity-3 thus sits at the substrate's practical numerical
limit at this width/tolerance; no parity-3 verdict was obtained.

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

### I4b. parity-3: a numerical boundary, not a clean verdict

parity-3 was NOT resolved. Two independent walls (O6, O8): the offline ceiling is intractable at this
config (each multi-seed fit ~1.5 h because the parity-3 weight regime is stiff), and coupled-learning
training itself trips the steady-state gate (a relaxation fails to converge within the horizon at the
weights parity-3 needs). On this substrate the canonical "parity wall" manifests not as a
representational-monotonicity limit (the CRN is nonlinear and signed, so that wall is escaped by
construction — see README) but as a **relaxation-stiffness / non-convergence limit**: simulating the
parity-3-scale dynamics reliably is itself the binding constraint. Per the escape hierarchy (spec
§11.1) this is where Rung 0 (energy net at this width/tolerance) blocks; the documented next moves are
to grow capacity / loosen the relaxation tolerance and horizon, or escape to the driven net (Rung 1).
This is recorded as a confidence-breaking event, not papered over.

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
  interaction energies that separating a hard task requires. XOR's offline ceiling finished in ~8 min;
  parity-3's did not finish in 2 h on 32 cores. A per-relaxation wall cap (Linux SIGALRM; scipy BDF is
  pure Python so the signal fires) + a hard `maxfun` cap make each fit bounded, which is what made the
  XOR ceiling tractable; parity-3 remained out of reach at this width/tolerance.
- **Learning-rule effective learning rate (η/β) is the sensitive knob.** The coupled-learning update
  is `(η/β)·contrast`; eff. lr ≳ several diverges into the weight clip (a would-be PASS reads as a
  negative-separation BOUNDARY). Eff. lr ≤ 1 with enough epochs reaches the ceiling. Report the
  effective lr, not η and β separately. (Cross-ref the commons lesson `nudge-strength-is-task-scaled`.)
- **Run the cheap part locally.** Only the offline *ceiling* needed the cloud; the learning rules
  (coupled / autocatalysis) are cheap enough to sweep locally. Splitting the headline run so the
  ceiling goes to AWS and the rule sweeps stay local would have found the η/β artifact before the
  first cloud run.
