# Finding: Keystone — the EP update equals the true gradient on the energy substrate

- Date: 2026-06-18
- Task: 9 (KEYSTONE, spec §5.2 — hard correctness test)
- Substrate: energy-based / chemical Hopfield net (gradient-flow, `energy.py`)
- Rule: chemical coupled-learning / equilibrium propagation (`coupled_learning.local_update`)
- Oracle: finite-difference true gradient (`baselines.fd_gradient`) — the source of truth for sign
- Status: PASS (keystone passes with brief thresholds un-loosened)

This doc records the measured alignment between the local co-activity contrast EP update and the
negative finite-difference true gradient, as a function of nudge strength β, on two tasks. The EP
update is `dw = (eta/beta)·mean_p[coactivity_free − coactivity_nudged]` with `eta = 1.0`.

---

## Observed

All numbers are alignment of `local_update(net, w, lay, X, y, beta, eta=1.0)` against
`neg_grad = −fd_gradient(net, w, lay, X, y)`, via `gradient_alignment` (`rho` = Pearson correlation
across the weight vector, `sign_match` = fraction of weights with matching sign, `cosine` = cosine
similarity). Setups are deterministic (`seed=0`), `w = w0 + 0.2`.

### Sign correction (FD-justified)

A sign flip was needed. The contrast was accumulated as `(coactivity_nudged − coactivity_free)`
(Task 8). On the FIRST run of the keystone this produced perfect **anti-alignment** to the true
gradient at every β:

REGRESSION — `hopfield_net(2, 4, seed=0)`, `regression_data(4, seed=0)` — BEFORE fix:

| β    | rho     | sign_match | cosine  |
|------|---------|------------|---------|
| 0.3  | −0.9966 | 0.000      | −0.9959 |
| 0.1  | −0.9994 | 0.000      | −0.9992 |
| 0.03 | −0.9999 | 0.000      | −0.9999 |
| 0.02 | −1.0000 | 0.000      | −1.0000 |

`|rho| → 1.0000` as β shrinks: the magnitude was already correct and converging; only the overall
sign was inverted. Per the pre-registered Task 8 sign-note ("if Task 9 sign-match is ~0, flip the
contrast sign — FD is the truth"), the accumulation was changed from `(cn − cf)` to `(cf − cn)` in
`coupled_learning.local_update`. The two pre-existing coupled-learning tests
(`test_nudge_moves_output_toward_target`, `test_training_runs_and_is_physics_local`) still pass after
the flip (neither asserts loss-direction).

### Regression task (the keystone) — AFTER fix

`hopfield_net(2, 4, seed=0)`, `regression_data(4, seed=0)`, `w = w0 + 0.2`.

| β    | rho     | sign_match | cosine  |
|------|---------|------------|---------|
| 0.3  | +0.9966 | 1.000      | +0.9959 |
| 0.1  | +0.9994 | 1.000      | +0.9992 |
| 0.03 | +0.9999 | 1.000      | +0.9999 |
| 0.02 | +1.0000 | 1.000      | +1.0000 |

Keystone hard assertions at β = 0.02: `sign_match = 1.000 ≥ 0.9`, `rho = 1.0000 ≥ 0.85`. Pass.
`rho` is monotone non-decreasing as β shrinks.

### Parity-3 task — AFTER fix

`hopfield_net(3, 4, seed=0)`, `parity_data(3)` (8 patterns, ±1 targets), `w = w0 + 0.2`.

| β    | rho     | sign_match | cosine  |
|------|---------|------------|---------|
| 0.3  | +0.9533 | 1.000      | +0.9650 |
| 0.1  | +0.9912 | 1.000      | +0.9936 |
| 0.03 | +0.9990 | 1.000      | +0.9993 |
| 0.02 | +0.9996 | 1.000      | +0.9997 |

Parity-3 ran without incident (no NaN / non-finite, no divergence). `sign_match = 1.000` at every β;
`rho` is monotone increasing toward 1 as β shrinks, with a visibly larger residual at large β
(0.9533 at β = 0.3) than the regression task.

---

## Interpretation

The energy-based net is a genuine gradient flow on `F(x; w)`, so equilibrium propagation is
rigorous: the two-phase co-activity contrast is the equilibrium-propagation estimator of `−∇_w L`,
exact in the limit `β → 0`. The data confirm this. On both tasks `rho → 1` and `cosine → 1`
monotonically as β shrinks, and `sign_match = 1.000` throughout once the sign is correct. This is the
result the whole energy-substrate construction exists to produce, and it carries the project thesis:
on this substrate the *chemistry-native local update IS the true gradient*, not merely correlated
with it.

The required sign flip was a sign convention bug, not a physics result. The pre-fix anti-alignment
was perfect (`rho = −1.0000`, `|cosine| = 1`), which is the diagnostic signature of an overall sign
inversion rather than a structural error: every weight component had the right magnitude and the
wrong sign. FD is the agreed source of truth for the `±` convention (project convention
"sign-via-test"), so the analytic contrast sign was corrected to match FD — never the reverse. After
the flip the alignment is perfect-to-correct without any threshold loosening or tolerance change.

The residual β-dependence is the expected O(β) truncation of the EP estimator: the contrast equals
`−∇L + O(β)`, so finite β leaves a small bias that vanishes as β → 0. This residual is larger on
parity-3 (rho 0.9533 at β = 0.3) than on the smooth regression task (rho 0.9966 at β = 0.3),
consistent with parity-3's sharper, more nonlinear loss landscape giving larger higher-order terms at
a given nudge; but on both tasks the bias shrinks monotonically and the β = 0.02 alignment is
essentially exact. No evidence of a numerics floor (relaxation tolerance, finite-difference step) was
seen — alignment kept improving as β shrank rather than saturating below 1, so the BDF relaxation and
the `fd_gradient` step (eps = 1e-5) are both fine for this regime.

This is the energy-substrate counterpart that Task 12 (driven net) will be measured against: there,
EP is only a heuristic (not a gradient flow), so its alignment is a *finding* to be reported across a
drive sweep, not a hard test. The contrast established here — rigorous on the gradient flow — is what
makes that comparison meaningful.
