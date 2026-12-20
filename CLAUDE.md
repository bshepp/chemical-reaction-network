# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A simulation study (portfolio project 05 of `physical-learning-substrates`) asking whether a
**mass-action chemical reaction network can both *compute* a task in its concentration dynamics and
*learn* it by a chemistry-native rule** — one where the network's own products reshape its own
reactions, rather than a CPU fitting rate constants offline. The portfolio throughline: a substrate
where the signal being processed is the same physical event that reshapes the processor (compute and
weight-update *co-located*). Every learning result must answer one audit question: **"who computes
the update?"**

The deliverable is a **four-point audit spectrum** — the *same* task and substrate, learned (or not)
at explicit points along the co-location axis: `offline` (CPU ceiling) → `physics-local`
(coupled-learning) → `co-located` (autocatalysis w/ chemical comparator) → `half-co-located`
(autocatalysis w/ CPU reward). Verdicts are pre-registered: **PASS / BOUNDARY / AMBIGUOUS /
FORECLOSE**, reported per (task × rule).

**Status: implementation complete (M0–M4, merged to `main`).** All 12 plan tasks are built (TDD,
per-task + whole-branch reviewed); the full suite passes. The keystone passes — EP is rigorous on the
energy substrate (`rho → 1.000`). **Both XOR and parity-3 are a PASS at the physics-local point:**
coupled-learning learns XOR to the offline ceiling (`+1.996` → `+1.983`) and learns **parity-3**
(sep `+1.935`, err 0.003, at H=4, with a grokking-like delayed transition), both 100% physics-local —
the chemistry escapes the parity wall at the learnability level. Both offline ceilings are now measured
on AWS: XOR `+1.996`, **parity-3 `+1.890` (REPRESENTABLE)** — co-equal with the physics-local learner,
i.e. the chemistry learns parity-3 *to its representability ceiling* (findings O10). **Autocatalysis is
a BOUNDARY** on both (no hidden-layer credit assignment). parity-3 needed one ~free fix: `solver.py`
`relax_ode` default `t_max` 400→2000 (a slow relaxation mode at a marginal transient; the rigorous
residual gate is unchanged) — and the parity-3 *ceiling* needed the matching fix in `headline_study.py`
(`CEIL_TMAX` 60→2000 + failure-tolerant post-fit forwards; findings O10). Read
`docs/superpowers/findings/2026-06-18-crn-findings.md` (and `...-keystone-alignment.md`) before further
work; the offline ceiling runs on AWS (`headline_study.py` + `infra/`, `--ceiling` for the targeted
parity-3-only run, see auto-memory `aws-compute-path`) but the cheap learning rules run locally. The
plan/spec below are the historical design record.

**Follow-on noise studies (merged to `main`):** two pre-registered studies (TDD, per-task + whole-branch
reviewed), both *honestly-documented confounds*, not forced PASSes. **C — read-noise tax** (`noise_read.py`,
parallel sweep, `--noise` AWS run): AMBIGUOUS as run (a convergence confound — holding eff-lr fixed left
low-β baselines un-converged at fixed epochs), but the converged β=0.3 slice leans **EXCEPTION** — 05's
chemical EP *tolerates* realistic read noise (more robust than `02`'s contrastive wall). **D — molecular
stochasticity** (`gillespie.py` exact Gillespie SSA + `noise_intrinsic.py`): FLAT, but R10 fired — the
driven net can't separate XOR offline (no operating point), so noise-as-resource is *untested*; the clean
test (chemical-Langevin on the *energy* substrate) stays open. Design:
`docs/superpowers/specs/2026-06-22-noise-studies-chemical-ep-design.md`; findings:
`docs/superpowers/findings/2026-06-22-noise-studies.md`. **NB:** pytest in this environment needs
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (a stray *global* hydra pytest plugin otherwise crashes collection;
this repo needs only numpy/scipy/pytest).

## Commands

```bash
pip install -r requirements.txt          # numpy, scipy, pytest only — no jax/torch/autograd

python -m pytest -q                       # full suite (tests/ import flat root modules via conftest.py)
python -m pytest tests/test_energy.py -q  # one module
python -m pytest tests/test_coupled_learning.py::test_keystone_ep_equals_true_gradient_as_beta_shrinks -q  # one test

python experiment.py                      # driver: prints the per-(task×rule) verdict table, writes experiment_results.json
```

`conftest.py` puts the repo root on `sys.path`, so tests import the flat modules directly
(`from energy import ...`). There is no `src/` layout and no package install step.

## Source of truth: spec + plan

Two documents define everything; read them before non-trivial work. **The plan is authoritative for
implementation** — it is the energy-based-primary revision and contains full TDD steps (failing test
→ run → minimal impl → run → commit) with the actual code for every module.

- Spec: `docs/superpowers/specs/2026-06-18-chemical-reaction-network-design.md`
- Plan: `docs/superpowers/plans/2026-06-18-chemical-reaction-network.md`

Note: the spec header carries a stale "re-sync the plan" warning; the plan as written already reflects
the energy-based primary, so follow the plan as-is. One intentional deviation documented in the plan's
self-review: the true-gradient oracle is **finite-difference** (`fd_gradient`), not the spec's
steady-state adjoint — the nets are small enough that FD is the robust oracle and the EP rule is the
fast gradient.

## Architecture (the big picture across files)

The system is built around **two substrates behind one relaxation seam**, three learning rules, and a
verdict driver. Implementation proceeds in milestones M0→M4.

**The relax seam** (`solver.py`): `relax_ode(rhs, x0, clamp, jac=None)` wraps
`scipy.integrate.solve_ivp(method="BDF")` (ported from `self-assembly/npp_cell2.py`). `clamp` holds
indices fixed (chemostat / boundary). A **steady-state residual gate** *raises* rather than return a
non-steady state — this is a runtime guard against silently-wrong fluxes/gradients, not just a test.
Both substrates relax through this one function.

**Primary substrate — energy-based / chemical Hopfield net** (`energy.py`, milestone M0): a *closed,
detailed-balanced* CRN realized as an **entropic (replicator) gradient flow**
`dx_i/dt = -x_i·(μ_i − μ̄_group)` on a free energy `F(x;w) = Σ x_i(ln(x_i/x*_i)−1) + ½ Σ w_ab·x_a·x_b`.
Logical units are dual-rail conserved-mass groups (value = `[v⁺]−[v⁻]`); weights are **interaction
energies `w`** (signed, clipped `[−W_MAX, +W_MAX]`). Inputs are *conserved totals* (initial amounts,
not sustained drive). Because it's a genuine gradient flow, the local update is the co-activity
contrast `Δw ∝ Δ⟨value_i·value_j⟩` and equilibrium propagation is **rigorous** — this is the whole
reason for the construction. `hopfield_net(n_in, n_hidden)` builds the feedforward topology; a bias
unit clamped to value +1 supplies thresholds; with `w=0` every free unit relaxes to value 0 (the
"null anchor").

**Comparison substrate — driven mass-action net** (`driven.py`, milestone M4): the original
construction — clamped chemostat inputs, catalytic weighted sums, annihilation nonlinearity, weights
are **rate constants** (non-negative, clipped `[P_MIN, P_MAX]`). Driven ⇒ *not* a gradient flow ⇒ EP
is only a **heuristic** here; its gradient alignment is *measured across a drive sweep* (a finding),
not asserted. Backed by the general engine in `crn.py` (`Reaction`/`CRN`, `mass_action_rhs`,
`mass_action_jac`, `conservation_laws`, dual-rail `encode_value`/`decode_rail`).

**The three rules** (all drive the *same* net, write through the *same* clipped parameter channel):
- `baselines.py` — offline-optimizer ceiling (`scipy.optimize`, audit `offline`); `fd_gradient` (the
  keystone oracle); `gradient_alignment` (sign_match/rho/cosine).
- `coupled_learning.py` (**the heart**, M1) — two-phase EP: `free_phase` then `nudged_phase` (weak
  conjugate force `β·(value−target)` on the output), update from the local co-activity contrast.
  Audit `physics-local`.
- `autocatalysis.py` (M2) — three-factor Hebbian `Δw ∝ reward·⟨value·value⟩`. Reward via a **chemical
  comparator** (annihilate output against target; residual *is* the error → audit `co-located`) or via
  CPU (audit `half-co-located`).

**The keystone** (`test_coupled_learning.py`, Task 9): the EP update must converge to the negative
true gradient (`fd_gradient`) as nudge `β→0`. **On the energy substrate this is a HARD correctness
test** — EP is rigorous on a gradient flow, so failure implicates a bug or numerics, *not* the
physics; fix it, don't loosen. This single test carries the thesis.

**The audit hook** (`audit.py`): `AuditLog.record(provenance)` tags every weight update at its source;
`.assert_pure(...)` makes "who computes the update?" a mechanically-checked fact. Headline runs assert
purity (coupled-learning = 100% `physics-local`; chemical-comparator autocatalysis = 100%
`co-located`).

**The driver** (`experiment.py`, M3): runs every rule × task, compares to the offline ceiling,
measures alignment, emits the per-(task×rule) `verdict()` table + JSON.

**Tasks & metrics** (`tasks.py`): XOR/parity-2 (warm-up), **parity-3** (the headline "escape the
parity wall" task), smooth `y=x₁·x₂` regression (cleanest alignment probe). Two-sided `separation`
and `verdict` idioms ported from `self-assembly/stage1_network.py`.

### The escape hierarchy (why no single module is load-bearing)

The plan builds **Rung 0** (energy-based net, M0–M3). If a rung *blocks*, escape down an ordered
hierarchy (spec §11.1): Rung 0 (energy net) → grow capacity / strict-mass-action variant → Rung 1
(driven net, M4) → Rung 2 (`node_perturbation.py`, model-free — **built only if reached**, not up
front) → Rung 3 (compiled chemical gradient descent or a clean documented FORECLOSE). A
representability gate runs *first* (offline-fit parity-3 before any learning rule); if even the
offline optimizer can't separate it, that's a representational FORECLOSE — a valid, cheap result.

## Conventions specific to this project

- **TDD, one test module per source module.** Execute the plan task-by-task; each task is a complete
  red→green→commit cycle with the code already written in the plan. Use the
  `superpowers:subagent-driven-development` or `executing-plans` skill.
- **Machinery vs measurement.** Machinery tasks (Tasks 1–8, 10) and the energy-substrate keystone
  (Task 9) have *hard* pass/fail tests — a failure is a real bug, fix it. The verdict task (11) and
  the driven-net keystone (12) are *measurements* — a sub-threshold result is a documented finding
  (AMBIGUOUS/BOUNDARY/FORECLOSE), not a test failure.
- **Never silently loosen a threshold or fudge a quantity to manufacture a PASS.** Loosening must be
  incremental, documented, and *downgrades* the verdict to AMBIGUOUS (spec §3.1 contingency).
- **Sign-via-test:** `fd_gradient` is the source of truth for any `±` convention; fix analytic signs
  to match FD, never the reverse.
- **Parameter bounds, clipped every step:** energy weights `w` signed `[−W_MAX=8, +W_MAX=8]`; driven /
  autocatalysis rates non-negative `[P_MIN=1e-4, P_MAX=50]`. A diverging integration is flagged and
  recorded, never silently dropped.
- **Reduction:** loss, error, FD gradient, and the coupled-learning contrast are all full-batch means
  over patterns, so the local update and the true gradient are directly comparable.
- **Port, don't import.** This repo is standalone. It only *reads* `F:\science-projects\physical-learning-substrates\co-located-ionic-computing`
  (read-only) and ports the few idioms it needs (the `solve_ivp` BDF idiom into `solver.py`; the
  `separation`/`verdict` idioms into `tasks.py`) with provenance headers. It writes nothing into sibling
  projects `01`–`04` (concurrent sessions); the one outward path is an upward contribution to
  `00-shared-harness` via the promotion-branch handoff (see "The commons"), never by editing its `master`.
- **House code pattern:** small focused flat modules; functions return numbers; each runnable module
  has a `main()` that prints a table and dumps JSON.
- **Findings docs** (`docs/superpowers/findings/`): keep an **Observed** section strictly separate from
  an **Interpretation** section.
- **Commits:** commit/push only when the user asks. Every commit message ends with
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
- **Publishing is gated.** Creating/pushing a GitHub remote is an outward-facing publish action —
  confirm name, visibility, and topics with the user first (spec §10).

## The commons — read at session start

`00` (`../00-shared-harness/`, repo `physical-learning-commons`) is the portfolio's shared **commons**:
it harvests cross-project lessons and advertises what each project should adopt. **Two directions:**
*down*, `00` advertises (it publishes `BULLETIN.md` and you port what's recommended — a pull model; the one
thing it writes into this repo is this pointer); *up*, you contribute reusable work to the commons via the
**promotion-branch handoff** below (the old "never touch `00`" rule is lifted for this).

**At session start, read:**
- `../00-shared-harness/BULLETIN.md` — what's newly available + the **Recommended adoptions** (find this
  project's entry; it may still record an earlier phase — this project is now **implementation-complete**,
  keystone PASS, XOR PASS, parity-3 a documented numerical boundary).
- `../00-shared-harness/synthesis/glossary.md` — shared vocabulary; use these terms.

**Check when relevant:** `../00-shared-harness/synthesis/verdict-registry.md` (portfolio scoreboard),
`lessons-ledger.md` (esp. `benchmark-adequacy-gate`, `nudge-strength-is-task-scaled` — directly relevant:
the EP rule's effective lr `η/β` was the sensitive knob here, findings §O7), and `hardware-paths.md`
(this project's FD-through-BDF ceiling is the reason it needed AWS — findings §I5).

**Contribute up (promotion-branch handoff):** with a reusable module or harvest-ready finding, stage it in
`../00-shared-harness/` on a branch `promote/05-<topic>` with a root `PROMOTION-05.md` handoff (generalize
code into the `commons/` stubs with attribution, or add lessons to `synthesis/`; flag provisional spots
`# RECONCILE(00-agent): …`). **Keep it local — don't push, don't touch `00`'s `master` or `BULLETIN.md`.**
The 00 agent reviews → merges (`--no-ff`) → advertises → deletes the branch. This project's harvest-ready
findings: `docs/superpowers/findings/2026-06-18-crn-findings.md` (energy-vs-driven EP rigor;
stiffness-is-the-cost; η/β sensitivity; run-the-cheap-part-locally) and `...-keystone-alignment.md`.
