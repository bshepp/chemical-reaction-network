# Chemical Reaction Network — computation & learning in concentration dynamics

Can a **mass-action chemical reaction network (CRN)** *compute* a task in its concentration
dynamics, and *learn* it by a **chemistry-native** rule — one where the network's own
products reshape its own reactions, rather than a CPU fitting rate constants offline?

This project is part of the [physical-learning-substrates](../README.md) portfolio. Its
throughline: a learning substrate where *the signal being processed is the same physical
event that reshapes the processor* — compute and weight-update **co-located**. The audit
question asked of every weight change is **"who computes the update?"** If a CPU optimizer
produces it, the substrate is a peripheral, not the learner.

CRNs are nonlinear (mass-action rate terms `∝ [A][B]`) and support signed state via dual-rail
encoding, so — unlike a passive resistor network — they **escape the parity monotonicity wall
by construction**. The genuine bet here is therefore not representability but **learnability**:
can a chemistry-native rule adapt the kinetics, with the update computed by the chemistry?

## The four-point "who computes the update?" spectrum

The same task and substrate, learned (or not) at four explicit points along the co-location axis:

| Rule | Error signal | Weight increment | Audit label |
|---|---|---|---|
| Offline optimizer (control) | CPU (global) | CPU sets rates | `offline` — the representability ceiling |
| Chemical coupled-learning | local flux contrast (two physical relaxations) | from local contrast | **physics-local** |
| Autocatalysis (chemical comparator) | chemical annihilation residual | autocatalytic, in-place | **co-located** (one-variable) |
| Autocatalysis (CPU reward) | CPU computes error | autocatalytic, in-place | half co-located |

## Tasks

- **XOR / parity-2** — the minimal nonlinear, non-monotone warm-up.
- **parity-3** — the portfolio-canonical "escape the wall" headline task.
- **smooth analog multiplication** (`y = x₁·x₂`) — the near-equilibrium probe for the
  coupled-learning gradient-alignment keystone.

## Pre-registered verdicts

- **PASS** — a chemistry-native rule learns the task (separation above the noise floor, near
  the offline ceiling) *and* the audit is physics-local / co-located.
- **BOUNDARY** — the offline optimizer separates the task (representable) but no chemical rule
  materially learns it: *representable, not locally learnable*.
- **FORECLOSE** — even the offline optimizer cannot realize the map within stoichiometric /
  stability limits: the binding constraint is documented.
- **AMBIGUOUS** — learns only under a transparently loosened bar (downgraded, never silently
  re-labelled PASS).

## Status

**Implementation complete** (12 tasks, M0–M4; built test-first, per-task and whole-branch reviewed).
Full test suite passes (35 tests).

**Headline results** (full account: [`docs/superpowers/findings/2026-06-18-crn-findings.md`](docs/superpowers/findings/2026-06-18-crn-findings.md)):

- **The thesis result (keystone):** on the gradient-flow energy substrate the chemistry-native
  coupled-learning update *is* the true gradient — alignment `rho → 1.000` as the nudge `β → 0`.
  Because the substrate is a genuine gradient flow, equilibrium propagation is rigorous, not heuristic.
- **Energy-vs-driven contrast:** the same recipe gives `rho = 1.000` on the energy net and `rho ≈ −0.076`
  on the *driven* mass-action net (not a gradient flow ⇒ EP is only a heuristic there).
- **XOR — a PASS at the physics-local point:** representable (offline ceiling separation `+1.996`) and
  *learned to the ceiling* by coupled-learning (`+1.983`, 100% physics-local). The simpler co-located
  autocatalysis does **not** learn it (BOUNDARY — no hidden-layer credit assignment).
- **parity-3 — also a PASS at the physics-local point (escapes the parity wall):** coupled-learning
  learns parity-3 at the smallest width tried (H=4), separation `+1.935`, error 0.003, 100%
  physics-local — with a striking grokking-like *delayed transition* (~200 flat epochs, then a sharp
  jump to the solution). It needed one ~free fix: raising the relaxation horizon (`t_max` 400→2000) so
  a slow mode settles below the steady-state gate. The independent offline ceiling (AWS) confirms
  representability at `+1.890`, **co-equal with the physics-local learner** — the chemistry learns
  parity-3 *to its representability ceiling* (the learner reaching separation is itself the constructive
  proof; the ceiling sharpens it from "separates" to "separates to the independently-confirmed bound").
- **The spectrum:** learning survives at `physics-local` (coupled-learning PASSes both tasks) and fails
  at the simplest `co-located` point (autocatalysis BOUNDARY on both) — a boundary set by the rule's
  credit-assignment power, not by audit purity (every cell is 100% pure at its provenance).

**Follow-on noise studies** (pre-registered; full account:
[`docs/superpowers/findings/2026-06-22-noise-studies.md`](docs/superpowers/findings/2026-06-22-noise-studies.md)) —
two studies probing the commons' open noise questions for 05, both returning *honestly-documented
confounds* rather than clean verdicts:

- **C — read-noise tax** (does the two-read contrastive update break under read noise in the training
  relaxations?): **AMBIGUOUS** as run (a convergence confound — holding the effective lr fixed across the
  β-sweep left the low-β baselines un-converged at fixed epochs), but the one converged slice (β=0.3)
  leans **EXCEPTION**: 05's chemical-EP update *tolerates* realistic read noise (independent noise
  degrades more than the common-mode control, but foreclosure needs ≈10× realistic) — *more* read-noise
  robust than the fully-co-located contrastive rule in `02`.
- **D — molecular stochasticity** (does finite copy number regularize?): exact Gillespie SSA on the
  driven net → **FLAT**, but the driven net can't separate XOR even offline (no operating point), so
  noise-as-resource is *untested, not answered* — the clean test (chemical-Langevin on the energy
  substrate) remains open. The SSA machinery is validated and reusable.

Design record (historical): [spec](docs/superpowers/specs/2026-06-18-chemical-reaction-network-design.md)
· [plan](docs/superpowers/plans/2026-06-18-chemical-reaction-network.md) · risk register: spec §11.
Noise-study design: [spec](docs/superpowers/specs/2026-06-22-noise-studies-chemical-ep-design.md) ·
[plan](docs/superpowers/plans/2026-06-22-noise-studies.md).

## Layout

| Module | Responsibility |
|---|---|
| `solver.py` | the `relax_ode` seam over `scipy.solve_ivp(BDF)` with a steady-state residual gate (both substrates relax through it) |
| `energy.py` | **primary substrate** — energy-based net as a replicator gradient flow on a free energy; `hopfield_net` builder |
| `crn.py` | general mass-action CRN model, RHS, analytic Jacobian, conservation laws, dual-rail encoding (backs the driven net) |
| `tasks.py` | XOR / parity-3 / smooth-regression datasets, two-sided separation/error metrics, verdict logic |
| `audit.py` | the provenance log ("who computes the update?") + purity assertions; now also records the portfolio **two-axis** grid (gradient-source × write-mechanism) + `is_physical` |
| `baselines.py` | offline-optimizer ceiling; finite-difference true-gradient oracle; alignment stats |
| `coupled_learning.py` | the two-phase chemical coupled-learning rule (the heart) |
| `autocatalysis.py` | reward-modulated autocatalysis (the dual-role bracket; chemical comparator / CPU reward) |
| `experiment.py` | driver — per-(task × rule) verdict table + JSON |
| `driven.py` | the driven mass-action comparison net (spec §11.1 Rung 1) |
| `headline_study.py`, `infra/` | the compute-heavy headline run (robust multi-seed ceiling) + its AWS launcher (`--ceiling`, `--noise`) |
| `noise_read.py`, `gillespie.py`, `noise_intrinsic.py` | the pre-registered noise studies — read-noise hook + parallel sweep + `classify_c` (C); exact Gillespie SSA + driven Ω-sweep + `classify_d` (D) |

## Running

```bash
pip install -r requirements.txt
python -m pytest -q          # full test suite (the offline-ceiling tests are slow — minutes)
python experiment.py         # the per-(task × rule) verdict table + experiment_results.json
```

## Method & conventions

Compute/simulation first; **foreclosure is a valid, cheap outcome**; observation is kept
separate from interpretation in findings docs; every learning result states *who computed the
update*. House code pattern: small focused modules, functions return numbers, each runnable
module has a `main()` that prints a table and dumps JSON, one pytest module per source module.

## Reuse & attribution

Self-contained. The `scipy.solve_ivp(BDF)` stiff-relaxation idiom is **ported (copied + adapted,
with provenance headers)** from `self-assembly/npp_cell2.py`; the two-sided `separation` /
`verdict` idioms from `self-assembly/stage1_network.py`. Nothing is imported across repos.

## Key references

- Soloveichik, Cook, Winfree, Bruck, *Computation with finite stochastic CRNs*, Nat. Comput. 2008 (CRN computation; dual-rail).
- Qian & Winfree, *Scaling up digital circuit computation with DNA strand displacement*, Science 2011.
- Vasić, Chalk, Khurshid, Soloveichik, *Deep Molecular Programming* / CRN++, ICML 2020.
- Stern, Hexner, Rocks, Liu, *Supervised learning in physical networks*, PRX 2021 (coupled learning).
- Scellier & Bengio, *Equilibrium Propagation*, Front. Comput. Neurosci. 2017.

## License

Apache License 2.0. See [LICENSE](LICENSE). Copyright 2026 Brian Sheppard.
