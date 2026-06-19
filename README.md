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

Design and implementation plan are written; implementation is pending.

- Design spec: [`docs/superpowers/specs/2026-06-18-chemical-reaction-network-design.md`](docs/superpowers/specs/2026-06-18-chemical-reaction-network-design.md)
- Implementation plan: [`docs/superpowers/plans/2026-06-18-chemical-reaction-network.md`](docs/superpowers/plans/2026-06-18-chemical-reaction-network.md)
- Risk register & diagnostic probes: spec §11.

## Planned layout

| Module | Responsibility |
|---|---|
| `crn.py` | mass-action CRN model, RHS, analytic Jacobian, conservation laws, dual-rail encoding, chemical-MLP builder |
| `solver.py` | the `relax` seam over `scipy.solve_ivp(BDF)` with a steady-state residual gate |
| `tasks.py` | XOR / parity-3 / smooth-regression datasets, separation/error metrics, verdict logic |
| `audit.py` | the provenance log ("who computes the update?") |
| `baselines.py` | offline-optimizer ceiling; steady-state adjoint gradient + finite-difference cross-check; alignment stats |
| `coupled_learning.py` | the two-phase chemical coupled-learning rule (the heart) |
| `autocatalysis.py` | reward-modulated autocatalysis (the dual-role bracket) |
| `experiment.py` | driver — per-(task × rule) verdict table + JSON |

## Running (once implemented)

```bash
pip install -r requirements.txt
python -m pytest -q          # full test suite
python experiment.py         # reproduce the verdict table + experiment_results.json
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
