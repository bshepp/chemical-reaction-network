# Chemical Reaction Network (compute + chemistry-native learning) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a *chemical energy-based model* (a closed, detailed-balanced CRN realized as an entropic gradient flow) that computes XOR/parity-3 in its equilibrium concentrations, and test whether the chemistry-native coupled-learning rule (`Δw ∝ Δ⟨value·value⟩`) and reward-modulated autocatalysis adapt it — auditing "who computes the update?" against an offline-optimizer ceiling. The driven mass-action net is retained as a comparison.

**Architecture:** The **primary substrate (§2.3 of the spec)** is a chemical Boltzmann/Hopfield network: dual-rail *units* are conserved-mass groups; an **entropic (replicator) gradient flow** `dx_i/dt = -x_i(μ_i − μ̄_group)` on a free energy `F(x;w)` relaxes (via `scipy.solve_ivp(BDF)`) to the constrained free-energy minimum. Because the flow is a genuine gradient flow, equilibrium propagation is **rigorous** and the local update is the co-activity contrast `Δw ∝ Δ⟨value_i·value_j⟩`. A general mass-action engine (`crn.py`) backs the **driven comparison net** (Milestone 4). Three rules across the audit spectrum (offline ceiling, coupled-learning, autocatalysis) feed an `experiment.py` verdict table.

**Tech Stack:** Python 3, numpy, scipy, pytest. No deep-learning frameworks; the true gradient is finite-difference through the relaxed equilibrium (the keystone oracle), and the EP rule is validated against it.

## Global Constraints

- **Stack:** numpy + scipy + pytest only. No jax/torch/autograd.
- **Layout:** flat modules at repo root; tests in `tests/`; a root `conftest.py` (already created) puts the repo root on `sys.path`.
- **House code pattern:** small focused modules; functions return numbers; each runnable module exposes a `main()` that prints a table and dumps JSON; one pytest module per source module.
- **Parameter bounds:** energy-based **interaction weights `w`** are bounded *signed* `[−W_MAX, +W_MAX]` (default `W_MAX = 8.0`); driven-net / autocatalysis **rate constants / catalyst concentrations** are *non-negative*, clipped to `[P_MIN, P_MAX]` (`P_MIN=1e-4`, `P_MAX=50.0`). Clip every step.
- **Reduction convention:** loss, error, FD gradient, and the coupled-learning contrast are all averaged over patterns (full-batch mean).
- **Audit discipline:** every weight update is tagged `offline` / `physics-local` / `co-located` / `half-co-located`. The headline coupled-learning run asserts 100% `physics-local`; the chemical-comparator autocatalysis run asserts 100% `co-located`.
- **Machinery vs measurement (read this).** **Machinery tasks** (Tasks 1–8, 10) have hard pass/fail tests — a failing test is a real bug, fix it. On the **energy-based substrate the keystone (Task 9) is also a hard correctness test** (EP is rigorous on a gradient flow, so `Δw → −∇L` *must* hold to tolerance; a failure is a bug or a numerics problem, per spec §5.2). The **verdict task** (Task 11) and the **driven-net keystone (Task 12)** are *measurements*: a sub-threshold scientific result is a documented finding (AMBIGUOUS/BOUNDARY/FORECLOSE), not a task failure. **Never fudge a quantity or relax a threshold silently to manufacture a PASS** (spec §3.1 contingency: loosening is incremental, documented, and downgrades the verdict).
- **Sign-via-test discipline:** the **finite-difference gradient is the source of truth** for any `±` convention; fix analytic signs to match FD, never the reverse.
- **Escape hierarchy (spec §11.1):** this plan builds **Rung 0** (energy-based, M0–M3). The **driven comparison is Rung 1** (M4). `node_perturbation.py` (Rung 2) is built **only if** the keystone cannot be made to hold on either substrate — not up front.
- **Commits:** every commit message ends with `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
- **Repo prerequisite:** the skeleton (`.gitignore`, `requirements.txt`, `conftest.py`, `tests/`, `README.md`) already exists.

---

## File structure

| File | Responsibility | Milestone |
|---|---|---|
| `solver.py` | generic `relax_ode(rhs, x0, clamp, jac=None)` over `solve_ivp(BDF)` + steady-state gate (used by both substrates) | M0 |
| `crn.py` | general mass-action model: `Reaction`/`CRN`, `stoich_matrix`, `mass_action_rhs`, `mass_action_jac`, `conservation_laws`, dual-rail `encode_value`/`decode_rail` | M0 (backs M4) |
| `energy.py` | the energy-based substrate: `EnergyNet`, `free_energy`, `chem_potential`, `coactivity ⟨value·value⟩`, `energy_rhs` (replicator flow), `relax_energy`, `hopfield_net` builder + `ELayout`, `input_clamp` | **M0 (primary)** |
| `tasks.py` | `xor_data`, `parity_data`, `regression_data`; `separation`; `task_error`; `verdict` | M0 |
| `audit.py` | provenance constants; `AuditLog` + purity assertions | M0 |
| `baselines.py` | `forward_outputs`, `loss`, `fd_gradient` (over `w`), `gradient_alignment`, `offline_fit` (ceiling / representability gate) | M0 |
| `coupled_learning.py` | `free_phase`, `nudged_phase`, `local_update` (co-activity contrast), `train` | M1 |
| `autocatalysis.py` | `chemical_error`, `cpu_error`, `hebbian_update`, `train` (both audit variants) | M2 |
| `experiment.py` | driver — per-(task × rule) verdict table + JSON | M3 |
| `driven.py` | the driven mass-action comparison net: `chemical_mlp` builder + flux-contrast `train` | M4 (comparison) |
| `node_perturbation.py` | model-free local rule — **contingency only** (spec §11.1 Rung 2) | conditional |

---

## Milestone 0 — energy-based substrate & representability gate (Tasks 1–8)

*Build the gradient-flow chemical energy-based model and the offline ceiling. Gating question (spec §11.1 Rung 0 / §11.3): can the offline optimizer separate parity-3 on this substrate? If not → grow capacity, else escape to M4.*

---

### Task 1: Generic ODE relax seam (`solver.py`)

**Files:**
- Create: `solver.py`
- Test: `tests/test_solver.py`

**Interfaces:**
- Produces: `relax_ode(rhs, x0, clamp, jac=None, t_max=400.0, rtol=1e-8, atol=1e-11, residual_tol=1e-5) -> x_ss`. `rhs(t,x)->(n,)`; `clamp` is `{index: value}` (held fixed: value reset + derivative zeroed each step); raises `RuntimeError` if BDF fails or the free-species residual exceeds `residual_tol`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_solver.py
import numpy as np
import pytest
from solver import relax_ode


def test_linear_decay_to_zero():
    # dx/dt = -x relaxes to 0
    x = relax_ode(lambda t, y: -y, np.array([3.0, 1.0]), clamp={})
    assert x == pytest.approx([0.0, 0.0], abs=1e-6)


def test_clamp_holds_and_others_relax():
    # dx0/dt clamped at 2.0; dx1/dt = x0 - x1 -> relaxes to x1 = 2.0
    def rhs(t, y):
        return np.array([0.0, y[0] - y[1]])
    x = relax_ode(rhs, np.array([2.0, 0.0]), clamp={0: 2.0})
    assert x[0] == pytest.approx(2.0)
    assert x[1] == pytest.approx(2.0, abs=1e-5)


def test_residual_gate_raises_on_nonsteady():
    # dx/dt = 1 never reaches steady state -> gate must raise
    with pytest.raises(RuntimeError):
        relax_ode(lambda t, y: np.ones_like(y), np.array([0.0]), clamp={}, t_max=5.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_solver.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'solver'`.

- [ ] **Step 3: Write minimal implementation**

```python
# solver.py
"""Generic stiff relaxation seam over scipy.integrate.solve_ivp(method='BDF'). Ported idiom
from self-assembly/npp_cell2.py (relax2: BDF for multi-timescale stiff relaxation). Clamped
indices are held fixed (chemostat / boundary condition): value reset and derivative zeroed
each evaluation. A steady-state residual gate refuses to return a non-steady state. Both the
energy-based gradient flow (energy.py) and the mass-action net (crn.py) relax through here."""
import numpy as np
from scipy.integrate import solve_ivp


def relax_ode(rhs, x0, clamp, jac=None, t_max=400.0, rtol=1e-8, atol=1e-11, residual_tol=1e-5):
    x0 = np.asarray(x0, float).copy()
    clamped = np.array(sorted(clamp), int) if clamp else np.array([], int)
    for i, v in clamp.items():
        x0[i] = v

    def f(t, x):
        xx = x.copy()
        for i, v in clamp.items():
            xx[i] = v
        d = rhs(t, xx)
        if clamped.size:
            d = np.asarray(d, float).copy()
            d[clamped] = 0.0
        return d

    kw = {}
    if jac is not None:
        def jf(t, x):
            xx = x.copy()
            for i, v in clamp.items():
                xx[i] = v
            J = np.asarray(jac(t, xx), float).copy()
            if clamped.size:
                J[clamped, :] = 0.0
            return J
        kw["jac"] = jf

    sol = solve_ivp(f, (0.0, t_max), x0, method="BDF", rtol=rtol, atol=atol, t_eval=[t_max], **kw)
    if not sol.success:
        raise RuntimeError(f"relax_ode: BDF failed: {sol.message}")
    xs = sol.y[:, -1]
    for i, v in clamp.items():
        xs[i] = v
    res = f(0.0, xs)
    m = float(np.max(np.abs(res))) if np.size(res) else 0.0
    if m > residual_tol:
        raise RuntimeError(f"relax_ode: not steady (max|residual|={m:.2e}); raise t_max")
    return xs
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_solver.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add solver.py tests/test_solver.py
git commit -m "$(cat <<'EOF'
feat: generic ODE relax seam over BDF with steady-state gate

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: General mass-action CRN model (`crn.py`)

**Files:**
- Create: `crn.py`
- Test: `tests/test_crn.py`

**Interfaces:**
- Produces: `Reaction(reactants, products, k_index)` (tuples of `(species_index, coeff)`); `CRN(n_species, reactions, n_rates)`; `stoich_matrix(crn)`; `mass_action_rates(crn, x, k)`; `mass_action_rhs(crn, k) -> f(t,x)`; `mass_action_jac(crn, k) -> J(t,x)`; `conservation_laws(crn)`; `encode_value(v, scale=1.0) -> (plus, minus)`; `decode_rail(x, p, m) -> float`; `reaction_fluxes(crn, x, k)` (alias of `mass_action_rates`, named for the learning rules). *(This module backs the M4 driven comparison; the energy-based primary uses `energy.py`.)*

- [ ] **Step 1: Write the failing test**

```python
# tests/test_crn.py
import numpy as np
import pytest
from crn import (Reaction, CRN, stoich_matrix, mass_action_rates, mass_action_rhs,
                 mass_action_jac, conservation_laws, encode_value, decode_rail)


def _AB():
    rxns = [Reaction(((0, 1),), ((1, 1),), 0), Reaction(((1, 1),), ((0, 1),), 1)]
    return CRN(2, rxns, 2)


def test_stoich_matrix():
    assert stoich_matrix(_AB()).tolist() == [[-1, 1], [1, -1]]


def test_rhs_matches_hand_value():
    f = mass_action_rhs(_AB(), np.array([0.5, 1.0]))
    assert f(0.0, np.array([2.0, 3.0])) == pytest.approx([2.0, -2.0])


def test_jacobian_matches_finite_difference():
    crn = _AB(); k = np.array([0.5, 1.0])
    f, J = mass_action_rhs(crn, k), mass_action_jac(crn, k)
    x = np.array([2.0, 3.0]); eps = 1e-6
    fd = np.zeros((2, 2))
    for j in range(2):
        xp = x.copy(); xp[j] += eps; xm = x.copy(); xm[j] -= eps
        fd[:, j] = (f(0, xp) - f(0, xm)) / (2 * eps)
    assert J(0, x) == pytest.approx(fd, abs=1e-5)


def test_conservation_law_total_mass():
    laws = conservation_laws(_AB())
    assert laws.shape[0] == 1
    assert (laws[0] / laws[0, 0]) == pytest.approx([1.0, 1.0])


def test_dual_rail_roundtrip():
    assert encode_value(0.7, 2.0) == pytest.approx((1.4, 0.0))
    assert encode_value(-0.5, 2.0) == pytest.approx((0.0, 1.0))
    assert decode_rail(np.array([1.4, 0.3]), 0, 1) == pytest.approx(1.1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_crn.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'crn'`.

- [ ] **Step 3: Write minimal implementation**

```python
# crn.py
"""General mass-action CRN model: d[X]/dt = S @ rates, its analytic Jacobian, conserved-moiety
extraction, and dual-rail encode/decode. Backs the driven comparison net (driven.py / M4); the
energy-based primary substrate is in energy.py. Each species appears at most once per side."""
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from scipy.linalg import null_space


@dataclass(frozen=True)
class Reaction:
    reactants: Tuple
    products: Tuple
    k_index: int


@dataclass
class CRN:
    n_species: int
    reactions: List[Reaction]
    n_rates: int


def stoich_matrix(crn):
    S = np.zeros((crn.n_species, len(crn.reactions)))
    for r, rx in enumerate(crn.reactions):
        for (i, c) in rx.reactants:
            S[i, r] -= c
        for (i, c) in rx.products:
            S[i, r] += c
    return S


def mass_action_rates(crn, x, k):
    x = np.asarray(x, float); k = np.asarray(k, float)
    rates = np.empty(len(crn.reactions))
    for r, rx in enumerate(crn.reactions):
        v = k[rx.k_index]
        for (i, c) in rx.reactants:
            v *= x[i] ** c
        rates[r] = v
    return rates


def mass_action_rhs(crn, k):
    S = stoich_matrix(crn)
    return lambda t, x: S @ mass_action_rates(crn, x, k)


def mass_action_jac(crn, k):
    S = stoich_matrix(crn); k = np.asarray(k, float)

    def J(t, x):
        x = np.asarray(x, float); n = crn.n_species
        drates = np.zeros((len(crn.reactions), n))
        for r, rx in enumerate(crn.reactions):
            for (j, cj) in rx.reactants:
                v = k[rx.k_index] * cj * x[j] ** (cj - 1)
                for (i, c) in rx.reactants:
                    if i != j:
                        v *= x[i] ** c
                drates[r, j] += v
        return S @ drates
    return J


def conservation_laws(crn):
    return null_space(stoich_matrix(crn).T).T


def encode_value(v, scale=1.0):
    a = scale * abs(v)
    return (a, 0.0) if v >= 0 else (0.0, a)


def decode_rail(x, plus_idx, minus_idx):
    return float(x[plus_idx] - x[minus_idx])


def reaction_fluxes(crn, x, k):
    """Per-reaction rate at a state (named for the learning rules; used by driven.py)."""
    return mass_action_rates(crn, x, k)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_crn.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add crn.py tests/test_crn.py
git commit -m "$(cat <<'EOF'
feat: general mass-action CRN model (backs the driven comparison)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: The energy-based substrate (`energy.py`) — the primary

**Files:**
- Create: `energy.py`
- Test: `tests/test_energy.py`

**Interfaces:**
- Produces:
  - `EnergyNet(n_species, groups, W_index, W_sign, n_weights, x_star)` — `groups` is a list of index-arrays (each a conserved-mass *unit*; a dual-rail pair `[plus, minus]`); `W_index[a,b]>=0` gives the trainable weight index for the species pair (symmetric, diagonal/intra-group = −1); `W_sign[a,b] ∈ {+1,−1}` realizes the `(+,−,−,+)` rail pattern so a single weight couples *unit values*; `x_star` the ideal reference (ones).
  - `free_energy(net, x, w) -> float`; `chem_potential(net, x, w) -> (n,)` (`μ = ∂F/∂x`); `coactivity(net, x) -> (n_weights,)` (`∂F/∂w_k = value_i·value_j`); `energy_rhs(net, w, nudge=None) -> rhs(t,x)` (replicator flow; optional `nudge` adds a per-species force); `relax_energy(net, w, x0, clamp, nudge=None, **kw) -> x_ss`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_energy.py
import numpy as np
import pytest
from energy import (EnergyNet, free_energy, chem_potential, coactivity, energy_rhs, relax_energy)


def _two_unit_net(w_val=0.5):
    # two dual-rail units: unit A = species {0,1}, unit B = species {2,3}; one interaction A-B.
    n = 4
    W_index = -np.ones((n, n), int)
    W_sign = np.zeros((n, n))
    # value-value coupling pattern (+,-,-,+) over rails (Ap,Bp)=+ (Am,Bm)=+ (Ap,Bm)=- (Am,Bp)=-
    pairs = {(0, 2): +1, (1, 3): +1, (0, 3): -1, (1, 2): -1}
    for (a, b), s in pairs.items():
        W_index[a, b] = W_index[b, a] = 0
        W_sign[a, b] = W_sign[b, a] = s
    return EnergyNet(n, [np.array([0, 1]), np.array([2, 3])], W_index, W_sign, 1, np.ones(n))


def test_chem_potential_is_grad_F():
    net = _two_unit_net(); w = np.array([0.7]); x = np.array([0.6, 0.4, 0.3, 0.7])
    eps = 1e-6
    fd = np.zeros(4)
    for i in range(4):
        xp = x.copy(); xp[i] += eps; xm = x.copy(); xm[i] -= eps
        fd[i] = (free_energy(net, xp, w) - free_energy(net, xm, w)) / (2 * eps)
    assert chem_potential(net, x, w) == pytest.approx(fd, abs=1e-5)


def test_coactivity_is_grad_F_wrt_w():
    net = _two_unit_net(); w = np.array([0.7]); x = np.array([0.6, 0.4, 0.3, 0.7])
    eps = 1e-6
    fd = (free_energy(net, x, w + eps) - free_energy(net, x, w - eps)) / (2 * eps)
    # coactivity = value_A * value_B = (0.6-0.4)*(0.3-0.7) = 0.2 * -0.4 = -0.08
    assert coactivity(net, x)[0] == pytest.approx(fd, abs=1e-5)
    assert coactivity(net, x)[0] == pytest.approx(-0.08, abs=1e-9)


def test_replicator_conserves_group_totals_and_descends_F():
    net = _two_unit_net(); w = np.array([1.5])
    x0 = np.array([0.5, 0.5, 0.5, 0.5])      # each unit total = 1.0
    rhs = energy_rhs(net, w)
    # clamp unit A to value +1 (Ap=1, Am≈0); unit B free
    x = relax_energy(net, w, x0, clamp={0: 1.0 - 1e-6, 1: 1e-6})
    assert x[2] + x[3] == pytest.approx(1.0, abs=1e-6)        # B's total conserved
    # with the +1/2 F convention, positive coupling PENALIZES co-occurrence, so a clamped
    # A=+1 drives B toward -1 (anti-aligned): x[2] < x[3]. (Learning finds task-appropriate signs.)
    assert x[2] < x[3]
    # F decreased from start to finish (gradient-flow Lyapunov)
    assert free_energy(net, x, w) <= free_energy(net, x0, w) + 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_energy.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'energy'`.

- [ ] **Step 3: Write minimal implementation**

```python
# energy.py
"""The energy-based substrate (spec sec 2.3) -- the milestone-0 primary. A chemical
Boltzmann/Hopfield network: dual-rail UNITS are conserved-mass groups; an entropic
(replicator) gradient flow dx_i/dt = -x_i (mu_i - mu_bar_group) on the free energy

    F(x;w) = sum_i x_i (ln(x_i/x*_i) - 1) + 1/2 sum_ab Wm[a,b] x_a x_b,
    Wm[a,b] = W_sign[a,b] * w[W_index[a,b]]   (symmetric, intra-unit = 0)

relaxes (via the BDF seam) to the constrained free-energy minimum. The (+,-,-,+) rail sign
pattern makes a single weight couple UNIT VALUES (value = x_plus - x_minus), so
coactivity_k = value_i * value_j = dF/dw_k. Because this is a genuine gradient flow, EP is
rigorous and the local rule is the co-activity contrast (coupled_learning.py). This is the
Onsager/replicator (well-mixed, detailed-balanced) reduction of a chemical reaction network."""
import numpy as np
from dataclasses import dataclass

_TINY = 1e-300


@dataclass
class EnergyNet:
    n_species: int
    groups: list           # list of np.ndarray of species indices (each a conserved unit)
    W_index: np.ndarray    # (n,n) int, -1 where no trainable coupling; symmetric
    W_sign: np.ndarray     # (n,n) float in {-1,0,+1}; symmetric
    n_weights: int
    x_star: np.ndarray


def _w_matrix(net, w):
    w = np.asarray(w, float)
    Wm = np.zeros((net.n_species, net.n_species))
    ii, jj = np.where(net.W_index >= 0)
    Wm[ii, jj] = net.W_sign[ii, jj] * w[net.W_index[ii, jj]]
    return Wm


def free_energy(net, x, w):
    x = np.asarray(x, float)
    ideal = np.sum(x * (np.log(np.maximum(x, _TINY) / net.x_star) - 1.0))
    inter = 0.5 * x @ _w_matrix(net, w) @ x
    return float(ideal + inter)


def chem_potential(net, x, w):
    x = np.asarray(x, float)
    return np.log(np.maximum(x, _TINY) / net.x_star) + _w_matrix(net, w) @ x


def coactivity(net, x):
    x = np.asarray(x, float)
    out = np.zeros(net.n_weights)
    ii, jj = np.where(net.W_index >= 0)
    np.add.at(out, net.W_index[ii, jj], 0.5 * net.W_sign[ii, jj] * x[ii] * x[jj])
    return out


def energy_rhs(net, w, nudge=None):
    """Replicator gradient flow. nudge (optional) is an additive per-species force on mu."""
    def rhs(t, x):
        mu = chem_potential(net, x, w)
        if nudge is not None:
            mu = mu + nudge(x)
        dx = np.zeros_like(x)
        for g in net.groups:
            xg = x[g]; tot = xg.sum()
            mubar = (xg * mu[g]).sum() / tot if tot > 0 else 0.0
            dx[g] = -xg * (mu[g] - mubar)
        return dx
    return rhs


def relax_energy(net, w, x0, clamp, nudge=None, **kw):
    from solver import relax_ode
    return relax_ode(energy_rhs(net, w, nudge), x0, clamp, jac=None, **kw)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_energy.py -q`
Expected: PASS (3 passed). If `test_coactivity_is_grad_F_wrt_w` fails, the `0.5`/sign in `coactivity` disagrees with `_w_matrix` — reconcile (FD is the truth). If relaxation is not steady, raise `t_max`.

- [ ] **Step 5: Commit**

```bash
git add energy.py tests/test_energy.py
git commit -m "$(cat <<'EOF'
feat: energy-based substrate (replicator gradient flow on free energy)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 4: The Hopfield-net builder (`energy.py`, append)

**Files:**
- Modify: `energy.py` (append)
- Test: `tests/test_energy.py` (append)

**Interfaces:**
- Produces:
  - `ELayout(n_in, n_hidden, in_units, hid_units, out_unit, bias_unit, value_of)` — each `*_unit` is a `(plus_idx, minus_idx)` tuple; `bias_unit` clamped to value +1; `value_of(x, unit) -> float` decodes a unit value.
  - `hopfield_net(n_in, n_hidden, budget=1.0, seed=0) -> (net, layout, w0)` — units: `n_in` inputs (clamped) + 1 bias (clamped +1) + `n_hidden` hidden (free) + 1 output (free). Trainable unit-unit interactions: input→hidden, bias→hidden, hidden→output, bias→output (feedforward). `w0` small random.
  - `input_clamp(layout, x_in, budget=1.0, floor=1e-3) -> dict` — clamp each input unit's rails to encode `x_in[i] ∈ {−1,+1}` (and the bias to +1) at the given budget, with a positive floor.
  - `init_state(net, layout, budget=1.0) -> x0` — every unit split evenly (free units start at value 0); inputs overwritten by `input_clamp`.

- [ ] **Step 1: Write the failing test (append to `tests/test_energy.py`)**

```python
def test_hopfield_topology_and_null_anchor():
    import numpy as np
    from energy import hopfield_net, input_clamp, init_state, relax_energy
    net, lay, w0 = hopfield_net(n_in=2, n_hidden=3, seed=0)
    assert len(lay.in_units) == 2 and len(lay.hid_units) == 3
    assert w0.shape[0] == net.n_weights and net.n_weights > 0
    # null anchor: with all weights zero, every free unit relaxes to value 0 -> output 0
    out = []
    for xin in ([1, 1], [1, -1], [-1, 1], [-1, -1]):
        clamp = input_clamp(lay, np.array(xin, float))
        x = relax_energy(net, np.zeros(net.n_weights), init_state(net, lay), clamp)
        out.append(lay.value_of(x, lay.out_unit))
    assert np.allclose(out, 0.0, atol=1e-4)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_energy.py -q`
Expected: FAIL with `ImportError: cannot import name 'hopfield_net'`.

- [ ] **Step 3: Write minimal implementation (append to `energy.py`)**

```python
# --- appended to energy.py ---
from dataclasses import dataclass as _dc


@_dc
class ELayout:
    n_in: int
    n_hidden: int
    in_units: list      # [(plus,minus), ...]
    hid_units: list
    out_unit: tuple
    bias_unit: tuple
    def value_of(self, x, unit):
        return float(x[unit[0]] - x[unit[1]])


def hopfield_net(n_in, n_hidden, budget=1.0, seed=0):
    idx = 0
    in_units, hid_units = [], []
    for _ in range(n_in):
        in_units.append((idx, idx + 1)); idx += 2
    bias_unit = (idx, idx + 1); idx += 2       # bias unit, clamped to value +1
    for _ in range(n_hidden):
        hid_units.append((idx, idx + 1)); idx += 2
    out_unit = (idx, idx + 1); idx += 2
    n = idx

    W_index = -np.ones((n, n), int)
    W_sign = np.zeros((n, n))
    counter = [0]

    def connect(u, v):
        k = counter[0]; counter[0] += 1
        (up, um), (vp, vm) = u, v
        pat = {(up, vp): +1.0, (um, vm): +1.0, (up, vm): -1.0, (um, vp): -1.0}
        for (a, b), s in pat.items():
            W_index[a, b] = W_index[b, a] = k
            W_sign[a, b] = W_sign[b, a] = s

    srcs = in_units + [bias_unit]
    for u in srcs:
        for h in hid_units:
            connect(u, h)
    for h in hid_units:
        connect(h, out_unit)
    connect(bias_unit, out_unit)

    groups = [np.array(u) for u in (in_units + [bias_unit] + hid_units + [out_unit])]
    net = EnergyNet(n, groups, W_index, W_sign, counter[0], np.ones(n))
    lay = ELayout(n_in, n_hidden, in_units, hid_units, out_unit, bias_unit)
    rng = np.random.default_rng(seed)
    w0 = rng.uniform(-0.3, 0.3, size=counter[0])
    return net, lay, w0


def input_clamp(layout, x_in, budget=1.0, floor=1e-3):
    clamp = {}
    for i, v in enumerate(x_in):
        p = floor + (budget - 2 * floor) * (1.0 + float(v)) / 2.0
        clamp[layout.in_units[i][0]] = p
        clamp[layout.in_units[i][1]] = budget - p
    bp = layout.bias_unit
    clamp[bp[0]] = budget - floor
    clamp[bp[1]] = floor
    return clamp


def init_state(net, layout, budget=1.0):
    x = np.zeros(net.n_species)
    for g in net.groups:
        x[g] = budget / len(g)
    return x
```

Note: the null anchor holds because with `w=0` the chemical potential is purely ideal (`μ_i = ln x_i`), so the replicator flow drives every *free* unit to an even split (value 0) regardless of the clamped inputs; only trained interactions break that symmetry. The bias unit is clamped to value +1 so a trained `bias→·` weight supplies a threshold.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_energy.py -q`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add energy.py tests/test_energy.py
git commit -m "$(cat <<'EOF'
feat: chemical Hopfield-net builder (dual-rail units, value-coupling weights)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 5: Tasks, metrics & verdict (`tasks.py`)

**Files:**
- Create: `tasks.py`
- Test: `tests/test_tasks.py`

**Interfaces:**
- Produces: `xor_data()`, `parity_data(n=3)`, `regression_data(n_samples=8, seed=0)` (continuous `y=x1*x2`); `separation(outputs, y)`; `task_error(outputs, y)`; `verdict(rule_score, ceiling_score, sign_match, rho, noise_floor, *, is_classification, k=3.0, tol=0.18, sm=0.9, rho_thresh=0.85, loosened=False)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_tasks.py
import numpy as np
import pytest
from tasks import xor_data, parity_data, regression_data, separation, task_error, verdict


def test_parity_is_product_of_bits():
    X, y = parity_data(3)
    assert X.shape == (8, 3) and np.all(np.isin(X, [-1, 1]))
    assert y == pytest.approx(np.prod(X, axis=1))


def test_xor_is_parity2():
    X, y = xor_data()
    assert X.shape == (4, 2) and y == pytest.approx(np.prod(X, axis=1))


def test_regression_is_continuous_product():
    X, y = regression_data(6, seed=0)
    assert X.shape == (6, 2) and not np.all(np.isin(X, [-1, 1]))
    assert y == pytest.approx(X[:, 0] * X[:, 1])


def test_separation_extremes():
    y = np.array([1, 1, -1, -1.0])
    assert separation(np.array([2.0, 3.0, -2.0, -3.0]), y) > 0
    assert separation(np.array([1.0, -1.0, 1.0, -1.0]), y) < 0


def test_verdict_branches():
    assert verdict(0.9, 0.95, 0.97, 0.95, 0.1, is_classification=True)["status"] == "PASS"
    assert verdict(0.05, 0.95, 0.2, 0.1, 0.1, is_classification=True)["status"] == "BOUNDARY"
    assert verdict(0.0, 0.05, 0.0, 0.0, 0.1, is_classification=True)["status"] == "FORECLOSE"
    assert verdict(0.8, 0.95, 0.6, 0.6, 0.1, is_classification=True, loosened=True)["status"] == "AMBIGUOUS"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_tasks.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'tasks'`.

- [ ] **Step 3: Write minimal implementation**

```python
# tasks.py
"""Tasks (XOR/parity-2, parity-3, smooth continuous regression), the two-sided separation
metric, normalized error, and the pre-registered verdict. Parity uses +/-1 encoding,
target = product of bits. separation/verdict idioms ported from self-assembly/stage1_network.py."""
import numpy as np
import itertools


def parity_data(n=3):
    X = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    return X, np.prod(X, axis=1)


def xor_data():
    return parity_data(2)


def regression_data(n_samples=8, seed=0):
    """Smooth analog multiplication with CONTINUOUS inputs -- the near-equilibrium keystone
    probe (spec sec 11.1)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    return X, X[:, 0] * X[:, 1]


def separation(outputs, y):
    outputs = np.asarray(outputs, float); y = np.asarray(y, float)
    pos, neg = outputs[y > 0], outputs[y < 0]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    return float((pos.min() - neg.max()) / (outputs.std() + 1e-12))


def task_error(outputs, y):
    outputs = np.asarray(outputs, float); y = np.asarray(y, float)
    return float(np.mean((outputs - y) ** 2) / (np.var(y) + 1e-12))


def verdict(rule_score, ceiling_score, sign_match, rho, noise_floor, *,
            is_classification, k=3.0, tol=0.18, sm=0.9, rho_thresh=0.85, loosened=False):
    if is_classification:
        ceiling_ok = ceiling_score >= k * noise_floor
        rule_ok = rule_score >= k * noise_floor
    else:
        ceiling_ok = ceiling_score >= 0.5
        rule_ok = rule_score >= 0.5
    reaches = rule_score >= ceiling_score * (1.0 - tol)
    aligned = (sign_match >= sm) and (rho >= rho_thresh)
    if not ceiling_ok:
        status = "FORECLOSE"
    elif rule_ok and reaches and aligned and not loosened:
        status = "PASS"
    elif rule_ok and (reaches or loosened):
        status = "AMBIGUOUS"
    else:
        status = "BOUNDARY"
    return {"status": status, "rule_score": float(rule_score), "ceiling_score": float(ceiling_score),
            "sign_match": float(sign_match), "rho": float(rho),
            "noise_floor": float(noise_floor), "loosened": bool(loosened)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_tasks.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add tasks.py tests/test_tasks.py
git commit -m "$(cat <<'EOF'
feat: tasks, two-sided separation, error, verdict logic

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 6: The audit hook (`audit.py`)

**Files:**
- Create: `audit.py`
- Test: `tests/test_audit.py`

**Interfaces:**
- Produces: constants `OFFLINE`, `PHYSICS_LOCAL`, `CO_LOCATED`, `HALF_CO_LOCATED`; `AuditLog.record(provenance, n=1)`, `.summary()`, `.assert_pure(provenance)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_audit.py
import pytest
from audit import AuditLog, OFFLINE, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED


def test_pure_physics_local():
    log = AuditLog(); log.record(PHYSICS_LOCAL, 40); log.record(PHYSICS_LOCAL, 40)
    assert log.summary()["fraction"][PHYSICS_LOCAL] == pytest.approx(1.0)
    assert log.assert_pure(PHYSICS_LOCAL) is True


def test_mixed_run_flagged():
    log = AuditLog(); log.record(CO_LOCATED, 5); log.record(HALF_CO_LOCATED, 5)
    with pytest.raises(AssertionError):
        log.assert_pure(CO_LOCATED)


def test_summary_counts():
    log = AuditLog(); log.record(OFFLINE, 7); log.record(PHYSICS_LOCAL, 3)
    s = log.summary()
    assert s["counts"][OFFLINE] == 7 and s["counts"][PHYSICS_LOCAL] == 3 and s["total"] == 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_audit.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'audit'`.

- [ ] **Step 3: Write minimal implementation**

```python
# audit.py
"""The audit hook: makes "who computes the update?" a logged, checkable fact. Headline runs
assert their provenance is pure (spec sec 6)."""

OFFLINE = "offline"
PHYSICS_LOCAL = "physics-local"
CO_LOCATED = "co-located"
HALF_CO_LOCATED = "half-co-located"
_ALL = (OFFLINE, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED)


class AuditLog:
    def __init__(self):
        self.records = []

    def record(self, provenance, n=1):
        assert provenance in _ALL, f"unknown provenance {provenance!r}"
        self.records.append((provenance, int(n)))

    def summary(self):
        counts = {}
        for prov, n in self.records:
            counts[prov] = counts.get(prov, 0) + n
        total = sum(counts.values())
        frac = {p: counts.get(p, 0) / total for p in counts} if total else {}
        return {"counts": counts, "total": total, "fraction": frac}

    def assert_pure(self, provenance):
        other = {p: c for p, c in self.summary()["counts"].items() if p != provenance and c > 0}
        if other:
            raise AssertionError(f"run not pure {provenance!r}: also saw {other}")
        return True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_audit.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add audit.py tests/test_audit.py
git commit -m "$(cat <<'EOF'
feat: audit hook for update provenance

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 7: Forward, FD gradient, alignment & offline ceiling (`baselines.py`)

**Files:**
- Create: `baselines.py`
- Test: `tests/test_baselines.py`

**Interfaces:**
- Consumes: `relax_energy`, `init_state`, `input_clamp` (energy); `ELayout` value decode; `OFFLINE`/`AuditLog` (audit); `separation` (tasks).
- Produces:
  - `forward_outputs(net, w, lay, X) -> (P,)` — relax each pattern (inputs clamped), decode the output unit value.
  - `loss(net, w, lay, X, y) -> float` (`0.5·mean (out−y)²`).
  - `fd_gradient(net, w, lay, X, y, eps=1e-5) -> (n_weights,)` — central-difference `dL/dw` (the keystone oracle).
  - `gradient_alignment(a, b) -> {sign_match, rho, cosine}`.
  - `offline_fit(net, w0, lay, X, y, *, w_max=8.0, maxiter=200, audit=None, use_de=False) -> {w, loss, outputs}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_baselines.py
import numpy as np
import pytest
from energy import hopfield_net
from tasks import xor_data, separation
from baselines import forward_outputs, fd_gradient, gradient_alignment, offline_fit


def test_gradient_alignment_extremes():
    v = np.array([1.0, -2.0, 3.0, -0.5])
    assert gradient_alignment(v, v)["cosine"] == pytest.approx(1.0)
    assert gradient_alignment(v, -v)["sign_match"] == pytest.approx(0.0)


def test_fd_gradient_finite_and_shaped():
    net, lay, w0 = hopfield_net(2, 3, seed=0)
    X, y = xor_data()
    g = fd_gradient(net, w0, lay, X, y)
    assert g.shape == (net.n_weights,) and np.all(np.isfinite(g))


def test_offline_separates_xor():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    res = offline_fit(net, w0, lay, X, y, maxiter=400)
    assert separation(res["outputs"], y) > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_baselines.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'baselines'`.

- [ ] **Step 3: Write minimal implementation**

```python
# baselines.py
"""Forward pass + offline 'CPU computes the update' ceiling for the energy-based net, plus the
finite-difference true gradient (the keystone oracle) and alignment stats. Loss
L = 0.5 * mean_patterns (out - y)^2, out = output-unit value at the relaxed equilibrium."""
import numpy as np
from energy import relax_energy, init_state, input_clamp
from scipy.optimize import minimize, differential_evolution
from audit import OFFLINE


def forward_outputs(net, w, lay, X):
    outs = np.empty(len(X))
    for p, xin in enumerate(X):
        x = relax_energy(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)))
        outs[p] = lay.value_of(x, lay.out_unit)
    return outs


def loss(net, w, lay, X, y):
    return float(0.5 * np.mean((forward_outputs(net, w, lay, X) - y) ** 2))


def fd_gradient(net, w, lay, X, y, eps=1e-5):
    w = np.asarray(w, float)
    g = np.zeros(net.n_weights)
    for k in range(net.n_weights):
        wp = w.copy(); wp[k] += eps; wm = w.copy(); wm[k] -= eps
        g[k] = (loss(net, wp, lay, X, y) - loss(net, wm, lay, X, y)) / (2 * eps)
    return g


def gradient_alignment(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    sign_match = float(np.mean(np.sign(a) == np.sign(b)))
    rho = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return {"sign_match": sign_match, "rho": rho, "cosine": cosine}


def offline_fit(net, w0, lay, X, y, *, w_max=8.0, maxiter=200, audit=None, use_de=False):
    def fobj(w):
        if audit is not None:
            audit.record(OFFLINE, net.n_weights)
        return loss(net, w, lay, X, y)
    if use_de:
        r = differential_evolution(fobj, [(-w_max, w_max)] * net.n_weights,
                                   maxiter=maxiter, tol=1e-8, seed=0, polish=True)
        w = r.x
    else:
        r = minimize(fobj, np.asarray(w0, float), jac=lambda w: fd_gradient(net, w, lay, X, y),
                     method="L-BFGS-B", bounds=[(-w_max, w_max)] * net.n_weights,
                     options={"maxiter": maxiter})
        w = r.x
    return {"w": w, "loss": loss(net, w, lay, X, y), "outputs": forward_outputs(net, w, lay, X)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_baselines.py -q`
Expected: PASS (3 passed). If XOR doesn't separate with L-BFGS-B, re-run with `use_de=True` or raise `n_hidden`. **Representability gate (spec §11.1 Rung 0 / §11.3):** run `offline_fit` on parity-3 (`hopfield_net(3, H)`) before any learning rule — if neither L-BFGS-B nor DE separates it for growing `H`, escape to M4 (driven net) or record a representational FORECLOSE.

- [ ] **Step 5: Commit**

```bash
git add baselines.py tests/test_baselines.py
git commit -m "$(cat <<'EOF'
feat: energy-net forward, FD gradient, alignment, offline ceiling

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Milestone 1 — the keystone: chemical coupled-learning (Tasks 8–9)

---

### Task 8: The coupled-learning rule (`coupled_learning.py`)

**Files:**
- Create: `coupled_learning.py`
- Test: `tests/test_coupled_learning.py`

**Interfaces:**
- Consumes: `relax_energy`, `init_state`, `input_clamp`, `coactivity` (energy); `PHYSICS_LOCAL`/`AuditLog`; `forward_outputs` (baselines); `task_error` (tasks).
- Produces:
  - `free_phase(net, w, lay, xin) -> (x, coact)` — inputs clamped, relax; return state + co-activities.
  - `nudged_phase(net, w, lay, xin, target, beta, free_out) -> (x, coact)` — add the weak output conjugate force `β·(value−target)` on the output rails, relax.
  - `local_update(net, w, lay, X, y, beta, eta, audit=None) -> dw` — `(η/β)·mean_p[coact_nudged − coact_free]`.
  - `train(net, w0, lay, X, y, *, beta, eta, epochs, w_max=8.0, audit=None) -> {w, history, outputs}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_coupled_learning.py
import numpy as np
import pytest
from energy import hopfield_net
from tasks import xor_data
from coupled_learning import free_phase, nudged_phase, train
from audit import AuditLog, PHYSICS_LOCAL


def test_nudge_moves_output_toward_target():
    net, lay, w0 = hopfield_net(2, 3, seed=1)
    w = w0 + 0.5
    xin = np.array([1.0, -1.0])
    xf, _ = free_phase(net, w, lay, xin)
    free_out = lay.value_of(xf, lay.out_unit)
    target = free_out + 0.5
    xn, _ = nudged_phase(net, w, lay, xin, target, beta=0.3, free_out=free_out)
    nud_out = lay.value_of(xn, lay.out_unit)
    assert free_out < nud_out <= target + 1e-6


def test_training_runs_and_is_physics_local():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    res = train(net, w0, lay, X, y, beta=0.1, eta=0.3, epochs=30, audit=audit)
    assert len(res["history"]) == 30
    assert audit.assert_pure(PHYSICS_LOCAL) is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled_learning.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'coupled_learning'`.

- [ ] **Step 3: Write minimal implementation**

```python
# coupled_learning.py
"""The heart: chemical coupled-learning (equilibrium propagation; Scellier-Bengio 2017) on the
energy-based gradient-flow substrate. Free phase clamps inputs; nudged phase adds a weak
conjugate force pulling the output value toward the target; each interaction weight updates
from the LOCAL co-activity contrast Delta<value_i value_j>. Because the substrate is a genuine
gradient flow, dw = (eta/beta)(coact_nudged - coact_free) -> -eta * grad L as beta -> 0
(rigorous; the keystone proves it). No global error signal touches a weight."""
import numpy as np
from energy import relax_energy, init_state, input_clamp, coactivity
from audit import PHYSICS_LOCAL
from baselines import forward_outputs


def free_phase(net, w, lay, xin):
    x = relax_energy(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)))
    return x, coactivity(net, x)


def nudged_phase(net, w, lay, xin, target, beta, free_out):
    op, om = lay.out_unit

    def nudge(x):
        f = np.zeros_like(x)
        val = x[op] - x[om]
        force = beta * (val - target)          # d/dx of (beta/2)(val - target)^2
        f[op] += force
        f[om] -= force
        return f
    x = relax_energy(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)), nudge=nudge)
    return x, coactivity(net, x)


def local_update(net, w, lay, X, y, beta, eta, audit=None):
    contrast = np.zeros(net.n_weights)
    P = len(X)
    for p, xin in enumerate(X):
        xf, cf = free_phase(net, w, lay, xin)
        free_out = lay.value_of(xf, lay.out_unit)
        xn, cn = nudged_phase(net, w, lay, xin, y[p], beta, free_out)
        contrast += (cn - cf)
    contrast /= P
    if audit is not None:
        audit.record(PHYSICS_LOCAL, net.n_weights)
    return (eta / beta) * contrast


def train(net, w0, lay, X, y, *, beta, eta, epochs, w_max=8.0, audit=None):
    from tasks import task_error
    w = np.asarray(w0, float).copy()
    history = []
    for _ in range(epochs):
        history.append(task_error(forward_outputs(net, w, lay, X), y))
        w = np.clip(w + local_update(net, w, lay, X, y, beta, eta, audit=audit), -w_max, w_max)
    return {"w": w, "history": history, "outputs": forward_outputs(net, w, lay, X)}
```

Sign note: the nudge `force = β·(val − target)` *raises* `F` for being far from target; the contrast `coact_nudged − coact_free` then descends `L` (verified in Task 9). If Task 9's sign-match is ~0, flip the contrast sign here — **FD is the truth**.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_coupled_learning.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add coupled_learning.py tests/test_coupled_learning.py
git commit -m "$(cat <<'EOF'
feat: chemical coupled-learning rule (co-activity contrast, the heart)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 9: KEYSTONE — the EP update equals the true gradient (hard test)

**Files:**
- Modify: `tests/test_coupled_learning.py` (append)
- Create: `docs/superpowers/findings/2026-06-18-keystone-alignment.md`

**Interfaces:**
- Consumes: `local_update` (coupled_learning); `fd_gradient`, `gradient_alignment` (baselines).

**This is a HARD test (spec §5.2).** On the gradient-flow energy substrate EP is rigorous, so the co-activity contrast *must* converge to `−∇L` as `β→0`. A failure implicates a **bug or numerics**, not the physics — fix it (do not loosen). The finding doc still records the measured alignment-vs-β curve for the record.

- [ ] **Step 1: Write the failing test (append to `tests/test_coupled_learning.py`)**

```python
def test_keystone_ep_equals_true_gradient_as_beta_shrinks():
    import numpy as np
    from energy import hopfield_net
    from tasks import regression_data
    from coupled_learning import local_update
    from baselines import fd_gradient, gradient_alignment

    net, lay, w0 = hopfield_net(2, 4, seed=0)
    w = w0 + 0.2
    X, y = regression_data(4, seed=0)
    neg_grad = -fd_gradient(net, w, lay, X, y)

    rhos = []
    for beta in (0.3, 0.1, 0.03):
        dw = local_update(net, w, lay, X, y, beta=beta, eta=1.0)
        rhos.append(gradient_alignment(dw, neg_grad)["rho"])
    assert all(np.isfinite(r) for r in rhos)
    assert rhos[-1] >= rhos[0] - 0.05            # alignment improves toward small beta

    dw = local_update(net, w, lay, X, y, beta=0.02, eta=1.0)
    align = gradient_alignment(dw, neg_grad)
    # HARD: on a gradient flow EP must track the gradient. Failure => bug/numerics, not physics.
    assert align["sign_match"] >= 0.9
    assert align["rho"] >= 0.85
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled_learning.py::test_keystone_ep_equals_true_gradient_as_beta_shrinks -q`
Expected: FAIL until the EP rule and `fd_gradient` agree. If sign-match ≈ 0, flip the contrast sign in `local_update` (Task 8). If `rho` is moderate but below threshold, shrink the smallest β and tighten the solver tolerances (EP is exact only as `β→0`).

- [ ] **Step 3: No new implementation if the test passes**

The behavior is produced by `local_update` (Task 8) on the gradient-flow substrate (Task 3). A persistent failure is a bug in the contrast sign, the nudge force, or the relaxation tolerance — **not** an acceptable scientific outcome on this substrate (that distinguishes the energy-based primary from the driven comparison, Task 12).

- [ ] **Step 4: Run test, then record the measurement**

Run: `python -m pytest tests/test_coupled_learning.py -q`
Expected: PASS (3 passed). Write `docs/superpowers/findings/2026-06-18-keystone-alignment.md` with an **Observed** section (rho/sign-match at each β, on regression and parity-3) and an **Interpretation** section (EP rigor confirmed on the gradient-flow substrate; note any residual β-dependence). Keep the two sections apart.

- [ ] **Step 5: Commit**

```bash
git add tests/test_coupled_learning.py docs/superpowers/findings/2026-06-18-keystone-alignment.md
git commit -m "$(cat <<'EOF'
test+findings: keystone - EP update equals true gradient (energy substrate)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Milestone 2 — the dual-role bracket: reward-modulated autocatalysis (Task 10)

---

### Task 10: Reward-modulated autocatalysis (`autocatalysis.py`)

**Files:**
- Create: `autocatalysis.py`
- Test: `tests/test_autocatalysis.py`

**Interfaces:**
- Consumes: `relax_ode` (solver); `Reaction`/`CRN`/`encode_value` (crn); `relax_energy`/`init_state`/`input_clamp` (energy); `CO_LOCATED`/`HALF_CO_LOCATED`/`AuditLog`; `forward_outputs` (baselines); `task_error` (tasks).
- Produces:
  - `chemical_error(out, target, k_ann=50.0, t=50.0) -> float` — pool `P=out⁺+target⁻`, `M=out⁻+target⁺`, run `P+M→∅`; residual `P−M == out−target`.
  - `cpu_error(out, target) -> float`.
  - `hebbian_update(net, w, lay, X, y, eta, comparator=True, audit=None) -> dw` — `eta·mean_p[reward_p · ⟨value_i·value_j⟩_p]` per interaction (reward from the chemical comparator or CPU).
  - `train(net, w0, lay, X, y, *, eta, epochs, comparator=True, w_max=8.0, audit=None) -> {w, history, outputs}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_autocatalysis.py
import numpy as np
import pytest
from energy import hopfield_net
from tasks import xor_data
from autocatalysis import chemical_error, train
from audit import AuditLog, CO_LOCATED, HALF_CO_LOCATED


def test_chemical_comparator_matches_subtraction():
    for out, tgt in [(0.8, 0.3), (-0.5, 0.4), (0.2, 0.2), (0.8, -0.3)]:
        assert chemical_error(out, tgt) == pytest.approx(out - tgt, abs=1e-3)


def test_train_comparator_is_co_located():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    res = train(net, w0, lay, X, y, eta=0.1, epochs=15, comparator=True, audit=audit)
    assert len(res["history"]) == 15
    assert audit.assert_pure(CO_LOCATED) is True


def test_train_cpu_reward_is_half_co_located():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    train(net, w0, lay, X, y, eta=0.1, epochs=5, comparator=False, audit=audit)
    assert audit.assert_pure(HALF_CO_LOCATED) is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_autocatalysis.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'autocatalysis'`.

- [ ] **Step 3: Write minimal implementation**

```python
# autocatalysis.py
"""The dual-role bracket: reward-modulated autocatalysis -- the product reshapes the reaction.
A three-factor Hebbian update grows each interaction weight from the co-activity of the two
coupled unit values times a reward. The reward is computed either by a CHEMICAL COMPARATOR
(annihilate the output against the target; the residual is the error -- fully co-located,
nothing external) or on the CPU (half co-located). The audit distinguishes the two points on
the 'who computes the update?' spectrum (spec sec 3.2)."""
import numpy as np
from crn import Reaction, CRN, encode_value
from solver import relax_ode
from energy import relax_energy, init_state, input_clamp, coactivity
from audit import CO_LOCATED, HALF_CO_LOCATED
from baselines import forward_outputs


def chemical_error(out, target, k_ann=50.0, t=50.0):
    """out - target via annihilation: out - target = (out+ + tgt-) - (out- + tgt+). Pool
    P = out+ + tgt-, M = out- + tgt+, run P + M -> 0; residual P - M == out - target."""
    op, om = encode_value(out)
    tp, tm = encode_value(target)
    P0, M0 = op + tm, om + tp
    crn = CRN(2, [Reaction(((0, 1), (1, 1)), (), 0)], 1)
    from crn import mass_action_rhs
    x = relax_ode(mass_action_rhs(crn, np.array([k_ann])), np.array([P0, M0]), clamp={}, t_max=t)
    return float(x[0] - x[1])


def cpu_error(out, target):
    return float(out - target)


def hebbian_update(net, w, lay, X, y, eta, comparator=True, audit=None):
    upd = np.zeros(net.n_weights)
    P = len(X)
    for p, xin in enumerate(X):
        x = relax_energy(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)))
        out = lay.value_of(x, lay.out_unit)
        reward = -(chemical_error(out, y[p]) if comparator else cpu_error(out, y[p]))
        upd += reward * coactivity(net, x)
    upd /= P
    if audit is not None:
        audit.record(CO_LOCATED if comparator else HALF_CO_LOCATED, net.n_weights)
    return eta * upd


def train(net, w0, lay, X, y, *, eta, epochs, comparator=True, w_max=8.0, audit=None):
    from tasks import task_error
    w = np.asarray(w0, float).copy()
    history = []
    for _ in range(epochs):
        history.append(task_error(forward_outputs(net, w, lay, X), y))
        w = np.clip(w + hebbian_update(net, w, lay, X, y, eta, comparator, audit=audit), -w_max, w_max)
    return {"w": w, "history": history, "outputs": forward_outputs(net, w, lay, X)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_autocatalysis.py -q`
Expected: PASS (3 passed). Whether autocatalysis *learns parity-3* is the Task 11 measurement — expected weakest (no hidden-layer credit assignment; spec §11.2).

- [ ] **Step 5: Commit**

```bash
git add autocatalysis.py tests/test_autocatalysis.py
git commit -m "$(cat <<'EOF'
feat: reward-modulated autocatalysis (chemical comparator; dual-role bracket)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Milestone 3 — the driver & verdict table (Task 11)

---

### Task 11: The experiment driver (`experiment.py`)

**Files:**
- Create: `experiment.py`
- Test: `tests/test_experiment.py`

**Interfaces:**
- Produces: `run(config=None) -> dict` mapping `"<task>/<rule>" -> {rule_score, ceiling_score, sign_match, rho, verdict, audit_fraction}` + a top-level `audit`; `main()` prints a table and writes `experiment_results.json`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_experiment.py
from experiment import run


def test_run_smoke_emits_verdicts_and_is_honest():
    res = run({"epochs": 10, "offline_maxiter": 50, "beta": 0.1, "eta": 0.3,
               "auto_eta": 0.1, "n_hidden": 4})
    assert "xor/coupled" in res and "xor/autocatalysis_chem" in res
    for key, cell in res.items():
        if key == "audit":
            continue
        assert cell["verdict"]["status"] in ("PASS", "AMBIGUOUS", "BOUNDARY", "FORECLOSE", "n/a")
    assert res["xor/coupled"]["audit_fraction"] == 1.0      # 100% physics-local
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_experiment.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'experiment'`.

- [ ] **Step 3: Write minimal implementation**

```python
# experiment.py
"""Driver: run each rule on each task (on the energy-based substrate), compare to the offline
ceiling, measure gradient alignment (coupled-learning), and emit the per-(task, rule) verdict
table + JSON. Answers 'who computes the update?' with a logged, asserted audit trail."""
import json
import numpy as np
from energy import hopfield_net
from tasks import xor_data, parity_data, separation, verdict
from audit import AuditLog, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED
from baselines import offline_fit, fd_gradient, gradient_alignment
import coupled_learning
import autocatalysis

DEFAULT = {"epochs": 60, "offline_maxiter": 250, "beta": 0.05, "eta": 0.3,
           "auto_eta": 0.1, "n_hidden": 4, "noise_floor": 0.05}
TASKS = {"xor": xor_data, "parity3": lambda: parity_data(3)}


def _coupled_cell(net, lay, w0, X, y, cfg, ceiling_sep):
    audit = AuditLog()
    res = coupled_learning.train(net, w0, lay, X, y, beta=cfg["beta"], eta=cfg["eta"],
                                 epochs=cfg["epochs"], audit=audit)
    dw = coupled_learning.local_update(net, res["w"], lay, X, y, cfg["beta"], 1.0)
    align = gradient_alignment(dw, -fd_gradient(net, res["w"], lay, X, y))
    sep = separation(res["outputs"], y)
    v = verdict(sep, ceiling_sep, align["sign_match"], align["rho"], cfg["noise_floor"],
                is_classification=True)
    return {"rule_score": sep, "ceiling_score": ceiling_sep, "sign_match": align["sign_match"],
            "rho": align["rho"], "verdict": v,
            "audit_fraction": audit.summary()["fraction"].get(PHYSICS_LOCAL, 0.0)}


def _auto_cell(net, lay, w0, X, y, cfg, ceiling_sep, comparator):
    audit = AuditLog()
    res = autocatalysis.train(net, w0, lay, X, y, eta=cfg["auto_eta"], epochs=cfg["epochs"],
                              comparator=comparator, audit=audit)
    sep = separation(res["outputs"], y)
    v = verdict(sep, ceiling_sep, 1.0, 1.0, cfg["noise_floor"], is_classification=True)
    prov = CO_LOCATED if comparator else HALF_CO_LOCATED
    return {"rule_score": sep, "ceiling_score": ceiling_sep, "sign_match": float("nan"),
            "rho": float("nan"), "verdict": v,
            "audit_fraction": audit.summary()["fraction"].get(prov, 0.0)}


def run(config=None):
    cfg = dict(DEFAULT)
    if config:
        cfg.update(config)
    out = {}
    for tname, tfn in TASKS.items():
        X, y = tfn()
        net, lay, w0 = hopfield_net(X.shape[1], cfg["n_hidden"], seed=0)
        offa = AuditLog()
        ceiling = offline_fit(net, w0, lay, X, y, maxiter=cfg["offline_maxiter"], audit=offa)
        ceiling_sep = separation(ceiling["outputs"], y)
        out[f"{tname}/offline_ceiling"] = {
            "rule_score": ceiling_sep, "ceiling_score": ceiling_sep, "sign_match": float("nan"),
            "rho": float("nan"),
            "verdict": {"status": "FORECLOSE" if ceiling_sep < cfg["noise_floor"] * 3 else "n/a"},
            "audit_fraction": offa.summary()["fraction"].get("offline", 0.0)}
        out[f"{tname}/coupled"] = _coupled_cell(net, lay, w0, X, y, cfg, ceiling_sep)
        out[f"{tname}/autocatalysis_chem"] = _auto_cell(net, lay, w0, X, y, cfg, ceiling_sep, True)
        out[f"{tname}/autocatalysis_cpu"] = _auto_cell(net, lay, w0, X, y, cfg, ceiling_sep, False)
    out["audit"] = "see per-cell audit_fraction"
    return out


def main():
    res = run()
    print(f"{'task/rule':<28}{'rule':>9}{'ceiling':>9}{'sign':>7}{'rho':>7}{'verdict':>11}")
    for key, c in res.items():
        if key == "audit":
            continue
        sm = "  nan" if not np.isfinite(c["sign_match"]) else f"{c['sign_match']:.2f}"
        rh = "  nan" if not np.isfinite(c["rho"]) else f"{c['rho']:.2f}"
        print(f"{key:<28}{c['rule_score']:>9.3f}{c['ceiling_score']:>9.3f}"
              f"{sm:>7}{rh:>7}{c['verdict']['status']:>11}")
    with open("experiment_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\nwrote experiment_results.json")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes, then run the experiment**

Run: `python -m pytest tests/test_experiment.py -q`
Expected: PASS (1 passed).
Run: `python experiment.py`
Expected: a per-(task, rule) verdict table + `experiment_results.json`. **The verdicts are the result** — record them; do not retune to force an outcome.

- [ ] **Step 5: Commit**

```bash
git add experiment.py tests/test_experiment.py
git commit -m "$(cat <<'EOF'
feat: experiment driver (per-task x rule verdict table + JSON)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Milestone 4 — the driven mass-action comparison (Task 12, spec §11.1 Rung 1)

*Build the original driven dual-rail net as the comparison. EP is a heuristic here (driven ⇒ not a gradient flow), so its keystone is a **measurement** (alignment-vs-drive curve), not a hard test. Build this if the energy-based net under-delivers on representability, or to report the energy-vs-driven contrast.*

---

### Task 12: Driven net + flux-contrast comparison (`driven.py`)

**Files:**
- Create: `driven.py`
- Test: `tests/test_driven.py`

**Interfaces:**
- Consumes: `Reaction`/`CRN`/`mass_action_rhs`/`mass_action_jac`/`reaction_fluxes` (crn); `relax_ode` (solver); `gradient_alignment` (baselines); `task_error`/`separation` (tasks); `PHYSICS_LOCAL`/`AuditLog`.
- Produces:
  - `chemical_mlp(n_in, n_hidden, gamma=1.0, k_ann=50.0, w_init=1.0) -> (crn, dlay, k0)` — dual-rail driven net: clamped inputs (chemostat), differential catalytic productions input→hidden→output, hidden/output degradation + annihilation (the nonlinearity); trainable = connection rates. `dlay` holds `out_plus/out_minus`, `trainable`, `input_clamp`.
  - `mass_relax(crn, k, clamp) -> x_ss` (wraps `relax_ode` with mass-action rhs/jac).
  - `forward_driven(crn, k, dlay, X) -> (P,)`.
  - `flux_local_update(crn, k, dlay, X, y, beta, eta, audit=None) -> dk` — the reaction-flux contrast `(η/β)·mean_p[s_r(nudged) − s_r(free)]`.
  - `train_driven(crn, k0, dlay, X, y, *, beta, eta, epochs, p_min=1e-4, p_max=50.0, audit=None) -> {k, history, outputs}`.
  - `fd_gradient_driven(crn, k, dlay, X, y, eps=1e-6) -> (n_trainable,)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_driven.py
import numpy as np
import pytest
from driven import chemical_mlp, forward_driven, flux_local_update, fd_gradient_driven, train_driven
from baselines import gradient_alignment
from tasks import xor_data
from audit import AuditLog, PHYSICS_LOCAL


def test_driven_forward_and_null_anchor():
    crn, dlay, k0 = chemical_mlp(2, 3, w_init=1.0)
    outs = forward_driven(crn, k0, dlay, np.array([[1.0, 1.0], [1.0, -1.0]]))
    # symmetric init -> ~0 output (weights, not topology, separate)
    assert np.allclose(outs, 0.0, atol=1e-6)


def test_driven_training_runs_physics_local():
    crn, dlay, k0 = chemical_mlp(2, 4, w_init=1.0)
    X, y = xor_data()
    audit = AuditLog()
    res = train_driven(crn, k0, dlay, X, y, beta=0.05, eta=0.2, epochs=20, audit=audit)
    assert len(res["history"]) == 20
    assert audit.assert_pure(PHYSICS_LOCAL) is True


def test_driven_alignment_is_measurable():
    # MEASUREMENT (not hard): EP is a heuristic on the driven net; just confirm it is finite.
    crn, dlay, k0 = chemical_mlp(2, 4, w_init=1.0)
    X, y = xor_data()
    k = k0 + 0.3
    dk = flux_local_update(crn, k, dlay, X, y, beta=0.05, eta=1.0)
    al = gradient_alignment(dk, -fd_gradient_driven(crn, k, dlay, X, y))
    assert np.isfinite(al["rho"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_driven.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'driven'`.

- [ ] **Step 3: Write minimal implementation**

```python
# driven.py
"""The driven mass-action comparison net (spec sec 2.4 / 11.1 Rung 1). Clamped (chemostat)
dual-rail inputs; differential catalytic productions (signed weights via +/- rate pairs);
hidden/output degradation + dual-rail annihilation (the nonlinearity). Inputs clamped =
sustained drive => NOT a gradient flow, so the flux-contrast coupled-learning rule is a
HEURISTIC here: its alignment with the true gradient is measured across the drive sweep, not
asserted. This is the comparison against the energy-based primary."""
import numpy as np
from dataclasses import dataclass
from crn import Reaction, CRN, mass_action_rhs, mass_action_jac, reaction_fluxes
from solver import relax_ode
from audit import PHYSICS_LOCAL


@dataclass
class DLayout:
    out_plus: int
    out_minus: int
    trainable: np.ndarray
    in_plus: list
    in_minus: list
    bias: int


def chemical_mlp(n_in, n_hidden, gamma=1.0, k_ann=50.0, w_init=1.0):
    idx = 0
    in_plus, in_minus = [], []
    for _ in range(n_in):
        in_plus.append(idx); in_minus.append(idx + 1); idx += 2
    bias = idx; idx += 1
    hid_plus, hid_minus = [], []
    for _ in range(n_hidden):
        hid_plus.append(idx); hid_minus.append(idx + 1); idx += 2
    out_plus, out_minus = idx, idx + 1; idx += 2
    n = idx
    rxns, kv, trainable = [], [], []

    def add(reac, prod, kval, tr):
        ki = len(kv); kv.append(kval)
        if tr:
            trainable.append(ki)
        rxns.append(Reaction(tuple(reac), tuple(prod), ki))

    def connect(sp, sm, dp, dm):
        add(((sp, 1),), ((sp, 1), (dp, 1)), w_init, True)
        add(((sm, 1),), ((sm, 1), (dm, 1)), w_init, True)
        add(((sp, 1),), ((sp, 1), (dm, 1)), w_init, True)
        add(((sm, 1),), ((sm, 1), (dp, 1)), w_init, True)

    for (sp, sm) in list(zip(in_plus, in_minus)) + [(bias, bias)]:
        for q in range(n_hidden):
            connect(sp, sm, hid_plus[q], hid_minus[q])
    for q in range(n_hidden):
        add(((hid_plus[q], 1),), (), gamma, False)
        add(((hid_minus[q], 1),), (), gamma, False)
        add(((hid_plus[q], 1), (hid_minus[q], 1)), (), k_ann, False)
    for (sp, sm) in list(zip(hid_plus, hid_minus)) + [(bias, bias)]:
        connect(sp, sm, out_plus, out_minus)
    add(((out_plus, 1),), (), gamma, False)
    add(((out_minus, 1),), (), gamma, False)
    add(((out_plus, 1), (out_minus, 1)), (), k_ann, False)

    crn = CRN(n, rxns, len(kv))
    dlay = DLayout(out_plus, out_minus, np.array(trainable, int), in_plus, in_minus, bias)
    return crn, dlay, np.array(kv, float)


def _input_clamp(dlay, xin):
    clamp = {dlay.bias: 1.0}
    for i, v in enumerate(xin):
        clamp[dlay.in_plus[i]] = 1.0 if v >= 0 else 0.0
        clamp[dlay.in_minus[i]] = 0.0 if v >= 0 else 1.0
    return clamp


def mass_relax(crn, k, clamp):
    return relax_ode(mass_action_rhs(crn, k), np.zeros(crn.n_species), clamp,
                     jac=mass_action_jac(crn, k))


def forward_driven(crn, k, dlay, X):
    outs = np.empty(len(X))
    for p, xin in enumerate(X):
        x = mass_relax(crn, k, _input_clamp(dlay, xin))
        outs[p] = x[dlay.out_plus] - x[dlay.out_minus]
    return outs


def _nudge_clamp(dlay, xin, nud):
    clamp = _input_clamp(dlay, xin)
    if nud >= 0:
        clamp[dlay.out_plus] = nud; clamp[dlay.out_minus] = 0.0
    else:
        clamp[dlay.out_plus] = 0.0; clamp[dlay.out_minus] = -nud
    return clamp


def flux_local_update(crn, k, dlay, X, y, beta, eta, audit=None):
    tr = dlay.trainable
    contrast = np.zeros(len(tr)); P = len(X)
    for p, xin in enumerate(X):
        xf = mass_relax(crn, k, _input_clamp(dlay, xin))
        sf = reaction_fluxes(crn, xf, k)
        free_out = xf[dlay.out_plus] - xf[dlay.out_minus]
        nud = free_out + beta * (y[p] - free_out)
        xn = mass_relax(crn, k, _nudge_clamp(dlay, xin, nud))
        sn = reaction_fluxes(crn, xn, k)
        contrast += (sn[tr] - sf[tr])
    contrast /= P
    if audit is not None:
        audit.record(PHYSICS_LOCAL, len(tr))
    return (eta / beta) * contrast


def fd_gradient_driven(crn, k, dlay, X, y, eps=1e-6):
    from tasks import task_error
    tr = dlay.trainable
    g = np.zeros(len(tr))
    for gi, r in enumerate(tr):
        kp = k.copy(); kp[r] += eps; km = k.copy(); km[r] -= eps
        lp = 0.5 * np.mean((forward_driven(crn, kp, dlay, X) - y) ** 2)
        lm = 0.5 * np.mean((forward_driven(crn, km, dlay, X) - y) ** 2)
        g[gi] = (lp - lm) / (2 * eps)
    return g


def train_driven(crn, k0, dlay, X, y, *, beta, eta, epochs, p_min=1e-4, p_max=50.0, audit=None):
    from tasks import task_error
    k = np.asarray(k0, float).copy(); tr = dlay.trainable
    history = []
    for _ in range(epochs):
        history.append(task_error(forward_driven(crn, k, dlay, X), y))
        dk = flux_local_update(crn, k, dlay, X, y, beta, eta, audit=audit)
        k[tr] = np.clip(k[tr] + dk, p_min, p_max)
    return {"k": k, "history": history, "outputs": forward_driven(crn, k, dlay, X)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_driven.py -q`
Expected: PASS (3 passed). Note: `test_driven_alignment_is_measurable` only checks the alignment is *finite* — the actual alignment-vs-drive curve is the §11.1 Rung-1 finding (vary input amplitude and β), recorded in the findings doc, **not** asserted.

- [ ] **Step 5: Commit**

```bash
git add driven.py tests/test_driven.py
git commit -m "$(cat <<'EOF'
feat: driven mass-action comparison net (flux-contrast; spec 11.1 Rung 1)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Final verification

- [ ] **Run the full suite**

Run: `python -m pytest -q`
Expected: all machinery tests pass (`test_solver`, `test_crn`, `test_energy` ×4, `test_tasks`, `test_audit`, `test_baselines`, `test_coupled_learning` incl. the hard keystone, `test_autocatalysis`, `test_experiment`, `test_driven`).

- [ ] **Reproduce the headline result**

Run: `python experiment.py`
Expected: the verdict table + `experiment_results.json`. Confirm `audit_fraction == 1.0` for `*/coupled` (physics-local) and `*/autocatalysis_chem` (co-located).

- [ ] **Run the representability gate explicitly (spec §11.1 Rung 0)**

In a scratch session: `offline_fit(*hopfield_net(3, H), *parity_data(3))` for `H ∈ {4,6,8}`. If parity-3 separates for some `H`, the energy-based net is representable → learning verdicts are meaningful. If not for any `H`, escape to M4 (driven net) or record a representational FORECLOSE with the binding constraint.

- [ ] **Record findings**

Write `docs/superpowers/findings/2026-06-18-crn-findings.md` with an **Observed** section (full verdict table; keystone alignment-vs-β on the energy substrate; offline ceiling separations for XOR and parity-3; audit fractions; and — if M4 was built — the driven net's alignment-vs-drive curve) and a separate **Interpretation** section (which rule learned which task; the energy-vs-driven contrast; where on the audit spectrum learning survived; the representability-vs-learnability verdict). Keep observation and interpretation apart. Commit it.

---

## Self-review notes (author check against the spec)

- **Spec §2.3 energy-based primary (gradient flow, conserved-total inputs, interaction-energy weights):** Tasks 3, 4. ✓
- **Spec §2.6 relax seam (closed + clamped), conservation/gradient-flow Lyapunov:** Tasks 1, 3 (`test_energy` F-descent). ✓
- **Spec §3.0 offline ceiling over interaction energies + §11.1 Rung-0 / §11.3 representability gate:** Task 7 + Final verification. ✓
- **Spec §3.1 coupled-learning `Δw ∝ Δ⟨value·value⟩` + §5.2 keystone (hard on energy substrate) + sign-via-test:** Tasks 8, 9. ✓
- **Spec §3.2 autocatalysis (corrected chemical comparator + CPU reward, both audit variants):** Task 10. ✓
- **Spec §3.3 audit spectrum + §6 purity assertions:** Tasks 6, 8, 10, 11. ✓
- **Spec §4 tasks (XOR, parity-3, smooth regression) + metrics:** Task 5. ✓
- **Spec §5.1 true gradient:** FD is the keystone oracle on the (small) energy net; the analytic adjoint is retained for the driven net’s gradient where cost matters (Task 12 uses FD for the comparison’s alignment, which is a measurement). *Deviation from “adjoint everywhere” noted: the energy net is small enough that FD is the robust oracle, and the EP rule itself is the fast gradient.* ✓ (documented)
- **Spec §2.4 / §11.1 Rung 1 driven comparison (heuristic EP, alignment-vs-drive measurement):** Task 12. ✓
- **Spec §11.1 Rung 2 node perturbation:** `node_perturbation.py` built only if reached — not in this plan’s default path. ✓ (intentional)
- **House pattern, machinery-vs-measurement, commit trailer:** Global Constraints + each task. ✓
- **Repo setup (spec §10):** done in the separate repo step. ✓
