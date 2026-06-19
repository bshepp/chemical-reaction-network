# Chemical Reaction Network (compute + chemistry-native learning) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a mass-action CRN that computes XOR/parity-3 in its concentration dynamics, and test whether *chemistry-native* learning rules (coupled-learning; reward-modulated autocatalysis) adapt its kinetics — auditing "who computes the update?" against an offline-optimizer ceiling.

**Architecture:** A general mass-action CRN engine (`crn.py` model + RHS + analytic Jacobian + conservation laws; `solver.py` `relax` seam over `scipy.solve_ivp(BDF)`), a dual-rail chemical-MLP builder, and three learning rules sharing one trainable rate-constant channel: an offline `scipy.optimize` ceiling (`baselines.py`, using a steady-state adjoint gradient that is FD-cross-checked), the two-phase coupled-learning rule (`coupled_learning.py`), and reward-modulated autocatalysis (`autocatalysis.py`). An `experiment.py` driver emits a per-(task × rule) verdict table + JSON, with an `audit.py` provenance log.

**Tech Stack:** Python 3, numpy, scipy, pytest. No deep-learning frameworks; the true gradient is a hand-written steady-state adjoint cross-checked against finite differences.

## Global Constraints

- **Stack:** numpy + scipy + pytest only. No jax/torch/autograd. (Spec §8.)
- **Layout:** flat modules at the repo root (matching the `self-assembly` / sibling house pattern); tests in `tests/` importing modules directly. A root `conftest.py` (created in the repo-setup step) puts the repo root on `sys.path`.
- **House code pattern:** small focused modules; functions return numbers; each runnable module exposes a `main()` that prints a table and dumps JSON; one pytest module per source module. (Spec §7, §9.)
- **Mass-action positivity (physical constraint):** trainable parameters are clipped to `[W_MIN, W_MAX]` with `W_MIN > 0` every update step. Defaults: `W_MIN = 1e-4`, `W_MAX = 50.0`. (Spec §2.4, §9.)
- **Reduction convention:** loss, task error, the adjoint gradient, and the coupled-learning contrast are all **averaged over patterns** (full-batch mean) so the local update and the true gradient are directly comparable. (Spec §4.3, §9.)
- **Audit discipline:** every weight update is tagged `offline` / `physics-local` / `co-located` / `half-co-located`. The headline coupled-learning run asserts 100% `physics-local`; the chemical-comparator autocatalysis run asserts 100% `co-located`. (Spec §6.)
- **Machinery vs measurement (read this).** Two kinds of task here. **Machinery tasks** (Tasks 1–8, 10) have hard pass/fail tests — a failing machinery test is a real bug, fix it. **Measurement/verdict tasks** (Task 9 keystone, Task 11 driver) *run and record*: per the spec's risk register (§11) and the portfolio's "foreclosure is a valid, cheap outcome" convention, a sub-threshold scientific result is a **documented finding (AMBIGUOUS/BOUNDARY/FORECLOSE)**, not a task failure. **Never fudge a local observable or relax a threshold silently to manufacture a PASS** — the §3.1 contingency requires loosening to be incremental, documented, and to downgrade the verdict.
- **Sign-via-test discipline:** wherever a `±` convention is in doubt (adjoint sign, coupled-learning contrast sign), the **finite-difference gradient is the source of truth** — fix the analytic sign to match FD, never the reverse. (Spec §5.1, §5.2.)
- **Commits:** every commit message ends with the trailer
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
- **Repo prerequisite:** this plan assumes the repository skeleton (`.gitignore`, `requirements.txt`, `conftest.py`, `tests/`, `README.md`) already exists — created by the separate "repository setup" step that runs *after* this plan document and *before* execution.

---

## File structure

| File | Responsibility |
|---|---|
| `crn.py` | `Reaction`/`CRN` model; `stoich_matrix`; `mass_action_rates`; `mass_action_rhs`; `mass_action_jac`; `conservation_laws`; dual-rail `encode_value`/`decode_rail`; `chemical_mlp` builder + `Layout` |
| `solver.py` | `relax(crn, k, x0, clamp) -> x_ss` over `solve_ivp(BDF)` with steady-state residual gate; `reaction_fluxes` |
| `tasks.py` | `xor_data`, `parity_data`, `regression_data`; `encode_inputs`; `separation`; `task_error`; `verdict` |
| `audit.py` | provenance constants; `AuditLog` with purity assertions |
| `baselines.py` | `adjoint_gradient`; `fd_gradient`; `gradient_alignment`; `offline_fit` (ceiling) |
| `coupled_learning.py` | `free_phase`; `nudged_phase`; `local_update`; `train` |
| `autocatalysis.py` | `chemical_error`; `cpu_error`; `hebbian_update`; `train` |
| `experiment.py` | `run(config)` driver + `main()` (per-(task,rule) verdict table + JSON) |
| `tests/test_*.py` | one per source module |

---

## Milestone 0 — substrate & representability gate (Tasks 1–7)

*Establishes the CRN engine and the offline ceiling. Gating question (spec risk §11.3): can the offline optimizer separate parity-3 at all? If not, that is a clean representational FORECLOSE — discovered on day one, before any learning rule is built.*

---

### Task 1: CRN model, mass-action RHS, Jacobian, conservation laws (`crn.py`)

**Files:**
- Create: `crn.py`
- Test: `tests/test_crn.py`

**Interfaces:**
- Produces:
  - `Reaction(reactants: tuple, products: tuple, k_index: int)` — `reactants`/`products` are tuples of `(species_index, stoich_coeff)`; each species appears at most once per side.
  - `CRN(n_species: int, reactions: list, n_rates: int)` (dataclass).
  - `stoich_matrix(crn) -> np.ndarray` shape `(n_species, n_reactions)`.
  - `mass_action_rates(crn, x, k) -> np.ndarray` shape `(n_reactions,)`, `rate_r = k[k_index] * Π x[i]**c`.
  - `mass_action_rhs(crn, k) -> f(t, x) -> (n_species,)`.
  - `mass_action_jac(crn, k) -> J(t, x) -> (n_species, n_species)`.
  - `conservation_laws(crn) -> np.ndarray` shape `(n_laws, n_species)` (left null space of the stoichiometry matrix).
  - `encode_value(v, scale=1.0) -> (plus, minus)`; `decode_rail(x, plus_idx, minus_idx) -> float`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_crn.py
import numpy as np
import pytest
from crn import (Reaction, CRN, stoich_matrix, mass_action_rates, mass_action_rhs,
                 mass_action_jac, conservation_laws, encode_value, decode_rail)


def _AB():
    # A (0) <-> B (1): forward k0 (A->B), reverse k1 (B->A)
    rxns = [Reaction(((0, 1),), ((1, 1),), 0), Reaction(((1, 1),), ((0, 1),), 1)]
    return CRN(2, rxns, 2)


def test_stoich_matrix():
    S = stoich_matrix(_AB())
    # reaction 0 consumes A makes B; reaction 1 the reverse
    assert S.tolist() == [[-1, 1], [1, -1]]


def test_mass_action_rates():
    crn = _AB()
    r = mass_action_rates(crn, np.array([2.0, 3.0]), np.array([0.5, 1.0]))
    assert r == pytest.approx([0.5 * 2.0, 1.0 * 3.0])


def test_rhs_matches_hand_value():
    crn = _AB()
    f = mass_action_rhs(crn, np.array([0.5, 1.0]))
    d = f(0.0, np.array([2.0, 3.0]))
    # dA/dt = -0.5*2 + 1.0*3 = 2.0 ; dB/dt = +0.5*2 - 1.0*3 = -2.0
    assert d == pytest.approx([2.0, -2.0])


def test_jacobian_matches_finite_difference():
    crn = _AB()
    k = np.array([0.5, 1.0])
    f, J = mass_action_rhs(crn, k), mass_action_jac(crn, k)
    x = np.array([2.0, 3.0])
    eps = 1e-6
    fd = np.zeros((2, 2))
    for j in range(2):
        xp = x.copy(); xp[j] += eps
        xm = x.copy(); xm[j] -= eps
        fd[:, j] = (f(0, xp) - f(0, xm)) / (2 * eps)
    assert J(0, x) == pytest.approx(fd, abs=1e-5)


def test_conservation_law_total_mass():
    # A<->B conserves A+B: the law vector [1,1] is in the left null space
    laws = conservation_laws(_AB())
    assert laws.shape[0] == 1
    lv = laws[0] / laws[0, 0]
    assert lv == pytest.approx([1.0, 1.0])


def test_dual_rail_roundtrip():
    p, m = encode_value(0.7, scale=2.0)
    assert (p, m) == pytest.approx((1.4, 0.0))
    p, m = encode_value(-0.5, scale=2.0)
    assert (p, m) == pytest.approx((0.0, 1.0))
    assert decode_rail(np.array([1.4, 0.3]), 0, 1) == pytest.approx(1.1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_crn.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'crn'`.

- [ ] **Step 3: Write minimal implementation**

```python
# crn.py
"""Mass-action chemical reaction network model: data structures, the polynomial RHS
d[X]/dt = S @ rates, its analytic Jacobian, conserved-moiety extraction, and dual-rail
encode/decode. The RHS/Jacobian here are the engine the BDF solver integrates and the
adjoint differentiates. Each species appears at most once on each side of a reaction."""
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from scipy.linalg import null_space


@dataclass(frozen=True)
class Reaction:
    reactants: Tuple        # ((species_index, coeff), ...)
    products: Tuple         # ((species_index, coeff), ...)
    k_index: int            # index into the rate-constant vector k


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
    x = np.asarray(x, float)
    k = np.asarray(k, float)
    rates = np.empty(len(crn.reactions))
    for r, rx in enumerate(crn.reactions):
        v = k[rx.k_index]
        for (i, c) in rx.reactants:
            v *= x[i] ** c
        rates[r] = v
    return rates


def mass_action_rhs(crn, k):
    S = stoich_matrix(crn)

    def f(t, x):
        return S @ mass_action_rates(crn, x, k)
    return f


def mass_action_jac(crn, k):
    S = stoich_matrix(crn)
    k = np.asarray(k, float)

    def J(t, x):
        x = np.asarray(x, float)
        n = crn.n_species
        drates = np.zeros((len(crn.reactions), n))      # d rate_r / d x_j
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
    """Rows span the left null space of S: vectors l with l^T S = 0, i.e. d(l.x)/dt = 0."""
    S = stoich_matrix(crn)
    ns = null_space(S.T)            # columns are vectors y with S^T y = 0
    return ns.T


def encode_value(v, scale=1.0):
    """Dual-rail encode a signed value: (plus, minus), value = plus - minus, one rail zero."""
    a = scale * abs(v)
    return (a, 0.0) if v >= 0 else (0.0, a)


def decode_rail(x, plus_idx, minus_idx):
    return float(x[plus_idx] - x[minus_idx])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_crn.py -q`
Expected: PASS (6 passed).

- [ ] **Step 5: Commit**

```bash
git add crn.py tests/test_crn.py
git commit -m "$(cat <<'EOF'
feat: mass-action CRN model, RHS, Jacobian, conservation laws

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: The `relax` seam (`solver.py`)

**Files:**
- Create: `solver.py`
- Test: `tests/test_solver.py`

**Interfaces:**
- Consumes: `mass_action_rhs`, `mass_action_jac`, `mass_action_rates` (crn).
- Produces:
  - `relax(crn, k, x0, clamp, t_max=300.0, rtol=1e-7, atol=1e-10, residual_tol=1e-5) -> x_ss (n_species,)`. `clamp` is `{species_index: fixed_value}` (chemostat: derivative forced to 0, value held). Raises `RuntimeError` if BDF fails or the returned state is not steady on the free species.
  - `reaction_fluxes(crn, x, k) -> (n_reactions,)` (alias for `mass_action_rates`, named for the learning rules).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_solver.py
import numpy as np
import pytest
from crn import Reaction, CRN
from solver import relax, reaction_fluxes


def _AB():
    rxns = [Reaction(((0, 1),), ((1, 1),), 0), Reaction(((1, 1),), ((0, 1),), 1)]
    return CRN(2, rxns, 2)


def test_reversible_reaches_equilibrium_constant():
    # A<->B, kf=2, kr=1 => at equilibrium B/A = kf/kr = 2, total A+B conserved = 3
    crn = _AB()
    x = relax(crn, np.array([2.0, 1.0]), np.array([3.0, 0.0]), clamp={})
    assert x[0] + x[1] == pytest.approx(3.0, abs=1e-6)        # conservation
    assert x[1] / x[0] == pytest.approx(2.0, abs=1e-4)        # equilibrium constant


def test_steady_residual_small():
    crn = _AB()
    x = relax(crn, np.array([2.0, 1.0]), np.array([3.0, 0.0]), clamp={})
    from crn import mass_action_rhs
    assert np.max(np.abs(mass_action_rhs(crn, np.array([2.0, 1.0]))(0, x))) < 1e-5


def test_clamp_holds_species():
    # clamp A at 5.0; B relaxes to kf/kr * A = 10.0
    crn = _AB()
    x = relax(crn, np.array([2.0, 1.0]), np.array([5.0, 0.0]), clamp={0: 5.0})
    assert x[0] == pytest.approx(5.0)
    assert x[1] == pytest.approx(10.0, abs=1e-4)


def test_reaction_fluxes_at_state():
    crn = _AB()
    r = reaction_fluxes(crn, np.array([2.0, 3.0]), np.array([0.5, 1.0]))
    assert r == pytest.approx([1.0, 3.0])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_solver.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'solver'`.

- [ ] **Step 3: Write minimal implementation**

```python
# solver.py
"""The relax seam: integrate the mass-action ODEs to steady state with a stiff BDF solver,
holding clamped species fixed (chemostat). Ported idiom from self-assembly/npp_cell2.py
(relax2/relax_fast: scipy.integrate.solve_ivp(method='BDF') for stiff relaxation). The
analytic Jacobian is passed to the solver (jac=) to speed and stabilize the stiff solve,
and a steady-state residual gate refuses to return a non-steady state."""
import numpy as np
from scipy.integrate import solve_ivp
from crn import mass_action_rhs, mass_action_jac, mass_action_rates


def reaction_fluxes(crn, x, k):
    return mass_action_rates(crn, x, k)


def relax(crn, k, x0, clamp, t_max=300.0, rtol=1e-7, atol=1e-10, residual_tol=1e-5):
    k = np.asarray(k, float)
    x0 = np.asarray(x0, float).copy()
    clamped = np.array(sorted(clamp), int) if clamp else np.array([], int)
    for i, v in clamp.items():
        x0[i] = v
    f = mass_action_rhs(crn, k)
    Jf = mass_action_jac(crn, k)

    def rhs(t, x):
        xx = x.copy()
        for i, v in clamp.items():
            xx[i] = v
        d = f(t, xx)
        if clamped.size:
            d[clamped] = 0.0
        return d

    def jac(t, x):
        xx = x.copy()
        for i, v in clamp.items():
            xx[i] = v
        Jm = Jf(t, xx)
        if clamped.size:
            Jm[clamped, :] = 0.0
        return Jm

    sol = solve_ivp(rhs, (0.0, t_max), x0, method="BDF", jac=jac,
                    rtol=rtol, atol=atol, t_eval=[t_max])
    if not sol.success:
        raise RuntimeError(f"relax: BDF failed: {sol.message}")
    xs = sol.y[:, -1]
    for i, v in clamp.items():
        xs[i] = v
    res = f(0.0, xs)
    if clamped.size:
        res[clamped] = 0.0
    m = float(np.max(np.abs(res))) if res.size else 0.0
    if m > residual_tol:
        raise RuntimeError(f"relax: not steady (max|residual|={m:.2e} > {residual_tol:.0e}); "
                           f"raise t_max or check the network")
    return xs
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_solver.py -q`
Expected: PASS (4 passed). If `test_reversible_reaches_equilibrium_constant` is not steady, raise `t_max`.

- [ ] **Step 5: Commit**

```bash
git add solver.py tests/test_solver.py
git commit -m "$(cat <<'EOF'
feat: relax seam over BDF with steady-state residual gate

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: The dual-rail chemical-MLP builder (`crn.py`, append)

**Files:**
- Modify: `crn.py` (append)
- Test: `tests/test_crn.py` (append)

**Interfaces:**
- Produces:
  - `Layout(n_in, n_hidden, in_plus, in_minus, bias, hid_plus, hid_minus, out_plus, out_minus, trainable)` (dataclass; `in_plus[i]`/`in_minus[i]` are species indices of input `i`'s rails; `bias` is the bias species index; `out_plus`/`out_minus` are the output rail indices; `trainable` is the int array of `k`-indices the rules update).
  - `chemical_mlp(n_in, n_hidden, gamma=1.0, k_ann=50.0, w_init=1.0, seed=0) -> (crn, layout, k0)`. Builds a 2-layer dual-rail network: input rails (clamped) + a bias rail (clamped to 1), a hidden layer with linear catalytic production from inputs (signed via differential `+`/`-` rate pairs), hidden degradation (`gamma`) and dual-rail annihilation (`k_ann`, the nonlinearity), then the same input→hidden motif from hidden→output. `k0` is the initial rate vector (degradation/annihilation fixed; trainable connection rates set to `w_init`).
  - `input_clamp(layout, x_in, scale=1.0) -> dict` — the chemostat clamp `{species: value}` for one input pattern `x_in` (length `n_in`, values in `{-1,+1}`), including the bias rail.
  - `base_state(crn) -> np.ndarray` — an all-zeros initial `x0` of length `n_species`.

- [ ] **Step 1: Write the failing test (append to `tests/test_crn.py`)**

```python
def test_chemical_mlp_topology_and_conservation_free_of_inputs():
    from crn import chemical_mlp, conservation_laws
    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=3)
    assert len(lay.in_plus) == 2 and len(lay.hid_plus) == 3
    assert k0.shape[0] == crn.n_rates
    # trainable indices are a strict subset of the rate vector (degradation/annihilation fixed)
    assert lay.trainable.max() < crn.n_rates and len(lay.trainable) < crn.n_rates


def test_null_anchor_zero_output_separation():
    # uniform weights + symmetric +/- rails => output ~ 0 for every input (weights, not
    # topology, must separate). With equal +/- connection rates the net weight is zero.
    import numpy as np
    from crn import chemical_mlp, input_clamp, base_state, decode_rail
    from solver import relax
    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=3, w_init=1.0)
    outs = []
    for xin in ([1, 1], [1, -1], [-1, 1], [-1, -1]):
        clamp = input_clamp(lay, np.array(xin, float))
        x = relax(crn, k0, base_state(crn), clamp)
        outs.append(decode_rail(x, lay.out_plus, lay.out_minus))
    assert np.allclose(outs, 0.0, atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_crn.py -q`
Expected: FAIL with `ImportError: cannot import name 'chemical_mlp'`.

- [ ] **Step 3: Write minimal implementation (append to `crn.py`)**

```python
# --- appended to crn.py ---
from dataclasses import field


@dataclass
class Layout:
    n_in: int
    n_hidden: int
    in_plus: list
    in_minus: list
    bias: int
    hid_plus: list
    hid_minus: list
    out_plus: int
    out_minus: int
    trainable: np.ndarray


def chemical_mlp(n_in, n_hidden, gamma=1.0, k_ann=50.0, w_init=1.0, seed=0):
    """Dual-rail 2-layer mass-action net. Signed trainable weights are realized as a
    differential pair of positive catalytic rates (k_plus feeds same-sign rail, k_minus
    feeds opposite-sign rail; net weight = (k_plus - k_minus)/gamma). The dual-rail
    annihilation H+ + H- -> 0 is the nonlinearity. Inputs + bias are clamped (chemostat)."""
    # species layout
    idx = 0
    in_plus, in_minus = [], []
    for _ in range(n_in):
        in_plus.append(idx); in_minus.append(idx + 1); idx += 2
    bias = idx; idx += 1                                   # bias rail (clamped to 1)
    hid_plus, hid_minus = [], []
    for _ in range(n_hidden):
        hid_plus.append(idx); hid_minus.append(idx + 1); idx += 2
    out_plus = idx; out_minus = idx + 1; idx += 2
    n_species = idx

    reactions, k_vals, trainable = [], [], []

    def add_rxn(reactants, products, k_value, is_trainable):
        kix = len(k_vals)
        k_vals.append(k_value)
        if is_trainable:
            trainable.append(kix)
        reactions.append(Reaction(tuple(reactants), tuple(products), kix))

    def connect(src_plus, src_minus, dst_plus, dst_minus):
        # differential pair of catalytic productions: net dst += (k+ - k-)*(src+ - src-)
        add_rxn(((src_plus, 1),), ((src_plus, 1), (dst_plus, 1)), w_init, True)    # k+ : +->+
        add_rxn(((src_minus, 1),), ((src_minus, 1), (dst_minus, 1)), w_init, True)  # k+ : -->-
        add_rxn(((src_plus, 1),), ((src_plus, 1), (dst_minus, 1)), w_init, True)    # k- : +->-
        add_rxn(((src_minus, 1),), ((src_minus, 1), (dst_plus, 1)), w_init, True)   # k- : -->+

    # input(+bias) -> hidden
    srcs = list(zip(in_plus, in_minus)) + [(bias, bias)]   # bias uses one rail as both
    for (sp, sm) in srcs:
        for q in range(n_hidden):
            connect(sp, sm, hid_plus[q], hid_minus[q])
    # hidden degradation + annihilation (fixed, not trainable)
    for q in range(n_hidden):
        add_rxn(((hid_plus[q], 1),), (), gamma, False)
        add_rxn(((hid_minus[q], 1),), (), gamma, False)
        add_rxn(((hid_plus[q], 1), (hid_minus[q], 1)), (), k_ann, False)
    # hidden(+bias) -> output
    srcs2 = list(zip(hid_plus, hid_minus)) + [(bias, bias)]
    for (sp, sm) in srcs2:
        connect(sp, sm, out_plus, out_minus)
    # output degradation + annihilation
    add_rxn(((out_plus, 1),), (), gamma, False)
    add_rxn(((out_minus, 1),), (), gamma, False)
    add_rxn(((out_plus, 1), (out_minus, 1)), (), k_ann, False)

    crn = CRN(n_species, reactions, len(k_vals))
    lay = Layout(n_in, n_hidden, in_plus, in_minus, bias, hid_plus, hid_minus,
                 out_plus, out_minus, np.array(trainable, int))
    return crn, lay, np.array(k_vals, float)


def input_clamp(layout, x_in, scale=1.0):
    """Chemostat clamp for one pattern. x_in entries in {-1,+1}; bias rail clamped to 1."""
    clamp = {}
    for i, v in enumerate(x_in):
        p, m = encode_value(float(v), scale)
        clamp[layout.in_plus[i]] = p
        clamp[layout.in_minus[i]] = m
    clamp[layout.bias] = 1.0
    return clamp


def base_state(crn):
    return np.zeros(crn.n_species)
```

Note on the null-anchor: with `w_init` equal on the `k+` and `k-` rails, every net weight `(k+ − k−)` is exactly 0, so the output is 0 for all inputs — the topology alone separates nothing; only trained (asymmetric) weights can. The bias "rail" reuses one species index for both `+`/`−` source slots so a single clamped bias species feeds both output rails through the differential pair (its net contribution is also 0 until trained).

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_crn.py -q`
Expected: PASS (8 passed).

- [ ] **Step 5: Commit**

```bash
git add crn.py tests/test_crn.py
git commit -m "$(cat <<'EOF'
feat: dual-rail chemical-MLP builder with differential signed weights

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 4: Tasks, metrics & verdict (`tasks.py`)

**Files:**
- Create: `tasks.py`
- Test: `tests/test_tasks.py`

**Interfaces:**
- Produces:
  - `xor_data() -> (X (4,2), y (4,))`; `parity_data(n=3) -> (X (2**n, n), y (2**n,))`; `regression_data(n_samples=8, seed=0) -> (X (P,2), y (P,))` (smooth `y = x1*x2`). All `X` entries in `{-1,+1}` for parity/xor; targets in `{-1,+1}` for parity (`y = Π x_i`), real for regression.
  - `separation(outputs, y) -> float` — two-sided class separation `(min positive-class output − max negative-class output) / (std(outputs)+eps)`.
  - `task_error(outputs, y) -> float` — normalized MSE.
  - `verdict(rule_score, ceiling_score, sign_match, rho, noise_floor, *, is_classification, k=3.0, tol=0.18, sm=0.9, rho_thresh=0.85, loosened=False) -> dict` with `status` in `PASS`/`AMBIGUOUS`/`BOUNDARY`/`FORECLOSE`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_tasks.py
import numpy as np
import pytest
from tasks import xor_data, parity_data, regression_data, separation, task_error, verdict


def test_parity_targets_are_product_of_bits():
    X, y = parity_data(3)
    assert X.shape == (8, 3) and y.shape == (8,)
    assert np.all(np.isin(X, [-1, 1]))
    assert y == pytest.approx(np.prod(X, axis=1))


def test_xor_is_parity2():
    X, y = xor_data()
    assert X.shape == (4, 2)
    assert y == pytest.approx(np.prod(X, axis=1))


def test_separation_extremes():
    y = np.array([1, 1, -1, -1.0])
    perfect = np.array([2.0, 3.0, -2.0, -3.0])      # classes cleanly split
    assert separation(perfect, y) > 0
    mixed = np.array([1.0, -1.0, 1.0, -1.0])         # interleaved
    assert separation(mixed, y) < 0


def test_task_error_zero_and_positive():
    y = np.array([0.4, 0.6])
    assert task_error(y, y) == pytest.approx(0.0)
    assert task_error(y + 0.1, y) > 0.0


def test_verdict_branches():
    # PASS: rule reaches ceiling, aligned, separation above noise floor
    v = verdict(0.9, 0.95, 0.97, 0.95, noise_floor=0.1, is_classification=True)
    assert v["status"] == "PASS"
    # BOUNDARY: ceiling separates but rule does not
    v = verdict(0.05, 0.95, 0.2, 0.1, noise_floor=0.1, is_classification=True)
    assert v["status"] == "BOUNDARY"
    # FORECLOSE: even the ceiling cannot separate
    v = verdict(0.0, 0.05, 0.0, 0.0, noise_floor=0.1, is_classification=True)
    assert v["status"] == "FORECLOSE"
    # AMBIGUOUS: learns + separates but only under a loosened bar
    v = verdict(0.8, 0.95, 0.6, 0.6, noise_floor=0.1, is_classification=True, loosened=True)
    assert v["status"] == "AMBIGUOUS"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_tasks.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'tasks'`.

- [ ] **Step 3: Write minimal implementation**

```python
# tasks.py
"""Tasks (XOR/parity-2, parity-3, smooth regression), the two-sided separation metric and
normalized error, and the pre-registered verdict logic. Parity uses +/-1 encoding with
target = product of bits. The separation/verdict idioms are ported from
self-assembly/stage1_network.py (two-sided separation; SNR-vs-noise-floor verdict)."""
import numpy as np
import itertools


def parity_data(n=3):
    X = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    y = np.prod(X, axis=1)
    return X, y


def xor_data():
    return parity_data(2)


def regression_data(n_samples=8, seed=0):
    """Smooth analog multiplication y = x1*x2 with CONTINUOUS inputs -- the near-equilibrium
    probe for the keystone (spec sec 11.1): weak, continuous drive is where the coupled-
    learning contrast is most likely to track the gradient."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    y = X[:, 0] * X[:, 1]
    return X, y


def separation(outputs, y):
    outputs = np.asarray(outputs, float)
    y = np.asarray(y, float)
    pos, neg = outputs[y > 0], outputs[y < 0]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    gap = pos.min() - neg.max()
    return float(gap / (outputs.std() + 1e-12))


def task_error(outputs, y):
    outputs = np.asarray(outputs, float)
    y = np.asarray(y, float)
    return float(np.mean((outputs - y) ** 2) / (np.var(y) + 1e-12))


def verdict(rule_score, ceiling_score, sign_match, rho, noise_floor, *,
            is_classification, k=3.0, tol=0.18, sm=0.9, rho_thresh=0.85, loosened=False):
    """rule_score/ceiling_score are separation (classification, higher=better) or
    1/(1+error) proxies (regression). PASS requires the rule to reach the ceiling, clear
    the noise floor (classification), and align (coupled-learning). A loosened-bar result
    that still learns lands on AMBIGUOUS, never PASS (spec sec 3.1 / 5.3)."""
    if is_classification:
        ceiling_separates = ceiling_score >= k * noise_floor
        rule_separates = rule_score >= k * noise_floor
    else:
        ceiling_separates = ceiling_score >= 0.5
        rule_separates = rule_score >= 0.5
    reaches = rule_score >= ceiling_score * (1.0 - tol)
    aligned = (sign_match >= sm) and (rho >= rho_thresh)

    if not ceiling_separates:
        status = "FORECLOSE"
    elif rule_separates and reaches and aligned and not loosened:
        status = "PASS"
    elif rule_separates and (reaches or loosened):
        status = "AMBIGUOUS"
    else:
        status = "BOUNDARY"
    return {"status": status, "rule_score": float(rule_score),
            "ceiling_score": float(ceiling_score), "sign_match": float(sign_match),
            "rho": float(rho), "noise_floor": float(noise_floor), "loosened": bool(loosened)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_tasks.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add tasks.py tests/test_tasks.py
git commit -m "$(cat <<'EOF'
feat: tasks, two-sided separation, normalized error, verdict logic

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 5: The audit hook (`audit.py`)

**Files:**
- Create: `audit.py`
- Test: `tests/test_audit.py`

**Interfaces:**
- Produces: constants `OFFLINE`, `PHYSICS_LOCAL`, `CO_LOCATED`, `HALF_CO_LOCATED`; `AuditLog` with `.record(provenance, n=1)`, `.summary() -> dict`, `.assert_pure(provenance) -> True | raises`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_audit.py
import pytest
from audit import AuditLog, OFFLINE, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED


def test_pure_physics_local():
    log = AuditLog()
    log.record(PHYSICS_LOCAL, 40)
    log.record(PHYSICS_LOCAL, 40)
    assert log.summary()["fraction"][PHYSICS_LOCAL] == pytest.approx(1.0)
    assert log.assert_pure(PHYSICS_LOCAL) is True


def test_mixed_run_flagged():
    log = AuditLog()
    log.record(CO_LOCATED, 5)
    log.record(HALF_CO_LOCATED, 5)
    with pytest.raises(AssertionError):
        log.assert_pure(CO_LOCATED)


def test_summary_counts():
    log = AuditLog()
    log.record(OFFLINE, 7)
    log.record(PHYSICS_LOCAL, 3)
    s = log.summary()
    assert s["counts"][OFFLINE] == 7 and s["counts"][PHYSICS_LOCAL] == 3
    assert s["total"] == 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_audit.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'audit'`.

- [ ] **Step 3: Write minimal implementation**

```python
# audit.py
"""The audit hook: makes "who computes the update?" a logged, checkable fact. Every weight
change is tagged at its source. Headline runs assert their provenance is pure (spec sec 6)."""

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
        s = self.summary()
        other = {p: c for p, c in s["counts"].items() if p != provenance and c > 0}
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

### Task 6: Adjoint gradient, FD cross-check, alignment (`baselines.py`)

**Files:**
- Create: `baselines.py`
- Test: `tests/test_baselines.py`

**Interfaces:**
- Consumes: `relax` (solver); `stoich_matrix`, `mass_action_jac`, `mass_action_rates`, `decode_rail` (crn); `input_clamp`, `base_state` (crn); `task_error` (tasks).
- Produces:
  - `forward_outputs(crn, k, lay, X, scale=1.0) -> outputs (P,)` — relax each pattern (inputs clamped, output free), decode the output rail.
  - `loss(crn, k, lay, X, y, scale=1.0) -> float` — `0.5 * mean_p (out_p - y_p)^2`.
  - `adjoint_gradient(crn, k, lay, X, y, scale=1.0) -> grad (len(trainable),)` — `dL/dk` over the trainable indices, by the steady-state adjoint.
  - `fd_gradient(crn, k, lay, X, y, scale=1.0, eps=1e-6) -> grad (len(trainable),)` — central-difference cross-check.
  - `gradient_alignment(a, b) -> {sign_match, rho, cosine}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_baselines.py
import numpy as np
import pytest
from crn import chemical_mlp
from tasks import xor_data
from baselines import adjoint_gradient, fd_gradient, gradient_alignment


def test_adjoint_matches_finite_difference():
    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=2, seed=0)
    # break the +/- symmetry so the gradient is nontrivial
    rng = np.random.default_rng(1)
    k = k0.copy()
    k[lay.trainable] = rng.uniform(0.3, 1.5, size=len(lay.trainable))
    X, y = xor_data()
    ga = adjoint_gradient(crn, k, lay, X, y)
    fd = fd_gradient(crn, k, lay, X, y)
    assert ga == pytest.approx(fd, abs=1e-4)


def test_gradient_alignment_extremes():
    v = np.array([1.0, -2.0, 3.0, -0.5])
    same = gradient_alignment(v, v)
    assert same["sign_match"] == pytest.approx(1.0)
    assert same["cosine"] == pytest.approx(1.0)
    opp = gradient_alignment(v, -v)
    assert opp["sign_match"] == pytest.approx(0.0)
    assert opp["cosine"] == pytest.approx(-1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_baselines.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'baselines'`.

- [ ] **Step 3: Write minimal implementation**

```python
# baselines.py
"""The offline 'CPU computes the update' control plus the gradient machinery the keystone
needs. The true loss gradient is the steady-state adjoint (dL/dk = -lambda^T dF/dk, one
linear solve through the mass-action Jacobian, reused across all trainable params), and is
validated against finite differences (the source of truth for sign/magnitude). Loss
L = 0.5 * mean_patterns (out - target)^2, out = [out+] - [out-]."""
import numpy as np
from crn import stoich_matrix, mass_action_jac, mass_action_rates, decode_rail, input_clamp, base_state
from solver import relax


def _free_indices(crn, clamp):
    return np.array([i for i in range(crn.n_species) if i not in clamp], int)


def forward_outputs(crn, k, lay, X, scale=1.0):
    outs = np.empty(len(X))
    for p, xin in enumerate(X):
        x = relax(crn, k, base_state(crn), input_clamp(lay, xin, scale))
        outs[p] = decode_rail(x, lay.out_plus, lay.out_minus)
    return outs


def loss(crn, k, lay, X, y, scale=1.0):
    outs = forward_outputs(crn, k, lay, X, scale)
    return float(0.5 * np.mean((outs - y) ** 2))


def adjoint_gradient(crn, k, lay, X, y, scale=1.0):
    k = np.asarray(k, float)
    S = stoich_matrix(crn)
    Jfun = mass_action_jac(crn, k)
    P = len(X)
    grad = np.zeros(len(lay.trainable))
    for p, xin in enumerate(X):
        clamp = input_clamp(lay, xin, scale)
        free = _free_indices(crn, clamp)
        fpos = {int(s): j for j, s in enumerate(free)}
        x = relax(crn, k, base_state(crn), clamp)
        J = Jfun(0.0, x)
        Jff = J[np.ix_(free, free)]
        out = decode_rail(x, lay.out_plus, lay.out_minus)
        e = (out - y[p]) / P                                  # d(mean loss)/d out
        dLdx = np.zeros(len(free))
        dLdx[fpos[lay.out_plus]] += e
        dLdx[fpos[lay.out_minus]] -= e
        lam = np.linalg.solve(Jff.T, dLdx)                    # Jff^T lambda = dL/dx_free
        # dF/dk_r restricted to free rows: S[free, r] * activity_r, activity_r = rate_r/k_r
        rates = mass_action_rates(crn, x, k)
        for gi, r in enumerate(lay.trainable):
            rx = crn.reactions[r]
            kr = k[rx.k_index]
            activity = rates[r] / kr if kr != 0 else 0.0
            dFdk_free = S[free, r] * activity
            grad[gi] += -lam @ dFdk_free
    return grad


def fd_gradient(crn, k, lay, X, y, scale=1.0, eps=1e-6):
    k = np.asarray(k, float)
    grad = np.zeros(len(lay.trainable))
    for gi, r in enumerate(lay.trainable):
        kp = k.copy(); kp[r] += eps
        km = k.copy(); km[r] -= eps
        grad[gi] = (loss(crn, kp, lay, X, y, scale) - loss(crn, km, lay, X, y, scale)) / (2 * eps)
    return grad


def gradient_alignment(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    sign_match = float(np.mean(np.sign(a) == np.sign(b)))
    rho = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return {"sign_match": sign_match, "rho": rho, "cosine": cosine}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_baselines.py -q`
Expected: PASS (2 passed). If `test_adjoint_matches_finite_difference` fails by a global sign, flip the sign of the `grad[gi] += -lam @ dFdk_free` accumulation — **FD is the source of truth** (Global Constraints). If it fails by magnitude, check the `1/P` mean factor matches `loss`.

- [ ] **Step 5: Commit**

```bash
git add baselines.py tests/test_baselines.py
git commit -m "$(cat <<'EOF'
feat: steady-state adjoint gradient + FD cross-check + alignment

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 7: Offline optimizer ceiling + representability gate (`baselines.py`, append)

**Files:**
- Modify: `baselines.py` (append)
- Test: `tests/test_baselines.py` (append)

**Interfaces:**
- Consumes: `adjoint_gradient`, `loss`, `forward_outputs` (baselines); `OFFLINE`, `AuditLog` (audit); `separation` (tasks).
- Produces: `offline_fit(crn, k0, lay, X, y, *, w_min=1e-4, w_max=50.0, maxiter=200, scale=1.0, audit=None, use_de=False) -> {k, loss, outputs}` — minimize the loss over the trainable indices with L-BFGS-B (adjoint gradient) or `differential_evolution` (`use_de=True`, gradient-free, for parity if L-BFGS-B stalls). Tags every evaluation `OFFLINE` in the audit.

- [ ] **Step 1: Write the failing test (append to `tests/test_baselines.py`)**

```python
def test_offline_separates_xor():
    import numpy as np
    from crn import chemical_mlp
    from tasks import xor_data, separation
    from baselines import offline_fit, forward_outputs
    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=4, seed=0)
    X, y = xor_data()
    res = offline_fit(crn, k0, lay, X, y, maxiter=300)
    outs = res["outputs"]
    # the ceiling should separate XOR: positive class outputs above negative class
    assert separation(outs, y) > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_baselines.py::test_offline_separates_xor -q`
Expected: FAIL with `ImportError: cannot import name 'offline_fit'`.

- [ ] **Step 3: Write minimal implementation (append to `baselines.py`)**

```python
# --- appended to baselines.py ---
from scipy.optimize import minimize, differential_evolution
from audit import OFFLINE


def offline_fit(crn, k0, lay, X, y, *, w_min=1e-4, w_max=50.0, maxiter=200,
                scale=1.0, audit=None, use_de=False):
    """Offline ceiling: fit trainable rate constants to the task. The CPU computes the
    update (audit-tagged OFFLINE) -- this is the representability control, not learning."""
    k = np.asarray(k0, float).copy()
    tr = lay.trainable

    def setk(theta):
        kk = k.copy()
        kk[tr] = np.clip(theta, w_min, w_max)
        return kk

    def fobj(theta):
        if audit is not None:
            audit.record(OFFLINE, len(tr))
        return loss(crn, setk(theta), lay, X, y, scale)

    if use_de:
        bounds = [(w_min, w_max)] * len(tr)
        r = differential_evolution(fobj, bounds, maxiter=maxiter, tol=1e-8, seed=0, polish=True)
        theta = r.x
    else:
        def fgrad(theta):
            return adjoint_gradient(crn, setk(theta), lay, X, y, scale)
        r = minimize(fobj, k[tr], jac=fgrad, method="L-BFGS-B",
                     bounds=[(w_min, w_max)] * len(tr), options={"maxiter": maxiter})
        theta = r.x

    kbest = setk(theta)
    return {"k": kbest, "loss": loss(crn, kbest, lay, X, y, scale),
            "outputs": forward_outputs(crn, kbest, lay, X, scale)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_baselines.py -q`
Expected: PASS (3 passed). If L-BFGS-B fails to separate XOR, re-run with `use_de=True` in the test, or increase `n_hidden`. **This is the representability probe (spec §11.3):** if neither L-BFGS-B nor DE separates parity-3 later, that is a representational FORECLOSE — grow `n_hidden`/nonlinearity or record the foreclosure with its binding constraint.

- [ ] **Step 5: Commit**

```bash
git add baselines.py tests/test_baselines.py
git commit -m "$(cat <<'EOF'
feat: offline-optimizer ceiling (representability gate)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Milestone 1 — the keystone: chemical coupled-learning (Tasks 8–9)

*The heart. Build the two-phase contrastive rule, then measure whether its local update tracks the true gradient as β→0.*

---

### Task 8: The coupled-learning rule (`coupled_learning.py`)

**Files:**
- Create: `coupled_learning.py`
- Test: `tests/test_coupled_learning.py`

**Interfaces:**
- Consumes: `relax`, `reaction_fluxes` (solver); `input_clamp`, `base_state`, `decode_rail` (crn); `OFFLINE`/`PHYSICS_LOCAL`/`AuditLog` (audit); `forward_outputs`, `loss` (baselines); `task_error`/`separation` (tasks).
- Produces:
  - `free_phase(crn, k, lay, xin, scale=1.0) -> (x_ss, fluxes)` — inputs clamped, output free.
  - `nudged_phase(crn, k, lay, xin, target, beta, free_out, scale=1.0) -> (x_ss, fluxes)` — additionally clamp the output rail toward `free_out + beta*(target - free_out)`.
  - `local_update(crn, k, lay, X, y, beta, eta, scale=1.0, audit=None) -> dtheta (len(trainable),)` — `(eta/beta) * mean_p [ fluxes_nudged - fluxes_free ]` on the trainable reactions.
  - `train(crn, k0, lay, X, y, *, beta, eta, epochs, w_min=1e-4, w_max=50.0, scale=1.0, audit=None) -> {k, history, outputs}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_coupled_learning.py
import numpy as np
import pytest
from crn import chemical_mlp
from tasks import xor_data, task_error
from coupled_learning import free_phase, nudged_phase, train
from audit import AuditLog, PHYSICS_LOCAL


def test_nudge_moves_output_toward_target():
    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=3, seed=0)
    k = k0.copy()
    rng = np.random.default_rng(2)
    k[lay.trainable] = rng.uniform(0.3, 1.5, size=len(lay.trainable))
    xin = np.array([1.0, -1.0])
    xf, _ = free_phase(crn, k, lay, xin)
    from crn import decode_rail
    free_out = decode_rail(xf, lay.out_plus, lay.out_minus)
    target = free_out + 1.0
    xn, _ = nudged_phase(crn, k, lay, xin, target, beta=0.1, free_out=free_out)
    nud_out = decode_rail(xn, lay.out_plus, lay.out_minus)
    assert free_out < nud_out <= target + 1e-9


def test_training_runs_and_is_physics_local():
    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    res = train(crn, k0, lay, X, y, beta=0.05, eta=0.2, epochs=40, audit=audit)
    assert len(res["history"]) == 40
    assert audit.assert_pure(PHYSICS_LOCAL) is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coupled_learning.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'coupled_learning'`.

- [ ] **Step 3: Write minimal implementation**

```python
# coupled_learning.py
"""The heart: the two-phase chemical coupled-learning rule (Stern/Hexner/Rocks/Liu PRX 2021
form; eqprop limit, Scellier-Bengio 2017). Free phase clamps inputs; nudged phase also
drives the output rail a small step toward the target; each trainable reaction updates from
the LOCAL flux contrast between the two relaxed states. No global error signal touches a
weight -- the audit point made concrete. The exact local observable (steady-state reaction
flux) is the spec's default; if the keystone (Task 9) shows poor alignment, switch to the
integrated extent and re-run -- FD is the arbiter, do not fudge to force a pass."""
import numpy as np
from solver import relax, reaction_fluxes
from crn import input_clamp, base_state, decode_rail
from audit import PHYSICS_LOCAL
from baselines import forward_outputs


def free_phase(crn, k, lay, xin, scale=1.0):
    x = relax(crn, k, base_state(crn), input_clamp(lay, xin, scale))
    return x, reaction_fluxes(crn, x, k)


def nudged_phase(crn, k, lay, xin, target, beta, free_out, scale=1.0):
    clamp = input_clamp(lay, xin, scale)
    nud = free_out + beta * (target - free_out)
    # clamp the output rail to the nudged value (dual rail: put it all on the sign of nud)
    if nud >= 0:
        clamp[lay.out_plus] = nud; clamp[lay.out_minus] = 0.0
    else:
        clamp[lay.out_plus] = 0.0; clamp[lay.out_minus] = -nud
    x = relax(crn, k, base_state(crn), clamp)
    return x, reaction_fluxes(crn, x, k)


def local_update(crn, k, lay, X, y, beta, eta, scale=1.0, audit=None):
    tr = lay.trainable
    contrast = np.zeros(len(tr))
    P = len(X)
    for p, xin in enumerate(X):
        xf, sf = free_phase(crn, k, lay, xin, scale)
        free_out = decode_rail(xf, lay.out_plus, lay.out_minus)
        xn, sn = nudged_phase(crn, k, lay, xin, y[p], beta, free_out, scale)
        contrast += (sn[tr] - sf[tr])
    contrast /= P
    if audit is not None:
        audit.record(PHYSICS_LOCAL, len(tr))
    return (eta / beta) * contrast


def train(crn, k0, lay, X, y, *, beta, eta, epochs, w_min=1e-4, w_max=50.0, scale=1.0, audit=None):
    from tasks import task_error
    k = np.asarray(k0, float).copy()
    tr = lay.trainable
    history = []
    for _ in range(epochs):
        outs = forward_outputs(crn, k, lay, X, scale)
        history.append(task_error(outs, y))
        dtheta = local_update(crn, k, lay, X, y, beta, eta, scale, audit=audit)
        k[tr] = np.clip(k[tr] + dtheta, w_min, w_max)
    outs = forward_outputs(crn, k, lay, X, scale)
    return {"k": k, "history": history, "outputs": outs}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_coupled_learning.py -q`
Expected: PASS (2 passed). `test_training_runs_and_is_physics_local` only asserts the loop runs and stays physics-local — **whether it reduces error is the Task 9/11 measurement**, not asserted here.

- [ ] **Step 5: Commit**

```bash
git add coupled_learning.py tests/test_coupled_learning.py
git commit -m "$(cat <<'EOF'
feat: two-phase chemical coupled-learning rule (the heart)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

### Task 9: KEYSTONE — does the local update track the true gradient? (measurement)

**Files:**
- Modify: `tests/test_coupled_learning.py` (append)
- Create: `docs/superpowers/findings/2026-06-18-keystone-alignment.md` (the measurement record)

**Interfaces:**
- Consumes: `local_update` (coupled_learning); `adjoint_gradient`, `gradient_alignment` (baselines).

**This is a MEASUREMENT task (Global Constraints).** It records whether the chemical contrast aligns with `−∇L` as β→0. A strong result supports PASS; a weak result is the spec's risk §11.1 finding (a driven, non-equilibrium CRN need not be a gradient flow) — documented, **not** fudged. The hard-pass part of the test is only that alignment is *measurable and improves toward small β on the friendly smooth task*; the numeric threshold is recorded, and the §3.1 contingency governs any loosening.

- [ ] **Step 1: Write the measurement test (append to `tests/test_coupled_learning.py`)**

```python
def test_keystone_alignment_vs_beta_smooth_task():
    import numpy as np
    from crn import chemical_mlp
    from tasks import regression_data
    from coupled_learning import local_update
    from baselines import adjoint_gradient, gradient_alignment

    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=4, seed=0)
    k = k0.copy()
    rng = np.random.default_rng(3)
    k[lay.trainable] = rng.uniform(0.3, 1.5, size=len(lay.trainable))
    X, y = regression_data(n_samples=4, seed=0)
    neg_grad = -adjoint_gradient(crn, k, lay, X, y)

    rhos = []
    for beta in (0.2, 0.05, 0.01):
        dtheta = local_update(crn, k, lay, X, y, beta=beta, eta=1.0)
        rhos.append(gradient_alignment(dtheta, neg_grad)["rho"])

    # MACHINERY assertion (must hold): alignment is finite and computed at every beta.
    assert all(np.isfinite(r) for r in rhos)
    # MEASUREMENT assertion (records the central bet): smaller beta should not be worse.
    # If this fails, you have hit spec risk 11.1 -- record it, run the drive-sweep and
    # reversibility probes, downgrade to AMBIGUOUS. Do NOT change the rule to force it.
    assert rhos[-1] >= rhos[0] - 0.1
```

- [ ] **Step 2: Run the measurement**

Run: `python -m pytest tests/test_coupled_learning.py::test_keystone_alignment_vs_beta_smooth_task -q`
Expected: PASS if the contrast tracks the gradient on the near-equilibrium smooth task. If the *measurement* assertion fails, this is a finding, not a bug — proceed to Step 3 and record it; then apply the §11.1 probes (detailed-balance check, drive sweep, reversibility ablation) before deciding the verdict.

- [ ] **Step 3: Record the measurement**

Write `docs/superpowers/findings/2026-06-18-keystone-alignment.md` with an **Observed** section (the `rho` at each β, on the smooth task and on parity-3; sign-match; whether alignment improves as β→0) and a separate **Interpretation** section (does the chemical contrast track the gradient? if it degrades with drive, cite the §11.1 drive-sweep as the cause). Keep observation and interpretation apart (portfolio convention).

- [ ] **Step 4: Commit**

```bash
git add tests/test_coupled_learning.py docs/superpowers/findings/2026-06-18-keystone-alignment.md
git commit -m "$(cat <<'EOF'
test+findings: keystone alignment measurement (local rule vs true gradient)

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
- Consumes: `relax`, `reaction_fluxes` (solver); `input_clamp`, `base_state`, `decode_rail`, `encode_value` (crn); `CO_LOCATED`/`HALF_CO_LOCATED`/`AuditLog` (audit); `forward_outputs` (baselines); `task_error` (tasks).
- Produces:
  - `chemical_error(out, target, k_ann=50.0, t=50.0) -> float` — the **chemical comparator**: pool `P = out⁺+target⁻`, `M = out⁻+target⁺`, relax the annihilation `P + M -> 0`, and return the signed residual `P − M == out − target` as computed by the chemistry.
  - `cpu_error(out, target) -> float` — the off-chemistry error (CPU subtraction).
  - `hebbian_update(crn, k, lay, X, y, eta, scale=1.0, comparator=True, audit=None) -> dtheta` — three-factor rule `Δθ_r ∝ eta * mean_p [ reactant_r * product_r * reward_p ]` over trainable reactions, with `reward_p` from the chemical comparator (`comparator=True`, tagged `CO_LOCATED`) or CPU (`comparator=False`, tagged `HALF_CO_LOCATED`).
  - `train(crn, k0, lay, X, y, *, eta, epochs, comparator=True, w_min=1e-4, w_max=50.0, scale=1.0, audit=None) -> {k, history, outputs}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_autocatalysis.py
import numpy as np
import pytest
from crn import chemical_mlp
from tasks import xor_data
from autocatalysis import chemical_error, cpu_error, train
from audit import AuditLog, CO_LOCATED, HALF_CO_LOCATED


def test_chemical_comparator_matches_cpu_error():
    # the chemical annihilation residual must equal out - target
    for out, tgt in [(0.8, 0.3), (-0.5, 0.4), (0.2, 0.2)]:
        assert chemical_error(out, tgt) == pytest.approx(out - tgt, abs=1e-3)


def test_train_comparator_is_co_located():
    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    res = train(crn, k0, lay, X, y, eta=0.05, epochs=20, comparator=True, audit=audit)
    assert len(res["history"]) == 20
    assert audit.assert_pure(CO_LOCATED) is True


def test_train_cpu_reward_is_half_co_located():
    crn, lay, k0 = chemical_mlp(n_in=2, n_hidden=4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    train(crn, k0, lay, X, y, eta=0.05, epochs=5, comparator=False, audit=audit)
    assert audit.assert_pure(HALF_CO_LOCATED) is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_autocatalysis.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'autocatalysis'`.

- [ ] **Step 3: Write minimal implementation**

```python
# autocatalysis.py
"""The dual-role bracket: reward-modulated autocatalysis -- the product reshapes the
reaction. A three-factor Hebbian update grows each trainable reaction's effective rate from
the co-activity of its reactant x product x a reward signal. The reward is computed either
by a CHEMICAL COMPARATOR (annihilate the output rail against the target rail; the residual
is the error -- fully co-located, nothing external) or on the CPU (half co-located). The
audit distinguishes the two points on the 'who computes the update?' spectrum (spec sec 3.2)."""
import numpy as np
from solver import relax, reaction_fluxes
from crn import (Reaction, CRN, input_clamp, base_state, decode_rail, encode_value)
from audit import CO_LOCATED, HALF_CO_LOCATED
from baselines import forward_outputs


def chemical_error(out, target, k_ann=50.0, t=50.0):
    """Chemical comparator for out - target, computed by annihilation (not CPU subtraction).
    out - target = (out+ - out-) - (tgt+ - tgt-) = (out+ + tgt-) - (out- + tgt+). So pool
    P = out+ + tgt- (the 'plus' pool) and M = out- + tgt+ (the 'minus' pool), then let
    P + M -> 0 annihilate to completion; the surviving residual P - M == out - target."""
    # species: 0 = P (plus pool), 1 = M (minus pool)
    op, om = encode_value(out)
    tp, tm = encode_value(target)
    P0 = op + tm        # out's plus rail + target's minus rail
    M0 = om + tp        # out's minus rail + target's plus rail
    rxns = [Reaction(((0, 1), (1, 1)), (), 0)]      # P + M -> 0
    crn = CRN(2, rxns, 1)
    x = relax(crn, np.array([k_ann]), np.array([P0, M0]), clamp={}, t_max=t)
    return float(x[0] - x[1])


def cpu_error(out, target):
    return float(out - target)


def hebbian_update(crn, k, lay, X, y, eta, scale=1.0, comparator=True, audit=None):
    tr = lay.trainable
    upd = np.zeros(len(tr))
    P = len(X)
    for p, xin in enumerate(X):
        x = relax(crn, k, base_state(crn), input_clamp(lay, xin, scale))
        out = decode_rail(x, lay.out_plus, lay.out_minus)
        reward = -(chemical_error(out, y[p]) if comparator else cpu_error(out, y[p]))
        for gi, r in enumerate(tr):
            rx = crn.reactions[r]
            pre = np.prod([x[i] ** c for (i, c) in rx.reactants]) if rx.reactants else 0.0
            post = np.prod([x[i] ** c for (i, c) in rx.products]) if rx.products else 0.0
            upd[gi] += pre * post * reward
    upd /= P
    if audit is not None:
        audit.record(CO_LOCATED if comparator else HALF_CO_LOCATED, len(tr))
    return eta * upd


def train(crn, k0, lay, X, y, *, eta, epochs, comparator=True,
          w_min=1e-4, w_max=50.0, scale=1.0, audit=None):
    from tasks import task_error
    k = np.asarray(k0, float).copy()
    tr = lay.trainable
    history = []
    for _ in range(epochs):
        outs = forward_outputs(crn, k, lay, X, scale)
        history.append(task_error(outs, y))
        dtheta = hebbian_update(crn, k, lay, X, y, eta, scale, comparator, audit=audit)
        k[tr] = np.clip(k[tr] + dtheta, w_min, w_max)
    outs = forward_outputs(crn, k, lay, X, scale)
    return {"k": k, "history": history, "outputs": outs}
```

Note: the three-factor `pre * post * reward` is the discrete-epoch image of the autocatalytic meta-reaction `d[C_r]/dt ∝ [reactant]·[product]·[reward]`; the catalyst-concentration weight is realized as the connection's effective rate (spec §3.2). Reward is `−error` so the update climbs toward the target.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_autocatalysis.py -q`
Expected: PASS (3 passed). Whether autocatalysis *learns parity-3* is the Task 11 measurement — **expected to be the weakest spectrum point** (no hidden-layer credit assignment; spec §11.2).

- [ ] **Step 5: Commit**

```bash
git add autocatalysis.py tests/test_autocatalysis.py
git commit -m "$(cat <<'EOF'
feat: reward-modulated autocatalysis (dual-role bracket; chemical comparator)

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
- Consumes: everything above.
- Produces: `run(config=None) -> dict` mapping `"<task>/<rule>" -> {rule_score, ceiling_score, sign_match, rho, verdict, audit_fraction}`, plus a top-level `audit` summary; `main()` prints a table and writes `experiment_results.json`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_experiment.py
from experiment import run


def test_run_smoke_emits_verdicts_and_is_honest():
    res = run({"epochs": 12, "offline_maxiter": 60, "beta": 0.05, "eta": 0.15,
               "auto_eta": 0.05, "n_hidden": 4})
    # at least the XOR cells exist for both chemical rules + offline
    assert "xor/coupled" in res and "xor/autocatalysis_chem" in res
    for key, cell in res.items():
        if key == "audit":
            continue
        assert cell["verdict"]["status"] in ("PASS", "AMBIGUOUS", "BOUNDARY", "FORECLOSE")
    # headline coupled-learning run is 100% physics-local (honest audit)
    assert res["xor/coupled"]["audit_fraction"] == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_experiment.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'experiment'`.

- [ ] **Step 3: Write minimal implementation**

```python
# experiment.py
"""Driver: run each learning rule on each task, compare to the offline ceiling, measure
gradient alignment (coupled-learning), and emit the per-(task, rule) verdict table + JSON.
Answers 'who computes the update?' with a logged, asserted audit trail (spec sec 5, 6)."""
import json
import numpy as np
from crn import chemical_mlp
from tasks import xor_data, parity_data, separation, verdict
from audit import AuditLog, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED
from baselines import offline_fit, adjoint_gradient, gradient_alignment
import coupled_learning
import autocatalysis

DEFAULT = {"epochs": 60, "offline_maxiter": 200, "beta": 0.02, "eta": 0.15,
           "auto_eta": 0.05, "n_hidden": 4, "noise_floor": 0.05, "scale": 1.0}
TASKS = {"xor": xor_data, "parity3": lambda: parity_data(3)}


def _coupled_cell(crn, lay, k0, X, y, cfg, ceiling_sep):
    audit = AuditLog()
    res = coupled_learning.train(crn, k0, lay, X, y, beta=cfg["beta"], eta=cfg["eta"],
                                 epochs=cfg["epochs"], scale=cfg["scale"], audit=audit)
    neg_grad = -adjoint_gradient(crn, res["k"], lay, X, y, cfg["scale"])
    dtheta = coupled_learning.local_update(crn, res["k"], lay, X, y, cfg["beta"], 1.0, cfg["scale"])
    align = gradient_alignment(dtheta, neg_grad)
    sep = separation(res["outputs"], y)
    v = verdict(sep, ceiling_sep, align["sign_match"], align["rho"],
                cfg["noise_floor"], is_classification=True)
    return {"rule_score": sep, "ceiling_score": ceiling_sep, "sign_match": align["sign_match"],
            "rho": align["rho"], "verdict": v,
            "audit_fraction": audit.summary()["fraction"].get(PHYSICS_LOCAL, 0.0)}


def _auto_cell(crn, lay, k0, X, y, cfg, ceiling_sep, comparator):
    audit = AuditLog()
    res = autocatalysis.train(crn, k0, lay, X, y, eta=cfg["auto_eta"], epochs=cfg["epochs"],
                              comparator=comparator, scale=cfg["scale"], audit=audit)
    sep = separation(res["outputs"], y)
    # autocatalysis is not a gradient rule: report alignment as n/a (1.0 sign placeholder off)
    v = verdict(sep, ceiling_sep, 1.0, 1.0, cfg["noise_floor"], is_classification=True)
    prov = CO_LOCATED if comparator else HALF_CO_LOCATED
    return {"rule_score": sep, "ceiling_score": ceiling_sep, "sign_match": float("nan"),
            "rho": float("nan"), "verdict": v,
            "audit_fraction": audit.summary()["fraction"].get(prov, 0.0)}


def run(config=None):
    cfg = dict(DEFAULT)
    if config:
        cfg.update(config)
    out, master = {}, AuditLog()
    for tname, tfn in TASKS.items():
        X, y = tfn()
        n_in = X.shape[1]
        crn, lay, k0 = chemical_mlp(n_in=n_in, n_hidden=cfg["n_hidden"], seed=0)
        # offline ceiling (representability gate)
        offa = AuditLog()
        ceiling = offline_fit(crn, k0, lay, X, y, maxiter=cfg["offline_maxiter"],
                              scale=cfg["scale"], audit=offa)
        ceiling_sep = separation(ceiling["outputs"], y)
        out[f"{tname}/offline_ceiling"] = {
            "rule_score": ceiling_sep, "ceiling_score": ceiling_sep, "sign_match": float("nan"),
            "rho": float("nan"),
            "verdict": {"status": "FORECLOSE" if ceiling_sep < cfg["noise_floor"] * 3 else "n/a"},
            "audit_fraction": offa.summary()["fraction"].get("offline", 0.0)}
        out[f"{tname}/coupled"] = _coupled_cell(crn, lay, k0, X, y, cfg, ceiling_sep)
        out[f"{tname}/autocatalysis_chem"] = _auto_cell(crn, lay, k0, X, y, cfg, ceiling_sep, True)
        out[f"{tname}/autocatalysis_cpu"] = _auto_cell(crn, lay, k0, X, y, cfg, ceiling_sep, False)
    out["audit"] = master.summary()
    return out


def main():
    res = run()
    hdr = f"{'task/rule':<28}{'rule':>9}{'ceiling':>9}{'sign':>7}{'rho':>7}{'verdict':>11}"
    print(hdr)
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
Expected: a printed per-(task, rule) verdict table and `experiment_results.json`. **The verdicts are the result** — record them; do not retune to force a particular outcome.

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

## Final verification

- [ ] **Run the full suite**

Run: `python -m pytest -q`
Expected: all machinery tests pass (`test_crn`, `test_solver`, `test_tasks`, `test_audit`, `test_baselines`, `test_coupled_learning` machinery, `test_autocatalysis`, `test_experiment`). The keystone measurement assertion records the central bet.

- [ ] **Reproduce the headline result**

Run: `python experiment.py`
Expected: the verdict table + `experiment_results.json`. Confirm `audit_fraction == 1.0` for `*/coupled` (physics-local) and for `*/autocatalysis_chem` (co-located).

- [ ] **Record findings**

Write `docs/superpowers/findings/2026-06-18-crn-findings.md` with an **Observed** section (the full verdict table; the keystone alignment-vs-β numbers; the offline ceiling separations for XOR and parity-3; the audit fractions) and a separate **Interpretation** section (which rule learned which task; where on the audit spectrum learning survived; whether the §11.1 non-equilibrium degradation appeared; whether parity-3 is representable but not locally learnable — the representability-vs-learnability verdict). Keep observation and interpretation apart. Commit it.

---

## Self-review notes (author check against the spec)

- **Spec §2 architecture (dual-rail chemical MLP, `relax` seam):** Tasks 1–3. ✓
- **Spec §2.5 numerics (BDF, conservation, residual gate, Jacobian shared):** Tasks 1, 2. ✓
- **Spec §3.0 offline ceiling + §11.3 representability gate:** Task 7. ✓
- **Spec §3.1 coupled-learning + §5.2 keystone + sign-via-test + §3.1 contingency:** Tasks 8, 9. ✓
- **Spec §3.2 autocatalysis (chemical comparator + CPU reward, both audit variants):** Task 10. ✓
- **Spec §3.3 four-point audit spectrum + §6 audit purity assertions:** Tasks 5, 10, 11. ✓
- **Spec §4 tasks (XOR, parity-3, smooth regression) + metrics:** Task 4. ✓
- **Spec §5.1 adjoint built up front + FD cross-check:** Task 6. ✓
- **Spec §5.3 verdict (PASS/AMBIGUOUS/BOUNDARY/FORECLOSE):** Task 4 + Task 11. ✓
- **Spec §11 risk probes (drive sweep, reversibility, null-anchor, residual gate):** null-anchor Task 3; residual gate Task 2; drive-sweep/reversibility referenced in Task 9 findings. ✓ (the drive-sweep and reversibility ablation are run *if* the keystone degrades — Task 9 Step 2/3.)
- **House pattern, port-not-import, commit trailer, machinery-vs-measurement:** Global Constraints + each task. ✓
- **Repo setup (spec §10):** handled by the separate post-plan step, not a code task. ✓
