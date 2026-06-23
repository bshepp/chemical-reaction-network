# Noise Studies (C: read-noise tax · D: molecular stochasticity) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run two pre-registered noise studies on the chemical substrate — C: is the contrastive (two-read) coupled-learning update read-noise-fragile (H5)? D: does molecular stochasticity (Gillespie SSA) help or tax the driven net?

**Architecture:** C adds a read-noise hook over the existing energy-net coupled-learning rule (noise on the relaxed unit *values* feeding the co-activity contrast; independent vs common-mode control; β-sweep at fixed effective lr) — no new solver. D adds a new exact Gillespie SSA integrator (`gillespie.py`, propensity = Ω·mass_action_rate(N/Ω), reusing `crn.py`) and sweeps system size Ω at fixed offline-fit driven-net weights (D1, computation) plus optional stochastic learning (D2).

**Tech Stack:** numpy, scipy (already present); no new deps. Flat root modules + `tests/` (conftest puts root on path). House pattern: functions return numbers; each runnable module has `main()` printing a table + dumping JSON.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-06-22-noise-studies-chemical-ep-design.md` (frozen pre-registration — do NOT retune thresholds to the result).
- Energy weights clipped `[−8, 8]`; driven rates clipped `[1e-4, 50]`. Reductions are full-batch means over patterns.
- Effective lr held fixed across C's β-sweep: `η = 0.17·β`.
- `σ` is a **fraction of the value span** (`SPAN = 2.0`); read-noise std in value units = `σ·SPAN`. `σ_realistic = 0.01`.
- Audit: C records `PHYSICS_LOCAL` (read noise is a measurement non-ideality, not a change in who computes the update).
- Commit trailer on every commit: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
- Machinery tasks (1, 2a, 4, 5, 6a) have HARD pass/fail tests. The sweep/verdict steps (3, 6b, 7) are MEASUREMENTS → documented findings, never a test failure.

---

# Phase C — read-noise tax (energy net; XOR + parity-3)

### Task 1: read-noise machinery (`noise_read.py`)

**Files:**
- Create: `noise_read.py`
- Test: `tests/test_noise_read.py`

**Interfaces:**
- Consumes: `energy.coactivity(net, x)`, `energy.hopfield_net`, `coupled_learning.free_phase/nudged_phase/local_update`, `baselines.forward_outputs`, `audit.AuditLog/PHYSICS_LOCAL`.
- Produces: `SPAN=2.0`; `_relaxed_units(lay) -> [(plus,minus), ...]`; `noisy_coactivity(net, lay, x, eps) -> np.ndarray(n_weights)`; `noisy_local_update(net, w, lay, X, y, beta, eta, sigma, rng, common_mode, audit=None) -> np.ndarray(n_weights)`; `noisy_train(net, w0, lay, X, y, *, beta, eta, epochs, sigma, rng, common_mode, w_max=8.0, audit=None) -> {"w","outputs"}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_noise_read.py
import numpy as np
import pytest
from energy import hopfield_net
from coupled_learning import local_update
from tasks import xor_data
from noise_read import noisy_local_update, noisy_coactivity, _relaxed_units, SPAN


def test_sigma_zero_reproduces_noiseless_update():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    rng = np.random.default_rng(0)
    clean = local_update(net, w0, lay, X, y, beta=0.3, eta=0.05)
    noisy = noisy_local_update(net, w0, lay, X, y, beta=0.3, eta=0.05,
                               sigma=0.0, rng=rng, common_mode=False)
    assert np.allclose(clean, noisy, atol=1e-12)


def test_common_mode_cancels_more_than_independent():
    # At the SAME sigma, common-mode read noise must perturb the update FAR less than
    # independent noise (the shared eps cancels in the free-nudged contrast).
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    clean = local_update(net, w0, lay, X, y, beta=0.1, eta=0.017)
    dev_cm, dev_ind = [], []
    for s in range(8):
        cm = noisy_local_update(net, w0, lay, X, y, beta=0.1, eta=0.017, sigma=0.05,
                                rng=np.random.default_rng(s), common_mode=True)
        ind = noisy_local_update(net, w0, lay, X, y, beta=0.1, eta=0.017, sigma=0.05,
                                 rng=np.random.default_rng(s), common_mode=False)
        dev_cm.append(np.linalg.norm(cm - clean))
        dev_ind.append(np.linalg.norm(ind - clean))
    # independent deviation is several-fold larger than common-mode (the subtraction is the cause)
    assert np.mean(dev_ind) > 3.0 * np.mean(dev_cm)


def test_noisy_coactivity_shape_and_noiseless_identity():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    from energy import relax_energy, init_state, input_clamp, coactivity
    x = relax_energy(net, w0, init_state(net, lay), input_clamp(lay, np.array([1.0, -1.0])))
    zero = np.zeros(len(_relaxed_units(lay)))
    assert np.allclose(noisy_coactivity(net, lay, x, zero), coactivity(net, x), atol=1e-12)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_noise_read.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'noise_read'`.

- [ ] **Step 3: Write `noise_read.py`**

```python
# noise_read.py
"""Experiment C: read noise in the two-phase training relaxations. The coupled-learning update is
the contrast of co-activities between free and nudged phases -- a difference of two physical reads.
We add Gaussian read noise to the relaxed unit VALUES that feed that contrast (independent per phase
= real two-read noise; common-mode = same sample both phases = the isolating control). Because
coactivity_k == value_i*value_j exactly, perturbing values then calling coactivity gives the noisy
read. Inputs/bias are clamped (imposed, not measured) -> noise only on the relaxed units
(hidden + output). See spec 2026-06-22-noise-studies-chemical-ep-design.md."""
import numpy as np
from energy import coactivity
from coupled_learning import free_phase, nudged_phase
from baselines import forward_outputs
from audit import PHYSICS_LOCAL

SPAN = 2.0  # dual-rail value in [-1, 1]


def _relaxed_units(lay):
    """The measured (relaxed) units: hidden + output. Clamped input/bias are imposed, not read."""
    return list(lay.hid_units) + [lay.out_unit]


def _perturb_values(x, units, eps):
    xp = np.asarray(x, float).copy()
    for (p, m), e in zip(units, eps):
        xp[p] += e / 2.0
        xp[m] -= e / 2.0   # value = x[p]-x[m] shifts by e
    return xp


def noisy_coactivity(net, lay, x, eps):
    """Co-activity from the relaxed-unit values perturbed by read noise vector eps (one per unit)."""
    return coactivity(net, _perturb_values(x, _relaxed_units(lay), eps))


def noisy_local_update(net, w, lay, X, y, beta, eta, sigma, rng, common_mode, audit=None):
    units = _relaxed_units(lay)
    std = sigma * SPAN
    contrast = np.zeros(net.n_weights)
    P = len(X)

    def draw():
        return rng.normal(0.0, std, len(units)) if std > 0 else np.zeros(len(units))

    for p, xin in enumerate(X):
        xf, _ = free_phase(net, w, lay, xin)
        free_out = lay.value_of(xf, lay.out_unit)
        xn, _ = nudged_phase(net, w, lay, xin, y[p], beta, free_out)
        if common_mode:
            eps = draw()
            cf, cn = noisy_coactivity(net, lay, xf, eps), noisy_coactivity(net, lay, xn, eps)
        else:
            cf, cn = noisy_coactivity(net, lay, xf, draw()), noisy_coactivity(net, lay, xn, draw())
        contrast += (cf - cn)
    contrast /= P
    if audit is not None:
        audit.record(PHYSICS_LOCAL, net.n_weights)
    return (eta / beta) * contrast


def noisy_train(net, w0, lay, X, y, *, beta, eta, epochs, sigma, rng, common_mode,
                w_max=8.0, audit=None):
    w = np.asarray(w0, float).copy()
    for _ in range(epochs):
        w = np.clip(w + noisy_local_update(net, w, lay, X, y, beta, eta, sigma, rng,
                                           common_mode, audit), -w_max, w_max)
    return {"w": w, "outputs": forward_outputs(net, w, lay, X)}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_noise_read.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add noise_read.py tests/test_noise_read.py
git commit -m "feat(C): read-noise machinery for the contrastive update (independent vs common-mode)"
```

---

### Task 2: sweep driver + frozen `classify_c` (`noise_read.py` additions)

**Files:**
- Modify: `noise_read.py` (append the sweep + classifier + `main`)
- Test: `tests/test_noise_read.py` (append classifier tests)

**Interfaces:**
- Produces: `sweep_read(tasks, sigmas, betas, conditions, n_seeds, *, epochs=250, eff_lr=0.17, hidden=4) -> {(task,sigma,beta,cond): mean_sep}`; `sigma_star(results, task, beta, cond, sigmas, noise_floor=0.05) -> float`; `classify_c(results, task, sigmas, betas, sigma_realistic=0.01) -> str`.
- `tasks` arg shape: `{"xor": (X, y, 2), "parity3": (X, y, 3)}`. `conditions = ["independent", "common"]`.

- [ ] **Step 1: Write the failing classifier tests** (synthetic results — no training, fast and deterministic)

```python
# append to tests/test_noise_read.py
from noise_read import classify_c, sigma_star

_SIGS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
_BETAS = [0.3, 0.03]


def _mk(ind_star, cm_star, ind_star_hi):
    # build a results dict where independent forecloses at ind_star (beta=0.03) / ind_star_hi
    # (beta=0.3) and common-mode at cm_star (beta=0.03); separation 1.0 above, 0.0 below.
    r = {}
    for t in ("xor",):
        for b, istar in ((0.03, ind_star), (0.3, ind_star_hi)):
            for cond, star in (("independent", istar), ("common", cm_star if b == 0.03 else 1e9)):
                for s in _SIGS:
                    r[(t, s, b, cond)] = 0.0 if (s >= star and s > 0) else 1.0
    return r


def test_classify_c_confirmed():
    # independent forecloses at 1e-4 (<=1e-3), common-mode only at 1e-1 (>=10x), worse at small beta
    r = _mk(ind_star=1e-4, cm_star=1e-1, ind_star_hi=1e-2)
    assert classify_c(r, "xor", _SIGS, _BETAS) == "CONFIRMED"


def test_classify_c_exception():
    # never forecloses below realistic (independent star = inf)
    r = _mk(ind_star=1e9, cm_star=1e9, ind_star_hi=1e9)
    assert classify_c(r, "xor", _SIGS, _BETAS) == "EXCEPTION"


def test_sigma_star_picks_first_foreclosure():
    r = {("xor", s, 0.03, "independent"): (0.0 if s >= 1e-2 and s > 0 else 1.0) for s in _SIGS}
    assert sigma_star(r, "xor", 0.03, "independent", _SIGS) == 1e-2
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_noise_read.py -q`
Expected: FAIL with `ImportError: cannot import name 'classify_c'`.

- [ ] **Step 3: Append the sweep + classifier + `main` to `noise_read.py`**

```python
# --- append to noise_read.py ---
from energy import hopfield_net
from tasks import xor_data, parity_data, separation


def sweep_read(tasks, sigmas, betas, conditions, n_seeds, *, epochs=250, eff_lr=0.17, hidden=4):
    results = {}
    for tname, (X, y, n_in) in tasks.items():
        for beta in betas:
            eta = eff_lr * beta                 # hold effective lr fixed across the beta-sweep
            for cond in conditions:
                for sigma in sigmas:
                    seps = []
                    for s in range(n_seeds):
                        net, lay, w0 = hopfield_net(n_in, hidden, seed=s)
                        out = noisy_train(net, w0, lay, X, y, beta=beta, eta=eta, epochs=epochs,
                                          sigma=sigma, rng=np.random.default_rng(1000 + s),
                                          common_mode=(cond == "common"))
                        seps.append(separation(out["outputs"], y))
                    results[(tname, sigma, beta, cond)] = float(np.mean(seps))
    return results


def sigma_star(results, task, beta, cond, sigmas, noise_floor=0.05):
    """Smallest sigma>0 at which mean separation drops below 3*noise_floor; inf if never."""
    thresh = 3 * noise_floor
    for sigma in sorted(s for s in sigmas if s > 0):
        if results[(task, sigma, beta, cond)] < thresh:
            return sigma
    return float("inf")


def classify_c(results, task, sigmas, betas, sigma_realistic=0.01):
    """Frozen pre-registered verdict (spec 1.5)."""
    bmin, bmax = min(betas), max(betas)
    s_ind = sigma_star(results, task, bmin, "independent", sigmas)   # most-exposed beta
    s_cm = sigma_star(results, task, bmin, "common", sigmas)
    s_ind_hi = sigma_star(results, task, bmax, "independent", sigmas)
    if s_ind <= sigma_realistic / 10 and s_ind <= s_cm / 10 and s_ind <= s_ind_hi:
        return "CONFIRMED"
    if s_ind >= sigma_realistic:
        return "EXCEPTION"
    return "AMBIGUOUS"


def main():
    import json
    sigmas = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    betas = [0.3, 0.1, 0.03]
    conditions = ["independent", "common"]
    tasks = {"xor": (*xor_data(), 2), "parity3": (*parity_data(3), 3)}
    results = sweep_read(tasks, sigmas, betas, conditions, n_seeds=3)
    out = {f"{t}|{s}|{b}|{c}": v for (t, s, b, c), v in results.items()}
    verdicts = {t: classify_c(results, t, sigmas, betas) for t in tasks}
    with open("noise_read_results.json", "w") as f:
        json.dump({"results": out, "verdicts": verdicts, "sigma_realistic": 0.01}, f, indent=2)
    print(f"\n{'task':<8}{'beta':>6}{'cond':>12}  sep vs sigma")
    for t in tasks:
        for b in betas:
            for c in conditions:
                row = "  ".join(f"{results[(t,s,b,c)]:+.2f}" for s in sigmas)
                print(f"{t:<8}{b:>6}{c:>12}  {row}")
    print("\nverdicts:", verdicts)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_noise_read.py -q`
Expected: PASS (6 passed).

- [ ] **Step 5: Commit**

```bash
git add noise_read.py tests/test_noise_read.py
git commit -m "feat(C): read-noise sweep driver + frozen classify_c"
```

---

### Task 3: run the C sweep + findings (MEASUREMENT — not a test)

**Files:**
- Create: `noise_read_results.json` (generated)
- Create/append: `docs/superpowers/findings/2026-06-22-noise-studies.md`

- [ ] **Step 1: Smoke-run a tiny grid first** (catch errors cheaply before the full sweep)

Run:
```bash
python -c "from noise_read import sweep_read, classify_c, xor_data; \
sigs=[0.0,1e-2,1e-1]; betas=[0.3,0.03]; \
r=sweep_read({'xor':(*xor_data(),2)}, sigs, betas, ['independent','common'], 1, epochs=40); \
print(classify_c(r,'xor',sigs,betas)); print({k:round(v,2) for k,v in r.items()})"
```
Expected: runs without error in well under a minute; prints a verdict string + a small dict.

- [ ] **Step 2: Run the full sweep** (background; parity-3 dominates — may be 1–3 h)

Run: `python noise_read.py` (consider `run_in_background`; writes `noise_read_results.json`).
Expected: a table of separation vs σ per (task, β, condition) + the two verdicts.
If parity-3 is too slow locally: reduce `n_seeds` to 2 / trim σ grid first; if still infeasible, port to AWS via `infra/` (document the reduction in findings — never silently drop coverage).

- [ ] **Step 3: Write the C findings** (Observed | Interpretation strictly separated)

In `docs/superpowers/findings/2026-06-22-noise-studies.md`, add an **Observed** subsection with the σ\* table (independent vs common-mode, per β, per task), the verdict from `classify_c`, and the audit fraction (must be 100% physics-local). Add an **Interpretation** subsection mapping the result to the commons prediction (`contrastive-update-is-read-noise-fragile`, H5): CONFIRMED ⇒ 05's chemical EP carries the same two-read tax; EXCEPTION ⇒ a portfolio-relevant counterexample; note the β→0 trend.

- [ ] **Step 4: Commit**

```bash
git add noise_read_results.json docs/superpowers/findings/2026-06-22-noise-studies.md
git commit -m "findings(C): read-noise tax sweep result + verdict"
```

---

# Phase D — molecular stochasticity (Gillespie SSA; driven net; XOR)

### Task 4: Gillespie SSA integrator (`gillespie.py`) + A⇌B validation

**Files:**
- Create: `gillespie.py`
- Test: `tests/test_gillespie.py`

**Interfaces:**
- Consumes: `crn.mass_action_rates`, `crn.stoich_matrix`, `crn.CRN`, `crn.Reaction`.
- Produces: `ssa_steady(crn, k, omega, rng, *, init_conc, clamp=None, t_burn=20.0, t_window=80.0, max_events=2_000_000) -> np.ndarray(conc)` — exact SSA, propensity `a_r = omega * mass_action_rate(N/omega)`, clamped species held at `round(omega*conc)`, returns time-averaged concentration over `[t_burn, t_burn+t_window]`.

- [ ] **Step 1: Write the failing validation tests**

```python
# tests/test_gillespie.py
import numpy as np
import pytest
from crn import CRN, Reaction
from gillespie import ssa_steady


def _ab_crn():
    # A(0) <-> B(1):  A->B (k_index 0), B->A (k_index 1)
    return CRN(2, [Reaction(((0, 1),), ((1, 1),), 0), Reaction(((1, 1),), ((0, 1),), 1)], 2)


def test_ssa_mean_matches_deterministic_equilibrium_large_omega():
    crn = _ab_crn(); k = np.array([2.0, 1.0])  # A->B twice as fast -> [A]/[B] = k1/k0 = 0.5
    c = ssa_steady(crn, k, omega=2000.0, rng=np.random.default_rng(0),
                   init_conc={0: 1.0}, t_burn=20.0, t_window=200.0)
    total = c[0] + c[1]
    assert total == pytest.approx(1.0, abs=0.02)                 # conservation
    assert c[0] / c[1] == pytest.approx(0.5, rel=0.08)           # equilibrium ratio


def test_relative_fluctuation_scales_as_inv_sqrt_omega():
    # Coefficient of variation of the read should fall ~1/sqrt(omega): omega x100 -> ~x10 smaller.
    crn = _ab_crn(); k = np.array([1.0, 1.0])

    def cov(omega, seed):
        reads = [ssa_steady(crn, k, omega=omega, rng=np.random.default_rng(seed + i),
                            init_conc={0: 1.0}, t_burn=20.0, t_window=20.0)[0] for i in range(12)]
        return np.std(reads) / np.mean(reads)
    cov_lo, cov_hi = cov(30.0, 0), cov(3000.0, 100)
    assert cov_hi < cov_lo / 5.0          # ~sqrt(100)=10x; allow margin


def test_conservation_is_integer_exact():
    crn = _ab_crn(); k = np.array([1.5, 0.7])
    # with a small omega the integer total A+B must never drift from its initial value
    c = ssa_steady(crn, k, omega=50.0, rng=np.random.default_rng(3),
                   init_conc={0: 1.0}, t_burn=5.0, t_window=20.0)
    assert (c[0] + c[1]) == pytest.approx(1.0, abs=1e-9)         # 50/50 integer-preserved
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_gillespie.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'gillespie'`.

- [ ] **Step 3: Write `gillespie.py`**

```python
# gillespie.py
"""Exact Gillespie SSA for a mass-action CRN, with chemostat clamps and a time-averaged steady
read. Propensity a_r = omega * (deterministic mass-action rate at concentration N/omega), so the
SSA -> the deterministic ODE as omega -> inf and fluctuations scale ~1/sqrt(omega). Reuses crn.py.
Experiment D (spec 2026-06-22-noise-studies-chemical-ep-design.md)."""
import numpy as np
from crn import mass_action_rates, stoich_matrix


def ssa_steady(crn, k, omega, rng, *, init_conc, clamp=None, t_burn=20.0, t_window=80.0,
               max_events=2_000_000):
    """Run SSA to t_burn+t_window; return time-averaged concentration over [t_burn, t_burn+t_window].

    init_conc / clamp: dict {species_index: concentration}. Clamped species are held fixed
    (chemostat) at round(omega*conc) after every event. Concentration read = counts / omega.
    """
    S = np.rint(stoich_matrix(crn)).astype(np.int64)   # integer stoichiometry
    n = crn.n_species
    N = np.zeros(n)
    for i, v in (init_conc or {}).items():
        N[i] = round(omega * v)
    clamp = clamp or {}
    clamp_counts = {i: round(omega * v) for i, v in clamp.items()}
    for i, c in clamp_counts.items():
        N[i] = c

    t = 0.0
    acc = np.zeros(n)       # time-weighted accumulation of concentration over the window
    acc_t = 0.0
    win_lo, win_hi = t_burn, t_burn + t_window
    for _ in range(max_events):
        if t >= win_hi:
            break
        conc = N / omega
        a = omega * np.maximum(mass_action_rates(crn, conc, k), 0.0)
        a_tot = a.sum()
        if a_tot <= 0.0:                       # frozen state: it persists to win_hi
            if t < win_hi:
                lo = max(t, win_lo)
                acc += conc * max(0.0, win_hi - lo); acc_t += max(0.0, win_hi - lo)
            break
        tau = rng.exponential(1.0 / a_tot)
        t_next = t + tau
        lo, hi = max(t, win_lo), min(t_next, win_hi)   # overlap of [t,t_next] with the window
        if hi > lo:
            acc += conc * (hi - lo); acc_t += (hi - lo)
        r = rng.choice(len(crn.reactions), p=a / a_tot)
        N = N + S[:, r]
        np.maximum(N, 0, out=N)
        for i, c in clamp_counts.items():
            N[i] = c
        t = t_next
    return acc / acc_t if acc_t > 0 else N / omega
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_gillespie.py -q`
Expected: PASS (3 passed). (If `test_relative_fluctuation` is flaky, the SSA is correct but noisy — increase the per-omega sample count from 12 to 24, not the margin.)

- [ ] **Step 5: Commit**

```bash
git add gillespie.py tests/test_gillespie.py
git commit -m "feat(D): exact Gillespie SSA integrator + A<->B validation (mean->det, fluct~1/sqrt(omega))"
```

---

### Task 5: SSA forward for the driven net + driven offline fit (`noise_intrinsic.py`)

**Files:**
- Create: `noise_intrinsic.py`
- Test: `tests/test_noise_intrinsic.py`

**Interfaces:**
- Consumes: `driven.chemical_mlp/_input_clamp/forward_driven`, `gillespie.ssa_steady`, `baselines`-style fit, `tasks.xor_data/separation`.
- Produces: `ssa_forward_driven(crn, k, dlay, X, omega, rng, **ssa_kw) -> outputs(np.ndarray)`; `offline_fit_driven(crn, k0, dlay, X, y, *, maxiter=200) -> {"k","sep","outputs"}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_noise_intrinsic.py
import numpy as np
import pytest
from driven import chemical_mlp, forward_driven
from tasks import xor_data
from noise_intrinsic import ssa_forward_driven, offline_fit_driven


def test_ssa_forward_approaches_deterministic_as_omega_grows():
    crn, dlay, k = chemical_mlp(2, 4)
    X, y = xor_data()
    det = forward_driven(crn, k, dlay, X)
    big = ssa_forward_driven(crn, k, dlay, X, omega=4000.0, rng=np.random.default_rng(0),
                             t_burn=10.0, t_window=60.0)
    assert np.allclose(big, det, atol=0.15)   # SSA mean tracks the deterministic forward at large omega


def test_offline_fit_driven_improves_separation():
    crn, dlay, k0 = chemical_mlp(2, 4)
    X, y = xor_data()
    fit = offline_fit_driven(crn, k0, dlay, X, y, maxiter=60)
    base = __import__("tasks").separation(forward_driven(crn, k0, dlay, X), y)
    assert fit["sep"] >= base    # offline optimization does not worsen separation
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_noise_intrinsic.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'noise_intrinsic'`.

- [ ] **Step 3: Write the forward + offline fit in `noise_intrinsic.py`**

```python
# noise_intrinsic.py
"""Experiment D: molecular stochasticity (Gillespie SSA) on the driven mass-action net. D1
(primary, confound-free): at fixed offline-fit weights, sweep system size omega and measure task
separation under exact SSA execution vs the deterministic limit. D2 (optional): stochastic
learning. Spec 2026-06-22-noise-studies-chemical-ep-design.md."""
import numpy as np
from scipy.optimize import minimize
from driven import _input_clamp, forward_driven, fd_gradient_driven
from gillespie import ssa_steady
from tasks import separation


def ssa_forward_driven(crn, k, dlay, X, omega, rng, **ssa_kw):
    """Forward pass under SSA: per pattern, clamp inputs (chemostat), run SSA to a steady read,
    output = time-averaged (out_plus - out_minus)."""
    outs = np.empty(len(X))
    for p, xin in enumerate(X):
        clamp = _input_clamp(dlay, xin)
        c = ssa_steady(crn, k, omega, rng, init_conc=clamp, clamp=clamp, **ssa_kw)
        outs[p] = c[dlay.out_plus] - c[dlay.out_minus]
    return outs


def offline_fit_driven(crn, k0, dlay, X, y, *, maxiter=200, p_min=1e-4, p_max=50.0):
    """CPU offline ceiling for the driven net: L-BFGS on the trainable rates via the FD gradient."""
    tr = dlay.trainable
    k = np.asarray(k0, float).copy()

    def loss_at(ktr):
        kk = k.copy(); kk[tr] = ktr
        return float(0.5 * np.mean((forward_driven(crn, kk, dlay, X) - y) ** 2))

    def grad_at(ktr):
        kk = k.copy(); kk[tr] = ktr
        return fd_gradient_driven(crn, kk, dlay, X, y)

    r = minimize(loss_at, k[tr], jac=grad_at, method="L-BFGS-B",
                 bounds=[(p_min, p_max)] * len(tr), options={"maxiter": maxiter})
    k[tr] = r.x
    out = forward_driven(crn, k, dlay, X)
    return {"k": k, "sep": float(separation(out, y)), "outputs": out}
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_noise_intrinsic.py -q`
Expected: PASS (2 passed). (If `test_ssa_forward...` is borderline at atol=0.15, raise omega to 8000 — do NOT loosen atol; the point is SSA→deterministic.)

- [ ] **Step 5: Commit**

```bash
git add noise_intrinsic.py tests/test_noise_intrinsic.py
git commit -m "feat(D): SSA forward for the driven net + driven offline fit (the D1 operating point)"
```

---

### Task 6: D1 omega-sweep + frozen `classify_d` (`noise_intrinsic.py` additions)

**Files:**
- Modify: `noise_intrinsic.py`
- Test: `tests/test_noise_intrinsic.py`

**Interfaces:**
- Produces: `omega_sweep(crn, k, dlay, X, y, omegas, n_seeds, **ssa_kw) -> {omega: (mean_sep, std_sep)}`; `classify_d(sweep, sep_det) -> str` (NOISE-HELPS / NOISE-TAX / FLAT).

- [ ] **Step 1: Write the failing classifier tests** (synthetic)

```python
# append to tests/test_noise_intrinsic.py
from noise_intrinsic import classify_d


def test_classify_d_noise_helps():
    sweep = {10: (0.30, 0.01), 100: (0.25, 0.01), 1000: (0.16, 0.01)}  # finite omega beats det
    assert classify_d(sweep, sep_det=0.15) == "NOISE-HELPS"


def test_classify_d_noise_tax():
    sweep = {10: (0.02, 0.01), 100: (0.08, 0.01), 1000: (0.14, 0.01)}  # monotone down as omega falls
    assert classify_d(sweep, sep_det=0.15) == "NOISE-TAX"


def test_classify_d_flat():
    sweep = {10: (0.15, 0.01), 100: (0.15, 0.01), 1000: (0.15, 0.01)}
    assert classify_d(sweep, sep_det=0.15) == "FLAT"
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_noise_intrinsic.py -q`
Expected: FAIL with `ImportError: cannot import name 'classify_d'`.

- [ ] **Step 3: Append the sweep + classifier + `main`**

```python
# --- append to noise_intrinsic.py ---
from driven import chemical_mlp
from tasks import xor_data


def omega_sweep(crn, k, dlay, X, y, omegas, n_seeds, **ssa_kw):
    out = {}
    for omega in omegas:
        seps = [separation(ssa_forward_driven(crn, k, dlay, X, omega,
                                              np.random.default_rng(700 + omega_i * 13 + s), **ssa_kw), y)
                for omega_i, s in [(int(omega), s) for s in range(n_seeds)]]
        out[omega] = (float(np.mean(seps)), float(np.std(seps)))
    return out


def classify_d(sweep, sep_det):
    """Frozen pre-registered verdict (spec 2.4). margin = max(0.02, 2*max seed-std)."""
    omegas = sorted(sweep)
    means = [sweep[o][0] for o in omegas]
    margin = max(0.02, 2.0 * max(sweep[o][1] for o in omegas))
    if max(means) >= sep_det + margin:
        return "NOISE-HELPS"
    asc_with_omega = all(means[i] <= means[i + 1] + 1e-9 for i in range(len(means) - 1))
    if asc_with_omega and means[0] <= sep_det - margin:   # smallest omega (most noise) is worst
        return "NOISE-TAX"
    return "FLAT"


def main():
    import json
    crn, dlay, k0 = chemical_mlp(2, 4)
    X, y = xor_data()
    fit = offline_fit_driven(crn, k0, dlay, X, y, maxiter=200)   # R10: the D1 operating point
    omegas = [10, 30, 100, 300, 1000]
    sweep = omega_sweep(crn, fit["k"], dlay, X, y, omegas, n_seeds=5, t_burn=10.0, t_window=60.0)
    verdict = classify_d(sweep, fit["sep"])
    with open("noise_intrinsic_results.json", "w") as f:
        json.dump({"sep_det": fit["sep"], "sweep": {str(o): v for o, v in sweep.items()},
                   "verdict": verdict}, f, indent=2)
    print(f"driven XOR offline sep (det) = {fit['sep']:+.3f}")
    for o in omegas:
        print(f"  omega={o:<5} sep={sweep[o][0]:+.3f} +/- {sweep[o][1]:.3f}")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_noise_intrinsic.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add noise_intrinsic.py tests/test_noise_intrinsic.py
git commit -m "feat(D): D1 omega-sweep + frozen classify_d"
```

---

### Task 7: run D1 (+ optional D2) + findings (MEASUREMENT)

**Files:**
- Create: `noise_intrinsic_results.json` (generated)
- Append: `docs/superpowers/findings/2026-06-22-noise-studies.md`

- [ ] **Step 1: Time a single SSA relaxation first (R6 budget gate)**

Run:
```bash
python -c "import time,numpy as np; from driven import chemical_mlp,_input_clamp; from gillespie import ssa_steady; \
crn,dlay,k=chemical_mlp(2,4); t=time.perf_counter(); \
ssa_steady(crn,k,300.0,np.random.default_rng(0),init_conc=_input_clamp(dlay,[1,-1]),clamp=_input_clamp(dlay,[1,-1]),t_burn=10.0,t_window=60.0); \
print('one relaxation:', round(time.perf_counter()-t,2), 's')"
```
Expected: prints the per-relaxation wall time. The full D1 = 5 omegas × 4 patterns × 5 seeds = 100 relaxations. If one relaxation > ~5 s (so D1 > ~8 min), reduce `t_window`/`n_seeds` or cap omega at 300 — document the reduction in findings (do not silently drop).

- [ ] **Step 2: Run D1**

Run: `python noise_intrinsic.py` (writes `noise_intrinsic_results.json`).
Expected: the deterministic separation + the omega-sweep table + the `classify_d` verdict.

- [ ] **Step 3 (optional, R6-permitting): D2 stochastic learning**

Only if Step 1 showed SSA is cheap enough: add a `train_driven_ssa` variant (clone `driven.train_driven`, swapping `mass_relax` for an `ssa_steady` read in both phases) and compare final learning separation at one small omega vs deterministic. Report with the §2.1 weak-learner caveat. If SSA is too slow for a full learning loop, SKIP and record "D2 deferred (SSA cost, R6)" — D1 is the headline.

- [ ] **Step 4: Write the D findings** (Observed | Interpretation separated)

Add an **Observed** subsection: the driven-net deterministic XOR separation (R10 — note if offline can't separate, then D1 has no clean operating point), the omega-sweep table (mean ± std), and the `classify_d` verdict. **Interpretation**: map to `noise-as-resource` — NOISE-HELPS would be a cross-substrate confirmation of 03's frustrated-edge finding (the driven net IS frustrated); NOISE-TAX/FLAT are equally valid. State whether D2 was run or deferred.

- [ ] **Step 5: Commit**

```bash
git add noise_intrinsic_results.json docs/superpowers/findings/2026-06-22-noise-studies.md
git commit -m "findings(D): molecular-stochasticity omega-sweep result + verdict"
```

---

## Self-Review

**Spec coverage:** C hypothesis/independent-vs-common-mode/β-at-fixed-eff-lr/grid/`classify_c`/audit → Tasks 1–3 ✓. D1 computation + SSA + Ω-grid/`classify_d` → Tasks 4–6, run in 7 ✓. D2 optional → Task 7 Step 3 ✓. SSA validation (mean→det, fluct∝1/√Ω, conservation) → Task 4 ✓. Risk register: R3 (σ=0 identity test, Task 1) ✓; R2 (common-mode-cancels test, Task 1) ✓; R4 (η=0.17·β in `sweep_read`/spec) ✓; R5 (Task 4 tests) ✓; R6 (Task 7 Step 1 budget gate) ✓; R7 (time-averaged read in `ssa_steady`) ✓; R10 (offline-fit operating point, Task 5 + findings note) ✓; R1/R8/R9 are interpretation/handled-by-design (documented in findings).

**Placeholder scan:** every code step shows complete code; commands have expected output; no TBD/TODO. ✓

**Type consistency:** `noisy_train` returns `{"w","outputs"}` (Task 1) consumed by `sweep_read` (Task 2) ✓. `classify_c(results, task, sigmas, betas, sigma_realistic)` signature identical across Task 2 def and its tests ✓. `ssa_steady(crn,k,omega,rng,*,init_conc,clamp,t_burn,t_window,...)` identical in Tasks 4/5/7 ✓. `offline_fit_driven` returns `{"k","sep","outputs"}` consumed by `main`/`omega_sweep` ✓. `classify_d(sweep, sep_det)` consistent Task 6 ✓.

**Scope note:** Phase C and Phase D are independent (C ships without D). If preferred, split into two plans at the Phase boundary — but they share one spec + one findings doc, so this plan keeps them together with C first.
