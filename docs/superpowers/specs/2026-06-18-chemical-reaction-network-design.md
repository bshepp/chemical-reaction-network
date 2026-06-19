# Design — 05 · Chemical Reaction Network (computation & learning in concentration dynamics)

**Date:** 2026-06-18
**Status:** DESIGN (brainstormed from `SEED.md`; next step is `writing-plans`).
**Project role:** high-novelty bet — the most thematically resonant with the originating *self-assembly*
repo (autocatalysis: the product reshapes the reaction).
**Source seed:** `../../../SEED.md` (project 05). Portfolio conventions: `../../../../README.md`.
**Self-containment:** 05 is built **standalone**. It only *reads* from `F:\science-projects\self-assembly`
(shared upstream, read-only) and **ports** the few idioms it needs into `05/`. It writes nothing outside
`05-chemical-reaction-network\` — in particular it does **not** depend on or modify `00-shared-harness`,
because `00` is still a seed and sibling sessions (`01`–`04`) run concurrently.

---

## 1. Scope & intent

This spec covers **the core mass-action CRN that computes a task + the chemistry-native learning rules
(the heart) + an offline-optimizer ceiling as the BOUNDARY control.** It does **not** cover the
**reaction-diffusion** spatial variant or the **DNA strand-displacement** compilation — each gets its own
later spec once the core mechanism is validated. Rationale (mirroring how 01/02 scoped): isolate the genuine
scientific bet (does a *chemistry-native* rule learn?) from speculative add-ons; don't bundle a hard novel
result with two further-speculative substrates into one un-executable plan.

**The thesis under test (portfolio throughline).** A learning substrate where *the signal being processed is
the same physical event that reshapes the processor* — compute and weight-update co-located, and ideally
*one variable*. **The audit question, asked of every weight change: *who computes the update?*** If a CPU
optimizer produces the weight change, the substrate is a peripheral, not the learner. The goal is a substrate
whose own chemistry performs the update.

**Why a CRN escapes the parity wall by construction.** The ionic line established that **parity-3 forecloses
on a passive, monotone dual-role network** (positive conductances obey a maximum principle ⇒ output monotone
in every input ⇒ parity, which flips on every bit, is unreachable). A mass-action CRN is **nonlinear**
(bimolecular rate terms `∝ [A][B]`) and supports **signed/contrastive** state via dual-rail encoding, so it
is *not* a passive monotone substrate — parity-3 is reachable in principle. The genuine bet here is therefore
**not representability but learnability**: can a chemistry-native rule adapt the kinetics to *reach* that
mapping, with the update computed by the chemistry rather than a CPU?

**Honest framing of the stakes.** The two most likely informative outcomes are (a) a **PASS** — a local,
physics-driven chemical rule learns the task and its update tracks the true gradient; or (b) a **BOUNDARY**
— the CRN is representable (the offline optimizer finds rates that compute the task) but no chemical rule
materially learns them (representable, not locally learnable). Both are valuable and pre-registered. A clean
BOUNDARY here would sharpen the portfolio's central distinction between *representability* and *learnability*
in a substrate that is nonlinear by construction.

---

## 2. Architecture — structured dual-rail chemical neural network

### 2.1 The architectural fork (and why this approach)

Three ways to build a CRN that computes:

1. **Structured dual-rail chemical neural network** — *chosen.* A small, interpretable network of
   chemical-neuron motifs. Tractable, parity-3-capable, gives the coupled-learning rule a clean *local*
   seam, and the dual-rail trick is the exact chemical analog of 02's differential pair (the portfolio's
   signed-state theme made chemical).
2. **Unstructured reaction "soup" + trainable rate constants** — more emergent/native, but uninterpretable
   and prone to a murky FORECLOSE; hard to attribute *why* it learned or didn't. Rejected as the primary.
3. **Gene-regulatory / Hill-function network** — biologically resonant nonlinearity, but adds modeling
   assumptions. Deferred to a possible later variant.

### 2.2 Concentration encoding (dual-rail)

Concentrations are non-negative, but computation needs signed values, so each logical variable `v` is a
**species pair `(v⁺, v⁻)`** with value `= [v⁺] − [v⁻]`. A fast annihilation reaction `v⁺ + v⁻ → ∅`
(rate constant `k_ann` large) keeps each rail a clean difference. This is the canonical Soloveichik dual-rail
representation; it is how CRNs realize subtraction and signed quantities, and it is the chemical analog of
02's `V_out = V⁺ − V⁻`.

### 2.3 The computation (chemical-neuron motifs)

- **Inputs** → input-species rails **clamped (held fixed via chemostat) at a fixed concentration** during
  relaxation, so the same input is held across both coupled-learning phases. Parity-3: each `x_i ∈ {−1,+1}`
  clamped as `[X_i⁺]=c, [X_i⁻]=0` (for `+1`) or `[X_i⁺]=0, [X_i⁻]=c` (for `−1`), with a fixed input
  amplitude `c`. (A consumable-input variant — inputs as initial conditions that the network transforms — is
  a possible later ablation; the clamped form is required for the two-phase contrastive rule and is the
  primary.)
- **Weighted sum / multiplication** → catalytic bimolecular reactions. A catalytic reaction `A + C → B + C`
  has rate `∝ [A]·[C]`, so a **catalyst concentration `[C]` acts as a multiplicative weight** on the `A→B`
  pathway. Signed weights are realized by routing the `+`/`−` rails through `+`/`−` catalysts.
- **Nonlinearity** → a **saturating motif** (sequestration / Michaelis–Menten enzyme saturation). This
  curvature is the load-bearing element that clears the parity wall — the chemical analog of 02's edge-φ /
  periphery neuron. A purely linear (first-order) CRN is an affine map and provably cannot separate parity-3
  on its own (same argument as 02 §3.3); the spec fixes a small hidden layer of saturating neurons and treats
  the nonlinearity as essential, not optional.
- **Readout** → the output reporter rail difference `[R⁺] − [R⁻]` after relaxation to steady state (or a
  fixed time `T` long enough to reach steady state, per the `npp_cell2` `read_weight` convention).

### 2.4 Trainable "weights"

Two flavours, matching the learning-rule bracket (§3):

- **Rate constants `k_r`** of designated reactions (the "synaptic weights") — the natural target for
  coupled-learning.
- **Catalyst concentrations `[C_j]`** — a catalyst is itself a chemical species the network can *produce*,
  so adapting `[C_j]` in place is the dual-role hook autocatalysis uses.

All trainable parameters are **non-negative** (mass-action positivity), clipped to `[w_min>0, w_max]` every
step — the chemical counterpart of 01's `g_min>0` passivity clip, and a deliberate physical constraint.

### 2.5 Numerics — the `npp_cell2.py` reuse, behind one `relax` seam

Mass-action kinetics give polynomial ODEs `d[X]/dt = Σ_r ν_{r,X}·rate_r`, where `ν_{r,X}` is the net
stoichiometry of species `X` in reaction `r` and `rate_r = k_r·Π_reactants [·]`. These are integrated with
**`scipy.integrate.solve_ivp(method="BDF")`** — the exact stiff-relaxation idiom in `npp_cell2.relax2`
(fast annihilation + slow synaptic reactions = multi-timescale = genuinely stiff, the same regime as the
two-mobility NPP cell). The relaxation is wrapped behind one thin seam:

```
relax(crn, clamps) → steady_state          # the chemical analog of the portfolio's shared relax seam
```

`clamps` holds species held at fixed concentration (chemostat) — inputs in the free phase, and additionally
the output drive in the nudged phase. The reaction-diffusion variant later plugs into this same seam,
unchanged in signature.

**Mass-conservation laws.** The left null space of the stoichiometry matrix gives exact linear invariants
(conserved moieties). These are computed once and become **test assertions** (invariant under integration to
solver tolerance), the way `npp_cell2` conserves ion number — a strong correctness check on the RHS.

---

## 3. The learning rules (the heart)

All three rules drive the **same** CRN forward (§2) and write weights through the **same** non-negative
parameter channel, so non-idealities and stability limits hit all of them identically and the comparison is
clean. Every run emits an **audit record** stating, per weight update, who computed it.

### 3.0 Offline optimizer — the BOUNDARY control ("CPU computes the update")

`scipy.optimize` (least-squares for the smooth/regression objective; `differential_evolution` as a
gradient-free global fallback for parity) fits the trainable rate constants & catalyst concentrations to the
task loss over the dataset. This is the **representability ceiling** — the best achievable task error if a CPU
sets the chemistry. Always present; audit-tagged **`offline`** (allowed *only* in this control). If even this
cannot separate the task within stoichiometric/stability limits, the foreclosure is **representational** (the
kinetics cannot realize the map) — a clean, valuable result that mirrors the ionic cusp.

### 3.1 Chemical coupled-learning — the rigorous primary (fully physics-local)

The two-phase contrastive rule (Stern, Hexner, Rocks, Liu, *PRX* 2021 form; the equilibrium-propagation limit
of Scellier & Bengio 2017), translated to chemistry:

1. **Free phase** — clamp the input rails (chemostat), relax → steady state; record each reaction's **local
   flux/extent** `s_r(free)` — a genuine *reaction-local* chemical observable. The exact form (the
   steady-state reaction rate `rate_r`, vs. its time-integrated extent) is **pinned by the keystone alignment
   test** (§5.2): the plan commits to whichever local observable makes the contrast track the true gradient
   as β→0, and that test is the proof the choice is correct. **Contingency (if the keystone is blocking):**
   if neither local-observable form clears the alignment bar, loosen the operating criteria *incrementally and
   transparently* — first try the alternative observable, then widen the operating β, then relax the alignment
   threshold step-by-step — documenting each relaxation so the verdict reflects the **achieved** alignment
   honestly (a relaxed bar reads as AMBIGUOUS, never a silently re-labelled PASS), per the portfolio's
   pre-registration discipline.
2. **Nudged phase** — inputs still clamped; additionally drive the output rail toward the target with a weak
   influx of amplitude `β` (a chemostat/feed pulling `[R⁺]−[R⁻] → target`), relax → `s_r(nudged)`.
3. **Local update** — for every trainable reaction, using *only* its own two-phase local quantity:

   ```
   Δk_r = (η / β) · [ s_r(nudged) − s_r(free) ]
   ```

   `η` = learning rate (separate from nudge `β`). No global error signal touches a weight — this is the audit
   point made concrete.

Two correctness commitments (mirroring 01 §3):

- **Sign is verified, not asserted.** The `±` convention is pinned by the keystone test (§5): the local
  update must descend the loss, checked against the finite-difference true gradient. A sign error fails the
  alignment test — the test *is* the proof.
- **β-sweep.** Coupled learning equals the true gradient only in the small-nudge limit. The spec runs a small
  β-sweep to show the alignment-vs-β tradeoff and pick the operating β.

**Honest scope of the guarantee.** The equilibrium-propagation gradient guarantee is *rigorous* only for
**complex/detailed-balanced CRNs** (which are free-energy gradient flows with a Lyapunov function — the
relative-entropy `F`). For general mass-action CRNs driven away from equilibrium, the flux-contrast rule is a
*defined-from-local-observables heuristic* whose gradient-alignment we **measure** across the β-sweep. **Weak
alignment is itself a pre-registered, reportable verdict** (a local rule that does not track the gradient in a
non-equilibrium CRN), not a failure of the experiment. Audit label: **fully physics-local.**

### 3.2 Reward-modulated autocatalysis — the dual-role bracket (one-variable, most novel)

The seed's headline image — *the product reshapes the reaction*. The trainable weight is a **catalyst
concentration `[C_r]`**. A **three-factor Hebbian** meta-reaction autocatalytically grows/shrinks `[C_r]`
from the co-activity of reaction `r`'s reactant × product × a **reward species**:

```
d[C_r]/dt ∝ [reactant_r] · [product_r] · [reward]          (potentiation; a depression channel mirrors it)
```

— literally an autocatalytic reaction whose rate is gated by local co-activity and the reward. Two **audit
variants** of where the reward comes from:

- **Chemical comparator (fully co-located).** The target is presented as a species; the error is computed by
  *annihilating* the output rail against the target rail (`R⁺ + T⁻ → ∅`, `R⁻ + T⁺ → ∅`); the surviving
  residual *is* the reward/error species. **Nothing external computes the update** — the chemistry computes
  error and increment. Audit label: **fully co-located (one-variable).**
- **CPU reward (half co-located).** The error `e = target − output` is computed on CPU and injected as a
  reward influx; the increment is still the physical autocatalytic reaction. Audit label: **half co-located
  (teaching off-chemistry, increment physical)** — the 02-Manhattan bracket point.

**Honest risk.** Reward-modulated Hebbian learning converges more slowly and is more sensitive to rates than
the contrastive rule; it may learn the friendly task but stall on parity-3. That is a fine, reportable
bracket outcome — it locates *where on the audit spectrum* learning survives.

### 3.3 The payoff — a four-point "who computes the update?" spectrum

| Rule | Error / teaching signal | Weight increment | Audit label |
|---|---|---|---|
| Offline optimizer (control) | CPU (global) | CPU sets rates | `offline` (ceiling) |
| Chemical coupled-learning | local flux contrast (two physical relaxations) | from local contrast | **physics-local** |
| Autocatalysis (chemical comparator) | chemical annihilation residual | autocatalytic, in-place | **co-located** |
| Autocatalysis (CPU reward) | CPU computes error | autocatalytic, in-place | half co-located |

This is the project's central deliverable: the same task and substrate, learned (or not) at four explicit
points along the co-location axis.

---

## 4. Tasks & data flow

### 4.1 Tasks

- **Friendly warm-up = XOR / parity-2** (2 inputs, 4 patterns). The minimal nonlinear, non-monotone task —
  cheap, and it proves each chemical rule *learns something nonlinear at all* before the hard task. Used for
  the cleanest gradient-alignment measurement and as a smoke test in the suite (not a headline result).
- **Optional smooth probe = analog multiplication regression** `y ≈ x₁·x₂` — which mass action does natively
  (a single bimolecular reaction). The *cleanest* possible alignment probe (smooth, representable); included
  as a small extra, not a headline.
- **Headline = parity-3** (3 inputs, 8 patterns). The portfolio-canonical "escape the wall" task. Output read
  as the reporter rail difference `[R⁺]−[R⁻]`: one sign for even parity, the other for odd, with a margin.

Inputs use the `±1` dual-rail encoding (§2.2), matching the portfolio's parity convention.

### 4.2 Metrics

- **Classification (parity):** two-sided **class separation** (the idiom ported from `stage1_network.py`) —
  the gap between the two output-class concentration distributions, normalized by their spread; reported as an
  **SNR against a concentration noise floor**.
- **Regression:** normalized MSE (relative to target variance).
- **Mechanism check:** gradient-alignment **sign-match fraction** and **Pearson ρ** between the local update
  and `−∇L`, measured across the β-sweep (expect → 1 as β→0 for the coupled-learning keystone).

### 4.3 Data flow (per run)

```
build_crn(species, reactions, I/O rails, trainable params)  →  init weights (k_r, [C_j] > 0)
  for epoch in epochs:
     free_phase(inputs)            → steady state, local fluxes s(free)
     nudged_phase(inputs, tgt, β)  → s(nudged)          # coupled-learning
        OR autocatalytic meta-step                       # autocatalysis bracket
     Δweights = rule(...) ; weights ← clip(weights + Δ, w_min>0, w_max)    # mass-action positivity
     record separation / error
  evaluate vs offline ceiling  →  verdict + JSON
```

Full-batch over patterns is fine — the solver relaxes each pattern; the contrast and gradient are averaged
over patterns (full-batch mean) so the local update and the true gradient are directly comparable.

---

## 5. Baselines, keystone & verdict logic

### 5.1 True gradient — steady-state adjoint (built up front), finite-difference cross-check

The task loss `L` (½·mean over patterns of the squared output–target error) has its gradient w.r.t. each
trainable parameter computed by the **steady-state adjoint method, built up front**. At the relaxed steady
state `F(x; k) = 0`, the parameter sensitivity is `∂x/∂k = −(∂F/∂x)^{-1} ∂F/∂k`, so
`∂L/∂k = (∂L/∂x)·∂x/∂k`; introducing the adjoint variable `λ` solving `(∂F/∂x)^T λ = ∂L/∂x` gives
`∂L/∂k = −λ^T (∂F/∂k)` — **one linear solve through the Jacobian `∂F/∂x` of the mass-action RHS**, reused
across all trainable parameters at once (cheap relative to one finite-difference re-relaxation per parameter).
The **analytic mass-action Jacobian `∂F/∂x` is written once and shared** between the adjoint solve and the
BDF integrator (passed as `jac=` to `solve_ivp`, which speeds and stabilizes the stiff relaxation).

**Finite-difference** (perturb `k_r ± ε`, re-`relax`, measure `ΔL`) is retained as the **cross-check oracle**:
it validates the adjoint on a small network to solver tolerance (exactly as 01 used FD to validate its
adjoint), and is the source-of-truth the adjoint's sign and magnitude are checked against. The adjoint is the
gradient used everywhere downstream (the keystone alignment, the offline optimizer's gradient); FD is the
test-time check that it is correct.

### 5.2 The keystone test (carries the whole thesis)

The chemical coupled-learning local update must converge to the **negative true gradient** as the nudge
`β → 0`: sign-match fraction → 1, Pearson ρ → 1. This is the single test that proves "the chemistry computes
the (correct) update," mirroring 01's keystone. A sign error or a non-gradient rule fails it.

### 5.3 Pre-registered verdict (per task × rule; thresholds are config constants)

| Verdict | Condition |
|---|---|
| **PASS** | a chemistry-native rule reaches separation ≥ `k`× noise floor (or error ≤ ceiling × (1 + `tol`)) **AND** its audit is `physics-local`/`co-located` **AND** (coupled-learning) alignment sign-match ≥ `0.9`, ρ ≥ `0.85` at the operating β → *the chemistry computes the update* |
| **BOUNDARY** | the offline optimizer separates the task (representable) but **no** chemical rule materially learns it → *representable, not locally learnable* (the representability-vs-learnability distinction, in a nonlinear substrate) |
| **AMBIGUOUS** | a chemical rule learns and partially aligns, but clears only a **loosened** bar (alignment below the pre-registered threshold per the §3.1 contingency, or error between the offline ceiling and chance) → reported *with the relaxation steps taken*, never re-labelled PASS |
| **FORECLOSE** | even the offline optimizer cannot realize the map within stoichiometric/stability limits → *document the binding constraint* (mass conservation, stiffness, dynamic range) |

`k` (SNR multiple, default 3), `tol` (~15–20 % relative), and the alignment thresholds are config constants.
Verdicts are reported **per task and per rule** (an ablation-style table), so the result can be PASS for
coupled-learning on XOR, BOUNDARY for autocatalysis on parity-3, etc. — the spectrum, not a single bit.

---

## 6. The audit hook

The honesty mechanism that makes "who computes the update?" a *logged, checkable fact* (mirrors 01 §6 / 02
§5). A lightweight recorder each run holds; every weight change is tagged at its source:

- `physics-local` — chemical coupled-learning (reaction-local two-phase quantities only),
- `co-located` — autocatalysis with the chemical comparator (chemistry computes error *and* increment),
- `half-co-located` — autocatalysis with CPU reward (error off-chemistry, increment physical),
- `offline` — the offline-optimizer ceiling (allowed *only* in the control run).

The run's JSON summary reports the provenance breakdown, and the headline runs **assert** their purity at run
end: the coupled-learning run is **100 % `physics-local`**; the chemical-comparator autocatalysis run is
**100 % `co-located`**; any mixed headline run is flagged as a bug. The thesis claim becomes mechanically
verifiable, not asserted in prose.

---

## 7. Module decomposition (house pattern)

Small focused modules; functions return numbers; each runnable module exposes a `main()` that prints a table
and dumps JSON; one pytest module per source module. All files in `05-chemical-reaction-network/` (flat at
repo root, matching the `self-assembly` / sibling house pattern; a root `conftest.py` puts the repo root on
`sys.path`).

| Module | Purpose | Origin |
|---|---|---|
| `crn.py` | CRN data model: `Species`/`Reaction` (stoichiometry, rate const, optional catalyst), dual-rail encode/decode, mass-action RHS `d[X]/dt`, conservation-law extraction; chemical-neuron network builders with designated I/O rails + trainable-parameter index | new |
| `solver.py` | The **`relax(crn, clamps) → steady_state`** seam over `solve_ivp(method="BDF")`; reaction-flux readout; steady-state residual check | **port** of the `npp_cell2.py` stiff-integration idiom (provenance header) |
| `tasks.py` | XOR/parity-2, parity-3 datasets (`±1` dual-rail); optional analog regression; **separation**/error metrics; **verdict** | new; `separation`/`verdict` idioms **ported** from `stage1_network.py` |
| `audit.py` | `AuditLog` + provenance constants (`offline`/`physics-local`/`co-located`/`half-co-located`); purity assertions | new (01's `audit.py` shape) |
| `coupled_learning.py` | **Heart:** `free_phase`, `nudged_phase`, reaction-flux contrast, `local_update`, `train` | new |
| `autocatalysis.py` | Reward-modulated autocatalytic rule: chemical comparator (annihilation residual) + three-factor Hebbian meta-reaction; `train`; both audit variants | new |
| `baselines.py` | Offline-optimizer ceiling (`scipy.optimize`, using the adjoint gradient); **steady-state adjoint gradient** (primary) + analytic mass-action Jacobian `∂F/∂x`; **finite-difference cross-check**; gradient-alignment stats (`sign_match`, `rho`, `cosine`) | new |
| `experiment.py` | Driver: all rules × both tasks vs ceiling → per-(task,rule) verdict table + JSON; `main()` | new |

### Reuse boundary: port, don't import

The portfolio is a **separate git repository** from `self-assembly`. Rather than a fragile cross-repo import,
**port (copy + adapt, with attribution in the module docstring)** the `solve_ivp` BDF stiff-relaxation idiom
from `npp_cell2.py` into `solver.py`, and the `separation`/`verdict` idioms from `stage1_network.py` into
`tasks.py`. This keeps `05` self-contained and independently `git init`-able (a portfolio convention).

---

## 8. Testing strategy

TDD; one test module per source module; numpy + scipy + pytest (matching `self-assembly`). **No new heavy
dependencies** — the true gradient is a hand-written steady-state adjoint, cross-checked against
finite-difference (no jax/autograd).

| Test module | Key checks |
|---|---|
| `test_solver.py` | `relax` matches a hand-solved `A⇌B` equilibrium (known `Keq`); steady-state RHS ≈ 0; BDF converges; chemostat clamp held |
| `test_crn.py` | mass-action RHS on a hand-computed reaction; **conservation laws invariant** under integration (to tol); dual-rail annihilation maintains the difference; builders produce valid topology + trainable index |
| `test_coupled_learning.py` | **KEYSTONE** — `Δk_local` → `−∇L` (adjoint, FD-checked) as β→0 (sign-match→1, ρ→1); free/nudged relaxations differ; training reduces XOR error; 100 % `physics-local` |
| `test_autocatalysis.py` | chemical comparator residual = `target − output`; reward-modulated update moves the catalyst the correct way; XOR smoke converges; `co-located` audit asserted |
| `test_tasks.py` | parity-2/parity-3 datasets & `±1` encoding correct; separation metric; verdict branches (PASS/BOUNDARY/FORECLOSE) |
| `test_audit.py` | provenance tagging; purity assertions (physics-local / co-located); mixed run flagged |
| `test_baselines.py` | **adjoint gradient == finite-difference** on a tiny reversible net (the adjoint correctness oracle), and both vs a closed-form where available; offline optimizer separates a representable toy; alignment extremes (`v·v`→1, `v·−v`→−1) |
| `test_experiment.py` | end-to-end smoke on a tiny config → per-(task,rule) verdict + JSON |

The `test_coupled_learning.py` keystone (local rule ≡ true gradient as β→0) carries the whole thesis.

---

## 9. Conventions & constraints

- **Compute/simulation first;** foreclosure is a valid, cheap outcome; **observation kept separate from
  interpretation** in the findings doc.
- Every learning result states **who computed the update** (physics / co-located / half / CPU) via the audit
  record.
- **House code pattern:** small focused modules, functions return numbers, `main()` prints a table + dumps
  JSON, pytest one module per source, `git init`, frequent commits — **commit/push only when the user asks.**
- **Mass-action positivity (physical constraint):** trainable parameters clipped to `[w_min>0, w_max]` every
  step (the chemical counterpart of 01's `g_min>0`). Stability: any integration that diverges (runaway
  concentrations) is flagged and that configuration recorded, not silently dropped.
- **Reduction convention:** loss, task error, the adjoint gradient (FD-checked), and the coupled-learning
  contrast are all averaged over patterns (full-batch mean) so the local update and the true gradient are
  directly comparable.
- **Parallel-execution constraint:** 05 reads `self-assembly` **read-only** and writes only inside
  `05-chemical-reaction-network\`. It does **not** depend on or modify `00-shared-harness` or the sibling
  projects `01`–`04`, which run concurrently. The coupled-learning rule is factored so it *could* later be
  lifted into `00`, but `00` is not touched here.
- **Commit trailer:** every commit message ends with
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

---

## 10. Repository setup (after the implementation plan)

Once the implementation plan exists, create a proper repository for this project:

- **Name:** `chemical-reaction-network` (drops the `05-` portfolio-ordering prefix, per user request; the user
  is running `01`–`05` simultaneously, so the repo name must not collide on the ordering number).
- **Contents:** full repo skeleton — source modules, `tests/`, `docs/` (this spec + the plan), `README.md`,
  `requirements.txt` (numpy, scipy, pytest), root `conftest.py` (repo root on `sys.path`), and a Python
  **`.gitignore`** (`__pycache__/`, `*.pyc`, `.pytest_cache/`, venv, `*.json` results scratch as appropriate,
  etc.).
- **GitHub:** description + topics set on the remote.
- **Outward-facing confirmation gate.** Creating a GitHub remote is a **publish** action. Before pushing,
  confirm **name, visibility (public/private), and topics** with the user. Do not push without that
  confirmation.

---

## 11. Risks, confidence-breaking events & diagnostic probes

A pre-registered risk register. For each way the project's confidence could break: the **confidence-breaking
event** (the observable that would falsify or weaken a claim) and the **cheapest early probe** that detects
*and localizes* it — so we learn *which* failure we are in before building everything downstream. Each probe is
designed to run early (mostly milestone 0/1) and to separate "the rule failed" from "the substrate can't"
from "the numerics lied."

### 11.1 Coupled-learning does not track the gradient on a driven (non-equilibrium) CRN — *the central bet*

- **Confidence-breaking event:** the flux-contrast local update fails to align with `−∇L` (adjoint) even as
  β→0 — sign-match and ρ stay low (the keystone fails). The deepest risk: a computing CRN is *driven* (clamped
  inputs = chemostats = sustained non-equilibrium), and the equilibrium-propagation gradient guarantee is
  rigorous only for detailed-balanced CRNs.
- **Probes (cheap → diagnostic):**
  1. **Detailed-balance / deficiency check (structural, once):** test the constructed CRN for complex balance
     (deficiency-zero / Wegscheider conditions) before training. Far-from-balanced ⇒ *predict* keystone
     degradation rather than discover it after a full run.
  2. **Drive sweep (localizes the cause):** measure alignment vs. input amplitude `c` (and nudge β). High
     alignment near zero drive that degrades as drive grows pins the non-equilibrium drive as the cause — an
     interpretable curve, not just a null.
  3. **Reversibility ablation (confirms the cause):** rebuild with all reactions reversible at
     near-detailed-balance rates and re-measure; recovery confirms the *drive* (not the rule) broke alignment.
- **If confirmed:** the §3.1 contingency + AMBIGUOUS verdict apply; report the alignment-vs-drive curve (where
  coupled learning stops being the gradient) as the result, and lean on the friendly smooth task for the clean
  keystone.

### 11.2 Autocatalysis cannot do hidden-layer credit assignment → stalls on parity-3

- **Confidence-breaking event:** the reward-modulated Hebbian rule fails to materially reduce parity-3 error
  even though the offline optimizer and/or coupled-learning succeed on the *same* network. Three-factor
  Hebbian has no principled hidden-layer credit assignment, and parity-3 requires a hidden layer.
- **Probes:**
  1. **Single-layer sanity first:** run the autocatalytic rule on a linearly-separable task (trivial credit
     assignment). Failure there ⇒ the rule *implementation* is wrong, not the task too hard.
  2. **XOR-before-parity-3 ladder (already in the task set):** learning XOR but not parity-3 localizes the
     failure to hidden-layer credit assignment — the expected bracket boundary.
  3. **Same-network comparison:** if coupled-learning learns parity-3 on the identical network and
     autocatalysis does not, the gap is the rule's credit-assignment limit (a clean bracket result, not a
     capacity artifact).
- **If confirmed:** a reportable BOUNDARY for autocatalysis on parity-3 — locates where on the audit spectrum
  learning survives (the bracket's whole point).

### 11.3 Representational foreclosure — the chemical net can't represent parity-3 at all

- **Confidence-breaking event:** even the offline optimizer (DE / least-squares) cannot separate parity-3 →
  everything downstream forecloses, and "rule failed" becomes indistinguishable from "net can't represent."
- **Probes (gating, run first):**
  1. **Representability-first milestone:** establish the offline ceiling on parity-3 *before* building any
     learning rule (milestone 0 gate). Can't separate ⇒ grow hidden-neuron count / nonlinearity strength
     until it can, or declare *representational* foreclosure (a valid result) — but know it on day one.
  2. **Nonlinearity null-anchor (like 02's null anchor):** confirm a linear/first-order net *cannot* separate
     parity-3 and that adding the saturating motif *enables* it — proves the nonlinearity is the load-bearing
     element and the topology isn't accidentally doing the work.
- **If confirmed:** a clean, cheap FORECLOSE with the binding constraint named (capacity / dynamic range).

### 11.4 Numerics lie — non-converged or non-steady relaxation corrupts fluxes & gradients

- **Confidence-breaking event:** BDF fails to converge, or the returned "steady state" isn't steady
  (`||F(x)|| ≫ 0`), so flux readouts, the contrast, and the adjoint are all silently wrong.
- **Probes (runtime guards, not just tests):**
  1. **Steady-state residual gate:** every `relax` asserts `||F(x)|| < tol`; otherwise lengthen `T` / tighten
     the solver and flag the configuration (never silently accept a non-steady state).
  2. **Conservation-law canary:** conserved moieties must stay invariant; drift signals integration trouble.
  3. **Adjoint-vs-FD agreement as a canary:** disagreement on a network where they should match implicates the
     steady state or the Jacobian — caught by `test_baselines`, and re-checkable mid-run on a probe network.

### 11.5 Dual-rail timescale separation is pathological (too-stiff, or not a clean difference)

- **Confidence-breaking event:** fast annihilation `k_ann` makes the system intractably stiff, or too-slow
  `k_ann` lets the rail drift from a clean `[v⁺]−[v⁻]` difference, corrupting the encoding.
- **Probe:** sweep `k_ann` and check jointly (a) the rail tracks the intended difference (a `test_crn`
  assertion) and (b) solver wall-cost; pick the regime that is both clean and tractable. Cheap; run once at
  milestone 0.

---

## 12. Out of scope / deferred

- **Reaction-diffusion variant** (spatial transport; the `npp_cell2` PDE class proper — adding diffusion to
  the mass-action RHS for reaction-diffusion computing, BZ-style). Its own spec; plugs into the same `relax`
  seam with a spatial discretization. Known risk to carry forward: the stiff PDE is materially more expensive
  than the well-mixed ODE, and pattern-forming instabilities complicate the steady-state readout.
- **DNA strand-displacement compilation** (Soloveichik; Qian & Winfree) — compiling the validated abstract
  CRN to a concrete, buildable DNA reaction set. Its own spec; depends on the abstract CRN result first.
- **Compiled chemical gradient descent / backprop-in-chemistry** (Vasić, Soloveichik et al.) — the strongest
  formal "PASS" mechanism, but a much larger build and arguably off-thesis (a designed circuit, not the
  network's own physics reshaping itself). A possible later spec if the native rules under-deliver.
- **Hardware** — compute/simulation first, per portfolio convention.

---

## 13. References

- Soloveichik, Cook, Winfree, Bruck, *Computation with finite stochastic chemical reaction networks*,
  *Nat. Comput.* 2008 — CRN computation; dual-rail representation.
- Qian & Winfree, *Scaling up digital circuit computation with DNA strand displacement cascades*, *Science*
  2011 — programmable CRN substrate (deferred DNA-SDN spec).
- Banda, Teuscher, Stefanovic — chemical/molecular learning (the chemical perceptron line).
- Vasić, Chalk, Khurshid, Soloveichik, *Deep Molecular Programming* / CRN++ , ICML 2020 — compiling NN
  training into mass-action CRNs (deferred backprop-in-chemistry spec).
- Adamatzky — reaction-diffusion computing, Belousov–Zhabotinsky (deferred RD spec).
- Stern, Hexner, Rocks, Liu, *Supervised learning in physical networks*, *PRX* 11, 021045 (2021) — the
  coupled-learning rule.
- Dillavou, Stern, Liu, Durian, *Demonstration of decentralized, physics-driven learning*, *PRApplied* 18,
  014040 (2022).
- Scellier & Bengio, *Equilibrium Propagation*, *Front. Comput. Neurosci.* 2017 — the `β→0` gradient limit.
- Reuse: `self-assembly/npp_cell2.py` (the `solve_ivp` BDF stiff-relaxation idiom), `stage1_network.py`
  (parity harness, two-sided separation, verdict). Foreclosure context:
  `self-assembly/docs/superpowers/specs/2026-06-18-phase2b-stage2a-findings.md` (the passive-monotone parity
  wall these substrates escape).
