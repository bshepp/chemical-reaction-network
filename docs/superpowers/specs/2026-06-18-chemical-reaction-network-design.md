# Design — 05 · Chemical Reaction Network (computation & learning in concentration dynamics)

**Date:** 2026-06-18
**Status:** DESIGN — **revised** (energy-based construction made the milestone-0 primary; driven net demoted to
a comparison; §11.1 turned into an ordered escape hierarchy). **NOTE:** the implementation plan
(`../plans/2026-06-18-chemical-reaction-network.md`) was drafted against the prior driven-net design and **must
be re-synced to this revision before execution** (milestone-0 builds the energy-based net + `energy.py`; the
keystone runs on the gradient-flow substrate; `node_perturbation.py` is a §11.1 contingency).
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

**Primary construction — a gradient flow by design (the §11.1 risk removed up front).** The deepest risk to
the coupled-learning rule is that a CRN which *computes by being driven* (inputs as sustained chemostats) is
**not a gradient flow**, so the equilibrium-propagation gradient guarantee — rigorous only for
**complex/detailed-balanced** CRNs — need not hold. Rather than mitigate that after the fact, the **primary
substrate is built to be a gradient flow by construction**: a **closed, detailed-balanced CRN** whose inputs
are **conserved-moiety totals** (initial amounts, not sustained drive) and whose trainable weights are
**chemical interaction energies** (a *chemical energy-based model* / Boltzmann–Hopfield network). A closed
detailed-balanced CRN relaxes to the constrained minimum of its free energy `F` along a (Onsager/Wasserstein)
**gradient flow** (Horn–Jackson–Feinberg; Mielke/Maas), so EP applies *rigorously* and the local update is a
clean concentration-product contrast (§3.1). The **driven dual-rail network of the original design is retained
as a documented comparison** (its alignment-vs-drive curve is itself a finding), not the headline.

**Escape paths stay open.** The energy-based primary can itself block — its constrained-equilibrium map may
not be expressive enough for parity-3, or its (generalized-mass-action) kinetics may be numerically fragile.
The design therefore keeps an **explicit, ordered escape hierarchy** (§11.1): grow capacity → fall back to the
driven net → fall back to a model-free **node-perturbation** local rule → compiled chemical gradient descent or
a clean documented FORECLOSE. No single construction is load-bearing for the project's value.

---

## 2. Architecture — chemical energy-based model (primary), driven dual-rail net (comparison)

### 2.1 The architectural fork (and why this approach)

Four ways to build a CRN that computes:

1. **Closed detailed-balanced *chemical energy-based model*** — *chosen as primary.* Inputs are conserved
   totals; the closed CRN relaxes along a **gradient flow** to the constrained minimum of its free energy `F`;
   trainable weights are **chemical interaction energies**. Because it is a genuine gradient flow, the
   coupled-learning rule is *rigorous* EP and the local update is a clean concentration-product contrast
   (§3.1). This removes the §11.1 risk by construction. Cost: it is a *generalized*-mass-action (activity-based)
   model, slightly beyond strict mass action, and converges toward project 03's energy-based theme (it still
   differs in substrate — concentration dynamics, chemical locality — so it survives the portfolio's
   decomposition rule; flag the overlap so 03/05 don't collide).
2. **Driven dual-rail chemical neural network** — *retained as the comparison* (§2.4). Inputs clamped as
   chemostats; catalytic weighted sums; a saturating nonlinearity. More expressive and strictly mass-action,
   but **driven ⇒ not a gradient flow ⇒ EP is a heuristic**, so its gradient-alignment is *measured* and its
   alignment-vs-drive curve is itself a finding.
3. **Unstructured reaction "soup" + trainable rates** — emergent but uninterpretable, prone to a murky
   FORECLOSE. Rejected.
4. **Gene-regulatory / Hill-function network** — biologically resonant nonlinearity, extra modeling
   assumptions. Deferred.

### 2.2 Concentration encoding (dual-rail)

Concentrations are non-negative, but computation needs signed values, so each logical variable `v` is a
**species pair `(v⁺, v⁻)`** with value `= [v⁺] − [v⁻]`. A fast annihilation reaction `v⁺ + v⁻ → ∅`
(rate constant `k_ann` large) keeps each rail a clean difference. This is the canonical Soloveichik dual-rail
representation; it is how CRNs realize subtraction and signed quantities, and it is the chemical analog of
02's `V_out = V⁺ − V⁻`. Both constructions below use it.

### 2.3 Primary — closed detailed-balanced chemical energy-based model

A **closed** CRN (no chemostats, no sustained external flux). Its dynamics conserve the moiety totals (the
left-null-space invariants of the stoichiometry matrix) and relax to the **unique constrained equilibrium that
minimizes the free energy** along an Onsager/Wasserstein **gradient flow** — the Horn–Jackson–Feinberg /
Mielke–Maas result for complex-balanced CRNs. Concretely:

- **Inputs as conserved totals.** Input bit `x_i` sets the **initial total** of a conserved input moiety
  (`±1` via the dual-rail split of that total), *not* a sustained drive. The equilibrium is a function of
  these totals → the input→output map. No drive ⇒ the system stays a gradient flow.
- **Trainable weights = chemical interaction energies (a chemical Boltzmann/Hopfield network).** Use a
  **non-ideal free energy** `F(x; w) = Σ_i x_i(ln(x_i/x_i*) − 1) + Σ_{i<j} w_{ij}·x_i·x_j`. The interaction
  coefficients `w_{ij}` are the weights; they enter the chemical potentials `μ_i = ∂F/∂x_i` and hence the
  detailed-balanced (activity-based) rates, so the CRN stays balanced w.r.t. the *modified* `F`. **Honest
  note:** this is *generalized* mass action (rates depend on activities, not raw concentrations) — a mild,
  standard extension; the strictly-mass-action complex-balanced variant (nonlinearity from higher-order
  complexes, weights = balanced rate constants) is the §11.1 escape if the activity-based kinetics prove
  fragile.
- **Why this is the point.** `∂F/∂w_{ij} = x_i·x_j`, so the EP update is the **local concentration-product
  contrast** `Δw_{ij} ∝ (1/β)[⟨x_i x_j⟩_nudged − ⟨x_i x_j⟩_free]` — maximally local (only the two interacting
  species' concentrations) and *provably the gradient* as β→0. This is the chemically-embodied
  contrastive-Hebbian / Boltzmann-machine rule.
- **Readout & nudge.** Output read as the output-species dual-rail difference at equilibrium. The nudged phase
  adds a **weak conjugate force** (a small bias `β·(target − output)` to the output species' chemical
  potential), which keeps the relaxation a gradient flow on `F + nudge` so EP holds.

### 2.4 Comparison — driven dual-rail chemical neural network (the original construction)

Retained as the comparison against the primary. Inputs are **clamped (chemostat) rails** `x_i ∈ {−1,+1}`;
**catalytic bimolecular reactions** (`A + C → B + C`, rate `∝ [A][C]`, catalyst conc = multiplicative weight,
signs via `+`/`−` rails) compute weighted sums; a **saturating motif** (sequestration / Michaelis–Menten)
supplies the curvature that clears the parity wall (the chemical analog of 02's edge-φ; a first-order net is
affine and cannot separate parity-3, same argument as 02 §3.3). Because it is *driven*, EP is a heuristic
here — its alignment with the true gradient is **measured across a drive sweep** (§11.1), and that curve is a
reportable finding rather than an assumed PASS.

### 2.5 Trainable "weights"

- **Primary (energy-based):** the **interaction energies `w_{ij}`** — real-valued (signed interactions are
  physical), bounded to `[−w_max, +w_max]` for stability.
- **Comparison (driven) & autocatalysis:** **rate constants `k_r`** and/or **catalyst concentrations `[C_j]`**
  — **non-negative** (mass-action positivity), clipped to `[w_min>0, w_max]` every step (the chemical
  counterpart of 01's `g_min>0`).

### 2.6 Numerics — the `npp_cell2.py` reuse, behind one `relax` seam

Mass-action (and generalized-mass-action) kinetics give ODEs `d[X]/dt = Σ_r ν_{r,X}·rate_r`, integrated with
**`scipy.integrate.solve_ivp(method="BDF")`** — the stiff-relaxation idiom in `npp_cell2.relax2` (fast
annihilation + slow synaptic reactions = multi-timescale = genuinely stiff). One thin seam serves both
constructions:

```
relax(crn, clamps={}) → steady_state       # closed relaxation for the primary; clamped for the comparison
```

For the **primary**, `clamps` is empty in the free phase (inputs are initial totals; the system relaxes
closed) and carries only the weak output nudge in the nudged phase. For the **comparison**, `clamps` holds the
input rails (chemostat) plus the output drive. The reaction-diffusion variant later plugs into this same seam,
unchanged in signature.

**Conservation laws carry the inputs (primary).** The left null space of the stoichiometry matrix gives the
conserved moieties; in the primary construction these **encode the inputs** (the input totals are the
conserved quantities) and are exact invariants — they become **test assertions** (invariant under integration
to solver tolerance), the way `npp_cell2` conserves ion number, and double as a numerics canary (§11.4).

---

## 3. The learning rules (the heart)

All three rules drive the **same** CRN forward (§2) and write weights through the **same** non-negative
parameter channel, so non-idealities and stability limits hit all of them identically and the comparison is
clean. Every run emits an **audit record** stating, per weight update, who computed it.

### 3.0 Offline optimizer — the BOUNDARY control ("CPU computes the update")

`scipy.optimize` (least-squares for the smooth/regression objective; `differential_evolution` as a
gradient-free global fallback for parity) fits the trainable parameters — **interaction energies `w_{ij}`** for
the energy-based primary, **rate constants / catalyst concentrations** for the driven comparison — to the task
loss over the dataset. This is the **representability ceiling** — the best achievable task error if a CPU sets
the chemistry, and the milestone-0 gate (§11.1 Rung 0 / §11.3). Always present; audit-tagged **`offline`**
(allowed *only* in this control). If even this cannot separate the task within stoichiometric/stability limits,
the foreclosure is **representational** (the kinetics cannot realize the map) — a clean, valuable result that
mirrors the ionic cusp.

### 3.1 Chemical coupled-learning — the rigorous primary (fully physics-local)

On the **energy-based substrate (§2.3)** the two-phase contrastive rule is *rigorous* equilibrium propagation
(Scellier & Bengio 2017; Stern/Hexner/Rocks/Liu *PRX* 2021), because the closed detailed-balanced CRN is a
genuine gradient flow on the free energy `F`:

1. **Free phase** — set the inputs (conserved totals), relax the **closed** CRN to its constrained free-energy
   minimum `x_free`; record each interaction's **local co-activity** `⟨x_i·x_j⟩_free`.
2. **Nudged phase** — add the **weak output conjugate force** `β·(target − output)` (a small bias to the
   output species' chemical potential), relax → `x_nudged`; record `⟨x_i·x_j⟩_nudged`.
3. **Local update** — for every trainable interaction, using *only* the two interacting species' concentrations:

   ```
   Δw_{ij} = (η / β) · [ ⟨x_i·x_j⟩_nudged − ⟨x_i·x_j⟩_free ]      (since ∂F/∂w_{ij} = x_i·x_j)
   ```

   `η` = learning rate (separate from nudge `β`). As `β → 0` this is **exactly** `−η·∂L/∂w_{ij}`. No global
   error signal touches a weight — the audit point made concrete. Audit label: **fully physics-local.**

Two correctness commitments (mirroring 01 §3):

- **Sign is verified, not asserted.** The `±` convention is pinned by the keystone test (§5.2): the update must
  descend the loss, checked against the finite-difference / adjoint gradient. A sign error fails alignment —
  the test *is* the proof.
- **β-sweep.** EP equals the true gradient only in the small-nudge limit. A small β-sweep shows the
  alignment-vs-β tradeoff and picks the operating β.

**Scope of the guarantee (now a feature, not a caveat).** Because the primary substrate is detailed-balanced
*by construction*, the EP guarantee holds rigorously — so on the energy-based net the **keystone is also a
correctness test of the implementation**: a clean alignment is expected, and a *failure there implicates a bug
(or a numerics problem), not the physics*. This is the whole reason for the §2.3 construction.

**Driven comparison (§2.4).** The same two-phase rule on the *driven* dual-rail net uses the **reaction-flux
contrast** `Δs_r = s_r(nudged) − s_r(free)` (steady-state rate or time-integrated extent, pinned empirically).
There EP is only a heuristic, so its gradient-alignment is **measured across the drive sweep** (§11.1), and the
**§3.1 contingency** applies: if alignment is blocking, loosen the operating criteria *incrementally and
transparently* (alternative observable → wider β → relaxed threshold), documenting each step so the verdict
reflects the **achieved** alignment (a relaxed bar reads AMBIGUOUS, never a silently re-labelled PASS). The
driven net's alignment-vs-drive curve is a reportable finding in its own right.

**Model-free safety net (escape path, §11.1).** If neither EP variant tracks the gradient acceptably, the
headline local rule falls back to **node perturbation** — perturb each reaction's rate, correlate with the
global reward; a genuinely local, model-free rule that needs *no* gradient structure (built only if reached in
the escape hierarchy, not up front).

### 3.2 Reward-modulated autocatalysis — the dual-role bracket (one-variable, most novel)

The seed's headline image — *the product reshapes the reaction*. The trainable weight is a **catalyst
concentration `[C_r]`**. A **three-factor Hebbian** meta-reaction autocatalytically grows/shrinks `[C_r]`
from the co-activity of reaction `r`'s reactant × product × a **reward species**:

```
d[C_r]/dt ∝ [reactant_r] · [product_r] · [reward]          (potentiation; a depression channel mirrors it)
```

— literally an autocatalytic reaction whose rate is gated by local co-activity and the reward. Two **audit
variants** of where the reward comes from:

- **Chemical comparator (fully co-located).** The target is presented as a species; the error `out − target`
  is computed by *annihilation*. Since `out − target = (R⁺ + T⁻) − (R⁻ + T⁺)`, pool `P = R⁺ + T⁻` (plus) and
  `M = R⁻ + T⁺` (minus) and run `P + M → ∅` to completion; the surviving residual `P − M` *is* the reward/error
  species. **Nothing external computes the update** — the chemistry computes error and increment. Audit label:
  **fully co-located (one-variable).** (Implemented and unit-tested in the plan's Task 10.)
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
| Chemical coupled-learning (energy-based) | local two-relaxation contrast `Δ⟨x_i·x_j⟩` | from local contrast | **physics-local** |
| Autocatalysis (chemical comparator) | chemical annihilation residual | autocatalytic, in-place | **co-located** |
| Autocatalysis (CPU reward) | CPU computes error | autocatalytic, in-place | half co-located |
| Node perturbation *(escape path, §11.1)* | global reward (scalar) | local rate perturbation × reward | physics-local (model-free) |

This is the project's central deliverable: the same task and substrate, learned (or not) at explicit points
along the co-location axis. The first four are the headline spectrum; node perturbation is built only if the
escape hierarchy (§11.1) reaches it.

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
build_crn(I/O rails, trainable params)  →  init weights   # energy-based: w_ij ; driven: k_r,[C_j]>0
  for epoch in epochs:
     free_phase(inputs)            → equilibrium; local quantity  ⟨x_i·x_j⟩(free)   # energy-based primary
                                       (driven comparison: steady state; flux s_r(free))
     nudged_phase(inputs, tgt, β)  → ⟨x_i·x_j⟩(nudged)  (driven: s_r(nudged))   # coupled-learning
        OR autocatalytic meta-step                                              # autocatalysis bracket
     Δweights = rule(...) ; weights ← clip(...)        # bounded signed (w_ij) or positive (k_r,[C_j])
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
`β → 0`: sign-match fraction → 1, Pearson ρ → 1. This is the single measurement that proves "the chemistry
computes the (correct) update," mirroring 01's keystone.

- **On the energy-based primary (§2.3): a hard correctness test.** EP is rigorous on a gradient flow, so the
  `Δ⟨x_i·x_j⟩` contrast *must* align with `−∇L` to solver tolerance. A failure here implicates a **bug or a
  numerics problem (§11.4), not the physics** — fix it. This is exactly why the energy-based substrate is the
  primary.
- **On the driven comparison (§2.4): a measurement.** EP is a heuristic, so alignment is recorded across the
  drive sweep (§11.1); weak alignment is a pre-registered, reportable finding (a local rule that does not track
  the gradient in a non-equilibrium CRN), governed by the §3.1 contingency, **not** a failed test.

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
| `crn.py` | CRN data model: `Reaction` (stoichiometry, rate const/optional catalyst), dual-rail encode/decode, mass-action RHS `d[X]/dt` + analytic Jacobian, conservation-law extraction; **two builders** — the energy-based closed net (primary; inputs as conserved totals) and the driven dual-rail net (comparison) — with designated I/O rails + trainable index | new |
| `energy.py` | The energy-based substrate: free energy `F(x; w) = F_ideal + Σ w_{ij}x_i x_j`, chemical potentials `μ = ∂F/∂x`, **generalized-mass-action (activity-based) rates** for the detailed-balanced net, and the EP local quantity `⟨x_i·x_j⟩` | new |
| `solver.py` | The **`relax(crn, clamps={}) → steady_state`** seam over `solve_ivp(method="BDF")` (closed *and* clamped); reaction-flux readout; steady-state residual gate | **port** of the `npp_cell2.py` stiff-integration idiom (provenance header) |
| `tasks.py` | XOR/parity-2, parity-3 datasets (`±1` dual-rail); smooth analog regression; **separation**/error metrics; **verdict** | new; `separation`/`verdict` idioms **ported** from `stage1_network.py` |
| `audit.py` | `AuditLog` + provenance constants (`offline`/`physics-local`/`co-located`/`half-co-located`); purity assertions | new (01's `audit.py` shape) |
| `coupled_learning.py` | **Heart:** `free_phase`, `nudged_phase`, `local_update`, `train` — the **co-activity contrast `Δ⟨x_i·x_j⟩`** (energy-based primary) and the **flux contrast `Δs_r`** (driven comparison) | new |
| `autocatalysis.py` | Reward-modulated autocatalytic rule: chemical comparator (annihilation residual) + three-factor Hebbian meta-reaction; `train`; both audit variants | new |
| `baselines.py` | Offline-optimizer ceiling (`scipy.optimize`, using the adjoint gradient); **steady-state adjoint gradient** (primary) + analytic Jacobian `∂F/∂x`; **finite-difference cross-check**; gradient-alignment stats (`sign_match`, `rho`, `cosine`) | new |
| `experiment.py` | Driver: all rules × both tasks vs ceiling → per-(task,rule) verdict table + JSON; `main()` | new |
| `node_perturbation.py` | *Contingency module* — model-free local rule (§11.1 escape 3); built **only if** the EP variants fail the keystone, not at milestone 0 | new (conditional) |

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
| `test_crn.py` | mass-action RHS + analytic Jacobian on a hand-computed reaction; **conservation laws invariant** (to tol) and **encode the inputs** in the energy-based net; dual-rail annihilation maintains the difference; both builders (energy-based, driven) produce valid topology + trainable index |
| `test_energy.py` | free energy `F` and `μ = ∂F/∂x` on a hand case; **closed relaxation descends `F` monotonically** to the constrained minimum (gradient-flow Lyapunov check); `∂F/∂w_{ij} == x_i·x_j` (the EP-quantity identity) |
| `test_coupled_learning.py` | **KEYSTONE (hard, energy-based)** — `Δw_{ij}` co-activity contrast `→ −∇L` (adjoint, FD-checked) as β→0 (sign-match→1, ρ→1) on the gradient-flow substrate; free/nudged relaxations differ; training reduces XOR error; 100 % `physics-local`. **(Driven comparison: same as a *measurement*, alignment recorded across the drive sweep.)** |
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
- **Parameter bounds (physical constraint):** energy-based **interaction energies `w_{ij}`** are bounded
  signed `[−w_max, +w_max]`; driven-net / autocatalysis **rate constants & catalyst concentrations** are
  **non-negative**, clipped to `[w_min>0, w_max]` (the chemical counterpart of 01's `g_min>0`). Clipping is
  applied every step. Stability: any integration that diverges (runaway concentrations) is flagged and that
  configuration recorded, not silently dropped.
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

### 11.1 The gradient-flow guarantee and the escape hierarchy — *the central bet, now structured*

The deepest risk — coupled-learning not tracking the gradient — is **removed by construction** on the primary
energy-based substrate (§2.3): a closed detailed-balanced CRN is a gradient flow, so EP is rigorous and the
keystone becomes a *correctness test* (§5.2). But the energy-based primary can itself block, so the design
keeps an **explicit, ordered escape hierarchy**. Each rung names its blocking condition, the probe that detects
it, and the next rung. **No single construction is load-bearing** — this hierarchy *is* the project's
robustness.

**Rung 0 (primary): energy-based closed detailed-balanced CRN + contrastive-Hebbian EP rule.**
- *Blocking A — representability:* a chemical Boltzmann machine at constrained equilibrium can't separate
  parity-3. **Probe:** offline-fit the energy-based net on parity-3 (the §11.3 gate, run on *this* net),
  milestone-0. → escape to Rung 1.
- *Blocking B — numerics:* the generalized-mass-action (activity-based) kinetics are too stiff / ill-conditioned.
  **Probe:** §11.4 guards (residual gate, adjoint≠FD canary). → escape to the **strict-mass-action
  complex-balanced variant** (nonlinearity from higher-order complexes; weights = balanced rate constants),
  still a gradient flow; if that also blocks, → Rung 1.
- *Blocking C — keystone fails despite the gradient-flow guarantee:* this implicates a **bug or numerics, not
  the physics** (§5.2). **Fix it; do not escape.**

**Rung 1: grow capacity, then the driven dual-rail net (§2.4).**
- First add hidden species / interaction terms to the energy-based net and re-probe representability.
- If still blocked, switch to the **driven dual-rail chemical NN** (more expressive, strictly mass-action). EP
  is now a heuristic ⇒ **measure** alignment across the **drive sweep** (vary input amplitude `c`, nudge `β`)
  and the **reversibility ablation** (all-reversible near-detailed-balance rates). The §3.1 contingency governs
  loosening; the alignment-vs-drive curve is a reportable finding (AMBIGUOUS if it learns only under a loosened
  bar).

**Rung 2: model-free node perturbation.**
- If neither EP variant tracks the gradient acceptably, switch the headline local rule to **node perturbation**
  (perturb each reaction's rate, correlate with the global reward) — local, model-free, needs no gradient
  structure, arguably more chemically plausible than the two-phase clamp protocol. Build `node_perturbation.py`
  here (not before).

**Rung 3: forced PASS or clean foreclosure.**
- **Compiled chemical gradient descent** (Vasić/Soloveichik; deferred §12) — guaranteed "chemistry computes the
  update," heavy and off-thesis; the rule of last resort.
- Otherwise a **clean documented FORECLOSE** with the thermodynamic reason named and the alignment-vs-drive
  curve as the deliverable — still a valuable result.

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
- Horn & Jackson, *General mass action kinetics*, Arch. Ration. Mech. Anal. 1972; Feinberg, *Foundations of
  Chemical Reaction Network Theory*, 2019 — complex balance, deficiency-zero, the free-energy Lyapunov function
  (the gradient-flow basis of the §2.3 energy-based primary).
- Mielke, *A gradient structure for reaction–diffusion systems and for energy-drift-diffusion*, Nonlinearity
  2011; Maas, *Gradient flows of the entropy for finite Markov chains*, JFA 2011 — the Onsager/Wasserstein
  gradient-flow structure that makes EP rigorous on closed detailed-balanced CRNs.
- Ackley, Hinton, Sejnowski, *A learning algorithm for Boltzmann machines*, Cogn. Sci. 1985; Hopfield 1982 —
  energy-based models; the contrastive-Hebbian `Δw_{ij} ∝ Δ⟨x_i x_j⟩` rule embodied chemically in §3.1.
- Werfel, Xie & Seung, *Learning curves for stochastic gradient descent in linear feedforward networks*, 2005
  (node perturbation); Williams, *REINFORCE*, Mach. Learn. 1992 — the model-free local rule of Rung 2 (§11.1).
- Rao & Esposito, *Nonequilibrium thermodynamics of chemical reaction networks*, PRX 2016 — the driven-CRN
  thermodynamics behind the §2.4 comparison and the alignment-vs-drive analysis.
- Reuse: `self-assembly/npp_cell2.py` (the `solve_ivp` BDF stiff-relaxation idiom), `stage1_network.py`
  (parity harness, two-sided separation, verdict). Foreclosure context:
  `self-assembly/docs/superpowers/specs/2026-06-18-phase2b-stage2a-findings.md` (the passive-monotone parity
  wall these substrates escape).
