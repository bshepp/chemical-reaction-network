# SEED — 05 · Chemical Reaction Network (computation & learning in concentration dynamics)

**Status:** SEED (turn into a spec with `brainstorming` first).
**Depends on:** the NPP PDE idiom from `self-assembly/npp_cell2.py`; scipy ODE.
**Priority:** high-novelty bet — the most thematically resonant with the originating repo's name,
*self-assembly*.

## Goal

Test whether a **chemical reaction network** (CRN) can *compute* a task in its concentration dynamics and
*learn* it by adapting rate constants / catalytic species — with the adaptation **co-located** in the
chemistry (autocatalysis: the product reshapes the reaction). This is the molecular embodiment of the
dual-role thesis, and CRNs are nonlinear (mass-action), so they **escape the monotonicity wall**.

## The question / verdict

- **Compute:** can a CRN map inputs (initial concentrations / input species) to a parity-3 (or friendlier)
  output concentration through its relaxation? 
- **Learn:** can a *chemical* learning rule adjust rate constants / catalyst concentrations so the
  network's own dynamics improve the mapping — *who computes the update?* the chemistry, or a CPU fitting
  rate constants offline (that would be representability, not learning).

## Physics / simulation

- **Mass-action CRN → ODEs:** for each reaction, mass-action kinetics give `d[X]/dt = Σ (rate terms)`;
  integrate with `scipy.integrate.solve_ivp` (stiff solver). This is the same ODE/PDE muscle as the NPP
  cell.
- **Reaction-diffusion** variant: add spatial transport (same PDE class as `npp_cell2`) for
  reaction-diffusion computing.
- **DNA strand-displacement** as a *programmable* CRN: any abstract CRN compiles to DNA reactions
  (Soloveichik; Qian & Winfree) — a concrete, buildable substrate.
- **Dual-role / learning:** autocatalytic or enzymatic feedback where the network's products modulate its
  own rates; a chemical analog of a local contrastive update on rate constants.

## Pre-registered verdicts

- **PASS:** the CRN's dynamics compute the task *and* a chemistry-native rule adapts the rates.
- **BOUNDARY:** computes with hand-set rates but no chemical rule learns them (representability only).
- **FORECLOSE:** the reachable concentration dynamics can't realize the mapping within stoichiometric /
  stability limits → document the binding constraint (mass conservation, stiffness, dynamic range).

## Reuse / references

- Reuse: `self-assembly/npp_cell2.py` (PDE/ODE idiom), parity harness.
- Soloveichik, Cook, Winfree, Bruck, *Nat. Comput.* 2008 (CRN computation); Qian & Winfree, *Science*
  2011 (DNA strand-displacement circuits); Banda, Teuscher, Stefanovic (chemical/molecular learning);
  Adamatzky (reaction-diffusion computing, BZ).

See `../README.md` for shared conventions.
