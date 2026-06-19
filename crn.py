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
