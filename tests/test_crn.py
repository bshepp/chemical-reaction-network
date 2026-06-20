import numpy as np
import pytest
from crn import (Reaction, CRN, stoich_matrix, mass_action_rates, mass_action_rhs,
                 mass_action_jac, conservation_laws, encode_value, decode_rail, reaction_fluxes)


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


def test_reaction_fluxes_alias():
    crn = _AB(); x = np.array([2.0, 3.0]); k = np.array([0.5, 1.0])
    np.testing.assert_array_equal(reaction_fluxes(crn, x, k), mass_action_rates(crn, x, k))
