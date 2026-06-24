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
