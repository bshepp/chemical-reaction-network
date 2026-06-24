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
