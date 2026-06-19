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
