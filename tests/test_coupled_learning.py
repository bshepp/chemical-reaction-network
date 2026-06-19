# tests/test_coupled_learning.py
import numpy as np
import pytest
from energy import hopfield_net
from tasks import xor_data
from coupled_learning import free_phase, nudged_phase, train
from audit import AuditLog, PHYSICS_LOCAL


def test_nudge_moves_output_toward_target():
    net, lay, w0 = hopfield_net(2, 3, seed=1)
    w = w0 + 0.5
    xin = np.array([1.0, -1.0])
    xf, _ = free_phase(net, w, lay, xin)
    free_out = lay.value_of(xf, lay.out_unit)
    target = free_out + 0.5
    xn, _ = nudged_phase(net, w, lay, xin, target, beta=0.3, free_out=free_out)
    nud_out = lay.value_of(xn, lay.out_unit)
    assert free_out < nud_out <= target + 1e-6


def test_training_runs_and_is_physics_local():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    res = train(net, w0, lay, X, y, beta=0.1, eta=0.3, epochs=30, audit=audit)
    assert len(res["history"]) == 30
    assert audit.assert_pure(PHYSICS_LOCAL) is True
