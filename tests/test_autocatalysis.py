# tests/test_autocatalysis.py
import numpy as np
import pytest
from energy import hopfield_net
from tasks import xor_data
from autocatalysis import chemical_error, train
from audit import AuditLog, CO_LOCATED, HALF_CO_LOCATED


def test_chemical_comparator_matches_subtraction():
    for out, tgt in [(0.8, 0.3), (-0.5, 0.4), (0.2, 0.2), (0.8, -0.3)]:
        assert chemical_error(out, tgt) == pytest.approx(out - tgt, abs=1e-3)


def test_train_comparator_is_co_located():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    res = train(net, w0, lay, X, y, eta=0.1, epochs=15, comparator=True, audit=audit)
    assert len(res["history"]) == 15
    assert audit.assert_pure(CO_LOCATED) is True


def test_train_cpu_reward_is_half_co_located():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    audit = AuditLog()
    train(net, w0, lay, X, y, eta=0.1, epochs=5, comparator=False, audit=audit)
    assert audit.assert_pure(HALF_CO_LOCATED) is True
