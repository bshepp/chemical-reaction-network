import pytest
from audit import AuditLog, OFFLINE, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED


def test_pure_physics_local():
    log = AuditLog(); log.record(PHYSICS_LOCAL, 40); log.record(PHYSICS_LOCAL, 40)
    assert log.summary()["fraction"][PHYSICS_LOCAL] == pytest.approx(1.0)
    assert log.assert_pure(PHYSICS_LOCAL) is True


def test_mixed_run_flagged():
    log = AuditLog(); log.record(CO_LOCATED, 5); log.record(HALF_CO_LOCATED, 5)
    with pytest.raises(AssertionError):
        log.assert_pure(CO_LOCATED)


def test_summary_counts():
    log = AuditLog(); log.record(OFFLINE, 7); log.record(PHYSICS_LOCAL, 3)
    s = log.summary()
    assert s["counts"][OFFLINE] == 7 and s["counts"][PHYSICS_LOCAL] == 3 and s["total"] == 10
