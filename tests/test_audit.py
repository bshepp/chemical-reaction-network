import pytest
from audit import (AuditLog, OFFLINE, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED,
                   Audit, PHYSICAL, CPU, ELECTRONIC)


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


# --- two-axis adoption (commons/audit.py) -------------------------------------------------------

def test_two_axis_projection_in_summary():
    # half-co-located projects onto the grid as (cpu error, physical write) -- the two-axis model's
    # headline cell (CPU gradient + physical write = the 04 Arm-2 inference pattern).
    log = AuditLog(); log.record(HALF_CO_LOCATED, 4)
    assert log.summary()["two_axis"] == {f"{CPU}|{PHYSICAL}": 4}


def test_is_physical_gate():
    # physics-local AND co-located are physical on both axes -> is_physical
    a = AuditLog(); a.record(PHYSICS_LOCAL, 3); a.record(CO_LOCATED, 2)
    assert a.is_physical() is True
    # half-co-located (CPU error) breaks the both-axes gate
    b = AuditLog(); b.record(CO_LOCATED, 3); b.record(HALF_CO_LOCATED, 1)
    assert b.is_physical() is False
    # offline is physical on neither axis
    c = AuditLog(); c.record(OFFLINE, 5)
    assert c.is_physical() is False


def test_two_axis_recorder_directly():
    # the ported commons Audit class is available for direct two-axis use
    au = Audit(); au.record(PHYSICAL, PHYSICAL, 2); au.record(CPU, PHYSICAL, 1)
    assert au.total() == 3
    assert au.is_physical() is False          # one update has a CPU gradient source
    assert au.is_pure(PHYSICAL, PHYSICAL) is False
    assert au.breakdown()[(CPU, PHYSICAL)] == 1
