import numpy as np
import pytest
from solver import relax_ode


def test_linear_decay_to_zero():
    # dx/dt = -x relaxes to 0
    x = relax_ode(lambda t, y: -y, np.array([3.0, 1.0]), clamp={})
    assert x == pytest.approx([0.0, 0.0], abs=1e-6)


def test_clamp_holds_and_others_relax():
    # dx0/dt clamped at 2.0; dx1/dt = x0 - x1 -> relaxes to x1 = 2.0
    def rhs(t, y):
        return np.array([0.0, y[0] - y[1]])
    x = relax_ode(rhs, np.array([2.0, 0.0]), clamp={0: 2.0})
    assert x[0] == pytest.approx(2.0)
    assert x[1] == pytest.approx(2.0, abs=1e-5)


def test_residual_gate_raises_on_nonsteady():
    # dx/dt = 1 never reaches steady state -> gate must raise
    with pytest.raises(RuntimeError):
        relax_ode(lambda t, y: np.ones_like(y), np.array([0.0]), clamp={}, t_max=5.0)
