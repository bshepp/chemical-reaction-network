# tests/test_energy.py
import numpy as np
import pytest
from energy import (EnergyNet, free_energy, chem_potential, coactivity, energy_rhs, relax_energy)


def _two_unit_net(w_val=0.5):
    # two dual-rail units: unit A = species {0,1}, unit B = species {2,3}; one interaction A-B.
    n = 4
    W_index = -np.ones((n, n), int)
    W_sign = np.zeros((n, n))
    # value-value coupling pattern (+,-,-,+) over rails (Ap,Bp)=+ (Am,Bm)=+ (Ap,Bm)=- (Am,Bp)=-
    pairs = {(0, 2): +1, (1, 3): +1, (0, 3): -1, (1, 2): -1}
    for (a, b), s in pairs.items():
        W_index[a, b] = W_index[b, a] = 0
        W_sign[a, b] = W_sign[b, a] = s
    return EnergyNet(n, [np.array([0, 1]), np.array([2, 3])], W_index, W_sign, 1, np.ones(n))


def test_chem_potential_is_grad_F():
    net = _two_unit_net(); w = np.array([0.7]); x = np.array([0.6, 0.4, 0.3, 0.7])
    eps = 1e-6
    fd = np.zeros(4)
    for i in range(4):
        xp = x.copy(); xp[i] += eps; xm = x.copy(); xm[i] -= eps
        fd[i] = (free_energy(net, xp, w) - free_energy(net, xm, w)) / (2 * eps)
    assert chem_potential(net, x, w) == pytest.approx(fd, abs=1e-5)


def test_coactivity_is_grad_F_wrt_w():
    net = _two_unit_net(); w = np.array([0.7]); x = np.array([0.6, 0.4, 0.3, 0.7])
    eps = 1e-6
    fd = (free_energy(net, x, w + eps) - free_energy(net, x, w - eps)) / (2 * eps)
    # coactivity = value_A * value_B = (0.6-0.4)*(0.3-0.7) = 0.2 * -0.4 = -0.08
    assert coactivity(net, x)[0] == pytest.approx(fd, abs=1e-5)
    assert coactivity(net, x)[0] == pytest.approx(-0.08, abs=1e-9)


def test_replicator_conserves_group_totals_and_descends_F():
    net = _two_unit_net(); w = np.array([1.5])
    x0 = np.array([0.5, 0.5, 0.5, 0.5])      # each unit total = 1.0
    rhs = energy_rhs(net, w)
    # clamp unit A to value +1 (Ap=1, Am≈0); unit B free
    x = relax_energy(net, w, x0, clamp={0: 1.0 - 1e-6, 1: 1e-6})
    assert x[2] + x[3] == pytest.approx(1.0, abs=1e-6)        # B's total conserved
    # with the +1/2 F convention, positive coupling PENALIZES co-occurrence, so a clamped
    # A=+1 drives B toward -1 (anti-aligned): x[2] < x[3]. (Learning finds task-appropriate signs.)
    assert x[2] < x[3]
    # F decreased from start to finish (gradient-flow Lyapunov)
    assert free_energy(net, x, w) <= free_energy(net, x0, w) + 1e-9


def test_hopfield_topology_and_null_anchor():
    import numpy as np
    from energy import hopfield_net, input_clamp, init_state, relax_energy
    net, lay, w0 = hopfield_net(n_in=2, n_hidden=3, seed=0)
    assert len(lay.in_units) == 2 and len(lay.hid_units) == 3
    assert w0.shape[0] == net.n_weights and net.n_weights > 0
    # null anchor: with all weights zero, every free unit relaxes to value 0 -> output 0
    out = []
    for xin in ([1, 1], [1, -1], [-1, 1], [-1, -1]):
        clamp = input_clamp(lay, np.array(xin, float))
        x = relax_energy(net, np.zeros(net.n_weights), init_state(net, lay), clamp)
        out.append(lay.value_of(x, lay.out_unit))
    assert np.allclose(out, 0.0, atol=1e-4)
