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


def test_keystone_ep_equals_true_gradient_as_beta_shrinks():
    import numpy as np
    from energy import hopfield_net
    from tasks import regression_data
    from coupled_learning import local_update
    from baselines import fd_gradient, gradient_alignment

    net, lay, w0 = hopfield_net(2, 4, seed=0)
    w = w0 + 0.2
    X, y = regression_data(4, seed=0)
    neg_grad = -fd_gradient(net, w, lay, X, y)

    rhos = []
    for beta in (0.3, 0.1, 0.03):
        dw = local_update(net, w, lay, X, y, beta=beta, eta=1.0)
        rhos.append(gradient_alignment(dw, neg_grad)["rho"])
    assert all(np.isfinite(r) for r in rhos)
    assert rhos[-1] >= rhos[0] - 0.05            # alignment improves toward small beta

    dw = local_update(net, w, lay, X, y, beta=0.02, eta=1.0)
    align = gradient_alignment(dw, neg_grad)
    # HARD: on a gradient flow EP must track the gradient. Failure => bug/numerics, not physics.
    assert align["sign_match"] >= 0.9
    assert align["rho"] >= 0.85
