# tests/test_baselines.py
import numpy as np
import pytest
from energy import hopfield_net
from tasks import xor_data, separation
from baselines import forward_outputs, fd_gradient, gradient_alignment, offline_fit


def test_gradient_alignment_extremes():
    v = np.array([1.0, -2.0, 3.0, -0.5])
    assert gradient_alignment(v, v)["cosine"] == pytest.approx(1.0)
    assert gradient_alignment(v, -v)["sign_match"] == pytest.approx(0.0)


def test_fd_gradient_finite_and_shaped():
    net, lay, w0 = hopfield_net(2, 3, seed=0)
    X, y = xor_data()
    g = fd_gradient(net, w0, lay, X, y)
    assert g.shape == (net.n_weights,) and np.all(np.isfinite(g))


def test_offline_separates_xor():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    res = offline_fit(net, w0, lay, X, y, maxiter=400)
    assert separation(res["outputs"], y) > 0.0
