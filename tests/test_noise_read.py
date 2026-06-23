# tests/test_noise_read.py
import numpy as np
import pytest
from energy import hopfield_net
from coupled_learning import local_update
from tasks import xor_data
from noise_read import noisy_local_update, noisy_coactivity, _relaxed_units, SPAN


def test_sigma_zero_reproduces_noiseless_update():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    rng = np.random.default_rng(0)
    clean = local_update(net, w0, lay, X, y, beta=0.3, eta=0.05)
    noisy = noisy_local_update(net, w0, lay, X, y, beta=0.3, eta=0.05,
                               sigma=0.0, rng=rng, common_mode=False)
    assert np.allclose(clean, noisy, atol=1e-12)


def test_common_mode_cancels_more_than_independent():
    # At the SAME sigma, common-mode read noise must perturb the update FAR less than
    # independent noise (the shared eps cancels in the free-nudged contrast).
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    X, y = xor_data()
    clean = local_update(net, w0, lay, X, y, beta=0.1, eta=0.017)
    dev_cm, dev_ind = [], []
    for s in range(8):
        cm = noisy_local_update(net, w0, lay, X, y, beta=0.1, eta=0.017, sigma=0.05,
                                rng=np.random.default_rng(s), common_mode=True)
        ind = noisy_local_update(net, w0, lay, X, y, beta=0.1, eta=0.017, sigma=0.05,
                                 rng=np.random.default_rng(s + 1000), common_mode=False)
        dev_cm.append(np.linalg.norm(cm - clean))
        dev_ind.append(np.linalg.norm(ind - clean))
    # independent deviation is several-fold larger than common-mode (the subtraction is the cause)
    assert np.mean(dev_ind) > 3.0 * np.mean(dev_cm)


def test_noisy_coactivity_shape_and_noiseless_identity():
    net, lay, w0 = hopfield_net(2, 4, seed=0)
    from energy import relax_energy, init_state, input_clamp, coactivity
    x = relax_energy(net, w0, init_state(net, lay), input_clamp(lay, np.array([1.0, -1.0])))
    zero = np.zeros(len(_relaxed_units(lay)))
    assert np.allclose(noisy_coactivity(net, lay, x, zero), coactivity(net, x), atol=1e-12)
