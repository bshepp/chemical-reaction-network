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


# --- Task 2: classifier tests (synthetic results, no training) ---
from noise_read import classify_c, sigma_star

_SIGS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
_BETAS = [0.3, 0.03]


def _mk(ind_star, cm_star, ind_star_hi):
    # build a results dict where independent forecloses at ind_star (beta=0.03) / ind_star_hi
    # (beta=0.3) and common-mode at cm_star (beta=0.03); separation 1.0 above, 0.0 below.
    r = {}
    for t in ("xor",):
        for b, istar in ((0.03, ind_star), (0.3, ind_star_hi)):
            for cond, star in (("independent", istar), ("common", cm_star if b == 0.03 else 1e9)):
                for s in _SIGS:
                    r[(t, s, b, cond)] = 0.0 if (s >= star and s > 0) else 1.0
    return r


def test_classify_c_confirmed():
    # independent forecloses at 1e-4 (<=1e-3), common-mode only at 1e-1 (>=10x), worse at small beta
    r = _mk(ind_star=1e-4, cm_star=1e-1, ind_star_hi=1e-2)
    assert classify_c(r, "xor", _SIGS, _BETAS) == "CONFIRMED"


def test_classify_c_exception():
    # never forecloses below realistic (independent star = inf)
    r = _mk(ind_star=1e9, cm_star=1e9, ind_star_hi=1e9)
    assert classify_c(r, "xor", _SIGS, _BETAS) == "EXCEPTION"


def test_classify_c_ambiguous():
    # independent and common-mode foreclose at the SAME sigma (1e-3): condition (a) passes
    # (1e-3 <= sigma_realistic/10) but (b) fails (1e-3 not <= s_cm/10 = 1e-4), and s_ind < sigma_realistic
    # -> neither CONFIRMED nor EXCEPTION -> AMBIGUOUS.
    r = _mk(ind_star=1e-3, cm_star=1e-3, ind_star_hi=1e-3)
    assert classify_c(r, "xor", _SIGS, _BETAS) == "AMBIGUOUS"


def test_sigma_star_picks_first_foreclosure():
    r = {("xor", s, 0.03, "independent"): (0.0 if s >= 1e-2 and s > 0 else 1.0) for s in _SIGS}
    assert sigma_star(r, "xor", 0.03, "independent", _SIGS) == 1e-2
