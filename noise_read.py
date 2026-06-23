# noise_read.py
"""Experiment C: read noise in the two-phase training relaxations. The coupled-learning update is
the contrast of co-activities between free and nudged phases -- a difference of two physical reads.
We add Gaussian read noise to the relaxed unit VALUES that feed that contrast (independent per phase
= real two-read noise; common-mode = same sample both phases = the isolating control). Because
coactivity_k == value_i*value_j exactly, perturbing values then calling coactivity gives the noisy
read. Inputs/bias are clamped (imposed, not measured) -> noise only on the relaxed units
(hidden + output). See spec 2026-06-22-noise-studies-chemical-ep-design.md."""
import numpy as np
from energy import coactivity
from coupled_learning import free_phase, nudged_phase
from baselines import forward_outputs
from audit import PHYSICS_LOCAL

SPAN = 2.0  # dual-rail value in [-1, 1]


def _relaxed_units(lay):
    """The measured (relaxed) units: hidden + output. Clamped input/bias are imposed, not read."""
    return list(lay.hid_units) + [lay.out_unit]


def _perturb_values(x, units, eps):
    xp = np.asarray(x, float).copy()
    for (p, m), e in zip(units, eps):
        xp[p] += e / 2.0
        xp[m] -= e / 2.0   # value = x[p]-x[m] shifts by e
    return xp


def noisy_coactivity(net, lay, x, eps):
    """Co-activity from the relaxed-unit values perturbed by read noise vector eps (one per unit)."""
    return coactivity(net, _perturb_values(x, _relaxed_units(lay), eps))


def noisy_local_update(net, w, lay, X, y, beta, eta, sigma, rng, common_mode, audit=None):
    units = _relaxed_units(lay)
    std = sigma * SPAN
    contrast = np.zeros(net.n_weights)
    P = len(X)

    def draw():
        return rng.normal(0.0, std, len(units)) if std > 0 else np.zeros(len(units))

    for p, xin in enumerate(X):
        xf, _ = free_phase(net, w, lay, xin)
        free_out = lay.value_of(xf, lay.out_unit)
        xn, _ = nudged_phase(net, w, lay, xin, y[p], beta, free_out)
        if common_mode:
            eps = draw()
            cf, cn = noisy_coactivity(net, lay, xf, eps), noisy_coactivity(net, lay, xn, eps)
        else:
            cf, cn = noisy_coactivity(net, lay, xf, draw()), noisy_coactivity(net, lay, xn, draw())
        contrast += (cf - cn)
    contrast /= P
    if audit is not None:
        audit.record(PHYSICS_LOCAL, net.n_weights)
    return (eta / beta) * contrast


def noisy_train(net, w0, lay, X, y, *, beta, eta, epochs, sigma, rng, common_mode,
                w_max=8.0, audit=None):
    w = np.asarray(w0, float).copy()
    for _ in range(epochs):
        w = np.clip(w + noisy_local_update(net, w, lay, X, y, beta, eta, sigma, rng,
                                           common_mode, audit), -w_max, w_max)
    return {"w": w, "outputs": forward_outputs(net, w, lay, X)}
