# noise_intrinsic.py
"""Experiment D: molecular stochasticity (Gillespie SSA) on the driven mass-action net. D1
(primary, confound-free): at fixed offline-fit weights, sweep system size omega and measure task
separation under exact SSA execution vs the deterministic limit. D2 (optional): stochastic
learning. Spec 2026-06-22-noise-studies-chemical-ep-design.md."""
import numpy as np
from scipy.optimize import minimize
from driven import _input_clamp, forward_driven, fd_gradient_driven
from gillespie import ssa_steady
from tasks import separation


def ssa_forward_driven(crn, k, dlay, X, omega, rng, **ssa_kw):
    """Forward pass under SSA: per pattern, clamp inputs (chemostat), run SSA to a steady read,
    output = time-averaged (out_plus - out_minus)."""
    outs = np.empty(len(X))
    for p, xin in enumerate(X):
        clamp = _input_clamp(dlay, xin)
        c = ssa_steady(crn, k, omega, rng, init_conc=clamp, clamp=clamp, **ssa_kw)
        outs[p] = c[dlay.out_plus] - c[dlay.out_minus]
    return outs


def offline_fit_driven(crn, k0, dlay, X, y, *, maxiter=200, p_min=1e-4, p_max=50.0):
    """CPU offline ceiling for the driven net: L-BFGS on the trainable rates via the FD gradient."""
    tr = dlay.trainable
    k = np.asarray(k0, float).copy()

    def loss_at(ktr):
        kk = k.copy(); kk[tr] = ktr
        return float(0.5 * np.mean((forward_driven(crn, kk, dlay, X) - y) ** 2))

    def grad_at(ktr):
        kk = k.copy(); kk[tr] = ktr
        return fd_gradient_driven(crn, kk, dlay, X, y)

    r = minimize(loss_at, k[tr], jac=grad_at, method="L-BFGS-B",
                 bounds=[(p_min, p_max)] * len(tr), options={"maxiter": maxiter})
    k[tr] = r.x
    out = forward_driven(crn, k, dlay, X)
    return {"k": k, "sep": float(separation(out, y)), "outputs": out}
