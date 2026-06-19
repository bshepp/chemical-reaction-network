# baselines.py
"""Forward pass + offline 'CPU computes the update' ceiling for the energy-based net, plus the
finite-difference true gradient (the keystone oracle) and alignment stats. Loss
L = 0.5 * mean_patterns (out - y)^2, out = output-unit value at the relaxed equilibrium."""
import numpy as np
from energy import relax_energy, init_state, input_clamp
from scipy.optimize import minimize, differential_evolution
from audit import OFFLINE


def forward_outputs(net, w, lay, X):
    outs = np.empty(len(X))
    for p, xin in enumerate(X):
        x = relax_energy(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)))
        outs[p] = lay.value_of(x, lay.out_unit)
    return outs


def loss(net, w, lay, X, y):
    return float(0.5 * np.mean((forward_outputs(net, w, lay, X) - y) ** 2))


def fd_gradient(net, w, lay, X, y, eps=1e-5):
    w = np.asarray(w, float)
    g = np.zeros(net.n_weights)
    for k in range(net.n_weights):
        wp = w.copy(); wp[k] += eps; wm = w.copy(); wm[k] -= eps
        g[k] = (loss(net, wp, lay, X, y) - loss(net, wm, lay, X, y)) / (2 * eps)
    return g


def gradient_alignment(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    sign_match = float(np.mean(np.sign(a) == np.sign(b)))
    rho = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return {"sign_match": sign_match, "rho": rho, "cosine": cosine}


def offline_fit(net, w0, lay, X, y, *, w_max=8.0, maxiter=200, audit=None, use_de=False):
    def fobj(w):
        if audit is not None:
            audit.record(OFFLINE, net.n_weights)
        return loss(net, w, lay, X, y)
    if use_de:
        r = differential_evolution(fobj, [(-w_max, w_max)] * net.n_weights,
                                   maxiter=maxiter, tol=1e-8, seed=0, polish=True)
        w = r.x
    else:
        r = minimize(fobj, np.asarray(w0, float), jac=lambda w: fd_gradient(net, w, lay, X, y),
                     method="L-BFGS-B", bounds=[(-w_max, w_max)] * net.n_weights,
                     options={"maxiter": maxiter})
        w = r.x
    return {"w": w, "loss": loss(net, w, lay, X, y), "outputs": forward_outputs(net, w, lay, X)}
