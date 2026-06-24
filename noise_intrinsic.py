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


from driven import chemical_mlp
from tasks import xor_data


def omega_sweep(crn, k, dlay, X, y, omegas, n_seeds, **ssa_kw):
    out = {}
    for omega in omegas:
        seps = [separation(ssa_forward_driven(crn, k, dlay, X, omega,
                                              np.random.default_rng(700 + omega_i * 13 + s), **ssa_kw), y)
                for omega_i, s in [(int(omega), s) for s in range(n_seeds)]]
        out[omega] = (float(np.mean(seps)), float(np.std(seps)))
    return out


def classify_d(sweep, sep_det):
    """Frozen pre-registered verdict (spec 2.4). margin = max(0.02, 2*max seed-std)."""
    omegas = sorted(sweep)
    means = [sweep[o][0] for o in omegas]
    margin = max(0.02, 2.0 * max(sweep[o][1] for o in omegas))
    if max(means) >= sep_det + margin:
        return "NOISE-HELPS"
    asc_with_omega = all(means[i] <= means[i + 1] + 1e-9 for i in range(len(means) - 1))
    if asc_with_omega and means[0] <= sep_det - margin:   # smallest omega (most noise) is worst
        return "NOISE-TAX"
    return "FLAT"


def main():
    import json
    crn, dlay, k0 = chemical_mlp(2, 4)
    X, y = xor_data()
    fit = offline_fit_driven(crn, k0, dlay, X, y, maxiter=200)   # R10: the D1 operating point
    omegas = [10, 30, 100, 300, 1000]
    sweep = omega_sweep(crn, fit["k"], dlay, X, y, omegas, n_seeds=5, t_burn=10.0, t_window=60.0)
    verdict = classify_d(sweep, fit["sep"])
    with open("noise_intrinsic_results.json", "w") as f:
        json.dump({"sep_det": fit["sep"], "sweep": {str(o): v for o, v in sweep.items()},
                   "verdict": verdict}, f, indent=2)
    print(f"driven XOR offline sep (det) = {fit['sep']:+.3f}")
    for o in omegas:
        print(f"  omega={o:<5} sep={sweep[o][0]:+.3f} +/- {sweep[o][1]:.3f}")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
