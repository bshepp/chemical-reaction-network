"""Diagnostic for findings O10: raising the ceiling's relaxation horizon is ~free.

The parity-3 offline-ceiling crash (O10) had two parts: a non-failure-tolerant post-fit forward,
and `CEIL_TMAX=60` being too short for parity-3's slow relaxation mode (residual hung at ~1.2e-5,
just over the 1e-5 steady-state gate). The fix raised `CEIL_TMAX` 60->2000. This probe shows WHY
that is cheap: because scipy's BDF strides through already-steady regions, integrating an
energy-net relaxation out to a much larger horizon costs almost nothing in wall time, while the
steady-state residual keeps dropping (so a slow mode is given room to settle below the gate). The
residual gate (`residual_tol=1e-5`) is never loosened — only the horizon grows.

Run from the repo root:  python probe_tmax.py
"""
import time

import numpy as np
from scipy.integrate import solve_ivp

from energy import hopfield_net, init_state, input_clamp, energy_rhs
from tasks import parity_data

# The ceiling's loose probe tolerance (matches headline_study.CEIL_RTOL / CEIL_ATOL).
CEIL_RTOL, CEIL_ATOL = 1e-5, 1e-7
T_MAXES = (60.0, 120.0, 300.0, 600.0, 1200.0, 2000.0)


def residual_at(net, w, x0, clamp, t_max):
    """Relax one pattern to `t_max` WITHOUT the steady-state gate; return (max|residual|, wall_s)."""
    rhs = energy_rhs(net, w)
    x0 = np.asarray(x0, float).copy()
    clamped = np.array(sorted(clamp), int) if clamp else np.array([], int)
    for i, v in clamp.items():
        x0[i] = v

    def f(t, x):
        xx = x.copy()
        for i, v in clamp.items():
            xx[i] = v
        d = rhs(t, xx)
        if clamped.size:
            d = np.asarray(d, float).copy()
            d[clamped] = 0.0
        return d

    t0 = time.perf_counter()
    sol = solve_ivp(f, (0.0, t_max), x0, method="BDF", rtol=CEIL_RTOL, atol=CEIL_ATOL, t_eval=[t_max])
    dt = time.perf_counter() - t0
    xs = sol.y[:, -1]
    for i, v in clamp.items():
        xs[i] = v
    return float(np.max(np.abs(f(t_max, xs)))), dt


def main():
    X, y = parity_data(3)
    net, lay, _ = hopfield_net(3, 4, seed=0)
    # A representative moderate weight vector (the separating regime has |w| of order 1-several);
    # deterministic via seed so the table reproduces.
    w = np.random.default_rng(0).uniform(-2.0, 2.0, net.n_weights)
    print(f"parity-3 H=4: n_weights={net.n_weights}, patterns={len(X)}, |w|max={np.max(np.abs(w)):.2f}")
    print(f"{'t_max':>7} {'worst_resid(8 pats)':>20} {'settled?':>9} {'wall_s(8 pats)':>15}")
    for tm in T_MAXES:
        worst, total_dt = 0.0, 0.0
        for xin in X:
            m, dt = residual_at(net, w, init_state(net, lay),
                                input_clamp(lay, np.asarray(xin, float)), tm)
            worst = max(worst, m)
            total_dt += dt
        print(f"{tm:>7.0f} {worst:>20.2e} {str(worst <= 1e-5):>9} {total_dt:>15.3f}")
    print("\nNote: wall time is ~flat as t_max grows 33x (BDF strides through steady regions),")
    print("while the residual keeps dropping -> raising CEIL_TMAX is ~free (findings O10).")


if __name__ == "__main__":
    main()
