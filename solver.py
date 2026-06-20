"""Generic stiff relaxation seam over scipy.integrate.solve_ivp(method='BDF'). Ported idiom
from self-assembly/npp_cell2.py (relax2: BDF for multi-timescale stiff relaxation). Clamped
indices are held fixed (chemostat / boundary condition): value reset and derivative zeroed
each evaluation. A steady-state residual gate refuses to return a non-steady state. Both the
energy-based gradient flow (energy.py) and the mass-action net (crn.py) relax through here."""
import numpy as np
from scipy.integrate import solve_ivp


# t_max default 2000: near marginal weight states (seen in parity-3 coupled-learning, |w|~0.7) a
# slow mode needs a longer horizon to settle the free-species residual below residual_tol. BDF
# strides through already-steady regions, so the larger horizon is ~free (~10% on easy relaxations)
# and keeps the rigorous residual gate intact rather than loosening it. See findings O8 / I4b.
def relax_ode(rhs, x0, clamp, jac=None, t_max=2000.0, rtol=1e-8, atol=1e-11, residual_tol=1e-5):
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

    kw = {}
    if jac is not None:
        def jf(t, x):
            xx = x.copy()
            for i, v in clamp.items():
                xx[i] = v
            J = np.asarray(jac(t, xx), float).copy()
            if clamped.size:
                J[clamped, :] = 0.0
            return J
        kw["jac"] = jf

    sol = solve_ivp(f, (0.0, t_max), x0, method="BDF", rtol=rtol, atol=atol, t_eval=[t_max], **kw)
    if not sol.success:
        raise RuntimeError(f"relax_ode: BDF failed: {sol.message}")
    xs = sol.y[:, -1]
    for i, v in clamp.items():
        xs[i] = v
    res = f(t_max, xs)
    m = float(np.max(np.abs(res))) if np.size(res) else 0.0
    if m > residual_tol:
        raise RuntimeError(f"relax_ode: not steady (max|residual|={m:.2e}); raise t_max")
    return xs
