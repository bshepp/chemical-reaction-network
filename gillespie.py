# gillespie.py
"""Exact Gillespie SSA for a mass-action CRN, with chemostat clamps and a time-averaged steady
read. Propensity a_r = omega * (deterministic mass-action rate at concentration N/omega), so the
SSA -> the deterministic ODE as omega -> inf and fluctuations scale ~1/sqrt(omega). Reuses crn.py.
Experiment D (spec 2026-06-22-noise-studies-chemical-ep-design.md)."""
import numpy as np
from crn import mass_action_rates, stoich_matrix


def ssa_steady(crn, k, omega, rng, *, init_conc, clamp=None, t_burn=20.0, t_window=80.0,
               max_events=2_000_000):
    """Run SSA to t_burn+t_window; return time-averaged concentration over [t_burn, t_burn+t_window].

    init_conc / clamp: dict {species_index: concentration}. Clamped species are held fixed
    (chemostat) at round(omega*conc) after every event. Concentration read = counts / omega.
    """
    S = np.rint(stoich_matrix(crn)).astype(np.int64)   # integer stoichiometry
    n = crn.n_species
    N = np.zeros(n)
    for i, v in (init_conc or {}).items():
        N[i] = round(omega * v)
    clamp = clamp or {}
    clamp_counts = {i: round(omega * v) for i, v in clamp.items()}
    for i, c in clamp_counts.items():
        N[i] = c

    t = 0.0
    acc = np.zeros(n)       # time-weighted accumulation of concentration over the window
    acc_t = 0.0
    win_lo, win_hi = t_burn, t_burn + t_window
    for _ in range(max_events):
        if t >= win_hi:
            break
        conc = N / omega
        a = omega * np.maximum(mass_action_rates(crn, conc, k), 0.0)
        a_tot = a.sum()
        if a_tot <= 0.0:                       # frozen state: it persists to win_hi
            if t < win_hi:
                lo = max(t, win_lo)
                acc += conc * max(0.0, win_hi - lo); acc_t += max(0.0, win_hi - lo)
            break
        tau = rng.exponential(1.0 / a_tot)
        t_next = t + tau
        lo, hi = max(t, win_lo), min(t_next, win_hi)   # overlap of [t,t_next] with the window
        if hi > lo:
            acc += conc * (hi - lo); acc_t += (hi - lo)
        r = rng.choice(len(crn.reactions), p=a / a_tot)
        N = N + S[:, r]
        np.maximum(N, 0, out=N)
        for i, c in clamp_counts.items():
            N[i] = c
        t = t_next
    return acc / acc_t if acc_t > 0 else N / omega
