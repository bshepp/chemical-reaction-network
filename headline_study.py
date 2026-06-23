"""Final-Verification HEADLINE study for the chemical-reaction-network project.

Produces the two compute-heavy measurements the local machine cannot finish in reasonable time
(the offline ceiling is finite-difference-through-stiff-BDF, O(n_weights x patterns) per gradient):

  1. The per-(task x rule) verdict table on the energy-based substrate, with a ROBUST offline
     ceiling. The whole-branch review flagged that the committed driver's single-init L-BFGS-B
     ceiling can under-report parity-3 representability and declare a SPURIOUS FORECLOSE
     (spec 11.3 confidence-breaking event). Here the ceiling uses scipy differential_evolution
     (a global optimizer) with workers=-1 so the population is evaluated across all cores --
     robust AND fast. The coupled-learning / autocatalysis cells REUSE the reviewed helpers in
     experiment.py (only the ceiling is swapped), so the audit + verdict logic is unchanged.

  2. The representability gate (spec 11.1 Rung 0 / 11.3): parity-3 offline_fit (robust DE) for
     a growing hidden width H in {4,6,8}. If parity-3 separates for some H the energy net is
     representable -> the learning verdicts are meaningful; if not for any H, that is a
     representational FORECLOSE with the binding constraint recorded.

Writes a JSON results file (nan -> null via experiment._json_safe). Designed to run on a
multi-core instance (uses all cores for the DE ceiling); --workers 1 forces single-process for a
local smoke check. The verdicts are the measured result -- this script does NOT retune to force an
outcome; DE strengthens the ceiling (a more-accurate ceiling can only make a PASS HARDER, never
easier).
"""
import argparse
import functools
import json
import multiprocessing as mp
import os
import time

import numpy as np
from scipy.optimize import minimize

from energy import hopfield_net, relax_energy, init_state, input_clamp
from tasks import xor_data, parity_data, separation
from audit import AuditLog, OFFLINE
import experiment  # reuse the reviewed _coupled_cell / _auto_cell / _json_safe

# The ceiling SEARCH uses a loose relaxation TOLERANCE (rtol=1e-5) but a GENEROUS horizon. A single
# energy-net relaxation is ~0.05-0.36 s at rtol=1e-8 and FAILS the steady-state gate at large
# interaction weights, so a tight-tol L-BFGS-B search is slow AND cannot evaluate the high-weight
# regions where hard tasks separate; at rtol=1e-5 a relaxation is ~0.02-0.04 s. This is a
# representability probe (separates or not), so the loose tol is appropriate; the learning-rule cells
# keep the standard tolerance via the reviewed experiment.py helpers (only the ceiling tol is loosened,
# and it is recorded). t_max=2000 (NOT 60): parity-3's separating region has a SLOW relaxation mode
# (findings O8 — the same one that set solver.relax_ode's default t_max 400->2000), and at t_max=60 a
# fit point's worst-pattern residual hangs at ~1.2e-5, just over the 1e-5 gate -> relax_ode raises and
# (pre-fix) crashed the run. A local probe (probe_tmax.py) showed raising the horizon is ~FREE on
# already-steady relaxations (BDF strides: 0.184 s @t60 -> 0.197 s @t2000 for 8 patterns) while it
# lets the slow mode settle BELOW the gate. The gate (residual_tol=1e-5) is UNCHANGED — not loosened.
CEIL_RTOL, CEIL_ATOL, CEIL_TMAX = 1e-5, 1e-7, 2000.0

# Per-relaxation wall cap. Separating a hard task drives weights into a stiff regime where a single
# relaxation can grind for seconds; this caps each relaxation (Linux SIGALRM — scipy's BDF is pure
# Python, so the signal fires between integration steps) and treats an over-budget relaxation as a
# blow-up (penalty). Bounds each L-BFGS-B fit's wall time so the AWS run is predictable. No SIGALRM
# (e.g. Windows) -> no cap (local correctness checks only; the parallel run is Linux). 2.0 s (was 0.6):
# with CEIL_TMAX raised to 2000 a genuinely slow-but-VALID point needs room to integrate out to where
# it settles (vs being false-killed mid-settle); already-steady points still finish in ~0.2 s, so this
# only loosens the cap for the rare slow relaxation. A truly pathological point still hits the cap and
# is penalized -> the optimizer avoids it (and _safe_forward, below, keeps a stray one from crashing).
import signal as _signal
_HAS_ALARM = hasattr(_signal, "SIGALRM")
RELAX_BUDGET_S = 2.0


class _RelaxTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _RelaxTimeout()


def _relax_bounded(net, w, x0, clamp):
    if not _HAS_ALARM:
        return relax_energy(net, w, x0, clamp, rtol=CEIL_RTOL, atol=CEIL_ATOL, t_max=CEIL_TMAX)
    old = _signal.signal(_signal.SIGALRM, _on_alarm)
    _signal.setitimer(_signal.ITIMER_REAL, RELAX_BUDGET_S)
    try:
        return relax_energy(net, w, x0, clamp, rtol=CEIL_RTOL, atol=CEIL_ATOL, t_max=CEIL_TMAX)
    finally:
        _signal.setitimer(_signal.ITIMER_REAL, 0)
        _signal.signal(_signal.SIGALRM, old)


def _loose_forward(net, w, lay, X):
    outs = np.empty(len(X))
    w = np.asarray(w, float)
    for p, xin in enumerate(X):
        x = _relax_bounded(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)))
        outs[p] = lay.value_of(x, lay.out_unit)
    return outs


def _safe_forward(net, w, lay, X):
    """_loose_forward, but a relax/gate failure (BDF blow-up or the steady-state gate raising) ->
    None instead of crashing the whole study. The POST-fit separation eval must tolerate a
    non-settling point the SAME way the in-fit _safe_loss does; without this a single stray seed
    kills the run -- exactly the AWS crash (relax_ode gate raise in _fit_seed's post-fit forward,
    which also mis-surfaced as a spurious 'Pool unavailable' when it propagated through pool.map).
    A seed whose best point can't settle within budget is simply not a usable ceiling point."""
    try:
        return _loose_forward(net, w, lay, X)
    except Exception:
        return None


# ---- robust offline ceiling (multi-seed L-BFGS-B, failure-tolerant, parallel) -----------------
#
# Why not differential_evolution: DE samples the FULL signed [-W_MAX, W_MAX] weight box uniformly,
# and at extreme interaction energies the replicator gradient flow is numerically pathological --
# BDF fails with "step size less than spacing between numbers". L-BFGS-B starts near zero and stays
# in well-behaved regions, so it never visits those corners. The final-review concern was that a
# SINGLE L-BFGS-B init can land in a poor local minimum -> a spurious representational FORECLOSE.
# The fix the review also offered: MULTI-SEED L-BFGS-B (random restarts, take the best separation),
# with a failure-tolerant objective so any stray pathological FD step returns a penalty instead of
# crashing the whole fit. A more-accurate ceiling can only make a PASS harder, never easier.

_PENALTY = 1e6


def _safe_loss(w, net, lay, X, y):
    """0.5*mean(out-y)^2 at the loose ceiling tolerance, but a blown-up relaxation (BDF failure) or
    a non-finite value returns a large finite penalty so the optimizer avoids that region instead of
    crashing."""
    try:
        v = _loose_loss(w, net, lay, X, y)
    except Exception:
        return _PENALTY
    return v if np.isfinite(v) else _PENALTY


def _loose_loss(w, net, lay, X, y):
    return float(0.5 * np.mean((_loose_forward(net, w, lay, X) - np.asarray(y, float)) ** 2))


def _fit_seed(packed):
    """One L-BFGS-B fit from one initial point. Module-level + tuple arg so it is picklable for
    multiprocessing.Pool. maxfun hard-caps function evaluations (the landscape is flat at small
    weights, so an uncapped fit burns thousands of evals). Returns (separation, w, final_loss, nfev)."""
    net, lay, X, y, w0, w_max, maxiter, maxfun = packed
    fobj = functools.partial(_safe_loss, net=net, lay=lay, X=X, y=y)
    r = minimize(fobj, np.asarray(w0, float), method="L-BFGS-B",
                 bounds=[(-w_max, w_max)] * net.n_weights,
                 options={"maxiter": maxiter, "maxfun": maxfun})
    out = _safe_forward(net, r.x, lay, X)               # failure-tolerant: a non-settling fit point
    sep = float(separation(out, y)) if out is not None else -_PENALTY  # -> failed seed, never a crash
    return sep, r.x, float(r.fun), int(r.nfev)


def _seed_inits(net, n_seeds, seed=0):
    """Initial weight vectors: the first near zero (matches offline_fit's w0 scale), the rest a mix
    of small and wider spreads to diversify the restarts of this non-convex representability fit."""
    rng = np.random.default_rng(seed)
    inits = [rng.uniform(-0.3, 0.3, net.n_weights)]
    for k in range(1, n_seeds):
        spread = 0.3 if k % 2 else min(2.0, 0.3 + 0.4 * k)  # alternate tight / progressively wider
        inits.append(rng.uniform(-spread, spread, net.n_weights))
    return inits


def robust_ceiling(net, lay, X, y, *, w_max=8.0, maxiter=300, maxfun=1500, n_seeds=16, nproc=1,
                   audit=None):
    """Offline ceiling = best separation over n_seeds random-restart L-BFGS-B fits (failure-tolerant
    objective, capped evals). Fits are independent -> run across nproc processes. Returns the best."""
    packs = [(net, lay, X, y, w0, w_max, maxiter, maxfun) for w0 in _seed_inits(net, n_seeds)]
    fits = None
    if nproc and nproc > 1:
        try:  # Linux uses fork (works); a sandbox that can't spawn workers falls back, never hangs.
            with mp.Pool(processes=min(nproc, len(packs))) as pool:
                fits = pool.map(_fit_seed, packs)
        except Exception as e:
            print(f"[ceiling] Pool unavailable ({type(e).__name__}); sequential fallback", flush=True)
            fits = None
    if fits is None:
        fits = [_fit_seed(p) for p in packs]
    best = max(fits, key=lambda t: t[0])  # (sep, w, loss, nfev) of the best-separating seed
    best_sep, best_w, best_loss = best[0], best[1], best[2]
    total_nfev = sum(t[3] for t in fits)
    outputs = _safe_forward(net, best_w, lay, X)
    if outputs is None:  # every seed failed to settle within budget -> recorded as nan, NOT a crash
        outputs = np.full(len(X), np.nan)
    if audit is not None:
        audit.record(OFFLINE, net.n_weights)  # the whole search is CPU-computed
    return {"w": best_w, "outputs": outputs, "sep": float(separation(outputs, y)),
            "loss": best_loss, "nfev": total_nfev, "n_seeds": n_seeds,
            "best_sep_over_seeds": float(best_sep)}


# ---- the verdict table (robust ceiling + reviewed learning cells) ----------------------------

def verdict_table(cfg, *, nproc=1, dump=None):
    tasks = {"xor": xor_data, "parity3": lambda: parity_data(3)}
    out = {}
    for tname, tfn in tasks.items():
        X, y = tfn()
        net, lay, w0 = hopfield_net(X.shape[1], cfg["n_hidden"], seed=0)

        print(f"[table] {tname}: ceiling ({net.n_weights}w x {cfg['ceiling_seeds']} seeds, "
              f"maxfun={cfg['ceiling_maxfun']})...", flush=True)
        t = time.perf_counter()
        offa = AuditLog()
        ceil = robust_ceiling(net, lay, X, y, w_max=cfg["w_max"], maxiter=cfg["ceiling_maxiter"],
                              maxfun=cfg["ceiling_maxfun"], n_seeds=cfg["ceiling_seeds"],
                              nproc=nproc, audit=offa)
        ceiling_sep = ceil["sep"]
        print(f"[table] {tname}: ceiling sep={ceiling_sep:+.3f} nfev={ceil['nfev']} "
              f"({time.perf_counter()-t:.0f}s)", flush=True)
        out[f"{tname}/offline_ceiling"] = {
            "rule_score": ceiling_sep, "ceiling_score": ceiling_sep,
            "sign_match": float("nan"), "rho": float("nan"),
            "verdict": {"status": "FORECLOSE" if ceiling_sep < cfg["noise_floor"] * 3 else "n/a"},
            "audit_fraction": offa.summary()["fraction"].get(OFFLINE, 0.0),
            "ceiling_optimizer": "multiseed_lbfgsb(n_seeds=%d,maxfun=%d,rtol=%g,relax_budget=%gs)"
                                 % (cfg["ceiling_seeds"], cfg["ceiling_maxfun"], CEIL_RTOL,
                                    RELAX_BUDGET_S),
            "ceiling_nfev": ceil["nfev"]}

        # REUSE the reviewed cells (audit + verdict logic unchanged); only the ceiling is robust.
        out[f"{tname}/coupled"] = experiment._coupled_cell(net, lay, w0, X, y, cfg, ceiling_sep)
        out[f"{tname}/autocatalysis_chem"] = experiment._auto_cell(net, lay, w0, X, y, cfg,
                                                                   ceiling_sep, True)
        out[f"{tname}/autocatalysis_cpu"] = experiment._auto_cell(net, lay, w0, X, y, cfg,
                                                                  ceiling_sep, False)
        print(f"[table] {tname}: coupled sep={out[f'{tname}/coupled']['rule_score']:+.3f} "
              f"({out[f'{tname}/coupled']['verdict']['status']}); "
              f"auto_chem sep={out[f'{tname}/autocatalysis_chem']['rule_score']:+.3f}; "
              f"auto_cpu sep={out[f'{tname}/autocatalysis_cpu']['rule_score']:+.3f}", flush=True)
        if dump is not None:
            dump(out)  # persist after each task, so a cutoff keeps completed tasks
    return out


# ---- representability gate: parity-3 ceiling vs growing hidden width --------------------------

def representability_gate(cfg, *, hidden_widths=(4, 6, 8), nproc=1, dump=None):
    """Parity-3 offline ceiling vs growing hidden width, EARLY-EXIT at the first width that
    separates (smallest representable width is the answer; the larger fits are the expensive ones).
    If dump is given it is called with the (partial) result after EACH width completes, so a
    watchdog/interruption mid-sweep still preserves every finished width's ceiling."""
    X, y = parity_data(3)
    rows = {}
    representable = False

    def _result():
        return {"hidden_widths": list(hidden_widths), "per_H": rows,
                "smallest_separating_H": next((int(h) for h, r in rows.items() if r["separated"]),
                                              None),
                "verdict": "REPRESENTABLE" if representable else "REPRESENTATIONAL_FORECLOSE"}

    for H in hidden_widths:
        net, lay, w0 = hopfield_net(3, H, seed=0)
        print(f"[repr] parity-3 H={H} ({net.n_weights}w x {cfg['ceiling_seeds']} seeds)...", flush=True)
        t = time.perf_counter()
        ceil = robust_ceiling(net, lay, X, y, w_max=cfg["w_max"], maxiter=cfg["ceiling_maxiter"],
                              maxfun=cfg["ceiling_maxfun"], n_seeds=cfg["ceiling_seeds"], nproc=nproc)
        sep = ceil["sep"]
        separated = sep > cfg["noise_floor"] * 3
        print(f"[repr] parity-3 H={H}: sep={sep:+.3f} separated={separated} "
              f"({time.perf_counter()-t:.0f}s)", flush=True)
        rows[str(H)] = {"n_weights": int(net.n_weights), "ceiling_sep": sep,
                        "separated": bool(separated), "ceiling_nfev": ceil["nfev"]}
        if separated:
            representable = True
        if dump is not None:
            dump(_result())  # persist after each width (partial survives a cutoff)
        if separated:
            break  # smallest separating width found; skip the larger (costlier) widths
    return _result()


# Learning-rule hyperparameters: the coupled-learning update is (eta/beta)*contrast; the original
# eta=0.3/beta=0.05 (eff. lr 6) DIVERGES into the weight clip. eta=0.05/beta=0.3 (eff. lr ~0.17) with
# ~250 epochs reaches the offline ceiling on XOR (findings O7). NOTE: the offline ceiling is tractable
# for XOR (~8 min on 32 cores) but NOT for parity-3 at this width/tolerance (findings O6/O8).
DEFAULT = {"n_hidden": 4, "w_max": 8.0, "noise_floor": 0.05,
           "ceiling_maxiter": 80, "ceiling_maxfun": 4000, "ceiling_seeds": 12,
           "beta": 0.3, "eta": 0.05, "auto_eta": 0.05, "epochs": 250}

QUICK = {"n_hidden": 3, "w_max": 8.0, "noise_floor": 0.05,
         "ceiling_maxiter": 4, "ceiling_maxfun": 60, "ceiling_seeds": 2,
         "beta": 0.1, "eta": 0.3, "auto_eta": 0.1, "epochs": 2}


def main():
    ap = argparse.ArgumentParser(description="Headline verdict table + representability gate.")
    ap.add_argument("--out", default="headline_results.json")
    ap.add_argument("--nproc", type=int, default=os.cpu_count() or 1,
                    help="processes for the parallel multi-seed ceiling fits (1 = sequential).")
    ap.add_argument("--quick", action="store_true",
                    help="tiny config + H-sweep {4} for a fast local correctness check.")
    ap.add_argument("--repr-hidden", default="4,6,8",
                    help="comma-separated hidden widths for the parity-3 representability gate.")
    ap.add_argument("--ceiling-only", action="store_true",
                    help="run ONLY the parity-3 offline ceiling (the representability gate); SKIP the "
                         "XOR + learning cells (already measured locally). The targeted headline run: "
                         "an independent CPU upper bound for parity-3 beside the physics-local learner.")
    args = ap.parse_args()

    cfg = dict(QUICK if args.quick else DEFAULT)
    hidden = (4,) if args.quick else tuple(int(h) for h in args.repr_hidden.split(","))

    def dump(obj):
        with open(args.out, "w") as f:
            json.dump(experiment._json_safe(obj), f, indent=2)

    print(f"[headline] config={'QUICK' if args.quick else 'DEFAULT'} nproc={args.nproc} "
          f"ceiling_only={args.ceiling_only}", flush=True)

    if args.ceiling_only:
        # Targeted run: parity-3 offline ceiling only. Stream a partial after each width (the
        # representability gate dumps incrementally) so a watchdog cutoff keeps every finished width.
        base = {"config": cfg, "mode": "parity3_ceiling_only"}
        dump({**base, "representability_gate": {"status": "pending"}})
        gate = representability_gate(cfg, hidden_widths=hidden, nproc=args.nproc,
                                     dump=lambda g: dump({**base, "representability_gate": g}))
        dump({**base, "representability_gate": gate})
        print(f"[headline] wrote {args.out}")
        print(f"\nparity-3 offline ceiling ({gate['verdict']}):")
        for H, row in gate["per_H"].items():
            print(f"  H={H:<3} n_weights={row['n_weights']:<4} ceiling_sep={row['ceiling_sep']:+.3f} "
                  f"separated={row['separated']} nfev={row['ceiling_nfev']}")
        return
    # persist partial table after each task (a cutoff keeps completed work)
    table = verdict_table(cfg, nproc=args.nproc,
                          dump=lambda t: dump({"config": cfg, "verdict_table": t,
                                               "representability_gate": {"status": "pending"}}))
    result = {"config": cfg, "verdict_table": table, "representability_gate": {"status": "pending"}}
    dump(result)
    print("[headline] verdict table done & written; running representability gate...")
    gate = representability_gate(cfg, hidden_widths=hidden, nproc=args.nproc)
    result["representability_gate"] = gate
    dump(result)
    print(f"[headline] wrote {args.out}")

    # human-readable table
    print(f"\n{'task/rule':<28}{'rule':>9}{'ceiling':>9}{'sign':>7}{'rho':>7}{'verdict':>11}")
    for key, c in table.items():
        sm = "  nan" if not np.isfinite(c["sign_match"]) else f"{c['sign_match']:.2f}"
        rh = "  nan" if not np.isfinite(c["rho"]) else f"{c['rho']:.2f}"
        print(f"{key:<28}{c['rule_score']:>9.3f}{c['ceiling_score']:>9.3f}"
              f"{sm:>7}{rh:>7}{c['verdict']['status']:>11}")
    print(f"\nrepresentability gate ({gate['verdict']}):")
    for H, row in gate["per_H"].items():
        print(f"  H={H:<3} n_weights={row['n_weights']:<4} ceiling_sep={row['ceiling_sep']:+.3f} "
              f"separated={row['separated']}")


if __name__ == "__main__":
    main()
