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


# --- sweep driver + classifier ---
from energy import hopfield_net
from tasks import xor_data, parity_data, separation


def _sweep_cell(job):
    """One grid cell at one seed: build the net, run noisy_train, return (key, seed, separation).
    Module-level + plain-data arg so it is picklable for multiprocessing.Pool (the net is built
    INSIDE the worker, not pickled). Deterministic: net seed = `seed`, noise rng = default_rng(1000+seed)
    -- identical to the sequential path regardless of execution order, so parallel == sequential.

    Failure-tolerant (the O10 lesson): if a relaxation fails the steady-state gate / BDF mid-training
    (the noisy update can push weights into a stiff regime), the cell is recorded as a FORECLOSED run
    (separation 0.0 -- a diverged train has no separation), never a raise. One bad cell must not break
    the Pool (a worker exception propagates through pool.map and masquerades as an infra failure) nor
    crash the sequential fallback."""
    tname, X, y, n_in, sigma, beta, eta, cond, seed, epochs, hidden = job
    try:
        net, lay, w0 = hopfield_net(n_in, hidden, seed=seed)
        out = noisy_train(net, w0, lay, X, y, beta=beta, eta=eta, epochs=epochs, sigma=sigma,
                          rng=np.random.default_rng(1000 + seed), common_mode=(cond == "common"))
        sep = float(separation(out["outputs"], y))
    except Exception:
        sep = 0.0   # diverged/failed training at this (sigma, beta) -> no separation (foreclosed)
    return (tname, sigma, beta, cond), seed, sep


def sweep_read(tasks, sigmas, betas, conditions, n_seeds, *, epochs=250, eff_lr=0.17, hidden=4,
               nproc=1):
    """Run the (task x sigma x beta x condition x seed) grid; return {(task,sigma,beta,cond): mean_sep}.
    The grid cells are independent -> with nproc>1 they run across processes (the 288-cell C grid is
    embarrassingly parallel; on a 32-core box this is ~minutes vs ~hours). nproc=1 (default) is the
    original sequential path. eff_lr is held fixed across the beta-sweep via eta = eff_lr * beta."""
    jobs = []
    for tname, (X, y, n_in) in tasks.items():
        for beta in betas:
            eta = eff_lr * beta                 # hold effective lr fixed across the beta-sweep
            for cond in conditions:
                for sigma in sigmas:
                    for s in range(n_seeds):
                        jobs.append((tname, X, y, n_in, sigma, beta, eta, cond, s, epochs, hidden))
    fits = None
    if nproc and nproc > 1:
        import multiprocessing as mp
        try:  # Force 'fork' on Linux: fast, and avoids the spawn/forkserver module re-import that
              # broke bare mp.Pool on newer Python (3.14 made forkserver the Linux default). Windows
              # has no fork -> get_context raises -> graceful sequential fallback (local only).
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=min(nproc, len(jobs))) as pool:
                fits = pool.map(_sweep_cell, jobs)
        except Exception as e:
            print(f"[sweep] parallel unavailable ({type(e).__name__}: {e}); sequential fallback",
                  flush=True)
            fits = None
    if fits is None:
        fits = [_sweep_cell(j) for j in jobs]
    seps = {}
    for key, _seed, sep in fits:
        seps.setdefault(key, []).append(sep)
    return {key: float(np.mean(v)) for key, v in seps.items()}


def sigma_star(results, task, beta, cond, sigmas, noise_floor=0.05):
    """Smallest sigma>0 at which mean separation drops below 3*noise_floor; inf if never."""
    thresh = 3 * noise_floor
    for sigma in sorted(s for s in sigmas if s > 0):
        if results[(task, sigma, beta, cond)] < thresh:
            return sigma
    return float("inf")


def classify_c(results, task, sigmas, betas, sigma_realistic=0.01):
    """Frozen pre-registered verdict (spec 1.5)."""
    bmin, bmax = min(betas), max(betas)
    s_ind = sigma_star(results, task, bmin, "independent", sigmas)   # most-exposed beta
    s_cm = sigma_star(results, task, bmin, "common", sigmas)
    s_ind_hi = sigma_star(results, task, bmax, "independent", sigmas)
    if s_ind <= sigma_realistic / 10 and s_ind <= s_cm / 10 and s_ind <= s_ind_hi:
        return "CONFIRMED"
    if s_ind >= sigma_realistic:
        return "EXCEPTION"
    return "AMBIGUOUS"


def main():
    import json, argparse, os
    ap = argparse.ArgumentParser(description="Experiment C read-noise sweep + classify_c.")
    ap.add_argument("--nproc", type=int, default=1,
                    help="processes for the grid (1 = sequential; on AWS pass the core count).")
    args = ap.parse_args()
    sigmas = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    betas = [0.3, 0.1, 0.03]
    conditions = ["independent", "common"]
    tasks = {"xor": (*xor_data(), 2), "parity3": (*parity_data(3), 3)}
    print(f"[noise_read] C sweep: nproc={args.nproc}", flush=True)
    results = sweep_read(tasks, sigmas, betas, conditions, n_seeds=3, nproc=args.nproc)
    out = {f"{t}|{s}|{b}|{c}": v for (t, s, b, c), v in results.items()}
    verdicts = {t: classify_c(results, t, sigmas, betas) for t in tasks}
    with open("noise_read_results.json", "w") as f:
        json.dump({"results": out, "verdicts": verdicts, "sigma_realistic": 0.01}, f, indent=2)
    print(f"\n{'task':<8}{'beta':>6}{'cond':>12}  sep vs sigma")
    for t in tasks:
        for b in betas:
            for c in conditions:
                row = "  ".join(f"{results[(t,s,b,c)]:+.2f}" for s in sigmas)
                print(f"{t:<8}{b:>6}{c:>12}  {row}")
    print("\nverdicts:", verdicts)


if __name__ == "__main__":
    main()
