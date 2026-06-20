# experiment.py
"""Driver: run each rule on each task (on the energy-based substrate), compare to the offline
ceiling, measure gradient alignment (coupled-learning), and emit the per-(task, rule) verdict
table + JSON. Answers 'who computes the update?' with a logged, asserted audit trail."""
import json
import numpy as np
from energy import hopfield_net
from tasks import xor_data, parity_data, separation, verdict
from audit import AuditLog, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED
from baselines import offline_fit, fd_gradient, gradient_alignment
import coupled_learning
import autocatalysis


def _json_safe(obj):
    """Recursively replace non-finite floats (nan/inf) with None so the dump is valid JSON
    (RFC 8259 forbids NaN/Infinity tokens). Used only at the JSON write boundary; the in-memory
    result keeps nan for np.isfinite consumers."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


# The coupled-learning update is (eta/beta)*contrast; eta=0.3/beta=0.05 (eff. lr 6) diverges into the
# weight clip. eta=0.05/beta=0.3 (eff. lr ~0.17) with ~250 epochs reaches the offline ceiling on XOR
# (findings 2026-06-18-crn-findings.md O7). Report the effective lr (eta/beta), not eta/beta alone.
DEFAULT = {"epochs": 250, "offline_maxiter": 250, "beta": 0.3, "eta": 0.05,
           "auto_eta": 0.05, "n_hidden": 4, "noise_floor": 0.05}
TASKS = {"xor": xor_data, "parity3": lambda: parity_data(3)}


def _coupled_cell(net, lay, w0, X, y, cfg, ceiling_sep):
    audit = AuditLog()
    res = coupled_learning.train(net, w0, lay, X, y, beta=cfg["beta"], eta=cfg["eta"],
                                 epochs=cfg["epochs"], audit=audit)
    dw = coupled_learning.local_update(net, res["w"], lay, X, y, cfg["beta"], 1.0)
    align = gradient_alignment(dw, -fd_gradient(net, res["w"], lay, X, y))
    sep = separation(res["outputs"], y)
    v = verdict(sep, ceiling_sep, align["sign_match"], align["rho"], cfg["noise_floor"],
                is_classification=True)
    return {"rule_score": sep, "ceiling_score": ceiling_sep, "sign_match": align["sign_match"],
            "rho": align["rho"], "verdict": v,
            "audit_fraction": audit.summary()["fraction"].get(PHYSICS_LOCAL, 0.0)}


def _auto_cell(net, lay, w0, X, y, cfg, ceiling_sep, comparator):
    audit = AuditLog()
    res = autocatalysis.train(net, w0, lay, X, y, eta=cfg["auto_eta"], epochs=cfg["epochs"],
                              comparator=comparator, audit=audit)
    sep = separation(res["outputs"], y)
    # alignment (sign_match/rho) is the EP/coupled probe, N/A for the Hebbian autocatalysis rule;
    # pass 1.0 dummies so verdict() gates on separation + audit, not alignment (cell reports nan).
    v = verdict(sep, ceiling_sep, 1.0, 1.0, cfg["noise_floor"], is_classification=True)
    prov = CO_LOCATED if comparator else HALF_CO_LOCATED
    return {"rule_score": sep, "ceiling_score": ceiling_sep, "sign_match": float("nan"),
            "rho": float("nan"), "verdict": v,
            "audit_fraction": audit.summary()["fraction"].get(prov, 0.0)}


def run(config=None):
    cfg = dict(DEFAULT)
    if config:
        cfg.update(config)
    out = {}
    for tname, tfn in TASKS.items():
        X, y = tfn()
        net, lay, w0 = hopfield_net(X.shape[1], cfg["n_hidden"], seed=0)
        offa = AuditLog()
        ceiling = offline_fit(net, w0, lay, X, y, maxiter=cfg["offline_maxiter"], audit=offa)
        ceiling_sep = separation(ceiling["outputs"], y)
        out[f"{tname}/offline_ceiling"] = {
            "rule_score": ceiling_sep, "ceiling_score": ceiling_sep, "sign_match": float("nan"),
            "rho": float("nan"),
            "verdict": {"status": "FORECLOSE" if ceiling_sep < cfg["noise_floor"] * 3 else "n/a"},
            "audit_fraction": offa.summary()["fraction"].get("offline", 0.0)}
        out[f"{tname}/coupled"] = _coupled_cell(net, lay, w0, X, y, cfg, ceiling_sep)
        out[f"{tname}/autocatalysis_chem"] = _auto_cell(net, lay, w0, X, y, cfg, ceiling_sep, True)
        out[f"{tname}/autocatalysis_cpu"] = _auto_cell(net, lay, w0, X, y, cfg, ceiling_sep, False)
    out["audit"] = "see per-cell audit_fraction"
    return out


def main():
    res = run()
    print(f"{'task/rule':<28}{'rule':>9}{'ceiling':>9}{'sign':>7}{'rho':>7}{'verdict':>11}")
    for key, c in res.items():
        if key == "audit":
            continue
        sm = "  nan" if not np.isfinite(c["sign_match"]) else f"{c['sign_match']:.2f}"
        rh = "  nan" if not np.isfinite(c["rho"]) else f"{c['rho']:.2f}"
        print(f"{key:<28}{c['rule_score']:>9.3f}{c['ceiling_score']:>9.3f}"
              f"{sm:>7}{rh:>7}{c['verdict']['status']:>11}")
    with open("experiment_results.json", "w") as f:
        json.dump(_json_safe(res), f, indent=2)
    print("\nwrote experiment_results.json")


if __name__ == "__main__":
    main()
