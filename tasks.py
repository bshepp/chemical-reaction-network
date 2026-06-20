"""Tasks (XOR/parity-2, parity-3, smooth continuous regression), the two-sided separation
metric, normalized error, and the pre-registered verdict. Parity uses +/-1 encoding,
target = product of bits. separation/verdict idioms ported from self-assembly/stage1_network.py."""
import numpy as np
import itertools


def parity_data(n=3):
    X = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    return X, np.prod(X, axis=1)


def xor_data():
    return parity_data(2)


def regression_data(n_samples=8, seed=0):
    """Smooth analog multiplication with CONTINUOUS inputs -- the near-equilibrium keystone
    probe (spec sec 11.1)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    return X, X[:, 0] * X[:, 1]


def separation(outputs, y):
    outputs = np.asarray(outputs, float); y = np.asarray(y, float)
    pos, neg = outputs[y > 0], outputs[y < 0]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    return float((pos.min() - neg.max()) / (outputs.std() + 1e-12))


def task_error(outputs, y):
    outputs = np.asarray(outputs, float); y = np.asarray(y, float)
    return float(np.mean((outputs - y) ** 2) / (np.var(y) + 1e-12))


def verdict(rule_score, ceiling_score, sign_match, rho, noise_floor, *,
            is_classification, k=3.0, tol=0.18, sm=0.9, rho_thresh=0.85, loosened=False):
    if is_classification:
        ceiling_ok = ceiling_score >= k * noise_floor
        rule_ok = rule_score >= k * noise_floor
    else:
        ceiling_ok = ceiling_score >= 0.5
        rule_ok = rule_score >= 0.5
    reaches = rule_score >= ceiling_score * (1.0 - tol)
    aligned = (sign_match >= sm) and (rho >= rho_thresh)
    if not ceiling_ok:
        status = "FORECLOSE"
    elif rule_ok and reaches and aligned and not loosened:
        status = "PASS"
    elif rule_ok and (reaches or loosened):
        status = "AMBIGUOUS"
    else:
        status = "BOUNDARY"
    return {"status": status, "rule_score": float(rule_score), "ceiling_score": float(ceiling_score),
            "sign_match": float(sign_match), "rho": float(rho),
            "noise_floor": float(noise_floor), "loosened": bool(loosened)}
