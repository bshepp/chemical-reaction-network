# driven.py
"""The driven mass-action comparison net (spec sec 2.4 / 11.1 Rung 1). Clamped (chemostat)
dual-rail inputs; differential catalytic productions (signed weights via +/- rate pairs);
hidden/output degradation + dual-rail annihilation (the nonlinearity). Inputs clamped =
sustained drive => NOT a gradient flow, so the flux-contrast coupled-learning rule is a
HEURISTIC here: its alignment with the true gradient is measured across the drive sweep, not
asserted. This is the comparison against the energy-based primary."""
import numpy as np
from dataclasses import dataclass
from crn import Reaction, CRN, mass_action_rhs, mass_action_jac, reaction_fluxes
from solver import relax_ode
from audit import PHYSICS_LOCAL


@dataclass
class DLayout:
    out_plus: int
    out_minus: int
    trainable: np.ndarray
    in_plus: list
    in_minus: list
    bias: int


def chemical_mlp(n_in, n_hidden, gamma=1.0, k_ann=50.0, w_init=1.0):
    idx = 0
    in_plus, in_minus = [], []
    for _ in range(n_in):
        in_plus.append(idx); in_minus.append(idx + 1); idx += 2
    bias = idx; idx += 1
    hid_plus, hid_minus = [], []
    for _ in range(n_hidden):
        hid_plus.append(idx); hid_minus.append(idx + 1); idx += 2
    out_plus, out_minus = idx, idx + 1; idx += 2
    n = idx
    rxns, kv, trainable = [], [], []

    def add(reac, prod, kval, tr):
        ki = len(kv); kv.append(kval)
        if tr:
            trainable.append(ki)
        rxns.append(Reaction(tuple(reac), tuple(prod), ki))

    def connect(sp, sm, dp, dm):
        add(((sp, 1),), ((sp, 1), (dp, 1)), w_init, True)
        add(((sm, 1),), ((sm, 1), (dm, 1)), w_init, True)
        add(((sp, 1),), ((sp, 1), (dm, 1)), w_init, True)
        add(((sm, 1),), ((sm, 1), (dp, 1)), w_init, True)

    for (sp, sm) in list(zip(in_plus, in_minus)) + [(bias, bias)]:
        for q in range(n_hidden):
            connect(sp, sm, hid_plus[q], hid_minus[q])
    for q in range(n_hidden):
        add(((hid_plus[q], 1),), (), gamma, False)
        add(((hid_minus[q], 1),), (), gamma, False)
        add(((hid_plus[q], 1), (hid_minus[q], 1)), (), k_ann, False)
    for (sp, sm) in list(zip(hid_plus, hid_minus)) + [(bias, bias)]:
        connect(sp, sm, out_plus, out_minus)
    add(((out_plus, 1),), (), gamma, False)
    add(((out_minus, 1),), (), gamma, False)
    add(((out_plus, 1), (out_minus, 1)), (), k_ann, False)

    crn = CRN(n, rxns, len(kv))
    dlay = DLayout(out_plus, out_minus, np.array(trainable, int), in_plus, in_minus, bias)
    return crn, dlay, np.array(kv, float)


def _input_clamp(dlay, xin):
    clamp = {dlay.bias: 1.0}
    for i, v in enumerate(xin):
        clamp[dlay.in_plus[i]] = 1.0 if v >= 0 else 0.0
        clamp[dlay.in_minus[i]] = 0.0 if v >= 0 else 1.0
    return clamp


def mass_relax(crn, k, clamp):
    return relax_ode(mass_action_rhs(crn, k), np.zeros(crn.n_species), clamp,
                     jac=mass_action_jac(crn, k))


def forward_driven(crn, k, dlay, X):
    outs = np.empty(len(X))
    for p, xin in enumerate(X):
        x = mass_relax(crn, k, _input_clamp(dlay, xin))
        outs[p] = x[dlay.out_plus] - x[dlay.out_minus]
    return outs


def _nudge_clamp(dlay, xin, nud):
    clamp = _input_clamp(dlay, xin)
    if nud >= 0:
        clamp[dlay.out_plus] = nud; clamp[dlay.out_minus] = 0.0
    else:
        clamp[dlay.out_plus] = 0.0; clamp[dlay.out_minus] = -nud
    return clamp


def flux_local_update(crn, k, dlay, X, y, beta, eta, audit=None):
    tr = dlay.trainable
    contrast = np.zeros(len(tr)); P = len(X)
    for p, xin in enumerate(X):
        xf = mass_relax(crn, k, _input_clamp(dlay, xin))
        sf = reaction_fluxes(crn, xf, k)
        free_out = xf[dlay.out_plus] - xf[dlay.out_minus]
        nud = free_out + beta * (y[p] - free_out)
        xn = mass_relax(crn, k, _nudge_clamp(dlay, xin, nud))
        sn = reaction_fluxes(crn, xn, k)
        contrast += (sn[tr] - sf[tr])
    contrast /= P
    if audit is not None:
        audit.record(PHYSICS_LOCAL, len(tr))
    return (eta / beta) * contrast


def fd_gradient_driven(crn, k, dlay, X, y, eps=1e-6):
    from tasks import task_error
    tr = dlay.trainable
    g = np.zeros(len(tr))
    for gi, r in enumerate(tr):
        kp = k.copy(); kp[r] += eps; km = k.copy(); km[r] -= eps
        lp = 0.5 * np.mean((forward_driven(crn, kp, dlay, X) - y) ** 2)
        lm = 0.5 * np.mean((forward_driven(crn, km, dlay, X) - y) ** 2)
        g[gi] = (lp - lm) / (2 * eps)
    return g


def train_driven(crn, k0, dlay, X, y, *, beta, eta, epochs, p_min=1e-4, p_max=50.0, audit=None):
    from tasks import task_error
    k = np.asarray(k0, float).copy(); tr = dlay.trainable
    history = []
    for _ in range(epochs):
        history.append(task_error(forward_driven(crn, k, dlay, X), y))
        dk = flux_local_update(crn, k, dlay, X, y, beta, eta, audit=audit)
        k[tr] = np.clip(k[tr] + dk, p_min, p_max)
    return {"k": k, "history": history, "outputs": forward_driven(crn, k, dlay, X)}
