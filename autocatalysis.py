# autocatalysis.py
"""The dual-role bracket: reward-modulated autocatalysis -- the product reshapes the reaction.
A three-factor Hebbian update grows each interaction weight from the co-activity of the two
coupled unit values times a reward. The reward is computed either by a CHEMICAL COMPARATOR
(annihilate the output against the target; the residual is the error -- fully co-located,
nothing external) or on the CPU (half co-located). The audit distinguishes the two points on
the 'who computes the update?' spectrum (spec sec 3.2)."""
import numpy as np
from crn import Reaction, CRN, encode_value
from solver import relax_ode
from energy import relax_energy, init_state, input_clamp, coactivity
from audit import CO_LOCATED, HALF_CO_LOCATED
from baselines import forward_outputs


def chemical_error(out, target, k_ann=50.0, t=50.0):
    """out - target via annihilation: out - target = (out+ + tgt-) - (out- + tgt+). Pool
    P = out+ + tgt-, M = out- + tgt+, run P + M -> 0; residual P - M == out - target."""
    op, om = encode_value(out)
    tp, tm = encode_value(target)
    P0, M0 = op + tm, om + tp
    crn = CRN(2, [Reaction(((0, 1), (1, 1)), (), 0)], 1)
    from crn import mass_action_rhs
    x = relax_ode(mass_action_rhs(crn, np.array([k_ann])), np.array([P0, M0]), clamp={}, t_max=t)
    return float(x[0] - x[1])


def cpu_error(out, target):
    return float(out - target)


def hebbian_update(net, w, lay, X, y, eta, comparator=True, audit=None):
    upd = np.zeros(net.n_weights)
    P = len(X)
    for p, xin in enumerate(X):
        x = relax_energy(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)))
        out = lay.value_of(x, lay.out_unit)
        reward = -(chemical_error(out, y[p]) if comparator else cpu_error(out, y[p]))
        upd += reward * coactivity(net, x)
    upd /= P
    if audit is not None:
        audit.record(CO_LOCATED if comparator else HALF_CO_LOCATED, net.n_weights)
    return eta * upd


def train(net, w0, lay, X, y, *, eta, epochs, comparator=True, w_max=8.0, audit=None):
    from tasks import task_error
    w = np.asarray(w0, float).copy()
    history = []
    for _ in range(epochs):
        history.append(task_error(forward_outputs(net, w, lay, X), y))
        w = np.clip(w + hebbian_update(net, w, lay, X, y, eta, comparator, audit=audit), -w_max, w_max)
    return {"w": w, "history": history, "outputs": forward_outputs(net, w, lay, X)}
