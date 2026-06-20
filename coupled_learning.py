# coupled_learning.py
"""The heart: chemical coupled-learning (equilibrium propagation; Scellier-Bengio 2017) on the
energy-based gradient-flow substrate. Free phase clamps inputs; nudged phase adds a weak
conjugate force pulling the output value toward the target; each interaction weight updates
from the LOCAL co-activity contrast Delta<value_i value_j>. Because the substrate is a genuine
gradient flow, dw = (eta/beta)(coact_free - coact_nudged) -> -eta * grad L as beta -> 0
(rigorous; the keystone proves it; sign fixed against the FD oracle in Task 9). No global error
signal touches a weight."""
import numpy as np
from energy import relax_energy, init_state, input_clamp, coactivity
from audit import PHYSICS_LOCAL
from baselines import forward_outputs


def free_phase(net, w, lay, xin):
    x = relax_energy(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)))
    return x, coactivity(net, x)


def nudged_phase(net, w, lay, xin, target, beta, free_out):
    op, om = lay.out_unit

    def nudge(x):
        f = np.zeros_like(x)
        val = x[op] - x[om]
        force = beta * (val - target)          # d/dx of (beta/2)(val - target)^2
        f[op] += force
        f[om] -= force
        return f
    x = relax_energy(net, w, init_state(net, lay), input_clamp(lay, np.asarray(xin, float)), nudge=nudge)
    return x, coactivity(net, x)


def local_update(net, w, lay, X, y, beta, eta, audit=None):
    contrast = np.zeros(net.n_weights)
    P = len(X)
    for p, xin in enumerate(X):
        xf, cf = free_phase(net, w, lay, xin)
        free_out = lay.value_of(xf, lay.out_unit)
        xn, cn = nudged_phase(net, w, lay, xin, y[p], beta, free_out)
        contrast += (cf - cn)
    contrast /= P
    if audit is not None:
        audit.record(PHYSICS_LOCAL, net.n_weights)
    return (eta / beta) * contrast


def train(net, w0, lay, X, y, *, beta, eta, epochs, w_max=8.0, audit=None):
    from tasks import task_error
    w = np.asarray(w0, float).copy()
    history = []
    for _ in range(epochs):
        history.append(task_error(forward_outputs(net, w, lay, X), y))
        w = np.clip(w + local_update(net, w, lay, X, y, beta, eta, audit=audit), -w_max, w_max)
    return {"w": w, "history": history, "outputs": forward_outputs(net, w, lay, X)}
