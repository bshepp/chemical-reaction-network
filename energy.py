# energy.py
"""The energy-based substrate (spec sec 2.3) -- the milestone-0 primary. A chemical
Boltzmann/Hopfield network: dual-rail UNITS are conserved-mass groups; an entropic
(replicator) gradient flow dx_i/dt = -x_i (mu_i - mu_bar_group) on the free energy

    F(x;w) = sum_i x_i (ln(x_i/x*_i) - 1) + 1/2 sum_ab Wm[a,b] x_a x_b,
    Wm[a,b] = W_sign[a,b] * w[W_index[a,b]]   (symmetric, intra-unit = 0)

relaxes (via the BDF seam) to the constrained free-energy minimum. The (+,-,-,+) rail sign
pattern makes a single weight couple UNIT VALUES (value = x_plus - x_minus), so
coactivity_k = value_i * value_j = dF/dw_k. Because this is a genuine gradient flow, EP is
rigorous and the local rule is the co-activity contrast (coupled_learning.py). This is the
Onsager/replicator (well-mixed, detailed-balanced) reduction of a chemical reaction network."""
import numpy as np
from dataclasses import dataclass

_TINY = 1e-300


@dataclass
class EnergyNet:
    n_species: int
    groups: list           # list of np.ndarray of species indices (each a conserved unit)
    W_index: np.ndarray    # (n,n) int, -1 where no trainable coupling; symmetric
    W_sign: np.ndarray     # (n,n) float in {-1,0,+1}; symmetric
    n_weights: int
    x_star: np.ndarray


def _w_matrix(net, w):
    w = np.asarray(w, float)
    Wm = np.zeros((net.n_species, net.n_species))
    ii, jj = np.where(net.W_index >= 0)
    Wm[ii, jj] = net.W_sign[ii, jj] * w[net.W_index[ii, jj]]
    return Wm


def free_energy(net, x, w):
    x = np.asarray(x, float)
    ideal = np.sum(x * (np.log(np.maximum(x, _TINY) / net.x_star) - 1.0))
    inter = 0.5 * x @ _w_matrix(net, w) @ x
    return float(ideal + inter)


def chem_potential(net, x, w):
    x = np.asarray(x, float)
    return np.log(np.maximum(x, _TINY) / net.x_star) + _w_matrix(net, w) @ x


def coactivity(net, x):
    x = np.asarray(x, float)
    out = np.zeros(net.n_weights)
    ii, jj = np.where(net.W_index >= 0)
    np.add.at(out, net.W_index[ii, jj], 0.5 * net.W_sign[ii, jj] * x[ii] * x[jj])
    return out


def energy_rhs(net, w, nudge=None):
    """Replicator gradient flow. nudge (optional) is an additive per-species force on mu."""
    def rhs(t, x):
        mu = chem_potential(net, x, w)
        if nudge is not None:
            mu = mu + nudge(x)
        dx = np.zeros_like(x)
        for g in net.groups:
            xg = x[g]; tot = xg.sum()
            mubar = (xg * mu[g]).sum() / tot if tot > 0 else 0.0
            dx[g] = -xg * (mu[g] - mubar)
        return dx
    return rhs


def relax_energy(net, w, x0, clamp, nudge=None, **kw):
    from solver import relax_ode
    return relax_ode(energy_rhs(net, w, nudge), x0, clamp, jac=None, **kw)


# --- appended to energy.py ---
from dataclasses import dataclass as _dc


@_dc
class ELayout:
    n_in: int
    n_hidden: int
    in_units: list      # [(plus,minus), ...]
    hid_units: list
    out_unit: tuple
    bias_unit: tuple
    def value_of(self, x, unit):
        return float(x[unit[0]] - x[unit[1]])


def hopfield_net(n_in, n_hidden, budget=1.0, seed=0):
    idx = 0
    in_units, hid_units = [], []
    for _ in range(n_in):
        in_units.append((idx, idx + 1)); idx += 2
    bias_unit = (idx, idx + 1); idx += 2       # bias unit, clamped to value +1
    for _ in range(n_hidden):
        hid_units.append((idx, idx + 1)); idx += 2
    out_unit = (idx, idx + 1); idx += 2
    n = idx

    W_index = -np.ones((n, n), int)
    W_sign = np.zeros((n, n))
    counter = [0]

    def connect(u, v):
        k = counter[0]; counter[0] += 1
        (up, um), (vp, vm) = u, v
        pat = {(up, vp): +1.0, (um, vm): +1.0, (up, vm): -1.0, (um, vp): -1.0}
        for (a, b), s in pat.items():
            W_index[a, b] = W_index[b, a] = k
            W_sign[a, b] = W_sign[b, a] = s

    srcs = in_units + [bias_unit]
    for u in srcs:
        for h in hid_units:
            connect(u, h)
    for h in hid_units:
        connect(h, out_unit)
    connect(bias_unit, out_unit)

    groups = [np.array(u) for u in (in_units + [bias_unit] + hid_units + [out_unit])]
    net = EnergyNet(n, groups, W_index, W_sign, counter[0], np.ones(n))
    lay = ELayout(n_in, n_hidden, in_units, hid_units, out_unit, bias_unit)
    rng = np.random.default_rng(seed)
    w0 = rng.uniform(-0.3, 0.3, size=counter[0])
    return net, lay, w0


def input_clamp(layout, x_in, budget=1.0, floor=1e-3):
    clamp = {}
    for i, v in enumerate(x_in):
        p = floor + (budget - 2 * floor) * (1.0 + float(v)) / 2.0
        clamp[layout.in_units[i][0]] = p
        clamp[layout.in_units[i][1]] = budget - p
    bp = layout.bias_unit
    clamp[bp[0]] = budget - floor
    clamp[bp[1]] = floor
    return clamp


def init_state(net, layout, budget=1.0):
    x = np.zeros(net.n_species)
    for g in net.groups:
        x[g] = budget / len(g)
    return x
