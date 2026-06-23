"""The audit hook: makes "who computes the update?" a logged, checkable fact. Headline runs
assert their provenance is pure (spec sec 6).

Every update is recorded on TWO complementary views:

  * 05's **co-location spectrum** label — `offline` / `physics-local` / `co-located` /
    `half-co-located` — a 4-level *degree-of-co-location* scale (this project's native axis,
    the four points of the audit spectrum).
  * the portfolio-standard **two axes** — *(gradient/error source) x (weight-write mechanism)* —
    adopted from `00-shared-harness/commons/audit.py` (the canonical recorder, promoted from
    04-photonic-mzi-mesh; `synthesis/lessons-ledger.md#audit-is-two-axis`). Each co-location label
    projects onto the grid, so 05's audit is now directly comparable with 01-04's, and the value of
    the two-axis model is realized: `half-co-located` is exactly **(cpu-error, physical-write)** —
    the same cell as 04 Arm-2's "physical gradient, electronic write = inference, not learning"
    pattern — and a PASS is "physical on BOTH axes" (`AuditLog.is_physical`). The native label keeps
    the finer `physics-local` vs `co-located` distinction (both are (physical, physical) on the grid,
    differing only in the *degree* of locality of the physical computation).

Ported (port-not-import) from 00-shared-harness/commons/audit.py @ master (2026-06-22); the `Audit`
class is the commons recorder adapted to this module; `AuditLog` is 05's spectrum recorder, now
backed by it.
"""
from collections import Counter

# --- portfolio two axes (canonical poles, ported from commons/audit.py) -------------------------
PHYSICAL = "physical"      # gradient computed by — or weight written by — the medium's own physics
CPU = "cpu"                # gradient/error computed off-substrate (offline / CPU reward)
ELECTRONIC = "electronic"  # weight written by an external (CPU / electronic) controller, not the chemistry


class Audit:
    """Two-axis provenance recorder: ``(gradient_source, write_mechanism)`` (ported from commons).

    Counts every recorded update keyed by the pair. With no vocab supplied the axes accept any
    non-empty string; supply a vocab set per axis to reject typos.
    """

    def __init__(self, gradient_vocab=None, write_mechanism_vocab=None):
        self._gvocab = None if gradient_vocab is None else set(gradient_vocab)
        self._wvocab = None if write_mechanism_vocab is None else set(write_mechanism_vocab)
        self._counts = Counter()

    @staticmethod
    def _check(value, vocab, axis):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{axis} must be a non-empty string, got {value!r}")
        if vocab is not None and value not in vocab:
            raise ValueError(f"bad {axis} {value!r}; allowed {sorted(vocab)}")

    def record(self, gradient_source, write_mechanism, n_updates=1):
        self._check(gradient_source, self._gvocab, "gradient_source")
        self._check(write_mechanism, self._wvocab, "write_mechanism")
        self._counts[(gradient_source, write_mechanism)] += int(n_updates)

    def breakdown(self):
        """``{(gradient_source, write_mechanism): count}`` (tuple keys; commons-compatible)."""
        return dict(self._counts)

    def total(self):
        return sum(self._counts.values())

    def is_pure(self, gradient_source, write_mechanism):
        """True iff every recorded update has exactly the given provenance (and there is >=1)."""
        return self.total() > 0 and set(self._counts) == {(gradient_source, write_mechanism)}

    def is_physical(self, physical_values=(PHYSICAL,)):
        """True iff every recorded update is physical on BOTH axes — the PASS gate."""
        pv = set(physical_values)
        return self.total() > 0 and all(g in pv and w in pv for (g, w) in self._counts)


# --- 05's co-location spectrum (native 4-level axis) --------------------------------------------
OFFLINE = "offline"
PHYSICS_LOCAL = "physics-local"
CO_LOCATED = "co-located"
HALF_CO_LOCATED = "half-co-located"
_ALL = (OFFLINE, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED)

# Projection of each co-location label onto the portfolio two axes (gradient_source, write_mechanism).
# offline:         CPU computes the gradient, CPU/external sets the rates.
# physics-local:   chemistry nets the contrast (two physical relaxations) AND the update is physical.
# co-located:      chemistry nets the error (annihilation residual) in-place AND the update is physical
#                  -> same grid cell as physics-local; the finer distinction lives in the native label.
# half-co-located: CPU computes the reward (error), but the autocatalytic write is physical.
_TWO_AXIS = {
    OFFLINE: (CPU, ELECTRONIC),
    PHYSICS_LOCAL: (PHYSICAL, PHYSICAL),
    CO_LOCATED: (PHYSICAL, PHYSICAL),
    HALF_CO_LOCATED: (CPU, PHYSICAL),
}


class AuditLog:
    """05's co-location-spectrum recorder, now backed by the two-axis ``Audit``.

    Keeps the native 4-label record (``record`` / ``summary`` / ``assert_pure`` unchanged) AND
    projects every update onto the portfolio two axes, so the headline run can also assert
    ``is_physical()`` (physical on both axes = ``physics-local`` or ``co-located``).
    """

    def __init__(self):
        self.records = []
        self.axis = Audit()   # parallel two-axis view of the same updates

    def record(self, provenance, n=1):
        assert provenance in _ALL, f"unknown provenance {provenance!r}"
        self.records.append((provenance, int(n)))
        g, w = _TWO_AXIS[provenance]
        self.axis.record(g, w, n)

    def summary(self):
        counts = {}
        for prov, n in self.records:
            counts[prov] = counts.get(prov, 0) + n
        total = sum(counts.values())
        frac = {p: counts.get(p, 0) / total for p in counts} if total else {}
        # two-axis breakdown with JSON-safe "gradient|write" string keys (tuple keys aren't JSON-able).
        two_axis = {f"{g}|{w}": c for (g, w), c in self.axis.breakdown().items()}
        return {"counts": counts, "total": total, "fraction": frac, "two_axis": two_axis}

    def assert_pure(self, provenance):
        other = {p: c for p, c in self.summary()["counts"].items() if p != provenance and c > 0}
        if other:
            raise AssertionError(f"run not pure {provenance!r}: also saw {other}")
        return True

    def is_physical(self):
        """True iff every update is physical on BOTH portfolio axes (i.e. all physics-local /
        co-located). Offline and half-co-located (CPU error) fail this — the canonical PASS gate."""
        return self.axis.is_physical()
