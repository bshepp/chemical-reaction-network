"""The audit hook: makes "who computes the update?" a logged, checkable fact. Headline runs
assert their provenance is pure (spec sec 6)."""

OFFLINE = "offline"
PHYSICS_LOCAL = "physics-local"
CO_LOCATED = "co-located"
HALF_CO_LOCATED = "half-co-located"
_ALL = (OFFLINE, PHYSICS_LOCAL, CO_LOCATED, HALF_CO_LOCATED)


class AuditLog:
    def __init__(self):
        self.records = []

    def record(self, provenance, n=1):
        assert provenance in _ALL, f"unknown provenance {provenance!r}"
        self.records.append((provenance, int(n)))

    def summary(self):
        counts = {}
        for prov, n in self.records:
            counts[prov] = counts.get(prov, 0) + n
        total = sum(counts.values())
        frac = {p: counts.get(p, 0) / total for p in counts} if total else {}
        return {"counts": counts, "total": total, "fraction": frac}

    def assert_pure(self, provenance):
        other = {p: c for p, c in self.summary()["counts"].items() if p != provenance and c > 0}
        if other:
            raise AssertionError(f"run not pure {provenance!r}: also saw {other}")
        return True
