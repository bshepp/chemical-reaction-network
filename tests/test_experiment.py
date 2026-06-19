# tests/test_experiment.py
from experiment import run


def test_run_smoke_emits_verdicts_and_is_honest():
    res = run({"epochs": 10, "offline_maxiter": 50, "beta": 0.1, "eta": 0.3,
               "auto_eta": 0.1, "n_hidden": 4})
    assert "xor/coupled" in res and "xor/autocatalysis_chem" in res
    for key, cell in res.items():
        if key == "audit":
            continue
        assert cell["verdict"]["status"] in ("PASS", "AMBIGUOUS", "BOUNDARY", "FORECLOSE", "n/a")
    assert res["xor/coupled"]["audit_fraction"] == 1.0      # 100% physics-local


def test_json_safe_makes_valid_json():
    import json
    import math
    from experiment import _json_safe
    cell = {"rule_score": 0.5, "sign_match": float("nan"), "rho": float("inf"),
            "nested": {"a": float("nan")}, "list": [1.0, float("nan")]}
    safe = _json_safe(cell)
    s = json.dumps(safe, allow_nan=False)   # allow_nan=False RAISES if any nan/inf remain
    back = json.loads(s)
    assert back["sign_match"] is None and back["rho"] is None
    assert back["nested"]["a"] is None and back["list"][1] is None
    assert back["rule_score"] == 0.5
