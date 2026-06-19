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
