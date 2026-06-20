import numpy as np
import pytest
from tasks import xor_data, parity_data, regression_data, separation, task_error, verdict


def test_parity_is_product_of_bits():
    X, y = parity_data(3)
    assert X.shape == (8, 3) and np.all(np.isin(X, [-1, 1]))
    assert y == pytest.approx(np.prod(X, axis=1))


def test_xor_is_parity2():
    X, y = xor_data()
    assert X.shape == (4, 2) and y == pytest.approx(np.prod(X, axis=1))


def test_regression_is_continuous_product():
    X, y = regression_data(6, seed=0)
    assert X.shape == (6, 2) and not np.all(np.isin(X, [-1, 1]))
    assert y == pytest.approx(X[:, 0] * X[:, 1])


def test_separation_extremes():
    y = np.array([1, 1, -1, -1.0])
    assert separation(np.array([2.0, 3.0, -2.0, -3.0]), y) > 0
    assert separation(np.array([1.0, -1.0, 1.0, -1.0]), y) < 0


def test_verdict_branches():
    assert verdict(0.9, 0.95, 0.97, 0.95, 0.1, is_classification=True)["status"] == "PASS"
    assert verdict(0.05, 0.95, 0.2, 0.1, 0.1, is_classification=True)["status"] == "BOUNDARY"
    assert verdict(0.0, 0.05, 0.0, 0.0, 0.1, is_classification=True)["status"] == "FORECLOSE"
    assert verdict(0.8, 0.95, 0.6, 0.6, 0.1, is_classification=True, loosened=True)["status"] == "AMBIGUOUS"
