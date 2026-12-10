"""Unit tests for cellcheck.numerics."""
import pytest

# Author: <Asaiah Hubbard>
import numpy as np
from cellcheck.numerics import (
    capacity_fade_rate,
    fit_polynomial,
    moving_average,
    remaining_useful_life,
    smooth_capacity,
)


def test_moving_average():
    out = moving_average([1.0, 2.0, 3.0, 4.0], window=2)
    assert np.allclose(out, [1.5, 2.5, 3.5])
    with pytest.raises(ValueError):
        moving_average([1.0, 2.0], window=0)


def test_smooth_capacity():
    caps = np.array([5.0, 4.9, 4.8, 4.7, 4.6])
    out = smooth_capacity(caps, window=3)
    assert out.shape == caps.shape
    assert np.allclose(out[1:-1], [4.9, 4.8, 4.7])


def test_fit_polynomial():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 3.0, 5.0])
    coeffs = fit_polynomial(x, y, deg=1)
    assert np.allclose(coeffs, [2.0, 1.0])


def test_capacity_fade_rate():
    cycles = np.array([0, 10, 20])
    caps = np.array([5.0, 4.8, 4.6])
    assert capacity_fade_rate(cycles, caps) == pytest.approx(-0.02)


def test_remaining_useful_life():
    cycles = np.array([0, 100, 200])
    caps = np.array([5.0, 4.5, 4.0])
    rul = remaining_useful_life(cycles, caps, nominal_ah=5.0, threshold_pct=80)
    assert rul == pytest.approx(0.0)
