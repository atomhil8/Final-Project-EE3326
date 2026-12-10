"""Unit tests for cellcheck.basics."""
import pytest

# Author: <Fidel Hubbard>
from cellcheck.basics import (
    c_rate,
    charge_time_hours,
    count_temperature_violations,
    energy_wh,
    first_cycle_below,
    health_status,
    soh_percent,
    status_counts,
)


def test_soh_percent():
    assert soh_percent(4.25, 5.0) == pytest.approx(85.0)
    with pytest.raises(ValueError):
        soh_percent(4.0, 0)


def test_c_rate():
    assert c_rate(10.0, 5.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        c_rate(5.0, 0)


def test_energy_wh():
    assert energy_wh(4.6, 3.7) == pytest.approx(17.02)


def test_charge_time_hours():
    assert charge_time_hours(9.5, 10.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        charge_time_hours(5.0, 0)
    with pytest.raises(ValueError):
        charge_time_hours(5.0, 2.0, efficiency=1.5)


def test_health_status():
    assert health_status(95.0) == "Healthy"
    assert health_status(85.0) == "Degraded"
    assert health_status(70.0) == "End-of-Life"
    with pytest.raises(ValueError):
        health_status(-1.0)


def test_first_cycle_below():
    assert first_cycle_below([5.0, 4.1, 3.9], 5.0, threshold_pct=80) == 2
    assert first_cycle_below([5.0, 4.8], 5.0) is None


def test_count_temperature_violations():
    assert count_temperature_violations([0.0, 25.0, 45.0, -1.0, 46.0]) == 2


def test_status_counts():
    assert status_counts([95.0, 85.0, 70.0]) == {
        "Healthy": 1,
        "Degraded": 1,
        "End-of-Life": 1,
    }
