"""Unit tests for cellcheck.data_pipeline."""

import pytest
import pandas as pd
import numpy as np

from cellcheck.data_pipeline import (
    clean_cycle_data,
    resistance_growth,
    soh_pivot
)

# Author: Sean-Michael King


def test_remove_duplicates():
    df = pd.DataFrame({
        "cell_id": ["C01", "C01", "C01"],
        "cycle": [0, 0, 100],
        "capacity_ah": [5.0, 5.0, 4.8],
        "internal_resistance_mohm": [10, 10, 12]
    })

    result = clean_cycle_data(df)

    assert len(result) == 2


def test_missing_values():
    df = pd.DataFrame({
        "cell_id": ["C01", "C01", "C01"],
        "cycle": [0, 100, 200],
        "capacity_ah": [5.0, np.nan, 4.8],
        "internal_resistance_mohm": [10, np.nan, 12]
    })

    result = clean_cycle_data(df)

    assert result.loc[1, "capacity_ah"] == pytest.approx(4.9)
    assert result.loc[1, "internal_resistance_mohm"] == pytest.approx(11)


def test_resistance_growth():
    df = pd.DataFrame({
        "cell_id": ["C01", "C01"],
        "cycle": [0, 100],
        "internal_resistance_mohm": [10, 15]
    })

    result = resistance_growth(df)

    assert result["C01"] == pytest.approx(50.0)
    
def test_invalid_cycle_interval():
    df = pd.DataFrame({
        "cell_id": ["C01", "C01"],
        "cycle": [0, 100],
        "capacity_ah": [5.0, 4.8],
        "internal_resistance_mohm": [10, 12]
    })

    cells_df = pd.DataFrame({
        "cell_id": ["C01"],
        "nominal_capacity_ah": [5.0]
    })

    with pytest.raises(ValueError):
        soh_pivot(df, cells_df, every=0)
    with pytest.raises(ValueError):
        soh_pivot(df, cells_df, every=-100)
        
def test_capacity_outlier():
    df = pd.DataFrame({
        "cell_id": ["C01"] * 5,
        "cycle": [0, 100, 200, 300, 400],
        "capacity_ah": [5.0, 4.9, 20.0, 4.7, 4.6],
        "internal_resistance_mohm": [10, 11, 12, 13, 14]
    })

    result = clean_cycle_data(df)

    assert result.loc[2, "capacity_ah"] == pytest.approx(4.8)

def test_resistance_growth_multiple_cells():
    df = pd.DataFrame({
        "cell_id": ["C01", "C01", "C02", "C02"],
        "cycle": [0, 100, 0, 100],
        "internal_resistance_mohm": [10, 15, 20, 25]
    })

    result = resistance_growth(df)

    assert result["C01"] == pytest.approx(50.0)
    assert result["C02"] == pytest.approx(25.0)
