import pandas as pd
import numpy as np
from cellcheck.data_pipeline import (
    clean_cycle_data,
    resistance_growth,
    soh_pivot
)

def load_cycle_data(path):
    """Load battery cycle measurements from a CSV file."""
    return pd.read_csv(path)

def clean_cycle_data(df):
    """Remove duplicates and outliers, and repair missing measurements."""
    out = df.drop_duplicates().copy()

    cols = ["capacity_ah", "internal_resistance_mohm"]

    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    out.loc[out["capacity_ah"] <= 0, "capacity_ah"] = np.nan

    out = out.sort_values(["cell_id", "cycle"]).reset_index(drop=True)

    med = out.groupby("cell_id")["capacity_ah"].transform(
        lambda s: s.rolling(11, center=True, min_periods=1).median()
    )

    out.loc[(out["capacity_ah"] - med).abs() > 0.05 * med,
            "capacity_ah"] = np.nan

    for col in cols:
        out[col] = out.groupby("cell_id")[col].transform(
            lambda s: s.interpolate().bfill().ffill()
        )

    return out.reset_index(drop=True)


def latest_status(df, cells_df):
    """Calculate the latest state of health and status for each cell."""
    last = df.loc[df.groupby("cell_id")["cycle"].idxmax()]

    out = last.merge(cells_df, on="cell_id", how="left")

    out["soh_pct"] = [
        soh_percent(c, n)
        for c, n in zip(out["capacity_ah"],
                        out["nominal_capacity_ah"])
    ]

    out["status"] = out["soh_pct"].map(health_status)

    return out[["cell_id", "chemistry", "cycle",
                "capacity_ah", "internal_resistance_mohm",
                "soh_pct", "status"]].reset_index(drop=True)


def chemistry_summary(status_df):
    """Summarize battery health and resistance by chemistry."""
    return status_df.groupby("chemistry").agg(
        n_cells=("cell_id", "count"),
        mean_soh=("soh_pct", "mean"),
        min_soh=("soh_pct", "min"),
        mean_resistance_mohm=("internal_resistance_mohm", "mean")
    )


def resistance_growth(df):
    """Calculate the percentage increase in resistance for each cell."""
    ordered = df.sort_values("cycle")

    first = ordered.groupby("cell_id")["internal_resistance_mohm"].first()

    last = ordered.groupby("cell_id")["internal_resistance_mohm"].last()

    return 100 * (last - first) / first

def soh_pivot(df, cells_df, every=100):
    """Create a table of battery state of health at selected cycle intervals."""

    if every <= 0:
        raise ValueError("Cycle interval must be positive")

    tmp = df.merge(
        cells_df[["cell_id", "nominal_capacity_ah"]],
        on="cell_id"
    )

    tmp = tmp[tmp["cycle"] % every == 0].copy()

    tmp["soh"] = 100 * tmp["capacity_ah"] / tmp["nominal_capacity_ah"]

    return tmp.pivot_table(
        index="cycle",
        columns="cell_id",
        values="soh"
    )
def test_invalid_cycle_interval():
    df = pd.DataFrame()
    cells_df = pd.DataFrame()

    with pytest.raises(ValueError):
        soh_pivot(df, cells_df, every=0)

    with pytest.raises(ValueError):
        soh_pivot(df, cells_df, every=-100)
