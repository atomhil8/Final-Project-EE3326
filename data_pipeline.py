"""Part D: Pandas data pipeline."""
import numpy as np
import pandas as pd

from cellcheck.basics import health_status, soh_percent


def load_cycle_data(path):
    """Load the cycling CSV file into a DataFrame."""
    return pd.read_csv(path)


def clean_cycle_data(df):
    """Return a cleaned copy of the cycling data.

    Steps: drop duplicates, convert the value columns to numbers, mark capacity <= 0
    as missing, sort, remove spikes (more than 5 % away from the rolling median of 11
    cycles), then interpolate the gaps inside each cell.
    """
    out = df.drop_duplicates().copy()
    for col in ["capacity_ah", "internal_resistance_mohm"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    out.loc[out["capacity_ah"] <= 0, "capacity_ah"] = np.nan
    out = out.sort_values(["cell_id", "cycle"]).reset_index(drop=True)

    med = out.groupby("cell_id")["capacity_ah"].transform(
        lambda s: s.rolling(11, center=True, min_periods=1).median())
    out.loc[(out["capacity_ah"] - med).abs() > 0.05 * med, "capacity_ah"] = np.nan

    for col in ["capacity_ah", "internal_resistance_mohm"]:
        out[col] = out.groupby("cell_id")[col].transform(
            lambda s: s.interpolate().bfill().ffill())
    return out


def latest_status(df, cells_df):
    """Return the last cycle of every cell with its SOH percent and status."""
    last = df.loc[df.groupby("cell_id")["cycle"].idxmax()]
    out = last.merge(cells_df, on="cell_id", how="left")
    out["soh_pct"] = [soh_percent(c, n) for c, n in zip(out["capacity_ah"], out["nominal_capacity_ah"])]
    out["status"] = out["soh_pct"].map(health_status)
    columns = ["cell_id", "chemistry", "cycle", "capacity_ah", "internal_resistance_mohm", "soh_pct", "status"]
    return out[columns].reset_index(drop=True)


def chemistry_summary(status_df):
    """Return the number of cells, SOH statistics and mean resistance per chemistry."""
    return status_df.groupby("chemistry").agg(
        n_cells=("cell_id", "count"),
        mean_soh=("soh_pct", "mean"),
        min_soh=("soh_pct", "min"),
        mean_resistance_mohm=("internal_resistance_mohm", "mean"))


def resistance_growth(df):
    """Return a Series (index cell_id) with the resistance growth in percent."""
    ordered = df.sort_values("cycle")
    first = ordered.groupby("cell_id")["internal_resistance_mohm"].first()
    last = ordered.groupby("cell_id")["internal_resistance_mohm"].last()
    return 100 * (last - first) / first


def soh_pivot(df, cells_df, every=100):
    """Return a table of SOH percent every `every` cycles (rows) for each cell (columns)."""
    tmp = df.merge(cells_df[["cell_id", "nominal_capacity_ah"]], on="cell_id")
    tmp = tmp[tmp["cycle"] % every == 0].copy()
    tmp["soh"] = 100 * tmp["capacity_ah"] / tmp["nominal_capacity_ah"]
    return tmp.pivot_table(index="cycle", columns="cell_id", values="soh")
