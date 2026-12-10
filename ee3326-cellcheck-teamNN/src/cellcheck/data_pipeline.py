"""Part D: Pandas data pipeline."""
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
def soh_percent(capacity_ah, nominal_ah):
    if nominal_ah <= 0:
        raise ValueError("nominal_ah must be positive")
    return 100.0 * capacity_ah / nominal_ah

def c_rate(current_a, capacity_ah):
    if capacity_ah <= 0:
        raise ValueError("capacity_ah must be positive")
    return current_a / capacity_ah

def energy_wh(capacity_ah, voltage_v):
    return capacity_ah * voltage_v

def charge_time_hours(capacity_ah, current_a, efficiency=0.95):
    if current_a <= 0:
        raise ValueError("current_a must be positive")
    if not 0 < efficiency <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    return capacity_ah / (current_a * efficiency)

def health_status(soh):
    if soh < 0 or soh > 120:
        raise ValueError("soh must be between 0 and 120")
    if soh >= 90:
        return "Healthy"
    if soh >= 80:
        return "Degraded"
    return "End-of-Life"

def first_cycle_below(capacities, nominal_ah, threshold_pct=80):
    for cycle, cap in enumerate(capacities):
        if soh_percent(cap, nominal_ah) < threshold_pct:
            return cycle
    return None

def count_temperature_violations(temps, low=0.0, high=45.0):
    return sum(1 for t in temps if t < low or t > high)

def status_counts(soh_values):
    counts = {"Healthy": 0, "Degraded": 0, "End-of-Life": 0}
    for soh in soh_values:
        counts[health_status(soh)] += 1
    return counts

def load_cycle_data(path):
    return pd.read_csv(path)

def clean_cycle_data(df):
    out = df.drop_duplicates().copy()
    for col in ("capacity_ah", "internal_resistance_mohm"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    out.loc[out["capacity_ah"] <= 0, "capacity_ah"] = np.nan
    out = out.sort_values(["cell_id", "cycle"]).reset_index(drop=True)
    med = out.groupby("cell_id")["capacity_ah"].transform(
        lambda s: s.rolling(11, center=True, min_periods=1).median()
    )
    out.loc[(out["capacity_ah"] - med).abs() > 0.05 * med, "capacity_ah"] = np.nan
    for col in ("capacity_ah", "internal_resistance_mohm"):
        out[col] = out.groupby("cell_id")[col].transform(
            lambda s: s.interpolate().bfill().ffill()
        )
    return out.reset_index(drop=True)


def latest_status(df, cells_df):
    idx = df.groupby("cell_id")["cycle"].idxmax()
    last = df.loc[idx]
    out = last.merge(cells_df, on="cell_id", how="left")
    out["soh_pct"] = [
        soh_percent(cap, nom)
        for cap, nom in zip(out["capacity_ah"], out["nominal_capacity_ah"])
    ]
    out["status"] = out["soh_pct"].map(health_status)
    cols = [
        "cell_id",
        "chemistry",
        "cycle",
        "capacity_ah",
        "internal_resistance_mohm",
        "soh_pct",
        "status",
    ]
    return out[cols].reset_index(drop=True)

def chemistry_summary(status_df):
    return status_df.groupby("chemistry").agg(
        n_cells=("cell_id", "count"),
        mean_soh=("soh_pct", "mean"),
        min_soh=("soh_pct", "min"),
        mean_resistance_mohm=("internal_resistance_mohm", "mean"),
    )

def resistance_growth(df):
    ordered = df.sort_values(["cell_id", "cycle"])
    first = ordered.groupby("cell_id")["internal_resistance_mohm"].first()
    last = ordered.groupby("cell_id")["internal_resistance_mohm"].last()
    return 100.0 * (last - first) / first

def soh_pivot(df, cells_df, every=100):
    if every <= 0:
        raise ValueError("Cycle interval must be greater than zero")

    tmp = df.merge(cells_df[["cell_id", "nominal_capacity_ah"]],
                   on="cell_id", how="left")

    tmp = tmp[tmp["cycle"] % every == 0].copy()
    tmp["soh"] = 100.0 * tmp["capacity_ah"] / tmp["nominal_capacity_ah"]

    return tmp.pivot_table(index="cycle", columns="cell_id", values="soh")
class CycleHistory:
    REQUIRED = ("cycle", "capacity_ah", "internal_resistance_mohm", "avg_temp_c")

    def __init__(self, df):
        missing = [c for c in self.REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        self.df = df.sort_values("cycle").reset_index(drop=True).copy()

    def __len__(self):
        return len(self.df)

    def cycles(self):
        return self.df["cycle"].to_numpy()

    def capacity(self):
        return self.df["capacity_ah"].to_numpy(dtype=float)

    def resistance(self):
        return self.df["internal_resistance_mohm"].to_numpy(dtype=float)

    def temperatures(self):
        return self.df["avg_temp_c"].to_numpy(dtype=float)

    def latest(self):
        return self.df.iloc[-1].to_dict()

class BatteryCell(ABC):
    def __init__(self, cell_id, nominal_capacity_ah):
        if nominal_capacity_ah <= 0:
            raise ValueError("nominal_capacity_ah must be positive")
        self.cell_id = cell_id
        self.nominal_capacity_ah = nominal_capacity_ah
        self.history = None

    @property
    @abstractmethod
    def chemistry(self):
        pass

    @property
    @abstractmethod
    def nominal_voltage_v(self):
        pass

    @property
    @abstractmethod
    def max_temp_c(self):
        pass

    def attach_history(self, history):
        if not isinstance(history, CycleHistory):
            raise TypeError("history must be a CycleHistory instance")
        self.history = history

    def current_capacity(self):
        if self.history is None:
            raise RuntimeError("No CycleHistory attached to cell")
        return float(self.history.capacity()[-1])

    def soh(self):
        return soh_percent(self.current_capacity(), self.nominal_capacity_ah)

    def status(self):
        return health_status(self.soh())

    def energy_wh(self):
        return energy_wh(self.current_capacity(), self.nominal_voltage_v)

    def is_temperature_safe(self, temp_c):
        return 0 <= temp_c <= self.max_temp_c

    def predict_rul(self, threshold_pct=80):
        if self.history is None:
            raise RuntimeError("No CycleHistory attached to cell")
        return remaining_useful_life(
            self.history.cycles(),
            self.history.capacity(),
            self.nominal_capacity_ah,
            threshold_pct,
       )
    def __repr__(self):
        return f"{type(self).__name__}({self.cell_id!r}, {self.nominal_capacity_ah} Ah)"

    def __lt__(self, other):
        if not isinstance(other, BatteryCell):
            return NotImplemented
        return self.soh() < other.soh()

class NMCCell(BatteryCell):
    @property
    def chemistry(self):
        return "NMC"

    @property
    def nominal_voltage_v(self):
        return 3.7

    @property
    def max_temp_c(self):
        return 45

class LFPCell(BatteryCell):
    @property
    def chemistry(self):
        return "LFP"

    @property
    def nominal_voltage_v(self):
        return 3.2

    @property
    def max_temp_c(self):
        return 55

class NCACell(BatteryCell):
    @property
    def chemistry(self):
        return "NCA"

    @property
    def nominal_voltage_v(self):
        return 3.6

    @property
    def max_temp_c(self):
        return 45

class BatteryPack:
    def __init__(self, name, cells, series, parallel):
        cells = list(cells)
        if len(cells) != series * parallel:
            raise ValueError("len(cells) must equal series * parallel")
        if len({c.chemistry for c in cells}) > 1:
            raise ValueError("All cells in a pack must have the same chemistry")
        self.name = name
        self.cells = cells
        self.series = series
        self.parallel = parallel

    @property
    def voltage_v(self):
        return self.series * self.cells[0].nominal_voltage_v

    @property
    def capacity_ah(self):
        return self.parallel * min(c.current_capacity() for c in self.cells)

    @property
    def energy_kwh(self):
        return self.voltage_v * self.capacity_ah / 1000

    def weakest_cell(self):
        return min(self.cells)

    def __len__(self):
        return len(self.cells)

    def __iter__(self):
        return iter(self.cells)

class FleetAnalyzer:
    def __init__(self):
        self.cells = {}

    def add_cell(self, cell):
        if not isinstance(cell, BatteryCell):
            raise TypeError("cell must be a BatteryCell instance")
        self.cells[cell.cell_id] = cell

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, cell_id):
        return self.cells[cell_id]

    def rank_by_health(self):
        return sorted(self.cells.values())

    def cells_needing_attention(self):
        return sorted(cid for cid, c in self.cells.items() if c.status() != "Healthy")

    @classmethod
    def from_dataframes(cls, clean_df, cells_df):
        factory = {"NMC": NMCCell, "LFP": LFPCell, "NCA": NCACell}
        fleet = cls()
        for _, info in cells_df.iterrows():
            cell = factory[info["chemistry"]](
                info["cell_id"], float(info["nominal_capacity_ah"])
            )
            cell.attach_history(
                CycleHistory(clean_df[clean_df["cell_id"] == info["cell_id"]])
            )
            fleet.add_cell(cell)
        return fleet
