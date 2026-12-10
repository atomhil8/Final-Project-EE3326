"""Part E: object-oriented battery model."""
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

class CycleHistory:
    """The cycling history of one cell."""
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
    """Abstract lithium-ion cell."""

    def __init__(self, cell_id, nominal_capacity_ah):
        if nominal_capacity_ah <= 0:
            raise ValueError("nominal_capacity_ah must be positive")
        self.cell_id = cell_id
        self.nominal_capacity_ah = nominal_capacity_ah
        self.history = None

    @property
    @abstractmethod
    def chemistry(self):
        """Chemistry name, e.g. 'NMC'."""

    @property
    @abstractmethod
    def nominal_voltage_v(self):
        """Nominal cell voltage in volts."""

    @property
    @abstractmethod
    def max_temp_c(self):
        """Maximum safe operating temperature in degrees Celsius."""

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
    """Nickel-manganese-cobalt cell."""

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
    """Lithium-iron-phosphate cell."""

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
    """Nickel-cobalt-aluminium cell."""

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
    """A series-parallel battery pack built from identical-chemistry cells."""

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
    """Manages every cell under test."""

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
            cell_hist_df = clean_df[clean_df["cell_id"] == info["cell_id"]]
            cell.attach_history(CycleHistory(cell_hist_df))
            fleet.add_cell(cell)
        return fleet
