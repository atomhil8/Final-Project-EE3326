"""Part E: object-oriented battery model."""
from abc import ABC, abstractmethod

from cellcheck.basics import energy_wh, health_status, soh_percent
from cellcheck.numerics import remaining_useful_life


class CycleHistory:
    """The cycling history of one cell (a DataFrame sorted by cycle)."""

    REQUIRED = ("cycle", "capacity_ah", "internal_resistance_mohm", "avg_temp_c")

    def __init__(self, df):
        """Store a sorted copy of df; raise ValueError if a required column is missing."""
        missing = [c for c in self.REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        self.df = df.sort_values("cycle").reset_index(drop=True).copy()

    def __len__(self):
        """Return the number of cycles."""
        return len(self.df)

    def cycles(self):
        """Return the cycle numbers as a NumPy array."""
        return self.df["cycle"].to_numpy()

    def capacity(self):
        """Return the capacities (Ah) as a NumPy array."""
        return self.df["capacity_ah"].to_numpy(dtype=float)

    def resistance(self):
        """Return the internal resistances (mOhm) as a NumPy array."""
        return self.df["internal_resistance_mohm"].to_numpy(dtype=float)

    def temperatures(self):
        """Return the average temperatures (C) as a NumPy array."""
        return self.df["avg_temp_c"].to_numpy(dtype=float)

    def latest(self):
        """Return the last row as a dict."""
        return self.df.iloc[-1].to_dict()


class BatteryCell(ABC):
    """Abstract lithium-ion cell; subclasses give the chemistry-specific numbers."""

    def __init__(self, cell_id, nominal_capacity_ah):
        """Create a cell; raise ValueError if the nominal capacity is not positive."""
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
        """Attach a CycleHistory; raise TypeError for any other type."""
        if not isinstance(history, CycleHistory):
            raise TypeError("history must be a CycleHistory")
        self.history = history

    def current_capacity(self):
        """Return the last measured capacity; raise RuntimeError without a history."""
        if self.history is None:
            raise RuntimeError("no history attached to this cell")
        return float(self.history.capacity()[-1])

    def soh(self):
        """Return the state of health in percent."""
        return soh_percent(self.current_capacity(), self.nominal_capacity_ah)

    def status(self):
        """Return Healthy, Degraded or End-of-Life."""
        return health_status(self.soh())

    def energy_wh(self):
        """Return the stored energy in Wh (uses the subclass voltage)."""
        return energy_wh(self.current_capacity(), self.nominal_voltage_v)

    def is_temperature_safe(self, temp_c):
        """Return True if 0 <= temp_c <= max_temp_c."""
        return 0 <= temp_c <= self.max_temp_c

    def predict_rul(self, threshold_pct=80):
        """Return the predicted remaining useful life in cycles (Part C, degree 2)."""
        return remaining_useful_life(self.history.cycles(), self.history.capacity(),
                                     self.nominal_capacity_ah, threshold_pct)

    def __repr__(self):
        """Return text like NMCCell('C01', 5.0 Ah)."""
        return f"{type(self).__name__}({self.cell_id!r}, {self.nominal_capacity_ah} Ah)"

    def __lt__(self, other):
        """Compare by SOH so sorted() and min() find the weakest cell."""
        return self.soh() < other.soh()


class NMCCell(BatteryCell):
    """Nickel-manganese-cobalt cell."""

    @property
    def chemistry(self):
        """Return the chemistry name."""
        return "NMC"

    @property
    def nominal_voltage_v(self):
        """Return the nominal voltage in volts."""
        return 3.7

    @property
    def max_temp_c(self):
        """Return the maximum safe temperature in C."""
        return 45


class LFPCell(BatteryCell):
    """Lithium-iron-phosphate cell."""

    @property
    def chemistry(self):
        """Return the chemistry name."""
        return "LFP"

    @property
    def nominal_voltage_v(self):
        """Return the nominal voltage in volts."""
        return 3.2

    @property
    def max_temp_c(self):
        """Return the maximum safe temperature in C."""
        return 55


class NCACell(BatteryCell):
    """Nickel-cobalt-aluminium cell."""

    @property
    def chemistry(self):
        """Return the chemistry name."""
        return "NCA"

    @property
    def nominal_voltage_v(self):
        """Return the nominal voltage in volts."""
        return 3.6

    @property
    def max_temp_c(self):
        """Return the maximum safe temperature in C."""
        return 45


class BatteryPack:
    """A series-parallel battery pack built from cells of one chemistry."""

    def __init__(self, name, cells, series, parallel):
        """Create a pack; raise ValueError for a wrong cell count or mixed chemistries."""
        cells = list(cells)
        if len(cells) != series * parallel:
            raise ValueError("number of cells must equal series x parallel")
        if len({c.chemistry for c in cells}) > 1:
            raise ValueError("all cells in a pack must have the same chemistry")
        self.name = name
        self.cells = cells
        self.series = series
        self.parallel = parallel

    @property
    def voltage_v(self):
        """Return the pack voltage: series count x nominal cell voltage."""
        return self.series * self.cells[0].nominal_voltage_v

    @property
    def capacity_ah(self):
        """Return the pack capacity: parallel count x the weakest cell's capacity."""
        return self.parallel * min(c.current_capacity() for c in self.cells)

    @property
    def energy_kwh(self):
        """Return the pack energy in kWh."""
        return self.voltage_v * self.capacity_ah / 1000

    def weakest_cell(self):
        """Return the cell with the lowest SOH."""
        return min(self.cells)

    def __len__(self):
        """Return the number of cells."""
        return len(self.cells)

    def __iter__(self):
        """Iterate over the cells."""
        return iter(self.cells)


class FleetAnalyzer:
    """Manages every cell under test."""

    def __init__(self):
        """Create an empty fleet."""
        self.cells = {}

    def add_cell(self, cell):
        """Add a BatteryCell by its id; raise TypeError for any other type."""
        if not isinstance(cell, BatteryCell):
            raise TypeError("cell must be a BatteryCell")
        self.cells[cell.cell_id] = cell

    def __len__(self):
        """Return the number of cells."""
        return len(self.cells)

    def __getitem__(self, cell_id):
        """Return the cell with this id."""
        return self.cells[cell_id]

    def rank_by_health(self):
        """Return the cells sorted weakest first."""
        return sorted(self.cells.values())

    def cells_needing_attention(self):
        """Return the sorted ids of the cells whose status is not Healthy."""
        return sorted(cid for cid, c in self.cells.items() if c.status() != "Healthy")

    @classmethod
    def from_dataframes(cls, clean_df, cells_df):
        """Build a fleet from the cleaned cycle data and the cells table."""
        factory = {"NMC": NMCCell, "LFP": LFPCell, "NCA": NCACell}
        fleet = cls()
        for _, info in cells_df.iterrows():
            cell = factory[info["chemistry"]](info["cell_id"], float(info["nominal_capacity_ah"]))
            cell.attach_history(CycleHistory(clean_df[clean_df["cell_id"] == info["cell_id"]]))
            fleet.add_cell(cell)
        return fleet
