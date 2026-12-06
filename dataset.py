"""Provided data generator (copied from the project notebook) so the package can build its own data."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")


def generate_dataset(seed=3326, data_dir=DATA_DIR):
    """Create synthetic lithium-ion cycling data with realistic logging problems.

    Writes cycle_data.csv, cells.csv and ground_truth.csv into data_dir and returns
    their three paths. Copied from the project notebook (provided code).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cells = pd.DataFrame({
        "cell_id": [f"C{i:02d}" for i in range(1, 10)],
        "chemistry": ["NMC"] * 3 + ["LFP"] * 3 + ["NCA"] * 3,
        "nominal_capacity_ah": [5.0] * 3 + [3.0] * 3 + [4.8] * 3,
        "manufacturer": ["VoltCore", "VoltCore", "Ampera", "FerroCell", "FerroCell", "Ampera",
                         "NickelOne", "NickelOne", "Ampera"],
    })
    fade = {"NMC": (1.5e-4, 1.2e-7), "LFP": (5e-5, 2e-8), "NCA": (2.0e-4, 1.8e-7)}  # (b, c)
    r0 = {"NMC": 22.0, "LFP": 18.0, "NCA": 25.0}
    frames, truth = [], []
    for _, c in cells.iterrows():
        n_cycles = 301 if c.cell_id == "C06" else 601
        n = np.arange(n_cycles)
        b, cq = fade[c.chemistry]
        hot = c.cell_id == "C03"                      # this cell sits next to the inverter
        k = (2.0 if hot else 1.0) * rng.uniform(0.9, 1.1)
        c0 = c.nominal_capacity_ah * rng.uniform(1.0, 1.02)
        true_cap = c0 * (1 - k * b * n - k * cq * n ** 2)
        temp = (38 if hot else 25) + rng.normal(0, 1.5, n_cycles)
        if c.chemistry == "NCA":
            temp[rng.choice(n_cycles, 6, replace=False)] = rng.uniform(46, 50, 6)
        frames.append(pd.DataFrame({
            "cell_id": c.cell_id, "cycle": n,
            "capacity_ah": np.round(true_cap + rng.normal(0, 0.002 * c0, n_cycles), 4),
            "internal_resistance_mohm": np.round(r0[c.chemistry] * (1 + 0.0006 * k * n) + rng.normal(0, 0.15, n_cycles), 2).astype(object),
            "avg_temp_c": np.round(temp, 1),
        }))
        roots = np.roots([-k * cq * c0, -k * b * c0, c0 - 0.8 * c.nominal_capacity_ah])
        truth.append({"cell_id": c.cell_id, "true_eol_cycle": round(float(min(r.real for r in roots if r.real > 0)), 1)})
    df = pd.concat(frames, ignore_index=True)
    rows = len(df)
    df.loc[rng.choice(rows, 40, replace=False), "capacity_ah"] = np.nan
    df.loc[rng.choice(rows, 8, replace=False), "capacity_ah"] = 0.0
    spikes = rng.choice(rows, 15, replace=False)
    df.loc[spikes, "capacity_ah"] = df.loc[spikes, "capacity_ah"] * rng.choice([0.85, 1.15], 15)
    df.loc[rng.choice(rows, 20, replace=False), "internal_resistance_mohm"] = "n/a"
    df = pd.concat([df, df.sample(25, random_state=seed)], ignore_index=True)
    df.to_csv(data_dir / "cycle_data.csv", index=False)
    cells.to_csv(data_dir / "cells.csv", index=False)
    pd.DataFrame(truth).to_csv(data_dir / "ground_truth.csv", index=False)
    return data_dir / "cycle_data.csv", data_dir / "cells.csv", data_dir / "ground_truth.csv"
