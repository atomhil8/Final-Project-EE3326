"""Part F: fleet report, replacement plan and menu-driven CLI."""
from pathlib import Path

import pandas as pd

from cellcheck.data_pipeline import clean_cycle_data, load_cycle_data
from cellcheck.dataset import generate_dataset
from cellcheck.models import FleetAnalyzer


def fleet_report(fleet):
    """Return one row per cell (weakest first) with health and RUL information."""
    rows = []
    for cell in fleet.cells.values():
        rows.append({
            "cell_id": cell.cell_id,
            "chemistry": cell.chemistry,
            "cycles": int(cell.history.cycles()[-1]),
            "soh_pct": cell.soh(),
            "status": cell.status(),
            "resistance_mohm": float(cell.history.resistance()[-1]),
            "rul_cycles": cell.predict_rul(),
        })
    return pd.DataFrame(rows).sort_values("soh_pct").reset_index(drop=True)


def replacement_plan(report, cycles_per_month=30):
    """Return a copy of the report with months_left and a maintenance action."""
    plan = report.copy()
    plan["months_left"] = plan["rul_cycles"] / cycles_per_month
    actions = []
    for status, months in zip(plan["status"], plan["months_left"]):
        if status == "End-of-Life":
            actions.append("replace now")
        elif pd.isna(months):
            actions.append("monitor")
        elif months < 6:
            actions.append("within 6 months")
        elif months < 12:
            actions.append("within 12 months")
        else:
            actions.append("monitor")
    plan["action"] = actions
    return plan


def run_cli(fleet, input_func=input):
    """Run the menu-driven interface and return the list of menu choices entered."""
    history = []
    while True:
        print("\n1) List cells  2) Cell details  3) Fleet report  4) Replacement plan  q) Quit")
        choice = input_func("Choice: ").strip().lower()
        history.append(choice)
        if choice == "1":
            for cell in fleet.cells.values():
                print(cell)
        elif choice == "2":
            cid = input_func("Cell id: ").strip().upper()
            if cid not in fleet.cells:
                print(f"Unknown cell id: {cid}")
                continue
            cell = fleet[cid]
            print(f"{cell}  SOH {cell.soh():.1f} %  status {cell.status()}  "
                  f"RUL {cell.predict_rul():.0f} cycles  energy {cell.energy_wh():.1f} Wh")
        elif choice == "3":
            print(fleet_report(fleet).round(2).to_string())
        elif choice == "4":
            print(replacement_plan(fleet_report(fleet)).round(1).to_string())
        elif choice == "q":
            return history
        else:
            print("Invalid choice")


def main(data_dir="data"):
    """Load (or generate) the data, build the fleet and start the menu."""
    data_dir = Path(data_dir)
    if not (data_dir / "cycle_data.csv").exists():
        generate_dataset(data_dir=data_dir)
    clean = clean_cycle_data(load_cycle_data(data_dir / "cycle_data.csv"))
    fleet = FleetAnalyzer.from_dataframes(clean, pd.read_csv(data_dir / "cells.csv"))
    run_cli(fleet)


if __name__ == "__main__":
    main()
