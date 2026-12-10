"""Part F: fleet report, replacement plan and menu-driven CLI."""
import pandas as pd


def fleet_report(fleet):
    """Return one row per cell with health and remaining-useful-life information."""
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
    """Add months_left and a maintenance action to the fleet report."""
    plan = report.copy()                      # never modify the caller's DataFrame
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
    """Menu-driven interface to CellCheck. Returns the list of menu choices."""
    history = []
    while True:
        print("\nCellCheck menu")
        print("1) list cells   2) cell details   3) fleet report   4) replacement plan   q) quit")
        choice = input_func("Choice: ").strip().lower()
        history.append(choice)

        if choice == "1":
            for cid, cell in fleet.cells.items():
                print(f"{cid}  {cell.chemistry}  {cell.status()}")
        elif choice == "2":
            cid = input_func("Cell id: ").strip().upper()
            if cid not in fleet.cells:
                print(f"Unknown cell id: {cid}")
                continue
            cell = fleet[cid]
            print(f"{cid}: SOH {cell.soh():.1f} %, status {cell.status()}, "
                  f"RUL {cell.predict_rul():.0f} cycles, energy {cell.energy_wh():.1f} Wh")
        elif choice == "3":
            print(fleet_report(fleet))
        elif choice == "4":
            print(replacement_plan(fleet_report(fleet)))
        elif choice == "q":
            return history
        else:
            print("Invalid choice")


def main():
    """Build the fleet from the generated data and start the menu."""
    # Imported here so the functions above can be tested without Parts D and E.
    from pathlib import Path
    from .data_pipeline import load_cycle_data, clean_cycle_data
    from .models import FleetAnalyzer

    data_dir = Path("data")
    raw = load_cycle_data(data_dir / "cycle_data.csv")
    cells_df = pd.read_csv(data_dir / "cells.csv")   # confirm this name matches generate_dataset
    fleet = FleetAnalyzer.from_dataframes(clean_cycle_data(raw), cells_df)
    run_cli(fleet)


if __name__ == "__main__":
    main()
