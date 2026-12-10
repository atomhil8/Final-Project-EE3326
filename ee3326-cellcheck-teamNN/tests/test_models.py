"""Unit tests for cellcheck.models (notebook version: asserts + printed results)."""
import math
import pandas as pd
# from cellcheck.models import NMCCell, LFPCell, NCACell, BatteryPack, CycleHistory  # uncomment if imported from the package


def close(actual, expected, tol=1e-6):
    """Stand-in for pytest.approx so this cell works without pytest installed."""
    return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)


# Helper (not a test): builds a cell with a small CycleHistory attached
def make_cell(klass, cell_id, nominal, caps):
    cell = klass(cell_id, nominal)
    cell.attach_history(CycleHistory(pd.DataFrame({
        "cycle": range(len(caps)),
        "capacity_ah": caps,
        "internal_resistance_mohm": 20.0,
        "avg_temp_c": 25.0,
    })))
    return cell


# Author: <Adam> #1
def test_chemistry_properties_per_subclass():
    cells = [NMCCell("A", 5.0), LFPCell("B", 3.0), NCACell("C", 4.8)]
    chem = [c.chemistry for c in cells]
    volt = [c.nominal_voltage_v for c in cells]
    temp = [c.max_temp_c for c in cells]
    print("   chemistry :", chem)
    print("   voltage   :", volt)
    print("   max temp  :", temp)
    assert chem == ["NMC", "LFP", "NCA"]
    assert volt == [3.7, 3.2, 3.6]
    assert temp == [45, 55, 45]


# Author: <Adam> #2
def test_battery_pack_weakest_cell_limits_capacity():
    caps = [4.8, 4.7, 4.9, 4.5]
    cells = [make_cell(NMCCell, f"N{i}", 5.0, [5.0, c]) for i, c in enumerate(caps)]
    pack = BatteryPack("demo", cells, series=2, parallel=2)
    print("   voltage_v   :", pack.voltage_v, "(expected 7.4)")
    print("   capacity_ah :", pack.capacity_ah, "(expected 9.0 = 2 x 4.5)")
    print("   energy_kwh  :", pack.energy_kwh, "(expected", 7.4 * 9.0 / 1000, ")")
    print("   weakest     :", pack.weakest_cell().cell_id, "(expected N3)")
    print("   cells in pack:", [c.cell_id for c in pack])
    assert close(pack.voltage_v, 7.4)
    assert close(pack.capacity_ah, 9.0)          # 2 x 4.5 (weakest cell)
    assert close(pack.energy_kwh, 7.4 * 9.0 / 1000)
    assert pack.weakest_cell().cell_id == "N3"
    assert len(pack) == 4
    assert [c.cell_id for c in pack] == ["N0", "N1", "N2", "N3"]


# Author: <Adam> #3
def test_cells_sort_and_min_use_soh():
    a = make_cell(NMCCell, "A", 5.0, [5.0, 4.5])   # 90 %
    b = make_cell(NMCCell, "B", 5.0, [5.0, 3.9])   # 78 %
    d = make_cell(NMCCell, "D", 5.0, [5.0, 4.8])   # 96 %
    order = [c.cell_id for c in sorted([a, b, d])]
    print("   sorted order:", order, "(expected ['B', 'A', 'D'])")
    print("   min cell    :", min([a, b, d]).cell_id, "(expected B)")
    assert order == ["B", "A", "D"]
    assert min([a, b, d]) is b


def run_tests(*tests):
    """Run each test, print PASS/FAIL with details, then a summary."""
    passed = 0
    for t in tests:
        print(f"\n{t.__name__}")
        try:
            t()
            print("   -> PASS")
            passed += 1
        except AssertionError as e:
            print("   -> FAIL (assertion):", e)
        except Exception as e:
            print(f"   -> ERROR: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")


run_tests(
    test_chemistry_properties_per_subclass,
    test_battery_pack_weakest_cell_limits_capacity,
    test_cells_sort_and_min_use_soh,
)
