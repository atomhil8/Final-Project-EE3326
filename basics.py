"""Parts A and B: helper functions, loops and decisions."""


def soh_percent(capacity_ah, nominal_ah):
    """Return the state of health in percent.

    Args:
        capacity_ah: measured capacity in Ah.
        nominal_ah: rated capacity in Ah (must be > 0).

    Raises:
        ValueError: if nominal_ah is zero or negative.
    """
    if nominal_ah <= 0:
        raise ValueError("nominal_ah must be positive")
    return 100.0 * capacity_ah / nominal_ah


def c_rate(current_a, capacity_ah):
    """Return the C-rate (current divided by capacity), e.g. 10 A on 5 Ah is 2C."""
    return current_a / capacity_ah


def energy_wh(capacity_ah, voltage_v):
    """Return the stored energy in watt-hours (capacity x voltage)."""
    return capacity_ah * voltage_v


def charge_time_hours(capacity_ah, current_a, efficiency=0.95):
    """Return the hours needed to charge capacity_ah at current_a.

    Raises:
        ValueError: if current_a <= 0 or efficiency is not in (0, 1].
    """
    if current_a <= 0:
        raise ValueError("current_a must be positive")
    if not 0 < efficiency <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    return capacity_ah / (current_a * efficiency)


def health_status(soh):
    """Classify a state of health (percent) as Healthy, Degraded or End-of-Life.

    Raises:
        ValueError: if soh is below 0 or above 120.
    """
    if soh < 0 or soh > 120:
        raise ValueError("soh must be between 0 and 120")
    if soh >= 90:
        return "Healthy"
    elif soh >= 80:
        return "Degraded"
    else:
        return "End-of-Life"


def first_cycle_below(capacities, nominal_ah, threshold_pct=80):
    """Return the first cycle index whose SOH is below threshold_pct, or None."""
    for cycle, cap in enumerate(capacities):
        if soh_percent(cap, nominal_ah) < threshold_pct:
            return cycle
    return None


def count_temperature_violations(temps, low=0.0, high=45.0):
    """Count the temperatures outside the safe window [low, high]."""
    count = 0
    for t in temps:
        if t < low or t > high:
            count += 1
    return count


def status_counts(soh_values):
    """Return a dict counting the Healthy, Degraded and End-of-Life values."""
    counts = {"Healthy": 0, "Degraded": 0, "End-of-Life": 0}
    for soh in soh_values:
        counts[health_status(soh)] += 1
    return counts
