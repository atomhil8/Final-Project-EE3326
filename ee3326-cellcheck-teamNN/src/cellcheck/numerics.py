"""Part C: NumPy degradation modelling."""
import numpy as np


def rolling_median(x, window):
    """Return the sliding-window median of x (only the fully covered windows).

    Raises:
        ValueError: if window is smaller than 1 or longer than x.
    """
    x = np.asarray(x, dtype=float)
    if window < 1 or window > len(x):
        raise ValueError("window must be between 1 and len(x)")
    windows = np.lib.stride_tricks.sliding_window_view(x, window)
    return np.median(windows, axis=1)


def zscore_outliers(x, z=3.0):
    """Return a boolean mask that is True where |x - mean| / std is above z."""
    x = np.asarray(x, dtype=float)
    std = x.std()
    if std == 0:
        return np.zeros(x.shape, dtype=bool)
    return np.abs(x - x.mean()) / std > z


def fit_degradation(cycles, capacity, degree=2):
    """Return the polynomial coefficients (highest power first) of the capacity fade."""
    return np.polyfit(np.asarray(cycles, float), np.asarray(capacity, float), degree)


def predict_eol_cycle(coeffs, nominal_ah, threshold_pct=80):
    """Return the smallest real, positive cycle where the fit hits the EOL capacity.

    Returns np.nan when the fitted curve never reaches the threshold.
    """
    p = np.array(coeffs, dtype=float)
    p[-1] -= nominal_ah * threshold_pct / 100
    roots = np.roots(p)
    good = roots[np.isclose(roots.imag, 0) & (roots.real > 0)].real
    return float(good.min()) if good.size > 0 else np.nan


def remaining_useful_life(cycles, capacity, nominal_ah, threshold_pct=80, degree=2):
    """Return the cycles left before end of life (np.nan if EOL cannot be predicted)."""
    cycles = np.asarray(cycles, dtype=float)
    eol = predict_eol_cycle(fit_degradation(cycles, capacity, degree), nominal_ah, threshold_pct)
    if np.isnan(eol):
        return np.nan
    return max(0.0, eol - cycles[-1])
