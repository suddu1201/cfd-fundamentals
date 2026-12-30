"""Grid-convergence helpers: error norms and observed order of accuracy.

The observed order p comes from the error model  E(h) ~ K * h**p.
Taking logs gives a straight line, log E = log K + p log h, so p is the
slope on a log-log plot. Two grids give a local slope; a least-squares
fit over all grids gives one number for the whole study.

Without an exact solution, three grids are enough to estimate the order, the
grid-independent value (Richardson extrapolation) and an error band (GCI).
"""

import numpy as np


def l2_norm(e, dx):
    """Discrete L2 norm sqrt(dx * sum(e**2)).

    The dx weight makes it approximate the continuous integral norm, so
    the value does not grow just because the grid has more points.
    """
    return np.sqrt(dx * np.sum(e**2))


def linf_norm(e):
    """Maximum absolute error (the worst single point)."""
    return np.max(np.abs(e))


def local_orders(h, err):
    """Observed order between each pair of neighbouring grids.

    h   : grid spacings, any order (e.g. coarse to fine)
    err : errors on those grids
    Returns p_i = log(E_i / E_{i+1}) / log(h_i / h_{i+1}), one fewer
    entry than h. These should settle to a constant once the grid is in
    the asymptotic range; if they keep drifting, it is not there yet.
    """
    h, err = np.asarray(h, float), np.asarray(err, float)
    return np.log(err[:-1] / err[1:]) / np.log(h[:-1] / h[1:])


def fitted_order(h, err):
    """Least-squares slope of log(err) against log(h) over all grids.

    Returns (p, K) for the model err = K * h**p.
    """
    p, logK = np.polyfit(np.log(h), np.log(err), 1)
    return p, np.exp(logK)


def richardson(f_fine, f_coarse, r, p):
    """Richardson extrapolation: estimate of the value at h = 0.

    f_fine, f_coarse : the same quantity on grids h and r*h
    p                : order of the leading error term
    Assumes f(h) = f0 + C*h**p and eliminates C using the two grids.
    """
    return f_fine + (f_fine - f_coarse) / (r**p - 1.0)


def grid_convergence(f1, f2, f3, r=2.0, Fs=1.25):
    """Observed order, extrapolated value and GCI from three grids.

    f1, f2, f3 : a scalar result on the fine, medium and coarse grid
    r          : constant refinement ratio
    Fs         : safety factor (Roache: 1.25 with three grids)
    Returns a dict:
        p        observed order ln((f3 - f2)/(f2 - f1))/ln r
        f0       Richardson extrapolated value
        gci21    Fs*|f1 - f0|: error band on the fine grid, in the units of f
        gci32    the same for the medium grid
    The usual check gci32/(r^p * gci21) = 1 holds identically when p comes from the
    same three grids; use asymptotic_ratio with the theoretical order instead.
    If f does not converge monotonically, or the differences grow, the error model
    does not apply and every entry is nan.
    """
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0.0 or e32 / e21 <= 1.0:
        return dict(p=np.nan, f0=np.nan, gci21=np.nan, gci32=np.nan)
    p = np.log(e32 / e21) / np.log(r)
    g = Fs / (r**p - 1.0)
    return dict(p=p, f0=richardson(f1, f2, r, p), gci21=g * abs(e21), gci32=g * abs(e32))


def asymptotic_ratio(f1, f2, f3, p_theory, r=2.0):
    """(f3 - f2)/(r^p (f2 - f1)) with the THEORETICAL order p.

    Close to 1 means the three grids are in the asymptotic range, which is the
    condition for trusting richardson and the GCI.
    """
    return (f3 - f2) / (r**p_theory * (f2 - f1))
