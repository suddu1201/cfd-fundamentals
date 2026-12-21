"""Grid-convergence helpers: error norms and observed order of accuracy.

The observed order p comes from the error model  E(h) ~ K * h**p.
Taking logs gives a straight line, log E = log K + p log h, so p is the
slope on a log-log plot. Two grids give a local slope; a least-squares
fit over all grids gives one number for the whole study.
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
