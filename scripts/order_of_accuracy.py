"""Observed order of accuracy for every scheme in the repo.

Refine the grid, measure the error against the exact solution, and fit the
slope of log(error) vs log(dx). The slope is the observed order p.

How dt is refined matters, because every error here has a space part and a
time part,  E ~ A*dt**q + B*dx**2:
  * advection : dt = C*dx, fixed Courant number C, so both parts shrink
                together and the slope is the scheme's overall order.
  * FTCS      : dt = d*dx**2 (forced by stability), so the time part is
                O(dx**2) as well and the slope is 2.
  * BE / CN   : run with dt = r*dx (fixed r). Now the time part is O(dx**q)
                and dominates for BE, exposing its first-order time error.
                With dt ~ dx**2 instead, BE would also show slope 2 and its
                first-order time error would stay hidden.

Central (FTCS) advection is left out: it is unconditionally unstable, so
there is no converging sequence to measure.

Figures: results/order_of_accuracy.png, results/order_hunt.png
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from src.advection_1d import (upwind_advection, lax_wendroff_advection,
                              square_wave)
from src.diffusion_1d import (ftcs_step, backward_euler_step,
                              crank_nicolson_step, solve,
                              solve_cn_rannacher)
from src.convergence import l2_norm, local_orders, fitted_order


# ---------------------------------------------------------------- advection
def advection_error(scheme, N, C=0.5, T=1.0, profile="sine"):
    """L2 error after advecting for time T on a periodic grid of N points."""
    dx = 1.0 / N
    x = np.arange(N) * dx                 # periodic: x = 1 is the same as x = 0
    dt = C * dx                           # c = 1
    n_steps = round(T / dt)
    if profile == "sine":
        f = lambda s: np.sin(2 * np.pi * s)
    else:
        f = lambda s: square_wave(s, 0.25, 0.75)
    u = scheme(f(x), 1.0, dx, dt, n_steps)
    u_exact = f((x - n_steps * dt) % 1.0)
    return dx, l2_norm(u - u_exact, dx)


# ---------------------------------------------------------------- diffusion
def diffusion_error(step, M, d=None, r=None, T=0.1, profile="sine"):
    """L2 error at time T for u_t = u_xx on [0, 1], u = 0 at both ends.

    step : a step function such as ftcs_step, or "cn_rannacher"
    M : number of intervals (M + 1 points including the boundaries)
    Give either d (fixed diffusion number, dt = d*dx**2)
    or r (fixed dt/dx, dt = r*dx). n_steps is rounded and dt adjusted so
    the run ends exactly at T.
    """
    dx = 1.0 / M
    x = np.linspace(0.0, 1.0, M + 1)
    dt_target = d * dx**2 if d is not None else r * dx
    n_steps = max(1, round(T / dt_target))
    dt = T / n_steps
    if profile == "sine":
        u0 = np.sin(np.pi * x)
        u_exact = np.exp(-np.pi**2 * T) * np.sin(np.pi * x)
    else:
        # hat: Fourier sine series of the box 1 on (0.4, 0.6), 4000 modes
        u0 = np.where((x > 0.4) & (x < 0.6), 1.0, 0.0)
        u0[np.isclose(x, 0.4) | np.isclose(x, 0.6)] = 0.5
        k = np.arange(1, 4001)
        b = 2 / (k * np.pi) * (np.cos(k * np.pi * 0.4) - np.cos(k * np.pi * 0.6))
        u_exact = (b * np.exp(-(k * np.pi)**2 * T)) @ np.sin(np.outer(k, np.pi * x))
    if step == "cn_rannacher":
        u = solve_cn_rannacher(u0, dt / dx**2, n_steps)
    else:
        u = solve(step, u0, dt / dx**2, n_steps)
    return dx, l2_norm(u - u_exact, dx)


def study(label, error_fn, grids):
    """Run error_fn on each grid, print a table, return (h, err, p_fit)."""
    h, err = zip(*(error_fn(g) for g in grids))
    h, err = np.array(h), np.array(err)
    p_loc = local_orders(h, err)
    p_fit, _ = fitted_order(h[-3:], err[-3:])   # fit on the 3 finest grids
    print(f"\n{label}")
    print(f"  {'dx':>10s} {'L2 error':>11s} {'local p':>8s}")
    for i, (hi, ei) in enumerate(zip(h, err)):
        p_str = f"{p_loc[i-1]:8.3f}" if i > 0 else " " * 8
        print(f"  {hi:10.5f} {ei:11.3e} {p_str}")
    print(f"  fitted p (3 finest grids) = {p_fit:.3f}")
    return h, err, p_fit


def slope_guide(ax, h, err, p, style):
    """Reference line of slope p anchored at the coarsest point."""
    ax.loglog(h, err[0] * (h / h[0])**p, style, lw=1, color="grey")


if __name__ == "__main__":
    adv_grids = [20, 40, 80, 160, 320, 640]
    dif_grids = [10, 20, 40, 80, 160, 320]

    runs_main = [
        # (panel, label, function, grids, theoretical order)
        (0, "Upwind (C = 0.5)",
         lambda N: advection_error(upwind_advection, N), adv_grids, 1),
        (0, "Lax-Wendroff (C = 0.5)",
         lambda N: advection_error(lax_wendroff_advection, N), adv_grids, 2),
        (1, "FTCS (d = 0.4)",
         lambda M: diffusion_error(ftcs_step, M, d=0.4), dif_grids[:5], 2),
        (1, "Backward Euler (dt = 0.1 dx)",
         lambda M: diffusion_error(backward_euler_step, M, r=0.1), dif_grids, 1),
        (1, "Crank-Nicolson (dt = 0.1 dx)",
         lambda M: diffusion_error(crank_nicolson_step, M, r=0.1), dif_grids, 2),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    summary = []
    for panel, label, fn, grids, p_th in runs_main:
        h, err, p = study(label, fn, grids)
        summary.append((label, p_th, p))
        ax = axes[panel]
        ax.loglog(h, err, "o-", label=f"{label}: p = {p:.2f}")
    for ax, title in zip(axes, ["Linear advection, sine wave, t = 1 period",
                                "Heat equation, sin(pi x), t = 0.1"]):
        lines = ax.get_lines()
        h0 = lines[0].get_xdata()
        e0 = min(l.get_ydata()[0] for l in lines)
        ax.loglog(h0, 0.3 * e0 * (h0 / h0[0])**1, "k--", lw=0.8, label="slope 1")
        ax.loglog(h0, 0.3 * e0 * (h0 / h0[0])**2, "k:", lw=0.8, label="slope 2")
        ax.set_xlabel("dx")
        ax.set_ylabel("L2 error")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/order_of_accuracy.png", dpi=150)

    # ------------------------------------------- when observed != theoretical
    runs_hunt = [
        ("FTCS, d = 1/6 (error terms cancel)",
         lambda M: diffusion_error(ftcs_step, M, d=1/6), [10, 20, 40, 80], 2),
        ("Lax-Wendroff, square wave (not smooth)",
         lambda N: advection_error(lax_wendroff_advection, N, profile="square"),
         adv_grids, 2),
        ("Upwind, square wave (not smooth)",
         lambda N: advection_error(upwind_advection, N, profile="square"),
         adv_grids, 1),
        ("Crank-Nicolson, hat, dt = 0.1 dx",
         lambda M: diffusion_error(crank_nicolson_step, M, r=0.1, profile="hat"),
         [10, 20, 40, 80, 160, 320, 640], 2),
        ("Crank-Nicolson + Rannacher start, hat",
         lambda M: diffusion_error("cn_rannacher", M, r=0.1, profile="hat"),
         [10, 20, 40, 80, 160, 320, 640], 2),
    ]
    fig, ax = plt.subplots(figsize=(8, 7))
    for label, fn, grids, p_th in runs_hunt:
        h, err, p = study(label, fn, grids)
        summary.append((label, p_th, p))
        ax.loglog(h, err, "o-", label=f"{label}: p = {p:.2f} (theory {p_th})")
    ax.set_xlabel("dx")
    ax.set_ylabel("L2 error")
    ax.set_title("When the observed order is not the theoretical one")
    ax.grid(True, which="both", alpha=0.3)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    plt.tight_layout()
    plt.savefig("results/order_hunt.png", dpi=150)

    print("\nSummary")
    print(f"  {'case':45s} {'theory':>6s} {'observed':>8s}")
    for label, p_th, p in summary:
        print(f"  {label:45s} {p_th:6d} {p:8.2f}")
