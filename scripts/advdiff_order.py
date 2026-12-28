"""Observed order of accuracy for steady convection-diffusion schemes.

Fix the global Peclet number Pe_L = a*L/alpha = 50 and refine the grid from
N = 10 to N = 2560 intervals. The cell Peclet number Pe = Pe_L/N falls from 5
to about 0.02, so the study crosses the Pe = 2 switch:
  * central : second order once Pe < 2; wiggles above
  * upwind  : first order (numerical diffusion a*dx/2)
  * hybrid  : identical to central for Pe <= 2, so second order asymptotically;
              pure upwind with diffusion dropped above
The fitted order uses only the grids with Pe <= 1 (the asymptotic range).
Fitting across the switch would mix two different schemes into one number.
local_orders shows what happens across the whole range.

Figure: results/advdiff_order.png
Table:  results/advdiff_order.txt
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from src.advection_diffusion_1d import (A_central, A_upwind, A_hybrid,
                                        exact_steady, solve_steady)
from src.convergence import l2_norm, linf_norm, local_orders, fitted_order

PE_L = 50.0


def advdiff_error(A_func, N, Pe_L=PE_L, norm="l2"):
    """Error of scheme A_func on N intervals for a = 1, alpha = 1/Pe_L.

    Returns (dx, error) with the L2 (default) or Linf nodal error.
    """
    x, phi = solve_steady(A_func, 1.0, 1.0 / Pe_L, N)
    e = phi - exact_steady(x, Pe_L)
    dx = 1.0 / N
    return dx, (l2_norm(e, dx) if norm == "l2" else linf_norm(e))


if __name__ == "__main__":
    grids = [10, 20, 40, 80, 160, 320, 640, 1280, 2560]
    schemes = [("central", A_central, 2), ("upwind", A_upwind, 1),
               ("hybrid", A_hybrid, 2)]
    # hybrid == central for Pe <= 2, so draw it dashed on top of central
    style = {"central": dict(marker="o", ms=8, mfc="none"),
             "upwind": dict(marker="o", ms=6),
             "hybrid": dict(marker="s", ms=4, ls="--")}
    lines_out = []

    def out(s=""):
        """Print a line and keep it for the results table file."""
        print(s)
        lines_out.append(s)

    out(f"Steady convection-diffusion, Pe_L = {PE_L:g}, phi(0) = 0, phi(1) = 1 "
        f"(steady: one solve per grid, no time steps)")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    summary = []
    for name, A, p_th in schemes:
        h = np.array([1.0 / N for N in grids])
        e2 = np.array([advdiff_error(A, N)[1] for N in grids])
        einf = np.array([advdiff_error(A, N, norm="inf")[1] for N in grids])
        Pe = PE_L * h
        p2_loc, pinf_loc = local_orders(h, e2), local_orders(h, einf)
        asym = Pe <= 1.0
        p2, _ = fitted_order(h[asym], e2[asym])
        pinf, _ = fitted_order(h[asym], einf[asym])
        summary.append((name, p_th, p2, pinf))

        out(f"\n{name}")
        out(f"  {'N':>5s} {'Pe':>7s} {'min phi':>10s} {'max phi':>9s} "
            f"{'L2 error':>10s} {'local p':>8s} {'Linf error':>10s} {'local p':>8s}")
        for i, N in enumerate(grids):
            _, phi = solve_steady(A, 1.0, 1.0 / PE_L, N)
            pl2 = f"{p2_loc[i-1]:8.3f}" if i else " " * 8
            plinf = f"{pinf_loc[i-1]:8.3f}" if i else " " * 8
            out(f"  {N:5d} {Pe[i]:7.4f} {phi.min():+10.2e} {phi.max():9.4f} "
                f"{e2[i]:10.3e} {pl2} {einf[i]:10.3e} {plinf}")
        out(f"  fitted p over Pe <= 1 grids (N >= {grids[np.argmax(asym)]}): "
            f"L2 {p2:.3f}, Linf {pinf:.3f}  (theory {p_th})")

        for ax, e, p in zip(axes, [e2, einf], [p2, pinf]):
            ax.loglog(h, e, **style[name], label=f"{name}: p = {p:.2f} (Pe <= 1 fit)")

    for ax, lab in zip(axes, ["L2 error", "max nodal error"]):
        ax.axvline(2.0 / PE_L, color="k", ls="--", lw=0.8)
        ax.text(2.0 / PE_L, ax.get_ylim()[0] * 3, " Pe = 2", fontsize=8)
        ax.axvline(1.0 / PE_L, color="grey", ls=":", lw=0.8)
        ax.text(1.0 / PE_L, ax.get_ylim()[0] * 10, " Pe = 1", fontsize=8,
                color="grey")
        h_ref = np.array([1 / 2560, 1 / 80])
        ax.loglog(h_ref, 2.0 * h_ref, "k--", lw=0.6, label="slope 1")
        ax.loglog(h_ref, 20.0 * h_ref**2, "k:", lw=0.8, label="slope 2")
        ax.set_xlabel("dx")
        ax.set_ylabel(lab)
        ax.set_title(f"Steady convection-diffusion, Pe_L = {PE_L:g}")
        ax.grid(True, which="both", alpha=0.3)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/advdiff_order.png", dpi=150)

    out("\nSummary (fit over Pe <= 1 grids)")
    out(f"  {'scheme':8s} {'theory':>6s} {'L2 p':>6s} {'Linf p':>7s}")
    for name, p_th, p2, pinf in summary:
        out(f"  {name:8s} {p_th:6d} {p2:6.2f} {pinf:7.2f}")

    # error ratio at equal grid: what upwind costs
    out("\nError ratio upwind / central (L2) at equal N")
    for N in grids:
        eu, ec = advdiff_error(A_upwind, N)[1], advdiff_error(A_central, N)[1]
        out(f"  N = {N:5d}  Pe = {PE_L / N:7.4f}  ratio = {eu / ec:8.2f}")

    with open("results/advdiff_order.txt", "w") as f:
        f.write("\n".join(lines_out) + "\n")
