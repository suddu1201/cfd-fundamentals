"""Observed order of the Burgers schemes on a resolved viscous shock.

Exact solution: the travelling tanh shock with uL = 1, uR = 0, nu = 0.02
(thickness 0.16), moved from x = 0.7 for t = 0.4 on [0, 2]. The time step
follows the explicit limit, so space and time errors shrink together.

Figure: results/burgers_order.png
Table:  results/burgers_order.txt
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from src.burgers_1d import solve_burgers, travelling_shock
from src.convergence import l2_norm, local_orders, fitted_order


def burgers_run(scheme, n, nu=0.02, T=0.4, L=2.0, x0=0.7):
    """Run on n cells. Returns (dx, L2 error, u, n_steps)."""
    dx = L / n
    x = (np.arange(n) + 0.5) * dx
    u0 = travelling_shock(x, 0.0, nu, 1.0, 0.0, x0)
    (u,), n_steps = solve_burgers(u0, dx, nu, [T], scheme, "fixed")
    return dx, l2_norm(u - travelling_shock(x, T, nu, 1.0, 0.0, x0), dx), u, n_steps


def burgers_error(scheme, n):
    """(dx, L2 error) for the order test."""
    return burgers_run(scheme, n)[:2]


if __name__ == "__main__":
    lines_out = []

    def out(s=""):
        """Print a line and keep it for the results table file."""
        print(s)
        lines_out.append(s)

    grids = [50, 100, 200, 400, 800]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for scheme, p_th, col in [("godunov", 1, "C1"), ("muscl", 2, "C0")]:
        rows = [burgers_run(scheme, n) for n in grids]
        h, err = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        p_loc = local_orders(h, err)
        p, _ = fitted_order(h[-3:], err[-3:])
        out(f"\n{scheme} (theory {p_th})")
        out(f"  {'N':>4s} {'n_steps':>7s} {'min u':>9s} {'max u':>9s} {'L2 error':>10s} {'local p':>8s}")
        for i, (n, r) in enumerate(zip(grids, rows)):
            pl = f"{p_loc[i-1]:8.3f}" if i else ""
            out(f"  {n:4d} {r[3]:7d} {r[2].min():9.2e} {r[2].max():9.6f} {r[1]:10.3e} {pl}")
        out(f"  fitted p (3 finest) = {p:.3f}")
        ax.loglog(h, err, "o-", color=col, label=f"{scheme}: p = {p:.2f}")
        ax.loglog(h, 0.6 * err[-1] * (h / h[-1])**p_th, "k--" if p_th == 1 else "k:",
                  lw=0.8, label=f"slope {p_th}")
    ax.set_xlabel("dx")
    ax.set_ylabel("L2 error")
    ax.set_title("Burgers, travelling viscous shock, nu = 0.02")
    ax.grid(True, which="both", alpha=0.3)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/burgers_order.png", dpi=150)
    with open("results/burgers_order.txt", "w") as f:
        f.write("\n".join(lines_out).lstrip("\n") + "\n")
