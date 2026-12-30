"""Shock speed of Burgers' equation against Rankine-Hugoniot.

Integrating the conservation law across a jump gives the shock speed
s = [u^2/2]/[u] = (uL + uR)/2, whatever the viscosity.

  1. Four (uL, uR) pairs, nu = 0.005 and nu = 0: follow the point where
     u = (uL + uR)/2 and fit a line to x_s(t).
  2. The non-conservative upwind scheme for u u_x at nu = 0. It looks
     reasonable but its shock moves at the wrong speed, and refining the grid
     does not help.

Figure: results/burgers_shock_speed.png
Table:  results/burgers_shock_speed.txt
"""

import numpy as np
import matplotlib.pyplot as plt

from src.burgers_1d import solve_burgers, crossing

L, X0 = 4.0, 1.0
TIMES = np.linspace(0.5, 1.5, 41)       # start after the start-up transient


def track(uL, uR, nu, n, scheme):
    """Run a step from uL to uR. Returns x, last u, positions, speed, n_steps."""
    dx = L / n
    x = (np.arange(n) + 0.5) * dx
    u0 = np.where(x < X0, uL, uR)
    snaps, n_steps = solve_burgers(u0, dx, nu, TIMES, scheme, "fixed")
    xs = np.array([crossing(x, u, 0.5 * (uL + uR)) for u in snaps])
    return x, snaps[-1], xs, np.polyfit(TIMES, xs, 1)[0], n_steps


if __name__ == "__main__":
    lines_out = []

    def out(s=""):
        """Print a line and keep it for the results table file."""
        print(s)
        lines_out.append(s)

    pairs = [(1.0, 0.0), (1.2, 0.2), (2.0, 0.0), (1.0, -0.5)]
    out(f"Conservative MUSCL scheme, N = 800 on [0, {L:g}], t = 0.5 to 1.5")
    head = (f"  {'uL':>5s} {'uR':>5s} {'nu':>6s} {'n_steps':>7s} {'min u':>8s} {'max u':>8s} "
            f"{'RH speed':>8s} {'measured':>9s} {'rel err':>9s}")
    out(head)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 5))
    for k, (uL, uR) in enumerate(pairs):
        s_rh = 0.5 * (uL + uR)
        for nu in (0.005, 0.0):
            x, u, xs, s, n_steps = track(uL, uR, nu, 800, "muscl")
            out(f"  {uL:5.1f} {uR:5.1f} {nu:6.3f} {n_steps:7d} {u.min():8.4f} {u.max():8.4f} "
                f"{s_rh:8.4f} {s:9.6f} {abs(s / s_rh - 1):9.1e}")
            if nu > 0:
                a1.plot(xs[::4], TIMES[::4], "o", color=f"C{k}", ms=5,
                        label=f"uL = {uL:g}, uR = {uR:g}: s = {s:.4f}")
                a1.plot(X0 + s_rh * TIMES, TIMES, "k-", lw=0.8)
    a1.plot([], [], "k-", lw=0.8, label="Rankine-Hugoniot")
    a1.set_xlabel("shock position x")
    a1.set_ylabel("t")
    a1.set_title("Shock paths, conservative scheme, nu = 0.005")
    a1.legend(fontsize=8)

    uL, uR = 1.2, 0.2
    s_rh = 0.5 * (uL + uR)
    out(f"\nGrid refinement at nu = 0, uL = {uL:g}, uR = {uR:g}, RH speed = {s_rh:g}")
    out(f"  {'scheme':16s} {'N':>5s} {'n_steps':>7s} {'min u':>8s} {'max u':>8s} "
        f"{'measured':>9s} {'rel err':>9s}")
    grids = [200, 400, 800, 1600]
    style = {"godunov": ("C1", "Godunov (conservative)"), "muscl": ("C0", "MUSCL (conservative)"),
             "nonconservative": ("C3", "upwind u u_x (non-conservative)")}
    for scheme, (col, lab) in style.items():
        speeds = []
        for n in grids:
            x, u, xs, s, n_steps = track(uL, uR, 0.0, n, scheme)
            speeds.append(s)
            out(f"  {scheme:16s} {n:5d} {n_steps:7d} {u.min():8.4f} {u.max():8.4f} "
                f"{s:9.6f} {abs(s / s_rh - 1):9.1e}")
        a2.plot(x, u, color=col, lw=2, label=lab, ls="--" if scheme == "godunov" else "-")
        a3.semilogx(grids, speeds, marker="o", color=col, label=lab,
                    ls="--" if scheme == "godunov" else "-")
    _, u, xs, s, _ = track(1.0, 0.0, 0.0, 800, "nonconservative")
    out(f"\n  non-conservative with uR = 0 (uL = 1, RH speed 0.5): measured speed {s:.6f}, "
        f"shock still at x = {xs[-1]:.4f}")
    a2.axvline(X0 + s_rh * TIMES[-1], color="k", lw=0.8, label="exact shock position")
    a2.set_xlim(1.0, 2.4)
    a2.set_xlabel("x")
    a2.set_ylabel("u")
    a2.set_title(f"t = {TIMES[-1]:g}, nu = 0, N = {grids[-1]}")
    a2.legend(fontsize=8)
    a3.axhline(s_rh, color="k", lw=0.8, label="Rankine-Hugoniot")
    a3.set_xticks(grids, [str(n) for n in grids])
    a3.minorticks_off()
    a3.set_xlabel("number of cells N")
    a3.set_ylabel("measured shock speed")
    a3.set_title("Refining the grid does not fix the wrong speed")
    a3.legend(fontsize=8)
    for a in (a1, a2, a3):
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/burgers_shock_speed.png", dpi=150)
    with open("results/burgers_shock_speed.txt", "w") as f:
        f.write("\n".join(lines_out) + "\n")
