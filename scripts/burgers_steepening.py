"""Burgers equation: a smooth wave steepens into a shock, and nu sets its width.

  1. u(x,0) = 0.5 + sin(2 pi x), periodic, nu = 0.002. Snapshots through the
     inviscid breaking time t_b = 1/max(-u0') = 1/(2 pi) = 0.159, compared
     with the exact Cole-Hopf solution.
  2. The same wave at t = 0.3 for nu = 0.05 ... 0.001: the shock sharpens.
  3. Measured shock thickness against the exact 8 nu/(uL - uR) on a fixed
     grid. Once the shock is thinner than a few cells, the grid sets the
     thickness instead of the viscosity.

Figures: results/burgers_steepening.png, results/burgers_viscosity.png
Table:   results/burgers_steepening.txt
"""

import numpy as np
import matplotlib.pyplot as plt

from src.burgers_1d import (solve_burgers, cole_hopf_sine, shock_thickness)
from src.convergence import linf_norm, l2_norm

lines_out = []


def out(s=""):
    """Print a line and keep it for the results table file."""
    print(s)
    lines_out.append(s)


def cells(n, L=1.0):
    """Centres and width of n cells on [0, L]."""
    dx = L / n
    return (np.arange(n) + 0.5) * dx, dx


# ------------------------------------------------------- 1. steepening
N, NU = 800, 0.002
T_B = 1 / (2 * np.pi)
x, dx = cells(N)
u0 = 0.5 + np.sin(2 * np.pi * x)
times = [0.0, 0.08, T_B, 0.25, 0.4, 0.8]
out(f"Steepening: N = {N}, nu = {NU}, MUSCL, breaking time t_b = {T_B:.4f}")
out(f"  {'t':>6s} {'n_steps':>7s} {'min u':>8s} {'max u':>8s} {'max|u_x|':>9s} "
    f"{'Linf err':>9s} {'L2 err':>9s} {'mass error':>10s}")
fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
for ax, t in zip(axes.flat, times):
    (u,), n_steps = solve_burgers(u0, dx, NU, [t])
    ex = cole_hopf_sine(x, t, NU) if t > 0 else u0
    slope = np.max(np.abs(np.roll(u, -1) - u)) / dx
    out(f"  {t:6.3f} {n_steps:7d} {u.min():8.4f} {u.max():8.4f} {slope:9.2f} "
        f"{linf_norm(u - ex):9.2e} {l2_norm(u - ex, dx):9.2e} "
        f"{abs(np.sum(u - u0)) * dx:10.1e}")
    ax.plot(x, u0, color="grey", lw=1, ls=":", label="t = 0")
    ax.plot(x, u, "C0", lw=2, label="MUSCL")
    ax.plot(x[::20], ex[::20], "ko", ms=4, mfc="none", label="exact (Cole-Hopf)")
    ax.set_title(f"t = {t:.3f}" + ("  (inviscid breaking time)" if t == T_B else ""))
    ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("x")
for ax in axes[:, 0]:
    ax.set_ylabel("u")
axes[0, 0].legend(fontsize=8)
fig.suptitle(f"Burgers: fast fluid catches slow fluid, nu = {NU}, N = {N}")
plt.tight_layout()
plt.savefig("results/burgers_steepening.png", dpi=150)

# ------------------------------------------------- 2. smaller viscosity
T = 0.3
nus = [0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
# Explicit diffusion needs dt ~ dx^2/nu, so a fine grid at large nu is very slow
# and buys nothing: use only as many cells as the shock width needs.
grids = [400, 400, 400, 800, 1600, 1600]
out(f"\nViscosity sweep at t = {T}: MUSCL, grid matched to the shock width")
out(f"  {'nu':>6s} {'N':>5s} {'n_steps':>7s} {'min u':>8s} {'max u':>8s} {'max|u_x|':>9s} {'Linf err':>9s}")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
for k, (nu, n2) in enumerate(zip(nus, grids)):
    x2, dx2 = cells(n2)
    u02 = 0.5 + np.sin(2 * np.pi * x2)
    (u,), n_steps = solve_burgers(u02, dx2, nu, [T])
    err = linf_norm(u - cole_hopf_sine(x2, T, nu))
    slope = np.max(np.abs(np.diff(u))) / dx2
    out(f"  {nu:6.3f} {n2:5d} {n_steps:7d} {u.min():8.4f} {u.max():8.4f} {slope:9.2f} {err:9.2e}")
    a1.plot(x2, u, color=plt.cm.Blues(0.35 + 0.13 * k), lw=2, label=f"nu = {nu:g}")
a1.set_xlabel("x")
a1.set_ylabel("u")
a1.set_title(f"Smaller viscosity, sharper shock (t = {T})")
a1.legend(fontsize=8)

# ------------------------------------------------ 3. thickness vs nu
UL, UR, N3 = 1.0, 0.0, 200
x3, dx3 = cells(N3, 2.0)
step = np.where(x3 < 0.5, UL, UR)
nus3 = np.array([0.04, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005])
out(f"\nShock thickness (uL-uR)/max|u_x|, uL = {UL:g}, uR = {UR:g}, "
    f"N = {N3} on [0, 2], dx = {dx3:g}, t = 1.5")
out(f"  {'nu':>7s} {'exact':>8s} {'cells':>6s} {'godunov':>9s} {'ratio':>6s} "
    f"{'muscl':>9s} {'ratio':>6s} {'n_steps':>7s}")
meas = {"godunov": [], "muscl": []}
for nu in nus3:
    th = shock_thickness(nu, UL, UR)
    for s in meas:
        # largest slope over a few late snapshots: the sampled slope depends on
        # where the shock sits between two cell centres
        snaps, n_steps = solve_burgers(step, dx3, nu, np.linspace(1.45, 1.5, 11), s, "fixed")
        meas[s].append((UL - UR) * dx3 / max(np.max(np.abs(np.diff(u))) for u in snaps))
        assert all(u.min() > -1e-12 and u.max() < 1 + 1e-12 for u in snaps)
    g, m = meas["godunov"][-1], meas["muscl"][-1]
    out(f"  {nu:7.4f} {th:8.4f} {th / dx3:6.1f} {g:9.4f} {g / th:6.2f} "
        f"{m:9.4f} {m / th:6.2f} {n_steps:7d}")
a2.loglog(nus3, shock_thickness(nus3, UL, UR), "k-", lw=1, label="exact, 8 nu / (uL - uR)")
a2.loglog(nus3, meas["godunov"], "o-", color="C1", label="Godunov")
a2.loglog(nus3, meas["muscl"], "o-", color="C0", label="MUSCL")
a2.axhline(dx3, color="grey", ls="--", lw=1)
a2.text(nus3[0], dx3 * 1.08, "one cell", fontsize=8, color="grey", ha="right")
a2.set_xlabel("nu")
a2.set_ylabel("shock thickness")
a2.set_title(f"Fixed grid (dx = {dx3:g}): the thickness stops following nu")
a2.legend(fontsize=8)
for a in (a1, a2):
    a.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("results/burgers_viscosity.png", dpi=150)

with open("results/burgers_steepening.txt", "w") as f:
    f.write("\n".join(lines_out) + "\n")
