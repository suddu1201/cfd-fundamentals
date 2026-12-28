"""Cell Peclet number study for steady 1D convection-diffusion.

Problem: a phi' = alpha phi'' on [0, 1], phi(0) = 0, phi(1) = 1, a = 1.
Fix the grid (N = 20 intervals) and change alpha, so the cell Peclet number
Pe = a*dx/alpha sweeps through the predicted threshold Pe = 2.

  1. Profiles of central / upwind / hybrid against the exact solution at
     Pe = 1, 1.9, 2.1, 4, 10, plus the nodal max error of each scheme vs Pe.
  2. Oscillation onset: the undershoot -min(phi) and the number of
     non-monotone steps against Pe, with the closed-form central solution
     (r = (1 + Pe/2)/(1 - Pe/2)) overlaid.

The problem is steady, so there is no time loop; each run is one tridiagonal
solve. Every run prints N, Pe, min/max(phi), the nodal max error and the
Thomas-vs-dense-solve difference.

Figures: results/peclet_schemes.png, results/peclet_onset.png
Table:   results/peclet_study.txt
"""

import numpy as np
import matplotlib.pyplot as plt

from src.advection_diffusion_1d import (A_central, A_upwind, A_hybrid,
                                        exact_steady, assemble_steady,
                                        solve_steady, dense_matrix,
                                        central_discrete_exact)
from src.convergence import linf_norm

SCHEMES = [("central", A_central, "C0"),
           ("upwind", A_upwind, "C1"),
           ("hybrid", A_hybrid, "C2")]
N = 20
A_VEL = 1.0
lines_out = []


def out(s=""):
    """Print a line and keep it for the results table file."""
    print(s)
    lines_out.append(s)


def run(A_func, Pe):
    """Solve at cell Peclet number Pe on the fixed grid. Returns a result dict."""
    dx = 1.0 / N
    alpha = A_VEL * dx / Pe
    x, phi = solve_steady(A_func, A_VEL, alpha, N)
    sub, diag, sup, rhs = assemble_steady(A_func, A_VEL, alpha, N)
    phi_dense = np.linalg.solve(dense_matrix(sub, diag, sup), rhs)
    ex = exact_steady(x, Pe * N)
    return dict(x=x, phi=phi, err=linf_norm(phi - ex),
                thomas_diff=linf_norm(phi[1:-1] - phi_dense),
                undershoot=max(0.0, -phi.min()),
                overshoot=max(0.0, phi.max() - 1.0),
                n_down=int(np.sum(np.diff(phi) < 0.0)))


def row(name, Pe, r):
    """One printed table row."""
    out(f"  {name:8s} {N:4d} {Pe:6.2f} {r['phi'].min():+10.3e} "
        f"{r['phi'].max():10.3e} {r['err']:10.3e} {r['n_down']:6d} "
        f"{r['thomas_diff']:10.1e}")


HEADER = (f"  {'scheme':8s} {'N':>4s} {'Pe':>6s} {'min phi':>10s} "
          f"{'max phi':>10s} {'max err':>10s} {'#down':>6s} {'|T-dense|':>10s}")

# ------------------------------------------------------------ 1. profiles
Pe_show = [1.0, 1.9, 2.1, 4.0, 10.0]
out(f"Profiles, N = {N} intervals, a = 1, alpha = dx/Pe (steady: no time steps)")
out(HEADER)
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, Pe in zip(axes.flat, Pe_show):
    xf = np.linspace(0, 1, 4001)
    ax.plot(xf, exact_steady(xf, Pe * N), "k-", lw=1.2, label="exact")
    for name, A, col in SCHEMES:
        r = run(A, Pe)
        row(name, Pe, r)
        ax.plot(r["x"], r["phi"], "o-", ms=4, lw=1, color=col, label=name)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlim(0.5, 1.0)
    ax.set_title(f"Pe = {Pe:g}  (Pe_L = {Pe * N:g})")
    ax.set_xlabel("x")
    ax.set_ylabel("phi")
    ax.grid(alpha=0.3)
axes.flat[0].legend(fontsize=8)

# 6th panel: nodal max error vs Pe for each scheme
Pe_sweep = np.concatenate([np.linspace(0.2, 1.98, 90), np.linspace(2.02, 10, 400)])
ax = axes.flat[5]
for name, A, col in SCHEMES:
    ax.semilogy(Pe_sweep, [run(A, Pe)["err"] for Pe in Pe_sweep], color=col, label=name)
ax.axvline(2, color="k", ls="--", lw=0.8)
ax.set_xlabel("cell Peclet number Pe")
ax.set_ylabel("max nodal error")
ax.set_title(f"Max error vs Pe (N = {N})")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/peclet_schemes.png", dpi=150)

# ------------------------------------------------------------ 2. onset
res = {name: [run(A, Pe) for Pe in Pe_sweep] for name, A, _ in SCHEMES}
und_closed = np.array([max(0.0, -central_discrete_exact(Pe, N).min()) for Pe in Pe_sweep])
und_central = np.array([r["undershoot"] for r in res["central"]])
diff_closed = np.max(np.abs(und_central - und_closed))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
for (name, _, col), ls in zip(SCHEMES, ["-", "-", "--"]):
    a1.plot(Pe_sweep, [r["undershoot"] for r in res[name]], color=col, ls=ls, lw=2, label=name)
    a2.plot(Pe_sweep, [r["n_down"] for r in res[name]], color=col, ls=ls, lw=2, label=name)
a1.plot(Pe_sweep, und_closed, "k:", lw=1.5,
        label="closed form, r = (1+Pe/2)/(1-Pe/2)")
for a in (a1, a2):
    a.axvline(2, color="k", ls="--", lw=0.8)
    a.set_xlabel("cell Peclet number Pe = a dx / alpha")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
a1.set_ylabel("undershoot  -min(phi)")
a1.set_title("Size of the wiggle (exact solution has min = 0)")
a2.set_ylabel("number of steps with phi_{i+1} < phi_i")
a2.set_title(f"Non-monotone steps (exact solution: 0), N = {N}")
plt.tight_layout()
plt.savefig("results/peclet_onset.png", dpi=150)

out()
out("Onset sweep")
for name, _, _ in SCHEMES:
    osc = [Pe for Pe, r in zip(Pe_sweep, res[name]) if r["undershoot"] > 0 or r["n_down"] > 0]
    if osc:
        last_clean = max(Pe for Pe in Pe_sweep if Pe < min(osc))
        onset = f"monotone up to Pe = {last_clean:.2f}, oscillates from Pe = {min(osc):.2f}"
    else:
        onset = f"monotone over the whole sweep (Pe = {Pe_sweep[0]:.1f} to {Pe_sweep[-1]:.0f})"
    out(f"  {name:8s} {onset}, "
        f"max undershoot = {max(r['undershoot'] for r in res[name]):.3e}, "
        f"max |Thomas - dense| = {max(r['thomas_diff'] for r in res[name]):.1e}")
out(f"  central undershoot vs closed form: max difference {diff_closed:.1e}")

with open("results/peclet_study.txt", "w") as f:
    f.write("\n".join(lines_out) + "\n")
