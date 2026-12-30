"""Richardson extrapolation and the grid convergence index (GCI).

Three grids give an observed order p, an extrapolated value f0 and an error band
(GCI, safety factor 1.25) without knowing the exact answer. Here the exact answers
ARE known, so the band itself can be tested.

  1. Manufactured Poisson and convection-diffusion cases: does the band contain the
     true error, and how much better is the extrapolated value?
  2. Laminar flow in a square duct, treated as a blind prediction and then
     compared with the series solution.
  3. Where it breaks: grids too coarse to resolve a boundary layer.

Figure: results/grid_convergence.png
Table:  results/grid_convergence.txt
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from scripts.mms_order import convdiff_run, poisson_run
from src.advection_diffusion_1d import A_central, A_upwind, A_hybrid, exact_steady, solve_steady
from src.convergence import asymptotic_ratio, grid_convergence, local_orders
from src.mms import LX, LY, convdiff_integral, convdiff_phi, poisson_integral, poisson_u
from src.poisson_2d import make_problem, optimal_omega, solve, sor

lines_out = []


def out(s=""):
    """Print a line and keep it for the results table file."""
    print(s)
    lines_out.append(s)


def trapezoid_2d(u, h):
    """Trapezoidal integral of nodal values on a grid with square cells."""
    w0, w1 = np.ones(u.shape[0]), np.ones(u.shape[1])
    w0[[0, -1]] = w1[[0, -1]] = 0.5
    return h * h * (w0 @ u @ w1)


def trapezoid_1d(u, h):
    """Trapezoidal integral of nodal values with spacing h."""
    return h * (np.sum(u) - 0.5 * (u[0] + u[-1]))


def duct_exact():
    """Series solution of u_xx + u_yy = -1 in the unit square: (centre value, flow rate)."""
    k = np.arange(1, 200, 2)
    # below: 1D parabola minus the correction for the side walls
    centre = 1 / 8 - 4 / np.pi**3 * np.sum((-1.0)**((k - 1) // 2) / k**3 / np.cosh(k * np.pi / 2))
    flow = 1 / 12 - 16 / np.pi**5 * np.sum(np.tanh(k * np.pi / 2) / k**5)
    return centre, flow


def duct_run(n):
    """Centre velocity and flow rate of the square duct on n by n cells."""
    p = make_problem(n, n, 1.0, 1.0, -1.0,
                     {s: ("dirichlet", 0.0) for s in ("left", "right", "bottom", "top")})
    u, _ = solve(p, sor(optimal_omega(p)), tol=1e-11)
    return u[n // 2, n // 2], trapezoid_2d(u, p.dx)


HEAD = (f"  {'quantity':34s} {'grids':>12s} {'f fine':>11s} {'p':>6s} {'asym':>6s} {'f0':>11s} "
        f"{'GCI':>8s} {'true err':>8s} {'f0 err':>8s}  band holds?")


def report(name, grids, f, exact, p_th):
    """Print one GCI row for every consecutive triplet. f runs coarse to fine."""
    for i in range(len(f) - 2):
        f3, f2, f1 = f[i:i + 3]
        g = grid_convergence(f1, f2, f3)
        err = abs(f1 - exact)
        verdict = "no estimate" if np.isnan(g["p"]) else ("yes" if g["gci21"] >= err else "NO")
        out(f"  {name:34s} {'/'.join(str(n) for n in grids[i:i + 3]):>12s} {f1:11.7f} {g['p']:6.3f} "
            f"{asymptotic_ratio(f1, f2, f3, p_th):6.3f} {g['f0']:11.7f} {g['gci21']:8.1e} "
            f"{err:8.1e} {abs(g['f0'] - exact):8.1e}  {verdict}")


# --------------------------------------------------- 1. manufactured cases
grids = [8, 16, 32, 64, 128]
sols = [poisson_run(n) for n in grids]
centre = np.array([u[u.shape[0] // 2, u.shape[1] // 2] for _, u, _, _ in sols])
total = np.array([trapezoid_2d(u, h) for h, u, _, _ in sols])
centre_ex, total_ex = poisson_u(LX / 2, LY / 2), poisson_integral()
out("GCI = 1.25 |f1 - f0|, absolute. asym = 1 means asymptotic range (theoretical order).")
out("\nManufactured 2D Poisson (cells in y)")
out(HEAD)
report("u at the centre", grids, centre, centre_ex, 2)
report("integral of u", grids, total, total_ex, 2)

N_cd = [50, 100, 200, 400]
out("\nManufactured 1D convection-diffusion, a = 1, alpha = 0.02")
out(HEAD)
cd = {}
for name, A, p_th in [("central", A_central, 2), ("upwind", A_upwind, 1), ("hybrid", A_hybrid, 2)]:
    runs = [convdiff_run(A, n, 1.0) for n in N_cd]
    cd[name] = np.array([phi[n // 2] for n, (_, _, phi) in zip(N_cd, runs)])
    report(f"{name}: phi(0.5)", N_cd, cd[name], convdiff_phi(0.5), p_th)
    report(f"{name}: integral of phi", N_cd,
           np.array([trapezoid_1d(phi, h) for h, _, phi in runs]), convdiff_integral(), p_th)

# ------------------------------------------------------- 2. square duct
n_duct = [16, 32, 64]
uc, q = map(np.array, zip(*(duct_run(n) for n in n_duct)))
uc_ex, q_ex = duct_exact()
out("\nSquare duct, u_xx + u_yy = -1: blind prediction, then the series solution")
out(HEAD)
report("centre velocity", n_duct, uc, uc_ex, 2)
report("flow rate", n_duct, q, q_ex, 2)
for name, f, ex in [("centre velocity", uc, uc_ex), ("flow rate", q, q_ex)]:
    g = grid_convergence(*f[::-1])
    out(f"  {name}: {g['f0']:.7f}, fine grid {f[-1]:.7f} +/- {g['gci21']:.1e} "
        f"({100 * g['gci21'] / f[-1]:.3f}%), series {ex:.7f}")

# ------------------------------------------------- 3. unresolved layer
n_bl = [10, 20, 40, 80, 160, 320]
bl_ex = exact_steady(0.9, 50.0)
out("\nBoundary layer at Pe_L = 50 (no source), phi(0.9); cell Pe = 50/N")
out(HEAD)
bl = {}
for name, A, p_th in [("central", A_central, 2), ("upwind", A_upwind, 1), ("hybrid", A_hybrid, 2)]:
    bl[name] = np.array([solve_steady(A, 1.0, 1 / 50.0, n)[1][9 * n // 10] for n in n_bl])
    report(f"{name}: phi(0.9)", n_bl, bl[name], bl_ex, p_th)

# ------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
h = 1 / np.array(grids)
g = grid_convergence(*centre[:-4:-1])
ax = axes[0]
ax.errorbar(h[2:]**2, centre[2:],
            yerr=[1.25 * abs(c - g["f0"]) for c in centre[2:]], fmt="o", capsize=4,
            label="computed, with GCI band")
ax.plot([0, h[2]**2], [g["f0"], centre[2]], "C0-", lw=0.8)
ax.plot(0, g["f0"], "s", color="C1", ms=8, label="Richardson extrapolation")
ax.axhline(centre_ex, color="k", ls="--", lw=0.8, label="exact")
ax.set_xlabel("h^2")
ax.set_ylabel("u at the centre")
ax.set_title(f"2D Poisson: extrapolating to h = 0 (p = {g['p']:.3f})")

ax = axes[1]
err = np.abs(centre - centre_ex)
f0 = np.array([grid_convergence(*centre[i:i + 3][::-1])["f0"] for i in range(len(grids) - 2)])
gci = np.array([grid_convergence(*centre[i:i + 3][::-1])["gci21"] for i in range(len(grids) - 2)])
p_ext = local_orders(h[2:], np.abs(f0 - centre_ex))[-1]
ax.loglog(h, err, "o-", label="true error, computed value")
ax.loglog(h[2:], gci, "^--", color="C2", label="GCI (estimated band)")
ax.loglog(h[2:], np.abs(f0 - centre_ex), "s-", color="C1",
          label=f"true error, extrapolated value (slope {p_ext:.1f})")
ax.set_xlabel("h (finest of the three grids)")
ax.set_ylabel("error in u at the centre")
ax.set_title("The band covers the error; extrapolation beats it")
ax.xaxis.set_minor_formatter(NullFormatter())

ax = axes[2]
for name, col, m in [("central", "C0", "o-"), ("upwind", "C1", "o-"), ("hybrid", "C2", "s--")]:
    ax.semilogx(n_bl, bl[name], m, color=col, label=name)
ax.axhline(bl_ex, color="k", ls="--", lw=0.8, label="exact")
ax.axvline(25, color="grey", ls=":", lw=1)
ax.text(26, ax.get_ylim()[0] * 0.9, "cell Pe = 2", fontsize=8, color="grey")
ax.set_xticks(n_bl, [str(n) for n in n_bl])
ax.minorticks_off()
ax.set_xlabel("number of cells N")
ax.set_ylabel("phi(0.9)")
ax.set_title("Unresolved boundary layer: coarse triplets mislead")
for ax in axes:
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/grid_convergence.png", dpi=150)
with open("results/grid_convergence.txt", "w") as f:
    f.write("\n".join(lines_out) + "\n")
