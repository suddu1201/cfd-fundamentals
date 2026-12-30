"""Method of manufactured solutions: 2D Poisson and 1D convection-diffusion.

  1. Poisson, Dirichlet + Neumann sides, solved with SOR to a tight tolerance.
  2. Convection-diffusion with a source, all three schemes, flow in both
     directions (a = +1 and -1, so both upwind branches run).
  3. Does the method catch mistakes? Three deliberate faults in the Poisson run: a
     Neumann flux evaluated half a cell off, a 1% error in the source, and
     iterations stopped too early.

Figure: results/mms_order.png
Table:  results/mms_order.txt
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from src.advection_diffusion_1d import A_central, A_upwind, A_hybrid, solve_steady
from src.convergence import l2_norm, linf_norm, local_orders, fitted_order
from src.mms import (LX, poisson_problem, poisson_u, poisson_ux, convdiff_phi, convdiff_source)
from src.poisson_2d import solve, sor, optimal_omega

ALPHA = 0.02                  # with |a| = 1: Pe_L = 50, cell Pe = 50/N


def poisson_run(ny, fault=None, tol=1e-11):
    """Solve the manufactured Poisson problem. Returns (h, u, error field, n_iter)."""
    p = poisson_problem(ny)
    if fault == "flux":
        p.value["right"] = poisson_ux(LX, p.y - 0.5 * p.dy)
    elif fault == "source":
        p.f *= 1.01
    u, hist = solve(p, sor(optimal_omega(p)), tol=tol)
    X, Y = np.meshgrid(p.x, p.y, indexing="ij")
    return p.dy, u, u - poisson_u(X, Y), hist[-1][0]


def mms_poisson_error(ny, fault=None, tol=1e-11):
    """(h, L2 error) of the manufactured Poisson problem."""
    h, _, e, _ = poisson_run(ny, fault, tol)
    return h, l2_norm(e, h * h)


def convdiff_run(A_func, N, a):
    """Solve the manufactured convection-diffusion problem. Returns (dx, x, phi)."""
    x, phi = solve_steady(A_func, a, ALPHA, N, phi0=convdiff_phi(0.0), phi1=convdiff_phi(1.0),
                          source=lambda s: convdiff_source(s, a, ALPHA))
    return 1.0 / N, x, phi


def mms_convdiff_error(A_func, N, a=1.0):
    """(dx, L2 error) of the manufactured convection-diffusion problem."""
    dx, x, phi = convdiff_run(A_func, N, a)
    return dx, l2_norm(phi - convdiff_phi(x), dx)


if __name__ == "__main__":
    lines_out = []

    def out(s=""):
        """Print a line and keep it for the results table file."""
        print(s)
        lines_out.append(s)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # --------------------------------------------------------- 1. Poisson
    grids = [8, 16, 32, 64, 128]
    rows = [poisson_run(n) for n in grids]
    h = np.array([r[0] for r in rows])
    e2 = np.array([l2_norm(r[2], r[0]**2) for r in rows])
    einf = np.array([linf_norm(r[2]) for r in rows])
    p2, _ = fitted_order(h[-3:], e2[-3:])
    pinf, _ = fitted_order(h[-3:], einf[-3:])
    out("2D Poisson, u = sin(2x + 0.5) e^y + x^2 y, Dirichlet left/bottom, Neumann right/top")
    out("SOR to relative residual 1e-11")
    out(f"  {'ny':>4s} {'n_iter':>6s} {'min u':>8s} {'max u':>8s} {'L2 error':>10s} {'local p':>8s} "
        f"{'Linf error':>10s} {'local p':>8s}")
    q2, qinf = local_orders(h, e2), local_orders(h, einf)
    for i, (n, r) in enumerate(zip(grids, rows)):
        a, b = (f"{q2[i-1]:8.3f}", f"{qinf[i-1]:8.3f}") if i else (" " * 8, "")
        out(f"  {n:4d} {r[3]:6d} {r[1].min():8.4f} {r[1].max():8.4f} {e2[i]:10.3e} {a} "
            f"{einf[i]:10.3e} {b}")
    out(f"  fitted p (3 finest): L2 {p2:.3f}, Linf {pinf:.3f}  (theory 2)")
    axes[0].loglog(h, e2, "o-", label=f"L2: p = {p2:.2f}")
    axes[0].loglog(h, einf, "s-", label=f"max: p = {pinf:.2f}")
    axes[0].loglog(h, 0.5 * e2[-1] * (h / h[-1])**2, "k:", lw=0.8, label="slope 2")
    axes[0].set_title("2D Poisson, Dirichlet + Neumann")

    # -------------------------------------------- 2. convection-diffusion
    N_cd = [50, 100, 200, 400, 800, 1600]
    out(f"\n1D convection-diffusion, phi = 1 + sin(3x) + x^2, |a| = 1, alpha = {ALPHA} "
        "(steady: one solve per grid)")
    style = {"central": ("C0", "o-", 8, "none"), "upwind": ("C1", "o-", 5, None),
             "hybrid": ("C2", "s--", 4, None)}
    for name, A, p_th in [("central", A_central, 2), ("upwind", A_upwind, 1), ("hybrid", A_hybrid, 2)]:
        for vel in (1.0, -1.0):
            hs, es = map(np.array, zip(*(mms_convdiff_error(A, n, vel) for n in N_cd)))
            q, _ = fitted_order(hs[-3:], es[-3:])
            ql = local_orders(hs, es)
            phi = convdiff_run(A, N_cd[-1], vel)[2]
            out(f"  {name:8s} a = {vel:+.0f}  min/max phi {phi.min():.4f}/{phi.max():.4f}  "
                f"L2 errors " + " ".join(f"{e:.2e}" for e in es))
            out(f"  {'':8s}         local p " + " ".join(f"{v:.3f}" for v in ql)
                + f"  fitted (3 finest) {q:.3f}  (theory {p_th})")
            if vel > 0:
                c, m, ms, mfc = style[name]
                axes[1].loglog(hs, es, m, color=c, ms=ms, mfc=mfc, label=f"{name}: p = {q:.2f}")
                if name != "hybrid":
                    axes[1].loglog(hs, 0.5 * es[-1] * (hs / hs[-1])**p_th,
                                   "k--" if p_th == 1 else "k:", lw=0.8, label=f"slope {p_th}")
    axes[1].set_title("1D convection-diffusion with source, a = +1")

    # -------------------------------------------------- 3. seeded faults
    out("\nDeliberate faults in the Poisson run (L2 error)")
    out(f"  {'case':38s} " + " ".join(f"{f'ny={n}':>9s}" for n in grids) + "  fitted p (3 finest)")
    faults = [("correct code", None, 1e-11, "C0"),
              ("Neumann flux half a cell off", "flux", 1e-11, "C1"),
              ("source 1% too large", "source", 1e-11, "C3"),
              ("stopped at relative residual 1e-3", None, 1e-3, "C4")]
    for name, fault, tol, col in faults:
        hs, es = map(np.array, zip(*(mms_poisson_error(n, fault, tol) for n in grids)))
        q, _ = fitted_order(hs[-3:], es[-3:])
        out(f"  {name:38s} " + " ".join(f"{e:9.2e}" for e in es) + f"  {q:.2f}")
        axes[2].loglog(hs, es, "o-", color=col, label=f"{name}: p = {q:.2f}")
    axes[2].set_title("Seeded faults show up as a lost order")
    for ax in axes:
        ax.set_xlabel("grid spacing")
        ax.set_ylabel("error")
        ax.grid(True, which="both", alpha=0.3)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/mms_order.png", dpi=150)
    with open("results/mms_order.txt", "w") as f:
        f.write("\n".join(lines_out) + "\n")
