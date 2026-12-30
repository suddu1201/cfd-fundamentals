"""SOR: the optimal omega, and how iteration counts grow with the grid.

Test problem: laminar flow in a square duct, u_xx + u_yy = -1 with u = 0 on the
walls. Known centre velocity 0.07367135.

  1. Spectral radius of the SOR iteration matrix, computed numerically (N = 16) and
     minimised over omega, against Young's theory.
  2. Iteration count against omega (N = 32, 64), and the best omega found by
     scanning for each N, against omega_opt = 2/(1 + sin(pi/N)).
  3. Iterations against N for Jacobi, Gauss-Seidel and SOR at the theoretical omega.
  4. The multigrid idea in one table: the same smooth error on coarser grids.

Figure: results/poisson_sor.png
Table:  results/poisson_sor.txt
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

from src.poisson_2d import (make_problem, solve, solve_direct, fill_ghosts, jacobi_sweep,
                            red_black_sweep, sor, optimal_omega, jacobi_spectral_radius,
                            sor_spectral_radius)
from src.convergence import linf_norm, fitted_order

U_CENTRE = 0.07367135          # series solution, square duct
TOL = 1e-6
lines_out = []


def out(s=""):
    """Print a line and keep it for the results table file."""
    print(s)
    lines_out.append(s)


def duct(n, f=-1.0):
    """Square-duct problem on n by n cells."""
    return make_problem(n, n, 1.0, 1.0, f,
                        {s: ("dirichlet", 0.0) for s in ("left", "right", "bottom", "top")})


def count(case):
    """Iterations to reduce the duct residual by TOL. case = (n, method).

    method is "jacobi" or an SOR omega (1.0 is Gauss-Seidel).
    """
    n, method = case
    sweep = jacobi_sweep if method == "jacobi" else sor(method)
    return solve(duct(n), sweep, tol=TOL)[1][-1][0]


def iteration_matrix_radius(p, omega):
    """Largest |eigenvalue| of the SOR iteration matrix (needs f = 0, u = 0 on walls).

    The matrix is built column by column, by sweeping each unit vector once.
    """
    m = p.nx - 1
    M = np.empty((m * m, m * m))
    for k in range(m * m):
        P = np.zeros((p.nx + 3, p.ny + 3))
        P[2 + k // m, 2 + k % m] = 1.0
        fill_ghosts(P, p)
        red_black_sweep(P, p, omega)
        M[:, k] = P[2:-2, 2:-2].ravel()
    return np.max(np.abs(np.linalg.eigvals(M)))


if __name__ == "__main__":
    # ------------------------------------------- run every solve in parallel
    # The solves are independent, so they are spread over processes. The
    # longest cases (Jacobi on the finest grid) go first.
    grids = [8, 16, 32, 64, 128]
    omegas = {n: np.sort(np.append(np.linspace(1, 1.98, 50), optimal_omega(duct(n)))) for n in (32, 64)}
    # scan 2 - omega in steps of 2%, since the optimum approaches 2 as N grows
    scans = {n: 2 - (2 - optimal_omega(duct(n))) * np.arange(0.6, 1.601, 0.02) for n in grids}
    cases = ([(n, "jacobi") for n in grids[::-1]] + [(n, 1.0) for n in grids[::-1]]
             + [(n, w) for n in grids[::-1] for w in scans[n]]
             + [(n, w) for n in omegas for w in omegas[n]])
    with ProcessPoolExecutor(max_workers=8) as pool:
        result = dict(zip(cases, pool.map(count, cases)))
    its_j = {n: result[n, "jacobi"] for n in grids}
    its_gs = {n: result[n, 1.0] for n in grids}
    its_scan = {n: np.array([result[n, w] for w in scans[n]]) for n in grids}
    its_w = {n: [result[n, w] for w in omegas[n]] for n in omegas}
    grids = np.array(grids)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # ------------------------------------------- 1. spectral radius, N = 16
    p16 = duct(16, f=0.0)
    rho_j = jacobi_spectral_radius(p16)
    om_th = optimal_omega(p16)
    om = np.unique(np.concatenate([np.linspace(1, 1.95, 20), np.linspace(om_th - 0.05, om_th + 0.05, 9)]))
    rad = np.array([iteration_matrix_radius(p16, w) for w in om])
    th = np.array([sor_spectral_radius(w, rho_j) for w in om])
    best = minimize_scalar(lambda w: iteration_matrix_radius(p16, w),
                           bracket=(1.6, 1.7, 1.8), method="golden", options=dict(xtol=1e-5))
    out("Spectral radius of the SOR iteration matrix, N = 16")
    out(f"  optimal omega: numerical {best.x:.5f} (radius {best.fun:.5f}), "
        f"theory {om_th:.5f} (radius {om_th - 1:.5f})")
    off = np.abs(om - om_th) > 1e-3
    out(f"  max |numerical - theory| over the sweep, away from the optimum: "
        f"{np.max(np.abs(rad - th)[off]):.1e}")
    ax = axes[0, 0]
    w = np.linspace(1, 1.99, 1000)
    ax.plot(w, [sor_spectral_radius(v, rho_j) for v in w], "k-", lw=1, label="theory (Young)")
    ax.plot(om, rad, "o", color="C2", label="eigenvalues of the iteration matrix")
    ax.axvline(om_th, color="grey", ls="--", lw=1)
    ax.set_xlabel("omega")
    ax.set_ylabel("spectral radius")
    ax.set_title(f"N = 16: optimum at omega = {best.x:.4f} (theory {om_th:.4f})")

    # ----------------------------------------------- 2. iterations vs omega
    ax = axes[0, 1]
    for n, shade in [(32, 0.5), (64, 0.85)]:
        p, ws = duct(n), omegas[n]
        ax.semilogy(ws, its_w[n], "o-", ms=3, color=plt.cm.Greens(shade),
                    label=f"N = {n}")
        ax.axvline(optimal_omega(p), color=plt.cm.Greens(shade), ls="--", lw=1)
    ax.set_xlabel("omega (dashed: theoretical optimum)")
    ax.set_ylabel(f"iterations to residual {TOL:g}")
    ax.set_title("A sharp optimum: slightly too large beats slightly too small")

    # --------------------------------------------------- 3. scaling with N
    out(f"\nIterations to reduce the residual by {TOL:g} (square duct, start from u = 0)")
    out(f"  {'N':>4s} {'min u':>6s} {'max u':>8s} {'|SOR-direct|':>12s} {'Jacobi':>7s} {'GS':>6s} {'SOR':>5s} "
        f"{'omega theory':>12s} {'omega best':>10s} {'its at best':>11s}")
    counts = dict(Jacobi=[], GS=[], SOR=[])
    best_w, th_w = [], []
    for n in grids:
        p = duct(int(n))
        wt = optimal_omega(p)
        counts["Jacobi"].append(its_j[n])
        counts["GS"].append(its_gs[n])
        u, hist = solve(p, sor(wt), tol=TOL)
        counts["SOR"].append(hist[-1][0])
        scan, its = scans[n], its_scan[n]
        ties = scan[its == its.min()]
        best_w.append(ties.mean())
        th_w.append(wt)
        out(f"  {n:4d} {u.min():6.3f} {u.max():8.6f} {linf_norm(u - solve_direct(p)):12.1e} "
            f"{counts['Jacobi'][-1]:7d} {counts['GS'][-1]:6d} {counts['SOR'][-1]:5d} "
            f"{wt:12.4f} {best_w[-1]:10.4f} {its.min():11d}")
    out(f"  centre velocity at N = {grids[-1]}: {u[n // 2, n // 2]:.7f}  (series solution {U_CENTRE})")
    ax = axes[1, 0]
    expo = {}
    for (name, c), col in zip(counts.items(), ["C0", "C1", "C2"]):
        q, _ = fitted_order(grids[-3:], c[-3:])
        expo[name] = q
        ax.loglog(grids, c, "o-", color=col, label=f"{name}: iterations ~ N^{q:.2f}")
    ax.loglog(grids, 1.3 * counts["Jacobi"][-1] * (grids / grids[-1])**2.0, "k--", lw=0.8, label="slope 2")
    ax.loglog(grids, 0.6 * counts["SOR"][-1] * (grids / grids[-1])**1.0, "k:", lw=0.8, label="slope 1")
    ax.set_xticks(grids, [str(n) for n in grids])
    ax.minorticks_off()
    ax.set_xlabel("N (cells per side)")
    ax.set_ylabel(f"iterations to residual {TOL:g}")
    ax.set_title("Iteration count against grid size")
    out("  fitted exponents (3 finest): " + ", ".join(f"{k} {v:.2f}" for k, v in expo.items()))

    ax = axes[1, 1]
    nn = np.linspace(8, 128, 300)
    ax.semilogx(nn, 2 / (1 + np.sin(np.pi / nn)), "k-", lw=1, label="theory, 2/(1 + sin(pi/N))")
    ax.semilogx(grids, best_w, "o", color="C2", label="fewest iterations (scan)")
    ax.set_xticks(grids, [str(n) for n in grids])
    ax.minorticks_off()
    ax.set_xlabel("N (cells per side)")
    ax.set_ylabel("optimal omega")
    ax.set_title("The optimal omega tends to 2 as the grid is refined")
    for a in axes.flat:
        a.grid(True, which="both", alpha=0.3)
        a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/poisson_sor.png", dpi=150)

    # ----------------------------------------------- 4. why multigrid
    out("\nThe same smooth error, mode (4, 4), seen by Gauss-Seidel on coarser grids (theory)")
    out(f"  {'N':>4s} {'cells per half-wave':>19s} {'factor/iter':>11s} {'its for 10x':>11s}")
    for n in (128, 64, 32, 16):
        f = np.cos(4 * np.pi / n)**2
        out(f"  {n:4d} {n / 4:19.0f} {f:11.4f} {np.log(0.1) / np.log(f):11.1f}")

    with open("results/poisson_sor.txt", "w") as f:
        f.write("\n".join(lines_out) + "\n")
