"""Laplace's equation with mixed boundaries: Jacobi and Gauss-Seidel.

Rectangle 1.5 x 1. u = 0 on the left and bottom, u = sin(k x) on top,
insulated (du/dn = 0) on the right, with k = pi/(2*1.5). Exact solution:
u = sin(k x) sinh(k y)/sinh(k). Think of a plate with a heated top edge.

  1. Solve with both methods. Compare the measured convergence rate with theory.
  2. Track two errors separately: against the discrete solution (iteration
     error, goes to 0) and against the exact one (levels off at the
     discretisation error).
  3. Order of accuracy of the stencil with the ghost-node Neumann boundary.

Figure: results/poisson_laplace.png
Table:  results/poisson_laplace.txt
"""

import numpy as np
import matplotlib.pyplot as plt

from src.poisson_2d import (make_problem, solve, solve_direct, initial_padded,
                            jacobi_sweep, gauss_seidel_sweep, jacobi_spectral_radius)
from src.convergence import linf_norm, l2_norm, local_orders, fitted_order

LX, LY = 1.5, 1.0
K = np.pi / (2 * LX)


def exact(X, Y):
    """Exact solution of the heated-plate problem."""
    return np.sin(K * X) * np.sinh(K * Y) / np.sinh(K * LY)


def plate(ny):
    """The problem on 1.5*ny by ny square cells, and the exact nodal values."""
    p = make_problem(3 * ny // 2, ny, LX, LY, 0.0,
                     dict(left=("dirichlet", 0.0), right=("neumann", 0.0),
                          bottom=("dirichlet", 0.0),
                          top=("dirichlet", lambda x: np.sin(K * x))))
    return p, exact(*np.meshgrid(p.x, p.y, indexing="ij"))


def laplace_error(ny):
    """(dy, L2 discretisation error), from the direct solve of the stencil."""
    p, ex = plate(ny)
    return p.dy, l2_norm(solve_direct(p) - ex, p.dx * p.dy)


if __name__ == "__main__":
    lines_out = []

    def out(s=""):
        """Print a line and keep it for the results table file."""
        print(s)
        lines_out.append(s)

    NY = 32
    p, ex = plate(NY)
    ref = solve_direct(p)
    e_disc = linf_norm(ref - ex)
    rho_j = jacobi_spectral_radius(p)
    methods = [("Jacobi", jacobi_sweep, rho_j, "C0"),
               ("Gauss-Seidel", gauss_seidel_sweep, rho_j**2, "C1")]
    out(f"Laplace, mixed boundaries, {p.nx} x {p.ny} cells, stop at relative residual 1e-8")
    out(f"  {'method':13s} {'n_iter':>6s} {'min u':>7s} {'max u':>7s} {'|u-direct|':>10s} "
        f"{'|u-exact|':>10s} {'rate':>8s} {'theory':>8s}")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for name, sweep, rho, col in methods:
        u, hist = solve(p, sweep, tol=1e-8)
        n_iter = hist[-1][0]
        rate = (hist[-1][1] / hist[-51][1]) ** (1 / 50)
        out(f"  {name:13s} {n_iter:6d} {u.min():7.4f} {u.max():7.4f} {linf_norm(u - ref):10.2e} "
            f"{linf_norm(u - ex):10.2e} {rate:8.5f} {rho:8.5f}")
        # rerun, recording both errors
        P, e_it, e_ex, step = initial_padded(p), [], [], []
        for _ in range(n_iter):
            old = P.copy()
            sweep(P, p)
            v = P[1:-1, 1:-1]
            e_it.append(linf_norm(v - ref))
            e_ex.append(linf_norm(v - ex))
            step.append(linf_norm(P - old))
        axes[1].semilogy(e_it, color=col, lw=2, label=f"{name}: iteration error")
        axes[1].semilogy(e_ex, color=col, lw=1.5, ls="--", label=f"{name}: total error")
        k = int(np.argmax(np.array(step) < 1e-4))
        out(f"  {'':13s} change per iteration first < 1e-4 at iteration {k + 1}, "
            f"where the iteration error is still {e_it[k]:.1e}")
    axes[1].axhline(e_disc, color="k", ls=":", lw=1, label="discretisation error")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("max error")
    axes[1].set_title("Iterating below the discretisation error gains nothing")
    axes[1].legend(fontsize=8)

    X, Y = np.meshgrid(p.x, p.y, indexing="ij")
    c = axes[0].contourf(X, Y, u, 20, cmap="Blues")
    gx, gy = np.gradient(u, p.dx, p.dy)
    axes[0].quiver(X[::4, ::4], Y[::4, ::4], -gx[::4, ::4], -gy[::4, ::4], color="k", width=0.003)
    fig.colorbar(c, ax=axes[0], label="u", shrink=0.65)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Solution and flux -grad u (right side insulated)")

    grids = [8, 16, 32, 64, 128]
    h, err = map(np.array, zip(*(laplace_error(n) for n in grids)))
    p_loc = local_orders(h, err)
    p_fit, _ = fitted_order(h[-3:], err[-3:])
    out("\nDiscretisation error of the stencil (direct solve, no iterations)")
    out(f"  {'ny':>4s} {'L2 error':>10s} {'local p':>8s}")
    for i, n in enumerate(grids):
        out(f"  {n:4d} {err[i]:10.3e} " + (f"{p_loc[i-1]:8.3f}" if i else ""))
    out(f"  fitted p (3 finest) = {p_fit:.3f}  (theory 2)")
    axes[2].loglog(h, err, "o-", label=f"5-point stencil: p = {p_fit:.2f}")
    axes[2].loglog(h, 0.5 * err[-1] * (h / h[-1])**2, "k:", lw=0.8, label="slope 2")
    axes[2].set_xlabel("dy")
    axes[2].set_ylabel("L2 error")
    axes[2].set_title("Order with a ghost-node Neumann boundary")
    axes[2].legend(fontsize=8)
    for a in axes[1:]:
        a.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/poisson_laplace.png", dpi=150)
    with open("results/poisson_laplace.txt", "w") as f:
        f.write("\n".join(lines_out) + "\n")
