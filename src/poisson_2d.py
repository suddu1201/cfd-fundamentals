"""2D Poisson equation  u_xx + u_yy = f  on a rectangle, 5-point stencil.

Nodes x_i = i*dx (i = 0..nx), y_j = j*dy (j = 0..ny); arrays are indexed u[i, j].
Each side is Dirichlet (u given) or Neumann (outward normal derivative du/dn
given). A Neumann side keeps its boundary nodes as unknowns and closes the
stencil with a ghost node, u_ghost = u_mirror + 2*h*g, which is second order.
Laplace's equation is the case f = 0.

Iterative methods: jacobi_sweep, gauss_seidel_sweep (row by row, plain loop) and
red_black_sweep (Gauss-Seidel in checkerboard order, vectorised). `solve` drives
any of them (sor(omega) makes an over-relaxed sweep); `solve_direct` gives the exact discrete solution for checking.

The iterate is stored in a padded array P of shape (nx+3, ny+3), with one layer of
ghost nodes around the grid: P[1:-1, 1:-1] is u.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags, identity, kron
from scipy.sparse.linalg import spsolve

SIDES = ("left", "right", "bottom", "top")


@dataclass
class Problem:
    """Discrete Poisson problem; build it with make_problem."""
    nx: int
    ny: int
    dx: float
    dy: float
    x: np.ndarray
    y: np.ndarray
    f: np.ndarray          # source at every node, shape (nx+1, ny+1)
    kind: dict             # side -> "dirichlet" or "neumann"
    value: dict            # side -> boundary values along that side
    i0: int                # unknowns are u[i0:i1, j0:j1]
    i1: int
    j0: int
    j1: int

    @property
    def diag(self):
        """Magnitude of the diagonal coefficient, 2/dx^2 + 2/dy^2."""
        return 2.0 / self.dx**2 + 2.0 / self.dy**2


def make_problem(nx, ny, Lx, Ly, f, bc):
    """Set up a Problem on nx by ny intervals.

    f  : source, a function f(X, Y) or a constant
    bc : dict side -> (kind, value), with kind "dirichlet" or "neumann" and value
         a constant or a function of the coordinate along that side. Neumann
         values are the OUTWARD normal derivative.
    At least one side must be Dirichlet: with pure Neumann data the solution is
    only defined up to a constant and the matrix is singular.
    """
    x, y = np.linspace(0, Lx, nx + 1), np.linspace(0, Ly, ny + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    F = np.broadcast_to(f(X, Y) if callable(f) else float(f), X.shape).copy()
    kind, value = {}, {}
    for side in SIDES:
        kind[side], v = bc[side]
        if kind[side] not in ("dirichlet", "neumann"):
            raise ValueError(f"{side}: unknown boundary type {kind[side]!r}")
        s = y if side in ("left", "right") else x
        value[side] = np.broadcast_to(v(s) if callable(v) else float(v), s.shape).copy()
    if "dirichlet" not in kind.values():
        raise ValueError("pure Neumann problem is singular: fix u on at least one side")
    d = {s: int(kind[s] == "dirichlet") for s in SIDES}
    return Problem(nx, ny, Lx / nx, Ly / ny, x, y, F, kind, value,
                   d["left"], nx + 1 - d["right"], d["bottom"], ny + 1 - d["top"])


def initial_padded(p, u0=None):
    """Padded array holding u0 (default 0) with Dirichlet values and ghosts set."""
    P = np.zeros((p.nx + 3, p.ny + 3))
    u = P[1:-1, 1:-1]
    if u0 is not None:
        u[:] = u0
    # Neumann sides are left alone; at a shared corner the Dirichlet value wins
    if p.kind["bottom"] == "dirichlet":
        u[:, 0] = p.value["bottom"]
    if p.kind["top"] == "dirichlet":
        u[:, -1] = p.value["top"]
    if p.kind["left"] == "dirichlet":
        u[0, :] = p.value["left"]
    if p.kind["right"] == "dirichlet":
        u[-1, :] = p.value["right"]
    fill_ghosts(P, p)
    return P


def fill_ghosts(P, p):
    """Update the ghost nodes of Neumann sides: mirror value + 2*h*g."""
    if p.kind["left"] == "neumann":
        P[0, 1:-1] = P[2, 1:-1] + 2 * p.dx * p.value["left"]
    if p.kind["right"] == "neumann":
        P[-1, 1:-1] = P[-3, 1:-1] + 2 * p.dx * p.value["right"]
    if p.kind["bottom"] == "neumann":
        P[1:-1, 0] = P[1:-1, 2] + 2 * p.dy * p.value["bottom"]
    if p.kind["top"] == "neumann":
        P[1:-1, -1] = P[1:-1, -3] + 2 * p.dy * p.value["top"]


def _stencil_average(P, p, si, sj):
    """Value that satisfies the 5-point equation at nodes u[si, sj] (slices with stop)."""
    a = slice(si.start + 1, si.stop + 1, si.step)
    b = slice(sj.start + 1, sj.stop + 1, sj.step)
    w = slice(a.start - 1, a.stop - 1, a.step)
    e = slice(a.start + 1, a.stop + 1, a.step)
    s = slice(b.start - 1, b.stop - 1, b.step)
    n = slice(b.start + 1, b.stop + 1, b.step)
    return ((P[w, b] + P[e, b]) / p.dx**2 + (P[a, s] + P[a, n]) / p.dy**2
            - p.f[si, sj]) / p.diag


def residual(P, p):
    """f - (discrete Laplacian of u) at the unknown nodes. Ghosts must be current."""
    si, sj = slice(p.i0, p.i1), slice(p.j0, p.j1)
    u = P[1:-1, 1:-1][si, sj]
    return p.diag * (u - _stencil_average(P, p, si, sj))


def jacobi_sweep(P, p):
    """One Jacobi iteration, in place: every node uses only old neighbour values."""
    si, sj = slice(p.i0, p.i1), slice(p.j0, p.j1)
    P[1:-1, 1:-1][si, sj] = _stencil_average(P, p, si, sj)
    fill_ghosts(P, p)


def gauss_seidel_sweep(P, p):
    """One Gauss-Seidel iteration in row-by-row order, in place.

    Each node uses the newest neighbour values, so nodes must be visited one at
    a time. Plain Python loop: the textbook method, slow, for small grids.
    """
    cx, cy, inv = 1 / p.dx**2, 1 / p.dy**2, 1 / p.diag
    left, right = p.kind["left"] == "neumann", p.kind["right"] == "neumann"
    bottom, top = p.kind["bottom"] == "neumann", p.kind["top"] == "neumann"
    U, F = P.tolist(), p.f.tolist()
    gl, gr = (2 * p.dx * p.value["left"]).tolist(), (2 * p.dx * p.value["right"]).tolist()
    gb, gt = (2 * p.dy * p.value["bottom"]).tolist(), (2 * p.dy * p.value["top"]).tolist()
    for i in range(p.i0, p.i1):
        W, C, E, Fi = U[i], U[i + 1], U[i + 2], F[i]
        for j in range(p.j0, p.j1):
            w, e, s, n = W[j + 1], E[j + 1], C[j], C[j + 2]
            if i == 0 and left:                   # ghost = newest mirror value
                w = E[j + 1] + gl[j]
            if i == p.nx and right:
                e = W[j + 1] + gr[j]
            if j == 0 and bottom:
                s = C[j + 2] + gb[i]
            if j == p.ny and top:
                n = C[j] + gt[i]
            C[j + 1] = (cx * (w + e) + cy * (s + n) - Fi[j]) * inv
    P[:] = U
    fill_ghosts(P, p)


def red_black_sweep(P, p, omega=1.0):
    """One Gauss-Seidel iteration in red-black order, in place.

    Nodes with i + j even (red) only touch odd (black) neighbours, so each colour
    can be updated at once with array slices. Same asymptotic convergence rate
    as the row-by-row order.

    omega : relaxation factor. 1 is Gauss-Seidel; 1 < omega < 2 is SOR, which
    moves each node past its Gauss-Seidel value, u += omega*(u_GS - u).
    """
    u = P[1:-1, 1:-1]
    for colour in (0, 1):
        for i_start in (p.i0, p.i0 + 1):
            j_start = p.j0 + (i_start + p.j0 + colour) % 2
            si, sj = slice(i_start, p.i1, 2), slice(j_start, p.j1, 2)
            u[si, sj] += omega * (_stencil_average(P, p, si, sj) - u[si, sj])
        fill_ghosts(P, p)


def sor(omega):
    """SOR sweep with relaxation factor omega, ready to pass to solve()."""
    return lambda P, p: red_black_sweep(P, p, omega)


def solve(p, sweep, tol=1e-8, max_iter=200000, u0=None, check_every=1):
    """Iterate a sweep function until ||residual|| <= tol * ||initial residual||.

    check_every : test the residual only every so many iterations (cheaper)
    Returns (u, history), history being a list of (iteration, relative residual
    in the 2-norm). Raises RuntimeError if max_iter is reached.
    """
    P = initial_padded(p, u0)
    r0 = np.linalg.norm(residual(P, p))
    history = [(0, 1.0)]
    if r0 == 0.0:
        return P[1:-1, 1:-1].copy(), history
    for k in range(1, max_iter + 1):
        sweep(P, p)
        if k % check_every == 0:
            history.append((k, np.linalg.norm(residual(P, p)) / r0))
            if history[-1][1] <= tol:
                return P[1:-1, 1:-1].copy(), history
    raise RuntimeError(f"no convergence in {max_iter} iterations, "
                       f"relative residual {history[-1][1]:.2e}")


def _second_difference(n_nodes, h, lo_neumann, hi_neumann):
    """1D second-difference matrix on the unknown nodes of one direction."""
    lower, upper = np.ones(n_nodes - 1), np.ones(n_nodes - 1)
    if lo_neumann:
        upper[0] = 2.0         # the ghost folds onto the first interior node
    if hi_neumann:
        lower[-1] = 2.0
    return diags([lower, np.full(n_nodes, -2.0), upper], [-1, 0, 1]) / h**2


def solve_direct(p):
    """Exact solution of the discrete equations by a sparse direct solve.

    The reference for the iterative methods: iterate - solve_direct is the pure
    iteration error, with no discretisation error in it.
    """
    Tx = _second_difference(p.i1 - p.i0, p.dx, p.kind["left"] == "neumann",
                            p.kind["right"] == "neumann")
    Ty = _second_difference(p.j1 - p.j0, p.dy, p.kind["bottom"] == "neumann",
                            p.kind["top"] == "neumann")
    A = kron(Tx, identity(Ty.shape[0])) + kron(identity(Tx.shape[0]), Ty)
    P = initial_padded(p)
    # residual of the zero field carries the source and all the boundary data
    P[1:-1, 1:-1][p.i0:p.i1, p.j0:p.j1] = 0.0
    fill_ghosts(P, p)
    v = spsolve(A.tocsc(), residual(P, p).ravel())
    P[1:-1, 1:-1][p.i0:p.i1, p.j0:p.j1] = v.reshape(Tx.shape[0], Ty.shape[0])
    return P[1:-1, 1:-1].copy()


def jacobi_spectral_radius(p):
    """Theoretical spectral radius of the Jacobi iteration.

    The slowest mode is the smoothest one the boundaries allow: half a sine
    wave between two Dirichlet sides (angle pi/n per cell), a quarter wave between
    Dirichlet and Neumann (pi/2n), a constant between two Neumann sides (0).
    Gauss-Seidel converges at the square of this number.
    """
    def angle(n, a, b):
        return {0: np.pi / n, 1: np.pi / (2 * n), 2: 0.0}[
            (p.kind[a] == "neumann") + (p.kind[b] == "neumann")]
    cx, cy = 1 / p.dx**2, 1 / p.dy**2
    return (cx * np.cos(angle(p.nx, "left", "right"))
            + cy * np.cos(angle(p.ny, "bottom", "top"))) / (cx + cy)


def optimal_omega(p):
    """Young's optimal SOR factor, 2/(1 + sqrt(1 - rho_J^2))."""
    return 2.0 / (1.0 + np.sqrt(1.0 - jacobi_spectral_radius(p)**2))


def sor_spectral_radius(omega, rho_j):
    """Theoretical SOR spectral radius for Jacobi radius rho_j (Young).

    Below the optimum the real root of the smoothest mode dominates; above it
    every eigenvalue is complex with modulus omega - 1.
    """
    disc = (omega * rho_j)**2 - 4.0 * (omega - 1.0)
    if disc <= 0.0:
        return omega - 1.0
    return (0.5 * (omega * rho_j + np.sqrt(disc)))**2
