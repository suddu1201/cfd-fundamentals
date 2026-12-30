"""Steady 1D convection-diffusion:  a phi' = alpha phi'' + S  on [0, L].

The source S(x) is optional and zero by default.

Dirichlet ends phi(0) = phi0, phi(L) = phi1. The grid has N intervals,
nodes x_i = i*dx for i = 0..N, and the N-1 interior values are unknown.

Every scheme is written in Patankar's unified form. With the convective
strength F = a and diffusive conductance D = alpha/dx, each interior node obeys

    a_P phi_i = a_W phi_{i-1} + a_E phi_{i+1}
    a_W = D*A(|Pe|) + max( F, 0)
    a_E = D*A(|Pe|) + max(-F, 0)
    a_P = a_W + a_E            (a is constant, so F_e - F_w = 0)

where Pe = F/D = a*dx/alpha is the cell Peclet number. A scheme is just its
function A(|Pe|):

    central  A = 1 - |Pe|/2          (a_E < 0 once Pe > 2: wiggles)
    upwind   A = 1                   (always monotone, numerical diffusion)
    hybrid   A = max(0, 1 - |Pe|/2)  (central for Pe <= 2, pure upwind above)

On a uniform grid this is the same equation as the finite-difference form
(central or one-sided first derivative, central second derivative).
"""

import numpy as np

from src.linalg import thomas


def A_central(Pe):
    """Patankar A(|Pe|) for central differencing of the convection term."""
    return 1.0 - 0.5 * np.abs(Pe)


def A_upwind(Pe):
    """Patankar A(|Pe|) for first-order upwind convection (diffusion kept)."""
    return np.ones_like(np.asarray(Pe, float))


def A_hybrid(Pe):
    """Patankar A(|Pe|) for Spalding's hybrid scheme.

    Central while |Pe| <= 2. Above that the diffusion term is dropped and
    convection is upwinded, so a_E = 0 for a > 0.
    """
    return np.maximum(0.0, 1.0 - 0.5 * np.abs(Pe))


def exact_steady(x, Pe_L, L=1.0, phi0=0.0, phi1=1.0):
    """Exact solution phi = (e^(Pe_L x/L) - 1)/(e^(Pe_L) - 1), rescaled to phi0, phi1.

    Pe_L = a*L/alpha is the global Peclet number. Written as
    (e^(Pe_L (x/L - 1)) - e^(-Pe_L)) / (1 - e^(-Pe_L)) so that large Pe_L
    does not overflow. Assumes Pe_L > 0 (flow towards x = L).
    """
    s = np.asarray(x, float) / L
    shape = (np.exp(Pe_L * (s - 1.0)) - np.exp(-Pe_L)) / (1.0 - np.exp(-Pe_L))
    return phi0 + (phi1 - phi0) * shape


def assemble_steady(A_func, a, alpha, N, L=1.0, phi0=0.0, phi1=1.0, source=None):
    """Tridiagonal system for the N-1 interior unknowns.

    Returns (sub, diag, sup, rhs) in the full-length convention of
    src.linalg.thomas (sub[0] and sup[-1] unused). The boundary values are
    moved to the right-hand side: a_W*phi0 into the first row and a_E*phi1
    into the last. source : optional function S(x); each node gets S(x_i)*dx,
    the source integrated over its cell.
    """
    dx = L / N
    F, D = a, alpha / dx
    Pe = F / D
    aW = D * A_func(Pe) + max(F, 0.0)
    aE = D * A_func(Pe) + max(-F, 0.0)
    aP = aW + aE
    n = N - 1
    sub = np.full(n, -aW)
    diag = np.full(n, aP)
    sup = np.full(n, -aE)
    rhs = np.zeros(n)
    if source is not None:
        rhs += source(np.linspace(0.0, L, N + 1)[1:-1]) * dx
    rhs[0] += aW * phi0
    rhs[-1] += aE * phi1
    sub[0] = 0.0
    sup[-1] = 0.0
    return sub, diag, sup, rhs


def solve_steady(A_func, a, alpha, N, L=1.0, phi0=0.0, phi1=1.0, source=None):
    """Solve the steady problem with scheme A_func on N intervals.

    source : optional function S(x) on the right-hand side

    Returns (x, phi), both of length N+1, boundary values included.
    Uses the Thomas algorithm. For central differencing at Pe > 2 the
    matrix is not diagonally dominant; the solver has no pivoting, so the
    experiment scripts cross-check it against numpy.linalg.solve.
    """
    sub, diag, sup, rhs = assemble_steady(A_func, a, alpha, N, L, phi0, phi1, source)
    phi = np.empty(N + 1)
    phi[0], phi[-1] = phi0, phi1
    phi[1:-1] = thomas(sub, diag, sup, rhs)
    return np.linspace(0.0, L, N + 1), phi


def dense_matrix(sub, diag, sup):
    """Dense matrix from the thomas-convention diagonals (for cross-checks)."""
    return np.diag(diag) + np.diag(sub[1:], -1) + np.diag(sup[:-1], 1)


def central_ratio(Pe):
    """Root r = (1 + Pe/2)/(1 - Pe/2) of the central difference equation.

    The discrete solution is phi_i = A + B r**i. r < 0 for Pe > 2, so the
    r**i part changes sign at every node: the odd-even wiggle.
    """
    return (1.0 + 0.5 * Pe) / (1.0 - 0.5 * Pe)


def central_discrete_exact(Pe, N):
    """Closed-form central solution phi_i = (r**i - 1)/(r**N - 1), phi0=0, phi1=1.

    This is the exact solution of the *difference* equation, so it must match
    the numerical central solution to round-off. Not defined at Pe = 2.
    """
    r = central_ratio(Pe)
    i = np.arange(N + 1)
    return (r**i - 1.0) / (r**N - 1.0)
