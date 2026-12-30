"""Manufactured solutions for the 2D Poisson and 1D convection-diffusion solvers.

Method of manufactured solutions: pick any smooth function, put it into the
equation, and whatever is left over becomes the source term. The function is then
an exact solution, so the error is known on every grid. It need not be physical; it
should be smooth, not a polynomial the scheme solves exactly, and exercise every
term and boundary type in the code.
"""

import numpy as np

from src.poisson_2d import make_problem

LX, LY = 1.5, 1.0


def poisson_u(x, y):
    """Manufactured u = sin(2x + 0.5) e^y + x^2 y."""
    return np.sin(2 * x + 0.5) * np.exp(y) + x**2 * y


def poisson_ux(x, y):
    """du/dx of poisson_u."""
    return 2 * np.cos(2 * x + 0.5) * np.exp(y) + 2 * x * y


def poisson_uy(x, y):
    """du/dy of poisson_u."""
    return np.sin(2 * x + 0.5) * np.exp(y) + x**2


def poisson_f(x, y):
    """Source f = u_xx + u_yy of poisson_u."""
    return -3 * np.sin(2 * x + 0.5) * np.exp(y) + 2 * y


def poisson_integral():
    """Exact integral of poisson_u over the LX by LY rectangle."""
    return (0.5 * (np.cos(0.5) - np.cos(2 * LX + 0.5)) * (np.exp(LY) - 1)
            + LX**3 / 3 * LY**2 / 2)


def poisson_problem(ny):
    """The manufactured problem on 1.5*ny by ny square cells.

    Dirichlet on the left and bottom, non-zero Neumann on the right and top, so both
    boundary types are tested.
    """
    return make_problem(3 * ny // 2, ny, LX, LY, poisson_f, dict(
        left=("dirichlet", lambda y: poisson_u(0.0, y)),
        right=("neumann", lambda y: poisson_ux(LX, y)),
        bottom=("dirichlet", lambda x: poisson_u(x, 0.0)),
        top=("neumann", lambda x: poisson_uy(x, LY))))


def convdiff_phi(x):
    """Manufactured phi = 1 + sin(3x) + x^2."""
    return 1.0 + np.sin(3 * x) + x**2


def convdiff_source(x, a, alpha):
    """Source S = a phi' - alpha phi'' of convdiff_phi."""
    return a * (3 * np.cos(3 * x) + 2 * x) - alpha * (2 - 9 * np.sin(3 * x))


def convdiff_integral():
    """Exact integral of convdiff_phi over [0, 1]."""
    return 1.0 + (1 - np.cos(3.0)) / 3 + 1 / 3
