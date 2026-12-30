"""Blasius boundary layer:  f''' + 0.5 f f'' = 0,  f(0) = f'(0) = 0,  f'(inf) = 1.

Similarity form of the laminar flat-plate boundary layer, with
eta = y*sqrt(U/(nu*x)), u/U = f'(eta) and wall shear ~ f''(0).

It is a boundary-value problem: two conditions at the wall, one at infinity.
Shooting turns it into an initial-value problem. Guess s = f''(0), integrate
outwards with RK4, and correct s until f'(eta_max) = 1. "Infinity" is replaced
by a finite eta_max, which has to be checked like any other numerical parameter.
"""

import numpy as np


def blasius_rhs(y):
    """Right-hand side of the first-order system y = (f, f', f'')."""
    return np.array([y[1], y[2], -0.5 * y[0] * y[2]])


def integrate_rk4(s, eta_max, n):
    """March (f, f', f'') from the wall with f''(0) = s using classical RK4.

    n : number of steps of size eta_max/n
    Returns (eta, Y) with Y of shape (n+1, 3). Fourth-order accurate.
    """
    h = eta_max / n
    Y = np.empty((n + 1, 3))
    Y[0] = 0.0, 0.0, s
    for i in range(n):
        y = Y[i]
        k1 = blasius_rhs(y)
        k2 = blasius_rhs(y + 0.5 * h * k1)
        k3 = blasius_rhs(y + 0.5 * h * k2)
        k4 = blasius_rhs(y + h * k3)
        Y[i + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.linspace(0.0, eta_max, n + 1), Y


def solve_shooting(eta_max=12.0, n=1200, s0=0.1, s1=1.0, tol=1e-13, max_iter=50):
    """Solve the Blasius problem by shooting with a secant iteration on f''(0).

    s0, s1 : two starting guesses for f''(0)
    tol    : stop when |f'(eta_max) - 1| < tol
    Returns (eta, Y, history), where history lists (s, f'(eta_max) - 1) for
    every shot. Raises RuntimeError if the iteration does not converge.
    """
    history = []

    def miss(s):
        eta, Y = integrate_rk4(s, eta_max, n)
        history.append((s, Y[-1, 1] - 1.0))
        return eta, Y, history[-1][1]

    _, _, m0 = miss(s0)
    eta, Y, m1 = miss(s1)
    for _ in range(max_iter):
        if abs(m1) < tol:
            return eta, Y, history
        s0, s1, m0 = s1, s1 - m1 * (s1 - s0) / (m1 - m0), m1
        eta, Y, m1 = miss(s1)
    raise RuntimeError(f"shooting did not converge: miss = {m1:.2e}")


def topfer_wall_shear(eta_max=12.0, n=1200):
    """f''(0) from Topfer's scaling argument: one integration, no iteration.

    If F solves the ODE, so does k*F(k*eta). Integrate once with F''(0) = 1
    and read off F'(inf); rescaling to f'(inf) = 1 gives
    f''(0) = F'(inf)**(-3/2). An independent check on the shooting result.
    """
    _, Y = integrate_rk4(1.0, eta_max, n)
    return Y[-1, 1] ** -1.5


def simpson(y, h):
    """Composite Simpson integral of samples y with spacing h (odd length)."""
    assert len(y) % 2 == 1, "Simpson needs an even number of intervals"
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]) + y[-1])


def thicknesses(eta, Y):
    """Boundary-layer thicknesses in units of sqrt(nu*x/U).

    delta_99 : eta where u/U = 0.99 (one Newton correction from the nearest node)
    disp     : displacement thickness, integral of (1 - f')
    mom      : momentum thickness,     integral of f'(1 - f')
    Returns a dict that also holds the shape factor H = disp/mom.
    """
    h = eta[1] - eta[0]
    fp = Y[:, 1]
    i = np.argmin(np.abs(fp - 0.99))
    # solve f'(eta_i) + f''*d + f'''*d^2/2 = 0.99 for the offset d
    f, u, du = Y[i]
    ddu = -0.5 * f * du
    d = (0.99 - u) / du
    d = (0.99 - u - 0.5 * ddu * d**2) / du
    disp = simpson(1.0 - fp, h)
    mom = simpson(fp * (1.0 - fp), h)
    return dict(delta_99=eta[i] + d, disp=disp, mom=mom, H=disp / mom)
