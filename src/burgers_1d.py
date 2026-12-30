"""1D viscous Burgers equation  u_t + u u_x = nu u_xx, cell-centred grid.

Solved in conservation form  u_t + (u^2/2 - nu u_x)_x = 0  with a finite-volume
update: each cell changes only by the flux through its two faces, so the flux
leaving one cell enters the next and sum(u)*dx changes only through the ends.
That property is what makes a captured shock travel at the right speed.

Schemes for the convective face flux:
    godunov : piecewise-constant cells, first order, monotone
    muscl   : piecewise-linear cells with the van Leer limiter, second order
              in smooth regions, no new extrema at shocks
A non-conservative upwind scheme is included as a counter-example only.

Time stepping is SSP-RK2 (Heun). Two boundary types: "periodic", or "fixed",
where the cells outside the domain keep the initial end values.
"""

import numpy as np

SCHEMES = ("godunov", "muscl", "nonconservative")


def _with_ghosts(u, bc, ends):
    """Copy of u with two ghost cells on each side."""
    if bc == "periodic":
        return np.concatenate([u[-2:], u, u[:2]])
    return np.concatenate([[ends[0]] * 2, u, [ends[1]] * 2])


def godunov_flux(uL, uR):
    """Exact Riemann (Godunov) flux of f(u) = u^2/2 for face states uL, uR.

    Picks the upwind side; for a rarefaction through u = 0 it returns 0,
    so no entropy-violating expansion shock can form.
    """
    return np.maximum(0.5 * np.maximum(uL, 0.0)**2, 0.5 * np.minimum(uR, 0.0)**2)


def van_leer_slope(dm, dp):
    """Van Leer limited slope from backward and forward differences.

    Harmonic mean 2*dm*dp/(dm + dp) if both have the same sign, else 0.
    """
    prod = dm * dp
    ok = prod > 0.0
    s = np.zeros_like(prod)
    s[ok] = 2.0 * prod[ok] / (dm[ok] + dp[ok])
    return s


def rhs(u, dx, nu, scheme, bc, ends):
    """Semi-discrete du/dt for one of SCHEMES (diffusion is always central)."""
    g = _with_ghosts(u, bc, ends)                 # g[2:-2] are the real cells
    diffusive = nu * np.diff(g[1:-1]) / dx        # nu*u_x at the n+1 faces
    if scheme == "nonconservative":
        # u*u_x with a one-sided difference: right for smooth u, wrong at shocks
        back = (g[2:-2] - g[1:-3]) / dx
        fwd = (g[3:-1] - g[2:-2]) / dx
        conv = np.maximum(u, 0.0) * back + np.minimum(u, 0.0) * fwd
        return -conv + np.diff(diffusive) / dx
    if scheme == "godunov":
        uL, uR = g[1:-2], g[2:-1]
    elif scheme == "muscl":
        d = np.diff(g)
        s = van_leer_slope(d[:-1], d[1:])         # slopes of cells g[1:-1]
        uL = g[1:-2] + 0.5 * s[:-1]
        uR = g[2:-1] - 0.5 * s[1:]
    else:
        raise ValueError(f"unknown scheme {scheme!r}, use one of {SCHEMES}")
    return -np.diff(godunov_flux(uL, uR) - diffusive) / dx


def solve_burgers(u0, dx, nu, times, scheme="muscl", bc="periodic", cfl=0.4):
    """Advance u0 and return the solution at the requested times.

    u0    : cell values at t = 0 (not modified)
    nu    : viscosity, may be 0 (inviscid)
    times : increasing output times, hit exactly
    cfl   : dt = cfl / (max|u|/dx + 2*nu/dx^2), the combined convective and
            diffusive limit (explicit scheme)
    Returns (list of solutions, total number of time steps).
    """
    u, t, n_steps = np.array(u0, float), 0.0, 0
    ends = (u[0], u[-1])
    snaps = []
    for t_out in times:
        while t < t_out - 1e-14:
            dt = cfl / (np.max(np.abs(u)) / dx + 2.0 * nu / dx**2)
            dt = min(dt, t_out - t)
            k1 = rhs(u, dx, nu, scheme, bc, ends)
            k2 = rhs(u + dt * k1, dx, nu, scheme, bc, ends)
            u = u + 0.5 * dt * (k1 + k2)
            t += dt
            n_steps += 1
        snaps.append(u.copy())
    return snaps, n_steps


def travelling_shock(x, t, nu, uL, uR, x0):
    """Exact viscous shock joining uL (left) to uR < uL (right).

    A tanh profile that keeps its shape and moves at the Rankine-Hugoniot
    speed s = (uL + uR)/2; x0 is its centre at t = 0.
    """
    s, du = 0.5 * (uL + uR), uL - uR
    return s - 0.5 * du * np.tanh(du * (x - x0 - s * t) / (4.0 * nu))


def shock_thickness(nu, uL, uR):
    """Maximum-slope thickness (uL - uR)/max|u_x| = 8*nu/(uL - uR) of that shock."""
    return 8.0 * nu / (uL - uR)


def cole_hopf_sine(x, t, nu, mean=0.5, amp=1.0, n_quad=4001):
    """Exact solution for u(x, 0) = mean + amp*sin(2*pi*x), from Cole-Hopf.

    u is the average of u0(y) weighted by exp(-G/(2 nu)),
    G(y) = integral_0^y u0 + (x - y)^2/(2t). The smallest G is subtracted
    before the exponential, so small nu does not underflow. t > 0, nu > 0.
    """
    x = np.atleast_1d(x)
    w = 10.0 * np.sqrt(2.0 * nu * t)
    s = np.linspace(-(mean + amp) * t - w, (amp - mean) * t + w, n_quad)
    y = x[:, None] + s[None, :]
    u0 = mean + amp * np.sin(2 * np.pi * y)
    G = mean * y + amp * (1 - np.cos(2 * np.pi * y)) / (2 * np.pi) + s**2 / (2 * t)
    W = np.exp(-(G - G.min(axis=1, keepdims=True)) / (2 * nu))
    return np.sum(u0 * W, axis=1) / np.sum(W, axis=1)


def crossing(x, u, level):
    """Position where a decreasing profile first falls through `level` (linear interpolation)."""
    i = np.argmax((u[:-1] >= level) & (u[1:] < level))
    return x[i] + (u[i] - level) / (u[i] - u[i + 1]) * (x[i + 1] - x[i])
