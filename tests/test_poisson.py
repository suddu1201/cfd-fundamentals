"""Assertions for the 2D Poisson solver: iterative = direct, rates = theory.

Run from the repo root:  python -m tests.test_poisson
"""

import itertools

import numpy as np

from src.poisson_2d import (SIDES, make_problem, solve, solve_direct, jacobi_sweep,
                            gauss_seidel_sweep, red_black_sweep, jacobi_spectral_radius,
                            sor, optimal_omega)

SWEEPS = {"jacobi": jacobi_sweep, "gauss_seidel": gauss_seidel_sweep,
          "red_black": red_black_sweep}


def problem(kinds):
    """Small problem with dx != dy, a source and non-zero data on every side."""
    vals = [lambda s: 1 + s, lambda s: np.cos(s), lambda s: s**2, lambda s: 0.5 - s]
    return make_problem(8, 7, 1.5, 1.0, lambda X, Y: np.exp(X) * (1 + Y),
                        {s: (k, v) for s, k, v in zip(SIDES, kinds, vals)})


# every combination of Dirichlet/Neumann sides except pure Neumann
worst, count = 0.0, 0
for kinds in itertools.product(["dirichlet", "neumann"], repeat=4):
    if "dirichlet" not in kinds:
        continue
    p = problem(kinds)
    ref = solve_direct(p)
    for name, sweep in SWEEPS.items():
        u, hist = solve(p, sweep, tol=1e-11)
        err = np.max(np.abs(u - ref))
        worst, count = max(worst, err), count + 1
        assert err < 1e-8, f"{name} {kinds}: |iterative - direct| = {err:.1e}"
        rho = jacobi_spectral_radius(p) ** (1 if name == "jacobi" else 2)
        rate = (hist[-1][1] / hist[-11][1]) ** 0.1
        assert abs(rate - rho) < 5e-3, f"{name} {kinds}: rate {rate:.4f}, theory {rho:.4f}"
    # SOR at Young's optimal omega: same answer, fewer iterations than Gauss-Seidel
    n_gs = hist[-1][0]
    u, hist = solve(p, sor(optimal_omega(p)), tol=1e-11)
    err, count = np.max(np.abs(u - ref)), count + 1
    worst = max(worst, err)
    assert err < 1e-8, f"sor {kinds}: |iterative - direct| = {err:.1e}"
    assert hist[-1][0] < n_gs, f"sor {kinds}: {hist[-1][0]} iterations, Gauss-Seidel {n_gs}"
print(f"iterative = direct and rate = theory in {count} cases, worst difference {worst:.1e}")

try:
    problem(["neumann"] * 4)
except ValueError as e:
    print("pure Neumann rejected:", e)
else:
    raise AssertionError("pure Neumann problem was accepted")
