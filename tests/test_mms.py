"""Assertions for the verification toolkit itself.

The manufactured sources are derived by hand, so they are checked against finite
differences of the manufactured solutions; the Richardson/GCI helpers are checked
on data with a known answer.

Run from the repo root:  python -m tests.test_mms
"""

import numpy as np

from src import mms
from src.convergence import asymptotic_ratio, grid_convergence, richardson

rng = np.random.default_rng(1)
x, y, h = mms.LX * rng.random(200), mms.LY * rng.random(200), 1e-4
u = mms.poisson_u
checks = {
    "poisson u_x": (u(x + h, y) - u(x - h, y)) / (2 * h) - mms.poisson_ux(x, y),
    "poisson u_y": (u(x, y + h) - u(x, y - h)) / (2 * h) - mms.poisson_uy(x, y),
    "poisson f": (u(x + h, y) + u(x - h, y) + u(x, y + h) + u(x, y - h) - 4 * u(x, y)) / h**2
                 - mms.poisson_f(x, y),
}
phi, s = mms.convdiff_phi, rng.random(200)
for a, alpha in [(1.0, 0.02), (-1.0, 0.3)]:
    fd = (a * (phi(s + h) - phi(s - h)) / (2 * h)
          - alpha * (phi(s + h) - 2 * phi(s) + phi(s - h)) / h**2)
    checks[f"convdiff source, a = {a:+.0f}"] = fd - mms.convdiff_source(s, a, alpha)
for name, diff in checks.items():
    print(f"{name:28s} max |finite difference - formula| = {np.max(np.abs(diff)):.1e}")
    assert np.max(np.abs(diff)) < 1e-6, name

# f(h) = 3 + 0.7 h^1.5 exactly: order, limit and band must be recovered
f1, f2, f3 = (3 + 0.7 * hh**1.5 for hh in (0.1, 0.2, 0.4))
g = grid_convergence(f1, f2, f3)
assert abs(g["p"] - 1.5) < 1e-10 and abs(g["f0"] - 3) < 1e-10
assert abs(g["gci21"] - 1.25 * (f1 - 3)) < 1e-10
assert abs(asymptotic_ratio(f1, f2, f3, 1.5) - 1) < 1e-10
assert abs(richardson(f1, f2, 2, 1.5) - 3) < 1e-10
# oscillating or diverging sequences must not return an estimate
assert np.isnan(grid_convergence(1.0, 1.1, 1.05)["p"])
assert np.isnan(grid_convergence(1.0, 1.2, 1.3)["p"])
print("Richardson and GCI recover a known order, limit and band")
