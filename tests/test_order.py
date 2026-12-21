"""Regression test: every scheme still converges at its theoretical order.

If a later edit breaks a scheme (a wrong sign, a missing boundary term),
it usually still runs and still looks plausible, but its observed order
drops. This catches that in a couple of seconds.

Run from the repo root:  python -m tests.test_order
"""

from src.advection_1d import upwind_advection, lax_wendroff_advection
from src.diffusion_1d import ftcs_step, backward_euler_step, crank_nicolson_step
from src.convergence import fitted_order
from scripts.order_of_accuracy import advection_error, diffusion_error

cases = [
    ("upwind", lambda n: advection_error(upwind_advection, n), [80, 160, 320], 1),
    ("lax_wendroff", lambda n: advection_error(lax_wendroff_advection, n), [80, 160, 320], 2),
    ("ftcs", lambda m: diffusion_error(ftcs_step, m, d=0.4), [20, 40, 80], 2),
    ("backward_euler", lambda m: diffusion_error(backward_euler_step, m, r=0.1), [40, 80, 160], 1),
    ("crank_nicolson", lambda m: diffusion_error(crank_nicolson_step, m, r=0.1), [20, 40, 80], 2),
]

failed = 0
for name, fn, grids, p_expected in cases:
    h, err = zip(*(fn(g) for g in grids))
    p, _ = fitted_order(h, err)
    ok = abs(p - p_expected) < 0.1
    failed += not ok
    print(f"{name:16s} expected {p_expected}  observed {p:.3f}  {'OK' if ok else 'FAIL'}")

assert failed == 0, f"{failed} scheme(s) not at their theoretical order"
print("all schemes at their theoretical order")
