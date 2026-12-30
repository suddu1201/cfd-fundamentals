"""Regression test: every scheme still converges at its theoretical order.

If a later edit breaks a scheme (a wrong sign, a missing boundary term),
it usually still runs and still looks plausible, but its observed order
drops. This catches that in a couple of seconds.

Run from the repo root:  python -m tests.test_order
"""

from src.advection_1d import upwind_advection, lax_wendroff_advection
from src.diffusion_1d import ftcs_step, backward_euler_step, crank_nicolson_step
from src.convergence import fitted_order
from src.advection_diffusion_1d import A_central, A_upwind, A_hybrid
from scripts.order_of_accuracy import advection_error, diffusion_error
from scripts.advdiff_order import advdiff_error
from scripts.blasius_profile import wall_shear_error
from scripts.burgers_order import burgers_error
from scripts.poisson_laplace import laplace_error
from scripts.mms_order import mms_convdiff_error, mms_poisson_error

cases = [
    ("upwind", lambda n: advection_error(upwind_advection, n), [80, 160, 320], 1),
    ("lax_wendroff", lambda n: advection_error(lax_wendroff_advection, n), [80, 160, 320], 2),
    ("ftcs", lambda m: diffusion_error(ftcs_step, m, d=0.4), [20, 40, 80], 2),
    ("backward_euler", lambda m: diffusion_error(backward_euler_step, m, r=0.1), [40, 80, 160], 1),
    ("crank_nicolson", lambda m: diffusion_error(crank_nicolson_step, m, r=0.1), [20, 40, 80], 2),
    # steady convection-diffusion, Pe_L = 50; grids with cell Pe <= 0.3.
    # Upwind approaches order 1 slowly (0.90 at Pe = 0.3), so it uses finer grids.
    ("advdiff_central", lambda n: advdiff_error(A_central, n), [160, 320, 640], 2),
    ("advdiff_upwind", lambda n: advdiff_error(A_upwind, n), [640, 1280, 2560], 1),
    ("advdiff_hybrid", lambda n: advdiff_error(A_hybrid, n), [160, 320, 640], 2),
    # Blasius shooting: error in f''(0) against the RK4 step
    ("blasius_rk4", wall_shear_error, [96, 192, 384], 4),
    # viscous Burgers, resolved travelling shock
    ("burgers_godunov", lambda n: burgers_error("godunov", n), [200, 400, 800], 1),
    ("burgers_muscl", lambda n: burgers_error("muscl", n), [100, 200, 400], 2),
    # 2D Laplace with Dirichlet and Neumann sides
    ("poisson_5point", laplace_error, [16, 32, 64], 2),
    # manufactured solutions; a = -1 runs the other upwind branch
    ("mms_poisson", mms_poisson_error, [16, 32, 64], 2),
    ("mms_central", lambda n: mms_convdiff_error(A_central, n), [100, 200, 400], 2),
    ("mms_upwind", lambda n: mms_convdiff_error(A_upwind, n), [100, 200, 400], 1),
    ("mms_upwind_rev", lambda n: mms_convdiff_error(A_upwind, n, -1.0), [100, 200, 400], 1),
    ("mms_hybrid_rev", lambda n: mms_convdiff_error(A_hybrid, n, -1.0), [100, 200, 400], 2),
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
