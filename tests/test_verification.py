"""Sanity checks for the convergence helpers in src/convergence.py.

Prints values to inspect; nothing is asserted.
Run from the repo root:  python -m tests.test_verification
"""

import numpy as np

from src.convergence import linf_norm, l2_norm, local_orders, fitted_order

# Errors that drop by 4x each time h halves: exact second order.
h = [0.1, 0.05, 0.025]
err = [1e-2, 2.5e-3, 6.25e-4]
print("local orders  (expect [2. 2.]):", local_orders(h, err))
p, K = fitted_order(h, err)
print(f"fitted order  (expect 2, K=1): p={p:.6f}  K={K:.6f}")

# Max-norm error of a numerical vs reference solution.
u_num, u_ref = np.array([1, 2, 3]), np.array([1, 2.5, 3])
print("linf error    (expect 0.5):", linf_norm(u_num - u_ref))
print("l2 error      (expect 0.5, dx=1):", l2_norm(u_num - u_ref, dx=1.0))
