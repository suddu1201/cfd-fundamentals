"""Which errors survive Jacobi and Gauss-Seidel?

Unit square, u = 0 on every side, f = 0, N = 64. The exact answer is u = 0, so the
iterate IS the error and can be plotted directly.

  1. Start from random noise (every wavelength present) and watch the error field.
  2. Start from single modes sin(p pi x) sin(p pi y) and count the iterations
     needed to shrink each by 10x. Theory for Jacobi: factor cos(p pi/N) per
     iteration, slow for smooth modes (p near 1) and, less obviously,
     also for the checkerboard mode (p near N).

Figures: results/poisson_error_fields.png, results/poisson_error_modes.png
Table:   results/poisson_error_modes.txt
"""

import numpy as np
import matplotlib.pyplot as plt

from src.poisson_2d import make_problem, initial_padded, jacobi_sweep, gauss_seidel_sweep

N = 64
ZERO = {s: ("dirichlet", 0.0) for s in ("left", "right", "bottom", "top")}
prob = make_problem(N, N, 1.0, 1.0, 0.0, ZERO)
X, Y = np.meshgrid(prob.x, prob.y, indexing="ij")
METHODS = [("Jacobi", jacobi_sweep, "C0"), ("Gauss-Seidel", gauss_seidel_sweep, "C1")]
lines_out = []


def out(s=""):
    """Print a line and keep it for the results table file."""
    print(s)
    lines_out.append(s)


def smooth_share(e):
    """Fraction of the error energy in modes with both wavenumbers <= N/8."""
    S = np.sin(np.pi * np.outer(np.arange(1, N), np.arange(1, N)) / N)
    c2 = (S @ e[1:-1, 1:-1] @ S)**2
    return c2[:N // 8, :N // 8].sum() / c2.sum()


# ------------------------------------------------------- 1. error fields
shots = [0, 5, 50, 300, 1000]
noise = np.random.default_rng(0).uniform(-1, 1, X.shape)
out(f"Random initial error, N = {N}")
out(f"  {'method':13s} {'iter':>5s} {'min e':>10s} {'max e':>10s} {'rms e':>10s} {'smooth share':>12s}")
fig, axes = plt.subplots(2, len(shots), figsize=(17, 8), layout="constrained")
for row, (name, sweep, _) in zip(axes, METHODS):
    P, k = initial_padded(prob, noise), 0
    for ax, target in zip(row, shots):
        while k < target:
            sweep(P, prob)
            k += 1
        e = P[1:-1, 1:-1]
        m = np.max(np.abs(e))
        share = smooth_share(e)
        out(f"  {name:13s} {k:5d} {e.min():10.2e} {e.max():10.2e} "
            f"{np.sqrt(np.mean(e**2)):10.2e} {share:12.3f}")
        ax.imshow(e.T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-m, vmax=m,
                  interpolation="nearest")
        ax.set_title(f"{name}, {k} iterations\nmax|e| = {m:.1e}, smooth {100 * share:.0f}%",
                     fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle("Error field (colour scale renormalised in each panel): Gauss-Seidel "
             "leaves only smooth error; Jacobi also keeps the checkerboard")
plt.savefig("results/poisson_error_fields.png", dpi=150)

# ------------------------------------------------------- 2. single modes
modes = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 60, 62, 63]
counts = {name: [] for name, _, _ in METHODS}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
for name, sweep, col in METHODS:
    for mode in modes:
        P = initial_padded(prob, np.sin(mode * np.pi * X) * np.sin(mode * np.pi * Y))
        norms = [np.linalg.norm(P[1:-1, 1:-1])]
        while norms[-1] > 0.1 * norms[0]:
            sweep(P, prob)
            norms.append(np.linalg.norm(P[1:-1, 1:-1]))
        counts[name].append(len(norms) - 1)
        if mode in (1, 4, 16):
            a1.semilogy(np.array(norms) / norms[0], color=col, lw=2,
                        ls={1: "-", 4: "--", 16: ":"}[mode], label=f"{name}, p = {mode}")
out("\nIterations to shrink the mode sin(p pi x) sin(p pi y) by 10x")
out(f"  {'p':>3s} {'Jacobi':>7s} {'theory':>7s} {'Gauss-Seidel':>13s}")
theory = []
for i, mode in enumerate(modes):
    f = abs(np.cos(mode * np.pi / N))
    theory.append(1.0 if f < 0.1 else np.log(0.1) / np.log(f))
    out(f"  {mode:3d} {counts['Jacobi'][i]:7d} {theory[-1]:7.1f} {counts['Gauss-Seidel'][i]:13d}")
a1.set_xscale("symlog", linthresh=1)
a1.set_xlim(0, 3000)
a1.set_xlabel("iteration")
a1.set_ylabel("error norm / initial")
a1.set_title("Decay of single modes")
a2.semilogy(modes, theory, "k-", lw=1, label="Jacobi theory, ln 10 / -ln|cos(p pi/N)|")
for name, _, col in METHODS:
    a2.semilogy(modes, counts[name], "o", color=col, label=name)
a2.set_xlabel("mode number p (1 = smoothest, 63 = checkerboard)")
a2.set_ylabel("iterations to shrink 10x")
a2.set_title(f"Gauss-Seidel is slow only for smooth modes, Jacobi at both ends (N = {N})")
for a in (a1, a2):
    a.grid(True, which="both", alpha=0.3)
    a.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/poisson_error_modes.png", dpi=150)
with open("results/poisson_error_modes.txt", "w") as f:
    f.write("\n".join(lines_out) + "\n")
