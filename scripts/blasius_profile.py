"""Blasius flat-plate boundary layer by shooting, checked four ways.

  1. Shooting (hand-written RK4 + secant) for f''(0) and the thicknesses.
  2. Checks: scipy solve_bvp (a different method), Topfer's scaling (no
     iteration), the momentum-integral identity theta = 2 f''(0), and
     disp = eta - f as eta -> inf.
  3. Sensitivity to the numerical "infinity" eta_max, and to the RK4 step.

Figure: results/blasius.png
Table:  results/blasius.txt
Data:   data/blasius_profile.csv (reference profile for later validation)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

from src.blasius import (integrate_rk4, solve_shooting, thicknesses,
                         topfer_wall_shear)
from src.convergence import local_orders, fitted_order, linf_norm

# Literature value of f''(0) (Boyd, SIAM Review 50, 2008)
FPP0_REF = 0.332057336215196


def wall_shear_error(n, eta_max=12.0):
    """(step size, |f''(0) - reference|) for shooting with n RK4 steps."""
    _, Y, _ = solve_shooting(eta_max, n)
    return eta_max / n, abs(Y[0, 2] - FPP0_REF)


if __name__ == "__main__":
    lines_out = []

    def out(s=""):
        """Print a line and keep it for the results table file."""
        print(s)
        lines_out.append(s)

    # -------------------------------------------------------- 1. solution
    ETA_MAX, N = 12.0, 1200
    eta, Y, hist = solve_shooting(ETA_MAX, N)
    t = thicknesses(eta, Y)
    fpp0 = Y[0, 2]
    out(f"Shooting: eta_max = {ETA_MAX:g}, n_steps = {N}, RK4 step = {ETA_MAX / N:g}")
    out(f"  {'shot':>4s} {'guess s':>18s} {'miss at eta_max':>16s}")
    for k, (s, m) in enumerate(hist):
        out(f"  {k:4d} {s:18.14f} {m:+16.3e}")
    out(f"  min/max f' = {Y[:, 1].min():.6f} / {Y[:, 1].max():.6f}, "
        f"min/max f'' = {Y[:, 2].min():.3e} / {Y[:, 2].max():.6f}")
    out()
    out(f"  f''(0)                 = {fpp0:.12f}   (literature {FPP0_REF:.12f})")
    out(f"  delta_99               = {t['delta_99']:.6f} * sqrt(nu x / U)")
    out(f"  displacement thickness = {t['disp']:.6f} * sqrt(nu x / U)")
    out(f"  momentum thickness     = {t['mom']:.6f} * sqrt(nu x / U)")
    out(f"  shape factor H         = {t['H']:.4f}")
    out(f"  Cf * sqrt(Re_x) = 2 f''(0) = {2 * fpp0:.6f}")

    # ---------------------------------------------------------- 2. checks
    bvp = solve_bvp(lambda x, y: np.vstack([y[1], y[2], -0.5 * y[0] * y[2]]),
                    lambda a, b: np.array([a[0], a[1], b[1] - 1.0]),
                    np.linspace(0, ETA_MAX, 101),
                    np.vstack([np.linspace(0, ETA_MAX, 101), np.ones(101),
                               np.exp(-np.linspace(0, ETA_MAX, 101))]),
                    tol=1e-10, max_nodes=100000)
    assert bvp.success, bvp.message
    out("\nChecks")
    out(f"  |f''(0) - literature|          = {abs(fpp0 - FPP0_REF):.1e}")
    out(f"  |f''(0) - solve_bvp|           = {abs(fpp0 - bvp.sol(0)[2]):.1e}")
    out(f"  max |f' - f'_bvp| over profile = {linf_norm(Y[:, 1] - bvp.sol(eta)[1]):.1e}")
    out(f"  |f''(0) - Topfer scaling|      = {abs(fpp0 - topfer_wall_shear()):.1e}")
    out(f"  |theta - 2 f''(0)|             = {abs(t['mom'] - 2 * fpp0):.1e}")
    out(f"  |disp - (eta_max - f(eta_max))| = {abs(t['disp'] - (ETA_MAX - Y[-1, 0])):.1e}")

    # ----------------------------------------------------- 3. sensitivity
    out("\nEffect of the numerical infinity (RK4 step 0.01)")
    out(f"  {'eta_max':>7s} {'n_steps':>7s} {'f_pp(0)':>14s} {'error':>10s}")
    etas_max = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    err_inf = []
    for em in etas_max:
        _, Yk, _ = solve_shooting(float(em), int(100 * em))
        err_inf.append(abs(Yk[0, 2] - FPP0_REF))
        out(f"  {em:7d} {100 * em:7d} {Yk[0, 2]:14.10f} {err_inf[-1]:10.2e}")

    n_grid = [24, 48, 96, 192, 384]
    h, err_h = map(np.array, zip(*(wall_shear_error(n) for n in n_grid)))
    p_loc = local_orders(h, err_h)
    p_fit, _ = fitted_order(h[-3:], err_h[-3:])
    # eta_max = 12 matters here: at eta_max = 10 the truncation error is 1e-9
    # and hides the RK4 error on the finer steps (the fit then gives p = 2.1).
    out("\nEffect of the RK4 step (eta_max = 12)")
    out(f"  {'n_steps':>7s} {'step':>8s} {'error f_pp(0)':>13s} {'local p':>8s}")
    for i, n in enumerate(n_grid):
        pl = f"{p_loc[i-1]:8.3f}" if i else ""
        out(f"  {n:7d} {h[i]:8.5f} {err_h[i]:13.3e} {pl}")
    out(f"  fitted p (3 finest) = {p_fit:.3f}  (theory 4)")

    # ------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax = axes[0, 0]
    ax.plot(Y[:, 1], eta, "C0", lw=2, label="u/U = f'")
    ax.plot(Y[:, 2], eta, "C1", lw=2, label="f'' (shear)")
    ax.plot(0.5 * (eta * Y[:, 1] - Y[:, 0]), eta, "C2", lw=2,
            label="(v/U) sqrt(Re_x) = (eta f' - f)/2")
    ax.plot(bvp.sol(eta[::40])[1], eta[::40], "ko", ms=4, mfc="none", label="f', solve_bvp")
    for name, val in [("delta_99", t["delta_99"]), ("displacement", t["disp"]),
                      ("momentum", t["mom"])]:
        ax.axhline(val, color="grey", ls=":", lw=1)
        ax.text(1.03, val + 0.08, f"{name} = {val:.3f}", fontsize=8, ha="left")
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 8)
    ax.set_xlabel("profile value")
    ax.set_ylabel("eta = y sqrt(U / (nu x))")
    ax.set_title(f"Blasius profile, f''(0) = {fpp0:.6f}")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[0, 1]
    for k, (s, m) in enumerate(hist[:5]):
        e, Yk = integrate_rk4(s, ETA_MAX, N)
        ax.plot(e, Yk[:, 1], color=plt.cm.Blues(0.35 + 0.15 * k), lw=2,
                label=f"shot {k}: s = {s:.4f}")
    ax.axhline(1, color="k", ls="--", lw=0.8)
    ax.set_xlabel("eta")
    ax.set_ylabel("f'(eta)")
    ax.set_title("Shooting: correct f''(0) until f'(eta_max) = 1")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.semilogy(etas_max, err_inf, "o-")
    ax.set_xlabel("eta_max")
    ax.set_ylabel("|error in f''(0)|")
    ax.set_title("Domain truncation: where is 'infinity'?")

    ax = axes[1, 1]
    ax.loglog(h, err_h, "o-", label=f"RK4 shooting: p = {p_fit:.2f}")
    ax.loglog(h, 0.3 * err_h[-1] * (h / h[-1])**4, "k:", lw=0.8, label="slope 4")
    ax.set_xlabel("RK4 step in eta")
    ax.set_ylabel("|error in f''(0)|")
    ax.set_title("Step-size convergence (eta_max = 12)")
    ax.legend(fontsize=8)
    for a in axes.flat:
        a.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/blasius.png", dpi=150)

    # ---------------------------------------------------- reference profile
    np.savetxt("data/blasius_profile.csv",
               np.column_stack([eta, Y])[::10], delimiter=",", fmt="%.12e",
               header=("Blasius profile, f''' + 0.5 f f'' = 0, eta = y*sqrt(U/(nu*x))\n"
                       f"RK4 shooting, step {ETA_MAX / N:g}, eta_max {ETA_MAX:g}; "
                       "generated by scripts/blasius_profile.py\n"
                       "eta,f,u/U = f',f''"))
    with open("results/blasius.txt", "w") as f:
        f.write("\n".join(lines_out) + "\n")
