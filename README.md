# CFD Fundamentals: Solvers from Scratch

Finite-difference solvers for the 1D linear advection, heat and steady convection–diffusion equations, the Blasius boundary layer, Burgers' equation and the 2D Poisson equation, written from scratch in Python/NumPy. Each solver is verified against exact or reference solutions, and its stability limits are tested by experiment rather than only derived on paper.

![Observed order of accuracy for every scheme](results/order_of_accuracy.png)

*Grid-refinement study: L2 error against grid spacing on log–log axes. The slope is the observed order of accuracy, and every scheme lands on its theoretical value (upwind 0.98, Lax–Wendroff 2.00, FTCS 2.00, backward Euler 1.01, Crank–Nicolson 2.00). For backward Euler and Crank–Nicolson the time step is refined in proportion to Δx, so their time error shows in the slope instead of hiding behind the spatial error.*

---

## What's in here

| Equation | Schemes | Topics studied |
|---|---|---|
| Linear advection `u_t + c u_x = 0` (periodic) | First-order upwind, central (FTCS), Lax–Wendroff | CFL limit, numerical diffusion vs dispersion, measured numerical viscosity |
| Heat equation `u_t = α u_xx` (Dirichlet) | Explicit FTCS, backward Euler, Crank–Nicolson | Stability limit d ≤ 0.5, implicit unconditional stability, accuracy vs time step |
| Steady convection–diffusion `a φ' = α φ''`, φ(0) = 0, φ(1) = 1 | Central, first-order upwind, hybrid (Spalding) | Cell Péclet number, onset of wiggles at Pe = 2, accuracy cost of upwinding |
| Blasius boundary layer `f''' + ½ f f'' = 0` | RK4 shooting with secant iteration | Wall shear, boundary-layer thicknesses, choice of numerical infinity |
| Viscous Burgers `u_t + u u_x = ν u_xx` | Conservative finite volume: Godunov, MUSCL (van Leer) with SSP-RK2 | Shock formation, shock thickness, Rankine–Hugoniot speed, why conservation form matters |
| 2D Poisson / Laplace `u_xx + u_yy = f` (Dirichlet + Neumann) | 5-point stencil; Jacobi, Gauss–Seidel (row-by-row and red-black), SOR | Convergence rate, optimal ω, iteration count vs grid size, which error modes survive, iteration vs discretisation error |

The implicit schemes solve a tridiagonal system at every step with a hand-written **Thomas algorithm** (O(n)), verified against `numpy.linalg.solve`.

---

## Key results

The solvers are checked with manufactured solutions, Richardson extrapolation and the grid convergence index. The full account is in the [verification report](docs/verification_report.md).

**Order of accuracy** (`scripts/order_of_accuracy.py`, full table in `results/order_of_accuracy.txt`)

| Case | Theory | Observed |
|---|---|---|
| Upwind, sine wave, C = 0.5 | 1 | 0.98 |
| Lax–Wendroff, sine wave, C = 0.5 | 2 | 2.00 |
| FTCS heat, d = 0.4 | 2 | 2.00 |
| Backward Euler heat, Δt = 0.1Δx | 1 | 1.01 |
| Crank–Nicolson heat, Δt = 0.1Δx | 2 | 2.00 |
| FTCS heat, d = 1/6 | 2 | **4.00** |
| Lax–Wendroff, square wave | 2 | **0.31** |
| Upwind, square wave | 1 | **0.25** |
| Crank–Nicolson, top hat, Δt = 0.1Δx | 2 | **1.22** (local order falls to 0.88) |
| Crank–Nicolson + Rannacher start-up, top hat | 2 | 2.00 |

![When the observed order is not the theoretical one](results/order_hunt.png)

The bold rows are where observed and theoretical order disagree, and each has a cause:
- **FTCS at d = 1/6 is fourth order.** The leading time and space truncation errors have opposite signs and cancel exactly at this diffusion number.
- **Discontinuities cap the order for every scheme.** In the L2 norm, first-order upwind drops to 1/4 and Lax–Wendroff to 1/3. The theoretical order assumes a smooth solution; at a jump the Taylor expansion behind it does not exist.
- **Crank–Nicolson on rough data loses its order once d is large.** With Δt ∝ Δx the diffusion number grows as the grid is refined (d = 64 on the finest grid). CN's amplification factor for grid-scale modes tends to −1, so the high-frequency content of the top hat is never damped and the error stalls. Starting with four backward-Euler half-steps (Rannacher start-up) removes those modes and restores second order.

A regression test (`tests/test_order.py`) re-measures the order of every scheme and fails if any drifts by more than 0.1.

**Cell Péclet number** (`scripts/peclet_study.py`, `scripts/advdiff_order.py`; tables in `results/peclet_study.txt`, `results/advdiff_order.txt`)

![Oscillation onset vs cell Péclet number](results/peclet_onset.png)

*Steady convection–diffusion on N = 20 intervals, cell Péclet number Pe = aΔx/α swept from 0.2 to 10. Central differencing is monotone up to Pe = 1.98 and oscillates from Pe = 2.02, with a wiggle at every other node. Its undershoot matches the closed-form difference solution φᵢ = (rⁱ − 1)/(rᴺ − 1), r = (1 + Pe/2)/(1 − Pe/2), to 3 × 10⁻¹⁶. Upwind and hybrid never leave [0, 1].*

- The threshold is exactly Pe = 2. Above it r < 0 and the east coefficient a_E = D(1 − Pe/2) is negative, so a node is no longer a weighted average of its neighbours.
- Undershoot of central at N = 20: −0.024 at Pe = 2.1, −0.33 at Pe = 4, −0.67 at Pe = 10.
- The Thomas solver agrees with `numpy.linalg.solve` to 6 × 10⁻¹⁶ even where the central matrix is no longer diagonally dominant.

![Scheme comparison across Pe](results/peclet_schemes.png)

| Scheme, Pe_L = 50 | Theory | Observed (L2, Pe ≤ 1 grids) | Observed (L∞) |
|---|---|---|---|
| Central | 2 | 2.01 | 2.00 |
| First-order upwind | 1 | 0.96 (local order 0.99 at Pe = 0.02) | 0.94 |
| Hybrid | 2 | 2.01 | 2.00 |

![Observed order for convection-diffusion schemes](results/advdiff_order.png)

- **What upwind costs.** At equal grid, upwind's L2 error is 8× central's at Pe = 0.63 and 305× at Pe = 0.02. The gap doubles with every refinement because the orders differ by one. Upwind approaches order 1 only slowly (local order 0.80 → 0.99), because its numerical diffusion aΔx/2 is not small next to α until Pe ≪ 1.
- **Hybrid is central wherever Pe ≤ 2**, so its fine-grid error and order are identical to central's. On coarse grids it switches off diffusion and gives φ = 0 up to the last interior node. Its nodal error there is small (2 × 10⁻³ at Pe = 5) only because the exact solution is ≈ e^(−Pe) at those nodes; the whole boundary layer falls between two nodes. That error is not convergent: going from N = 10 to N = 20 the error *grows* (local order −3.1).

**Blasius boundary layer** (`scripts/blasius_profile.py`, table in `results/blasius.txt`)

![Blasius profile, shooting iterations and convergence](results/blasius.png)

*Laminar flat-plate boundary layer, solved by shooting on the unknown wall shear f''(0) (RK4, step 0.01, eta_max = 12). It converges in 8 shots from the starting guesses 0.1 and 1.0.*

| Quantity (lengths in √(νx/U)) | Computed | Check |
|---|---|---|
| f''(0) | 0.332057336 | literature 0.332057336 (difference 1 × 10⁻¹²) |
| δ₉₉ | 4.910 | |
| Displacement thickness δ* | 1.7208 | equals η − f(η) as η → ∞, to 3 × 10⁻¹¹ |
| Momentum thickness θ | 0.6641 | equals 2f''(0), to 1 × 10⁻¹¹ |
| Shape factor H = δ*/θ | 2.591 | |

- **Independent checks:** `scipy.solve_bvp` gives the same profile to 5 × 10⁻¹², and Töpfer's scaling argument (one integration, no iteration) gives the same f''(0) to 3 × 10⁻¹².
- **"Infinity" is a numerical parameter.** Cutting the domain at η = 5, right at the edge of the layer, overestimates the wall shear by 1.2%; at η = 10 the error is 10⁻⁹. With eta_max = 10 the RK4 convergence study appears to give order 2.1, because that truncation error hides the step-size error. At eta_max = 12 it gives 3.93 (theory 4).
- The profile is stored in `data/blasius_profile.csv` (η, f, f', f'') as a reference for validating later solvers.

**Burgers' equation** (`scripts/burgers_steepening.py`, `scripts/burgers_shock_speed.py`, `scripts/burgers_order.py`)

![A sine wave steepening into a shock](results/burgers_steepening.png)

*u(x,0) = 0.5 + sin(2πx), ν = 0.002, N = 800. Faster fluid catches slower fluid, and the wave turns into a shock around the inviscid breaking time t = 1/(2π). The max error against the exact Cole–Hopf solution stays below 0.8%, and total momentum is conserved to 10⁻¹⁶.*

![Shock thickness against viscosity](results/burgers_viscosity.png)

- **Viscosity sets the shock width until the grid does.** The exact thickness is 8ν/(u_L − u_R). MUSCL is within 1% of it with 8 cells across the shock and 6% with 4 cells. For a shock thinner than one cell the thickness stays near 1.6–1.8 cells however small ν is: a captured shock, not a resolved one. Godunov's numerical viscosity makes it thicker still.

![Shock speed: conservative vs non-conservative](results/burgers_shock_speed.png)

- **Shock speed.** For four (u_L, u_R) pairs at ν = 0.005 the measured speed matches Rankine–Hugoniot, s = (u_L + u_R)/2, to 1.2 × 10⁻⁵ or better (2.2 × 10⁻⁴ at ν = 0).
- **Why conservation form matters.** Upwinding `u u_x` directly gives a clean, monotone shock that moves at 0.557 instead of 0.700, a 20% error that does not shrink from N = 200 to 1600. With u_R = 0 that shock does not move at all.
- Observed order on a resolved viscous shock: Godunov 0.97 (theory 1), MUSCL 2.05 (theory 2).

**2D Poisson: Jacobi and Gauss–Seidel** (`scripts/poisson_laplace.py`, `scripts/poisson_error_modes.py`)

![Error field over iterations](results/poisson_error_fields.png)

*Error field on a 64 × 64 grid, starting from random noise. Gauss–Seidel removes everything rough within about 50 iterations; what is left is a smooth, domain-sized error that decays very slowly. Undamped Jacobi keeps that smooth error and also a checkerboard.*

![Cost of each error mode](results/poisson_error_modes.png)

- **Low-frequency error is the bottleneck.** Shrinking the smoothest mode by 10× takes 1911 Jacobi or 956 Gauss–Seidel iterations; the mode with p = 16 half-waves takes 7 or 6. The Jacobi counts follow the theoretical factor cos(pπ/N).
- **Jacobi is not a smoother unless it is damped:** the checkerboard mode (p = 63) is exactly as slow as the smoothest one. Gauss–Seidel removes it in 3 iterations.

![Laplace solution, error histories and order](results/poisson_laplace.png)

- Heated plate with one insulated side (48 × 32 cells): Jacobi needs 5492 iterations and Gauss–Seidel 2754 for a 10⁻⁸ residual reduction. Measured factors 0.99732 and 0.99466 equal the theoretical ρ_J and ρ_J².
- **Small changes per iteration do not mean converged.** Jacobi's change per iteration first drops below 10⁻⁴ while the iteration error is still 3.7 × 10⁻², about 370 times larger.
- The stencil with ghost-node Neumann boundaries is second order (observed 2.01). Iterating below the discretisation error (10⁻⁵ here) gains nothing.
- `tests/test_poisson.py` checks every sweep against a sparse direct solve for all 15 Dirichlet/Neumann combinations.

**SOR and iteration scaling** (`scripts/poisson_sor.py`, table in `results/poisson_sor.txt`)

![Optimal omega and iteration scaling](results/poisson_sor.png)

- **Optimal ω matches theory.** Minimising the spectral radius of the actual SOR iteration matrix at N = 16 gives ω = 1.67351; Young's formula 2/(1 + √(1 − ρ_J²)) gives 1.67351.
- Counting iterations to a finite tolerance favours a slightly larger ω (1.8322 against 1.8215 at N = 32). The spectral radius only describes the limit of many iterations, and exactly at the optimum the slowest error decays like kρᵏ rather than ρᵏ. The optimum is lopsided: ω too small costs far more than ω too large by the same amount.

| N | Jacobi | Gauss–Seidel | SOR at theoretical ω |
|---|---|---|---|
| 32 | 2825 | 1449 | 100 |
| 64 | 11302 | 5795 | 208 |
| 128 | 45193 | 23172 | 430 |
| Scaling | N^2.00 | N^2.00 | N^1.05 |

- **Why N².** The slowest mode shrinks by cos(π/N) ≈ 1 − π²/(2N²) per iteration, so the count grows like N². With N² unknowns the total work is about N⁴ for Jacobi and Gauss–Seidel and N³ for SOR.
- **Why this motivates multigrid.** Gauss–Seidel removes error that is rough *on its grid* in a few sweeps, but smooth error barely moves. "Smooth" is relative to the grid, though: a mode with 4 half-waves needs about 238 sweeps for a 10× reduction at N = 128, 59 at N = 64, 15 at N = 32 and 3 at N = 16. So smooth on the fine grid, pass the remaining error to a coarser grid where it looks rough and sweeps are cheap, and repeat. Each scale is removed on the grid where that is easy, the number of cycles no longer depends on N, and total work is proportional to the number of unknowns.

**Verification toolkit** (`scripts/mms_order.py`, `scripts/grid_convergence.py`; [report](docs/verification_report.md))

![Manufactured-solution orders and seeded faults](results/mms_order.png)

- **Manufactured solutions:** 2D Poisson with Dirichlet and non-zero Neumann sides converges at order 2.03 (L2) and 2.00 (max norm). Convection–diffusion with a source gives 2.00 (central, hybrid) and 1.00 (upwind) for flow in both directions.
- **Seeded faults are caught by the order, not by the size of the error.** Evaluating the Neumann flux half a cell off drops the order to 0.91, although on the coarsest grid that run has a *smaller* error than the correct code. A 1% source error, or stopping the iterations at a residual of 10⁻³, stops convergence altogether.

![Richardson extrapolation and GCI](results/grid_convergence.png)

- **Richardson and GCI:** the GCI band contains the true error in all 18 manufactured cases, and extrapolation cuts the error in u at the centre from 3.2 × 10⁻⁶ to 2.6 × 10⁻⁹.
- **Blind test, laminar flow in a square duct:** predicted flow rate 0.035116 ± 0.000035, series solution 0.035144.
- **It needs resolved grids.** With a boundary layer thinner than a cell, coarse grids give no estimate at all or a useless one (observed order 0.002).

**Advection**
- Upwind is exact at C = 1. Its numerical diffusion D = (cΔx/2)(1 − C) was measured from the variance growth of a Gaussian and matches the analytical value.
- Lax–Wendroff is second order but dispersive: the square wave develops over/undershoots (min < 0, max > 1). Upwind stays monotone.
- Central differencing (FTCS) is unconditionally unstable for advection.
- Upwind past the CFL limit (C = 1.05) blows up as a grid-scale sawtooth that stays at the square-wave edges and is carried along with them.

![Implicit vs explicit time stepping for the heat equation](results/implicit_runB.png)

*Heat equation with a top-hat initial condition at t = 0.04, d = 0.4, 5 and 50. At d = 50 both implicit schemes stay bounded, but Crank–Nicolson oscillates and goes negative while backward Euler stays smooth. Stable is not the same as accurate.*

**Diffusion**
- Max error against the exact solution `e^(−π²t) sin(πx)` (N = 51, d = 0.4, t = 0.1): FTCS 1.7 × 10⁻⁴, backward Euler 4.1 × 10⁻⁴, Crank–Nicolson 1.2 × 10⁻⁴.
- Stability limit confirmed by experiment: at d = 0.49 the solution decays smoothly. At d = 0.51 a 2Δx sawtooth grows by a factor of ≈1.04 per step and reaches ~5 × 10⁶ after 500 steps.
- Implicit schemes at t = 0.04, compared with a fine-Δt reference:

| d | Steps | Backward Euler error | Crank–Nicolson error | CN min(u) |
|---|---|---|---|---|
| 0.4 | 250 | 3.9 × 10⁻⁴ | 7.7 × 10⁻⁵ | 0.000 |
| 5 | 20 | 4.1 × 10⁻³ | 2.3 × 10⁻³ | 0.000 |
| 50 | 2 | 5.0 × 10⁻² | 4.2 × 10⁻¹ | −0.188 |

  CN is more accurate at moderate d. At large d its grid-scale amplification factor approaches −1, so sharp data oscillates instead of being damped. Backward Euler's factor approaches 0 (L-stable).

---

## Repository layout

```
cfd-fundamentals/
├── src/                     # reusable solver code
│   ├── advection_1d.py      # upwind, central, Lax–Wendroff; test profiles; exact solution
│   ├── diffusion_1d.py      # FTCS, backward Euler, Crank–Nicolson steps; solve(); Rannacher start-up
│   ├── advection_diffusion_1d.py  # steady convection–diffusion: central, upwind, hybrid; exact solution
│   ├── blasius.py           # Blasius boundary layer: RK4 shooting, thicknesses
│   ├── burgers_1d.py        # viscous Burgers: Godunov, MUSCL; Cole–Hopf and travelling-shock solutions
│   ├── poisson_2d.py        # 2D Poisson: 5-point stencil, Dirichlet/Neumann, Jacobi, Gauss–Seidel, SOR
│   ├── mms.py               # manufactured solutions and their sources
│   ├── convergence.py       # error norms, observed order, Richardson extrapolation, GCI
│   └── linalg.py            # Thomas algorithm (tridiagonal solver)
├── scripts/                 # one script per experiment, each writes a figure to results/
├── tests/
│   ├── test_mms.py          # manufactured sources, Richardson and GCI helpers
│   ├── test_poisson.py      # iterative = direct solve, convergence rate = theory
│   ├── test_thomas.py       # Thomas vs numpy.linalg.solve
│   └── test_order.py        # every scheme still converges at its theoretical order
├── data/                    # reference solutions (Blasius profile)
├── docs/                    # verification report
├── results/                 # figures and tables
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/suddu1201/cfd-fundamentals.git
cd cfd-fundamentals
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running

Run everything from the repository root as a module, so the `src` imports resolve:

```bash
python -m scripts.implicit_stability
python -m tests.test_thomas
python -m tests.test_order
python -m tests.test_poisson
python -m tests.test_mms
```

| Script | What it shows | Output |
|---|---|---|
| `upwind_first_look` | First-order upwind on a square wave and a Gaussian vs the exact solution | `results/advection_square.png`, `results/advection_gaussian.png` |
| `scheme_comparison` | Upwind vs central vs Lax–Wendroff on a square wave and a Gaussian | `results/scheme_comparison.png` |
| `central_blowup` | Growth of max\|u\| for central/FTCS advection | `results/central_blowup.png` |
| `viscosity_check` | Measured vs analytical upwind numerical viscosity | `results/viscosity_check.png` |
| `cfl_sweep` | Upwind at C = 0.95 (stable) vs C = 1.05 (unstable) | `results/cfl_sweep.png` |
| `heat_ftcs_stability` | FTCS vs exact solution; d = 0.49 vs 0.51 | `results/heat_runA.png`, `results/heat_runB.png` |
| `order_of_accuracy` | Grid-refinement study for every scheme, plus the cases where observed ≠ theoretical order | `results/order_of_accuracy.png`, `results/order_hunt.png`, `results/order_of_accuracy.txt` |
| `implicit_stability` | FTCS / backward Euler / Crank–Nicolson accuracy and stability up to d = 50 | `results/implicit_runB.png` |
| `peclet_study` | Steady convection–diffusion: oscillation onset of central at cell Pe = 2; central vs upwind vs hybrid profiles and errors | `results/peclet_onset.png`, `results/peclet_schemes.png`, `results/peclet_study.txt` |
| `advdiff_order` | Observed order of central, upwind and hybrid at Pe_L = 50, N = 10 to 2560 | `results/advdiff_order.png`, `results/advdiff_order.txt` |
| `blasius_profile` | Blasius profile by shooting: f''(0), thicknesses, checks, sensitivity to eta_max and step | `results/blasius.png`, `results/blasius.txt`, `data/blasius_profile.csv` |
| `burgers_steepening` | Sine wave steepening into a shock vs Cole–Hopf; shock thickness vs viscosity | `results/burgers_steepening.png`, `results/burgers_viscosity.png`, `results/burgers_steepening.txt` |
| `burgers_shock_speed` | Shock speed vs Rankine–Hugoniot; conservative vs non-conservative scheme | `results/burgers_shock_speed.png`, `results/burgers_shock_speed.txt` |
| `burgers_order` | Observed order of Godunov and MUSCL on a viscous shock | `results/burgers_order.png`, `results/burgers_order.txt` |
| `poisson_laplace` | Laplace with Dirichlet + Neumann sides: iteration vs discretisation error, order of the stencil | `results/poisson_laplace.png`, `results/poisson_laplace.txt` |
| `poisson_error_modes` | Error field over iterations; cost of removing each error mode | `results/poisson_error_fields.png`, `results/poisson_error_modes.png`, `results/poisson_error_modes.txt` |
| `poisson_sor` | Optimal SOR ω vs theory; iterations vs N for Jacobi, Gauss–Seidel and SOR | `results/poisson_sor.png`, `results/poisson_sor.txt` |
| `mms_order` | Manufactured solutions for 2D Poisson and 1D convection–diffusion; seeded faults | `results/mms_order.png`, `results/mms_order.txt` |
| `grid_convergence` | Richardson extrapolation and GCI against known answers; square-duct prediction; where it fails | `results/grid_convergence.png`, `results/grid_convergence.txt` |

---

## Next

- 2D lid-driven cavity, validated against Ghia et al. (1982)
