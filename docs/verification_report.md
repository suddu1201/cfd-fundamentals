# Verification report

**Scope:** the 2D Poisson solver (`src/poisson_2d.py`) and the steady 1D convection–diffusion solver (`src/advection_diffusion_1d.py`), with a summary of the observed order of every scheme in the repository.

**Result:** both solvers converge at their theoretical order for manufactured solutions that exercise every term, both boundary types and both flow directions. The grid convergence index (GCI) contained the true error in all 18 manufactured cases tested. It gives no usable estimate when the grids do not resolve the solution.

Verification asks whether the equations are solved correctly. Whether they are the right equations for a real flow is validation, which this report does not cover.

Reproduce it from the repository root:

```bash
python -m scripts.mms_order
python -m scripts.grid_convergence
python -m tests.test_order
python -m tests.test_mms
```

## 1. Method of manufactured solutions

Choose a smooth function, substitute it into the equation, and add whatever is left over as a source term. The function is then an exact solution, and the error is known on every grid.

| Solver | Manufactured solution | Boundaries |
|---|---|---|
| `u_xx + u_yy = f`, 1.5 × 1 | u = sin(2x + 0.5) eʸ + x²y, f = −3 sin(2x + 0.5) eʸ + 2y | Dirichlet left and bottom, non-zero Neumann right and top |
| `a φ' = α φ'' + S`, α = 0.02 | φ = 1 + sin 3x + x², S = a(3 cos 3x + 2x) − α(2 − 9 sin 3x) | Dirichlet; a = +1 and −1 |

The sources are derived by hand, so `tests/test_mms.py` checks them against finite differences of the solutions.

![Observed orders and seeded faults](../results/mms_order.png)

**2D Poisson** (SOR, relative residual 10⁻¹¹)

| Cells in y | Iterations | L2 error | Local order | Max error | Local order |
|---|---|---|---|---|---|
| 8 | 88 | 1.02 × 10⁻² | | 2.56 × 10⁻² | |
| 16 | 175 | 2.31 × 10⁻³ | 2.14 | 6.40 × 10⁻³ | 2.00 |
| 32 | 347 | 5.50 × 10⁻⁴ | 2.07 | 1.60 × 10⁻³ | 2.00 |
| 64 | 685 | 1.34 × 10⁻⁴ | 2.04 | 4.00 × 10⁻⁴ | 2.00 |
| 128 | 1352 | 3.31 × 10⁻⁵ | 2.02 | 1.00 × 10⁻⁴ | 2.00 |

**1D convection–diffusion** (N = 50 to 1600, cell Pe from 1 to 0.03; order fitted on the three finest grids)

| Scheme | Theory | a = +1 | a = −1 | L2 error at N = 1600, a = +1 |
|---|---|---|---|---|
| Central | 2 | 2.00 | 2.00 | 4.1 × 10⁻⁷ |
| Upwind | 1 | 1.00 | 1.00 | 7.4 × 10⁻⁴ |
| Hybrid | 2 | 2.00 | 2.00 | 4.1 × 10⁻⁷ |

All these grids have cell Pe ≤ 1, where hybrid is identical to central. This study therefore does not test hybrid's Pe > 2 branch; the Péclet study (`scripts/peclet_study.py`) runs it.

### Does the method catch mistakes?

Three faults were put into the Poisson run on purpose (right panel of the figure).

| Case | L2 error, 8 cells | L2 error, 128 cells | Fitted order |
|---|---|---|---|
| Correct code | 1.02 × 10⁻² | 3.31 × 10⁻⁵ | 2.03 |
| Neumann flux evaluated half a cell off | 5.81 × 10⁻³ | 7.59 × 10⁻⁴ | 0.91 |
| Source 1% too large | 9.35 × 10⁻³ | 5.14 × 10⁻³ | −0.02 |
| Stopped at relative residual 10⁻³ | 1.09 × 10⁻² | 2.71 × 10⁻³ | −0.27 |

On the coarsest grid two of the three faulty runs have a *smaller* error than the correct code. The size of the error on one grid says nothing about correctness; the order does.

The last case is not a coding error but a common practical one. A fixed residual tolerance leaves more error on a finer grid, because the slowest error mode decays more slowly there. The iteration error has to be kept well below the discretisation error.

## 2. Richardson extrapolation and GCI

Usually the exact answer is unknown. Three grids with refinement ratio r = 2 then give, for any scalar result f (f₁ on the fine grid, f₃ on the coarse grid):

- observed order: p = ln[(f₃ − f₂)/(f₂ − f₁)] / ln r
- extrapolated value: f₀ = f₁ + (f₁ − f₂)/(rᵖ − 1)
- error band: GCI = 1.25 |f₁ − f₀|, with 1.25 the usual safety factor for three grids

The check for the asymptotic range is (f₃ − f₂)/(rᵖ(f₂ − f₁)) ≈ 1. It must use the *theoretical* p: with the observed p from the same three grids it equals 1 by construction.

![Richardson extrapolation and GCI](../results/grid_convergence.png)

**Tested where the answer is known** (finest triplet of each case)

| Quantity | p | Asymptotic ratio | GCI | True error | Error of f₀ |
|---|---|---|---|---|---|
| Poisson, u at the centre | 1.999 | 0.999 | 3.9 × 10⁻⁶ | 3.2 × 10⁻⁶ | 2.6 × 10⁻⁹ |
| Poisson, integral of u | 2.000 | 1.000 | 4.5 × 10⁻⁵ | 3.6 × 10⁻⁵ | 7.9 × 10⁻⁹ |
| Central, φ(0.5) | 2.000 | 1.000 | 1.1 × 10⁻⁵ | 9.1 × 10⁻⁶ | 9.1 × 10⁻¹⁰ |
| Upwind, φ(0.5) | 1.006 | 1.004 | 3.0 × 10⁻³ | 2.4 × 10⁻³ | 1.3 × 10⁻⁵ |

The band held in all 18 triplets of the manufactured study (`results/grid_convergence.txt`); four of these are hybrid runs that repeat central exactly, so 14 are distinct. In the asymptotic range it is close to 1.25 times the true error, which is what the safety factor implies. The extrapolated centre value of the Poisson case converges at fourth order: removing the h² term leaves h⁴.

**Blind prediction: laminar flow in a square duct** (u_xx + u_yy = −1, grids 16/32/64)

| Quantity | Fine grid ± GCI | Extrapolated | Series solution |
|---|---|---|---|
| Centre velocity | 0.073657 ± 0.000018 | 0.0736714 | 0.0736714 |
| Flow rate | 0.035116 ± 0.000035 | 0.0351445 | 0.0351443 |

## 3. Where the method breaks down

The convection–diffusion boundary layer at Pe_L = 50 is about 0.02 wide. The table shows φ(0.9), exact value 0.0067.

| Scheme | Grids | Observed p | Outcome |
|---|---|---|---|
| Central | 10/20/40 | none | Wiggles: the values oscillate, no estimate |
| Hybrid | 10/20/40 | none | φ is almost 0 on both coarse grids: differences grow, no estimate |
| Hybrid | 20/40/80 | 0.002 | f₀ = 1.7, band ±2.2: formally correct, useless |
| Upwind | 10/20/40 | 0.997 | Looks perfect, but f₀ = −0.004, outside the physical range [0, 1] |
| Central, hybrid | 80/160/320 | 1.967 | Resolved: band 8.8 × 10⁻⁵, true error 6.8 × 10⁻⁵ |

The upwind row is the dangerous one. An observed order equal to theory, on one triplet of grids, is not proof of the asymptotic range: the next triplets give 1.21, 1.27 and 1.22. Use at least four grids and check that p stays constant.

In practice, check that the grid resolves the thinnest layer first, and only then quote a GCI.

## 4. Observed order of every scheme

From `tests/test_order.py`, which fails if any order is more than 0.1 from theory.

| Case | Theory | Observed |
|---|---|---|
| Advection: upwind | 1 | 0.97 |
| Advection: Lax–Wendroff | 2 | 2.00 |
| Heat: FTCS, d = 0.4 | 2 | 2.00 |
| Heat: backward Euler, Δt ∝ Δx | 1 | 1.02 |
| Heat: Crank–Nicolson, Δt ∝ Δx | 2 | 2.00 |
| Convection–diffusion: central, exact solution | 2 | 2.01 |
| Convection–diffusion: upwind, exact solution | 1 | 0.99 |
| Convection–diffusion: hybrid, exact solution | 2 | 2.01 |
| Blasius: RK4 shooting, error in f''(0) | 4 | 3.93 |
| Burgers: Godunov, viscous shock | 1 | 0.97 |
| Burgers: MUSCL, viscous shock | 2 | 2.09 |
| Laplace: 5-point stencil, exact solution | 2 | 2.01 |
| Poisson: manufactured solution | 2 | 2.05 |
| Convection–diffusion: central, manufactured, a = +1 | 2 | 2.00 |
| Convection–diffusion: upwind, manufactured, a = +1 | 1 | 0.99 |
| Convection–diffusion: upwind, manufactured, a = −1 | 1 | 1.00 |
| Convection–diffusion: hybrid, manufactured, a = −1 | 2 | 2.00 |

## 5. Limits of this report

- All solutions used for the orders are smooth. At shocks and other jumps the order drops for every scheme (see "Order of accuracy" in the README).
- Only uniform grids were tested, with refinement ratio 2.
- The manufactured solutions verify the steady solvers. The time-dependent solvers are checked against exact solutions instead.
- The square duct is a check against an analytical solution of the same equation, not a comparison with experiment.
