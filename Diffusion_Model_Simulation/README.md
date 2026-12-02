# 2D Diffusion of a Gaussian Blob (FEniCS)

`Diffusion_Model_0.py` solves the 2D diffusion equation on the unit square using the finite element method (FEniCS). The concentration starts as a narrow Gaussian at the center and diffuses outward. The problem has an analytical solution. Our group's FEM solver will be benchmarked against both the numerical result and the analytical result.

## Problem

$$
\frac{\partial u}{\partial t} = D \nabla^2 u
$$

Exact solution (a Gaussian that widens and flattens over time):

$$
u(x, y, t) = \frac{\sigma_0^2}{s^2} \exp\left(-\frac{(x-0.5)^2 + (y-0.5)^2}{2 s^2}\right), \qquad s^2 = \sigma_0^2 + 2 D t
$$

## Initial Conditions and Boundary Conditions

| Item | Value |
|---|---|
| Domain | Unit square [0, 1] x [0, 1] |
| Mesh | 64 x 64 `UnitSquareMesh`, P1 (linear) elements |
| Diffusion coefficient D | 0.01 |
| Source | None |
| Initial condition | Gaussian at (0.5, 0.5), peak 1, width sigma0 = 0.05 |
| Boundary condition | Dirichlet, u = exact solution on all edges (changes with time) |
| Time | T = 2.0, 100 steps (dt = 0.02) |
| Time propagator | Backward Euler (implicit) |

## Results

The animation shows the concentration spreading out from the center from t = 0 to t = 2.

![Diffusion of a Gaussian blob](results_from_FEniCS/diffusion.gif)