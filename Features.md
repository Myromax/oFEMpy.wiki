This page lists what ofempy can do today. Each section links to a page with the details: how to use the feature, and how it is implemented.

ofempy is a Python port of the MATLAB package oFEM (`+ofem_v2`). It keeps oFEM's algorithms and gives the same results up to rounding (see [Verification](#verification)). It differs in conventions (0-based indices, element index first) and fixes the bugs that came up during the port.

## Feature summary

| Area | What is available | Page |
|---|---|---|
| Meshes | gmsh API, `.msh`, `.geo` with parameters, Cubit/Trelis `.inp`; structured hypercubes; red refinement; triangles and tetrahedra | [Meshes and Geometry](Meshes-and-Geometry) |
| Finite elements | H1 (degree ≥ 1), H(curl) and H(div) (degree ≥ 0), hierarchical bases built with sympy, 2D and 3D | [Finite Elements](Finite-Elements) |
| Quadrature | symmetric simplex rules up to order 12 in 2D and 3D, Gauss-Legendre in 1D | [Finite Elements](Finite-Elements#quadrature) |
| Problems and assembly | stiffness, mass, H(curl) velocity term, volume forces; scalar, tensor, per-element and function materials; chunked vectorised assembly | [Problems and Assembly](Problems-and-Assembly) |
| Boundary conditions | Dirichlet, Neumann, Robin, tangential trace (H(curl)), normal trace (H(div)), absorbing boundary, waveguide port; any degree | [Boundary Conditions](Boundary-Conditions) |
| Solvers | direct (SuperLU) and AMG-preconditioned CG, complex systems, implicit Euler time stepping | [Solvers and Time Stepping](Solvers-and-Time-Stepping) |
| Preconditioners | smoothed aggregation AMG, Hiptmair-Xu (H(curl)), two-level additive Jacobi with gradient correction (frequency sweeps) | [Preconditioners](Preconditioners) |
| Eigenproblems | LOBPCG with projection onto the divergence-free space (Maxwell eigenvalues) | [Eigenvalue Problems](Eigenvalue-Problems) |
| Post-processing | gradients, H(curl)/H(div) fields and curls at any point, L2 recovery to P1, flux through surfaces, point location | [Post-processing and Export](Post-processing-and-Export) |
| Export | VTK `.vtu` for ParaView (fast writer), point clouds, matplotlib plots | [Post-processing and Export](Post-processing-and-Export) |
| GPU | AMG and Hiptmair-Xu cycles on CuPy (ROCm or CUDA) with parallel smoothers | [GPU Acceleration](GPU-Acceleration) |
| Performance | BLAS thread control for Krylov loops, half-memory Gauss-Seidel storage | [Preconditioners](Preconditioners#blas-threads) |

## Package layout

| Module | Content |
|---|---|
| `ofempy.geometry` | `Geometry`, `Part`, `Boundary`, `Region` |
| `ofempy.io` | `.inp` reader, `.vtu` writer |
| `ofempy.elements` | `H1Element`, `HCurlElement`, `HDivElement` |
| `ofempy.legendre`, `ofempy.quadrature` | Legendre polynomials, `gauss_simplex` |
| `ofempy.dofs` | `DOFHandler` |
| `ofempy.assembly` | reference tensor element matrices, triplet to sparse |
| `ofempy.problem` | `PhysicalProblem`, `InitialCondition` |
| `ofempy.materials`, `ofempy.volume_force` | `Material`, `VolumeForce` |
| `ofempy.boundary` | all boundary conditions and the boundary quadrature |
| `ofempy.preconditioners` | `SmoothedAggregationAMG`, `HiptmairXu`, `AdditiveJacobi` |
| `ofempy.solvers` | `lobpcg_mod_proj` |
| `ofempy.linalg` | Gauss-Seidel, factorisations, BLAS thread control |
| `ofempy.tools` | reconstruction, recovery, flux, point location, plots |
| `ofempy.gpu` | `DeviceAMG`, `DeviceHiptmairXu` |

The top-level package exports the classes needed for a simulation: `Geometry`, `H1Element`, `HCurlElement`, `HDivElement`, `DOFHandler`, `PhysicalProblem`, `InitialCondition`, `Material`, `VolumeForce`, the boundary conditions and `gauss_simplex`.

## Conventions

* **Indices start at 0**: `el`, `ed`, `fa`, `el2ed`, `el2fa`, `fa2ed`, DOF numbers, and `refTet` takes the values 0 and 1.
* **The element index comes first**: coordinates `co` are `(Nco, dim)`, Jacobians `Dk` and `DinvT` are `(Ne, d, d)`, field values are `(Ne, Np, dim)`. Connectivity is `int32`.
* **Functions of space** take points `X` of shape `(N, dim)` and return `(N,)`, `(N, dim)` or `(N, d, d)`. Boundary data may also take the outer unit normals: `f(X, n)`.
* **Names are snake_case**: `generate_dofs`, `set_para_s`, `set_boundary_condition`, `grad_cell`.
* **gmsh physical groups** follow the oFEM naming: `M:` parts, `BD:` boundaries, `ROI:` regions of interest.

## Not ported from oFEM

* `+oBEM` (boundary elements; a separate repository)
* older LOBPCG variants, the unfinished `MultiLevelV.m`, `pcgTest.m` (SciPy has `lobpcg` and `cg`)
* the Nédélec variants `NedelecIngel*`, `NedelecZagl*`, `*_original`
* `shrinkMesh.m`, `degenTensorTet.m` (unfinished in MATLAB)
* `HCurlElement.el2edges` (the same as `volume_force` with per-element values)

## Verification

The port was checked against MATLAB on the oFEM examples:

* Mesh topology, `refTet` and Jacobians are identical up to the index shift, including `.inp` meshes with parts, side sets and materials.
* H1, H(curl) and H(div) bases (2D and 3D, degree 0 to 4, both variants) agree to 1e-14.
* Assembled matrices, right-hand sides and solutions agree to rounding for H1 problems up to degree 3, for H(curl)/H(div) up to degree 2, and for time stepping with Neumann and Robin boundaries.
* Iteration counts of the preconditioners agree with MATLAB's (for example Hiptmair-Xu on the PEC cube: 9/10/11/11 against 9/10/11/10).
* Maxwell eigenvalues agree with MATLAB's `lobpcgModProj` and with a dense eigensolver.

The full list, and the oFEM bugs found and fixed along the way, are in the [README](https://github.com/Myromax/oFEMpy#verified-against-matlab).

## Tests

```sh
python -m pytest              # unit tests, about 10 s
python -m pytest -m examples  # the fast example scripts, about 30 s
```
