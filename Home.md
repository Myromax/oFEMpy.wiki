Welcome to the oFEMpy wiki!

ofempy is a Python finite element package, ported from the MATLAB package oFEM. It provides H1, H(curl) and H(div) elements of any degree on triangles and tetrahedra, boundary conditions, time stepping, AMG and Hiptmair-Xu preconditioners, LOBPCG eigenvalue solves, and optional GPU acceleration.

```sh
pip install ofempy
```

## Start here

* [Getting started](Getting-started): installation and a first simulation
* [Features](Features): an overview of everything ofempy can do

## Features in depth

Each page explains how to use a feature and how it is implemented.

| Page | Topics |
|---|---|
| [Meshes and Geometry](Meshes-and-Geometry) | gmsh, `.msh`, `.geo`, Cubit `.inp`, refinement, topology, vertex ordering |
| [Finite Elements](Finite-Elements) | H1, H(curl), H(div) bases, Piola maps, quadrature |
| [Problems and Assembly](Problems-and-Assembly) | materials, volume forces, DOF numbering, vectorised assembly |
| [Boundary Conditions](Boundary-Conditions) | Dirichlet, Neumann, Robin, trace conditions, absorbing boundary, waveguide port |
| [Solvers and Time Stepping](Solvers-and-Time-Stepping) | direct and CG solves, complex systems, implicit Euler |
| [Preconditioners](Preconditioners) | smoothed aggregation AMG, Hiptmair-Xu, additive Jacobi, BLAS threads |
| [Eigenvalue Problems](Eigenvalue-Problems) | LOBPCG with gradient projection for Maxwell eigenvalues |
| [Post-processing and Export](Post-processing-and-Export) | gradients, field recovery, fluxes, point location, ParaView export |
| [GPU Acceleration](GPU-Acceleration) | AMG and Hiptmair-Xu on CuPy with parallel smoothers |

## Elsewhere

* [Examples](https://github.com/Myromax/oFEMpy/tree/main/examples): ports of all oFEM examples
* [README](https://github.com/Myromax/oFEMpy#readme): differences from the MATLAB API, verification and performance
* [Issues](https://github.com/Myromax/oFEMpy/issues)
