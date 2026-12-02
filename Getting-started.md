ofempy is a Python finite element package, ported from the MATLAB package oFEM. It provides H1, H(curl) and H(div) elements of any degree on triangles and tetrahedra, boundary conditions, time stepping, and AMG / Hiptmair-Xu preconditioners. This page takes you from installing the package to a solved problem you can view in ParaView.

## Installation

ofempy needs Python 3.10 or newer.

```sh
pip install ofempy
```

To work on the code itself, or to run the examples and tests:

```sh
git clone https://github.com/Myromax/oFEMpy.git
cd oFEMpy
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest
```

The extras are `[plot]` (matplotlib) and `[test]` (pytest, matplotlib, meshio).

### Linux: `libGLU.so.1` missing

The gmsh wheel from PyPI links against `libGLU.so.1`. If `import gmsh` fails with `libGLU.so.1: cannot open shared object file`, install the system package:

* Fedora: `sudo dnf install mesa-libGLU`
* Fedora Atomic / Bazzite: `rpm-ostree install mesa-libGLU`
* Debian / Ubuntu: `sudo apt install libglu1-mesa`

Without root access, you can instead copy a 64-bit `libGLU.so.1` into the folder that holds `libgmsh.so*` inside your environment.

## Your first simulation

The script below solves the Poisson problem

$$-\Delta u = 2\pi^2 \sin(\pi x)\sin(\pi y) \text{ on } (0,1)^2, \qquad u = 0 \text{ on the boundary},$$

whose exact solution is $u = \sin(\pi x)\sin(\pi y)$. Save it as `poisson.py` and run it.

```python
import gmsh
import numpy as np
from ofempy import (Dirichlet, DOFHandler, Geometry, H1Element, Material,
                    PhysicalProblem, VolumeForce)

# 1. Mesh: build it with the gmsh API and read it without writing a file
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
try:
    s = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [s], name="M:Domain")
    gmsh.model.addPhysicalGroup(1, [t for _, t in gmsh.model.getEntities(1)], name="BD:Outer")
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.05)
    gmsh.model.mesh.generate(2)
    mesh = Geometry.from_gmsh()
finally:
    gmsh.finalize()

# 2. Element and degrees of freedom: 2D, polynomial degree 2
fe = H1Element(2, 2).compute_basis()
dofs = DOFHandler(mesh)
dofs.attach(fe)

# 3. Material and right-hand side, attached to the part "Domain"
mesh.set_material("Domain", Material(k=1.0))
VolumeForce(lambda X: 2 * np.pi**2 * np.sin(np.pi * X[:, 0]) * np.sin(np.pi * X[:, 1]),
            "Domain", mesh)

# 4. Problem: stiffness matrix built from the material parameter "k"
phys = PhysicalProblem(fe, mesh, has_stiffness=True)
phys.attach_dof_handler(dofs)
phys.set_para_s("k")
phys.set_boundary_condition(Dirichlet(0, "Outer", mesh))

# 5. Number the DOFs, assemble, solve
dofs.generate_dofs()
phys.assemble()
phys.solve()

# 6. Check and export
u = phys.vertex_values()
exact = np.sin(np.pi * mesh.co[:, 0]) * np.sin(np.pi * mesh.co[:, 1])
print("DOFs:", dofs.Nd, " max nodal error:", np.abs(u - exact).max())

phys.export_vtu("export/poisson", "U", cell_data={"grad_U": phys.grad_cell()})
```

Output:

```
DOFs: 1957  max nodal error: 4.36e-05
```

Open `export/poisson.vtu` in [ParaView](https://www.paraview.org/) to see the solution `U` and the cell gradient `grad_U`.

The first `compute_basis()` call for an element type, dimension and degree takes a few seconds, because the basis is built with sympy. Later calls in the same process reuse it.

## How a simulation is built

Each simulation follows the same steps:

| Step | What you call | Note |
|---|---|---|
| Mesh | `Geometry.from_gmsh()`, `from_msh(path)`, `from_geo(path)`, `from_inp(path)` | gmsh physical groups name the parts and boundaries |
| Element | `H1Element(dim, p)`, `HCurlElement(dim, p)`, `HDivElement(dim, p)` | H1: p ≥ 1; H(curl), H(div): p ≥ 0 |
| DOFs | `DOFHandler(mesh)`, `.attach(fe)` | |
| Data | `mesh.set_material(part, Material(...))`, `VolumeForce(value, part, mesh)` | stored on the mesh |
| Problem | `PhysicalProblem(fe, mesh, has_stiffness=..., has_mass=...)`, `set_para_s` / `set_para_m` | names the material parameter for `S` and `M` |
| Boundary conditions | `phys.set_boundary_condition(...)` | `Dirichlet`, `Neumann`, `Robin`, `DirichletEdge`, `NormalTrace`, ... |
| Assemble and solve | `dofs.generate_dofs()`, `phys.assemble()`, `phys.solve()` | `generate_dofs()` must come before `assemble()` |
| Output | `phys.export_vtu(...)`, `phys.grad_cell()`, `phys.vertex_values()` | `.vtu` files for ParaView |

### Naming parts and boundaries

ofempy uses the oFEM convention for gmsh physical group names:

* `M:<name>`: a part of the domain that carries a material, for example `M:Copper`
* `BD:<name>`: a boundary, for example `BD:Outer`
* `ROI:<name>`: a region of interest for post-processing

In the code you refer to them without the prefix: `"Copper"`, `"Outer"`.

### Materials and functions of space

A material parameter can be a scalar, a constant tensor, one value per element, or a function. Functions of space take the points as an array `X` of shape `(N, dim)` and return `(N,)` values:

```python
mesh.set_material("Domain", Material(k=lambda X: 1 + X[:, 0]))
```

Boundary data can also be a function `f(X, n)`, where `n` holds the outer unit normals.

## Things to know early

* **Indices start at 0**: element connectivity, DOF numbers, edges and faces.
* **`phys.u` holds coefficients, not nodal values.** The H1 basis is hierarchical, so the higher-order DOFs of a constant field are 0. To get values at the mesh vertices, use `phys.vertex_values()` or `export_vtu`.
* **`solve()` uses the stiffness matrix `S` only.** If your static problem also has Robin, mass or damping terms, pass the full matrix: `phys.solve(matrix=phys.system_matrix())`.
* **Large 3D or high-order problems**: the default direct solver slows down quickly (about 40 s at 54k DOFs in 3D). Use `phys.solve(method="cg")`, which runs CG with an AMG preconditioner.
* **Reusing a mesh**: materials, forces and boundary conditions are stored on the mesh. Reset them before you set up a second problem on the same mesh:

  ```python
  for p in mesh.parts:
      p.material = None
      p.force = None
  for b in mesh.bd:
      b.condition = None
  ```

## Next steps

The [Features](Features) page gives an overview of everything ofempy can do, with a detailed page for each area.

The [examples folder](https://github.com/Myromax/oFEMpy/tree/main/examples) holds ports of all oFEM examples. Good starting points:

* [H1/Static/Capacitor2D](https://github.com/Myromax/oFEMpy/tree/main/examples/H1/Static/Capacitor2D): `tutorial.py` explains each step of a 2D capacitor simulation
* [H1/QuasiStatic/Heat2D](https://github.com/Myromax/oFEMpy/tree/main/examples/H1/QuasiStatic/Heat2D): time stepping with `parabolic_solve`
* [H1/QuasiStatic/RobinBoundary](https://github.com/Myromax/oFEMpy/tree/main/examples/H1/QuasiStatic/RobinBoundary): Robin boundary conditions in 2D and 3D
* [HCurl/FullWave/MaxwellEigenvalue2D](https://github.com/Myromax/oFEMpy/tree/main/examples/HCurl/FullWave/MaxwellEigenvalue2D): Maxwell eigenvalues with LOBPCG
* [HCurl/QuasiStatic/EddyCurrentPreconditioners](https://github.com/Myromax/oFEMpy/tree/main/examples/HCurl/QuasiStatic/EddyCurrentPreconditioners): eddy currents with Hiptmair-Xu and AdditiveJacobi preconditioners
* [HDiv/Static/CylinderFlow](https://github.com/Myromax/oFEMpy/tree/main/examples/HDiv/Static/CylinderFlow): a mixed H(div) formulation

If you are coming from MATLAB oFEM, read the "Differences to the MATLAB API" section of the [README](https://github.com/Myromax/oFEMpy#differences-to-the-matlab-api).
