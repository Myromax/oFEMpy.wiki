Boundary conditions are created on a named boundary (a `BD:` group) and registered with the problem:

```python
phys.set_boundary_condition(Dirichlet(100.0, "Hot", mesh))
phys.set_boundary_condition(Robin(20.0, 25.0, 25.0, "Cooled", mesh))
phys.set_boundary_condition(Neumann(0.0, "Insulated", mesh))
```

The condition is stored on the boundary (`mesh.bd[i].condition`). A boundary without a condition is a homogeneous natural boundary.

## Overview

| Condition | Space | Kind | Equation |
|---|---|---|---|
| `Dirichlet(value, name, mesh)` | H1 | essential | $u = g$ |
| `Neumann(value, name, mesh, order=None)` | H1 | natural | $k\,\partial u/\partial n = g$ |
| `Robin(value, alpha, beta, name, mesh, order=None, lumped=False)` | H1 | mixed | $k\,\partial u/\partial n + \alpha u = \beta g$ |
| `DirichletEdge(value, name, mesh, order=None)` | H(curl) | essential | $n\times u = n\times g$ |
| `NormalTrace(name, mesh, value=0, order=None)` | H(div) | essential | $u\cdot n = g$ |
| `AbsorbingBoundaryCondition(name, mesh, factor=1.0, order=None)` | H(curl) | mixed | adds $\mathrm{factor}\int (n\times u)\cdot(n\times v)$ |
| `WaveguideInput(u_in, x, name, mesh, k=10, axes=(0, 1))` | H(curl), 3D | essential | tangential field of a sampled port mode |

All conditions work for any polynomial degree in 2D and 3D, unless noted.

## Boundary data

Values (`value`, `alpha`, `beta`, `factor`) can be:

* a constant (complex values are allowed)
* a function `g(X)` of the points `X` `(N, dim)`
* a function `g(X, n)` that also gets the outer unit normals `n` `(N, dim)`

The number of arguments is detected with `inspect.signature`. For `DirichletEdge` the value is a vector `(dim,)` or a function returning `(N, dim)`; a nonzero scalar is rejected.

```python
Neumann(lambda X, n: n[:, 0] * 5.0, "Outer", mesh)   # flux depending on the normal
DirichletEdge(np.array([0.0, 0.0, 1.0]), "Port", mesh)
```

## Dirichlet (H1)

Only the vertex DOFs get the value: `u[n2DOF[nodes, 0]] = g(co[nodes])`. All other DOFs on the boundary (edges, faces) are fixed to zero. This is exact for data that is linear on each boundary cell, such as constants. For curved data at high degree, refine the boundary or use a Robin condition with a large $\alpha$.

## Neumann and Robin (H1)

`Neumann` adds $\int_\Gamma g\,v\,ds$ to the right-hand side. `Robin` adds $\int_\Gamma \beta g\,v\,ds$ to the right-hand side and $\int_\Gamma \alpha\,u\,v\,ds$ to `phys.M_robin`.

> **`solve()` uses only `S`.** With a Robin condition in a static problem, pass the full matrix: `phys.solve(matrix=phys.system_matrix())`, or `matrix=phys.S + phys.M_robin` if the problem also has a mass matrix you do not want. Without it the Robin term is ignored, and a pure Robin problem is singular (values around 1e15). `parabolic_solve` includes `M_robin` automatically.

The quadrature order is chosen automatically: exact for constant data (`p` for the load, `2p` for the mass term), and `2p + 2` for function data, capped at the highest available rule. `order=` overrides it.

`Robin(..., lumped=True)` returns the row-sum lumped boundary mass matrix, which is what `Robin.m` produced (see below).

## DirichletEdge and NormalTrace (H(curl), H(div))

These fix the tangential (H(curl)) or normal (H(div)) trace. The DOFs of the boundary edges, and faces in 3D, are fixed. For zero data (the common PEC or no-flux case) they are simply set to 0.

For nonzero data the DOF values are the L2 projection of the data onto the discrete trace space:

$$\sum_j \left(\mathrm{tr}\,\phi_j, \mathrm{tr}\,\phi_i\right)_\Gamma c_j = \left(g, \mathrm{tr}\,\phi_i\right)_\Gamma \quad \text{for all boundary DOFs } i$$

This is exact for data in the discrete trace space (for example constant fields) at any degree. Boundary DOFs already fixed by an earlier condition keep their values and are moved to the right-hand side.

`NormalTrace` with a nonzero `value` is an extension; MATLAB's `NormalTrace(name, mesh)` only fixes zero.

## AbsorbingBoundaryCondition (H(curl))

A first-order absorbing boundary: adds $\mathrm{factor}\int_\Gamma (n\times u)\cdot(n\times v)\,ds$ to `M_robin`, with no right-hand side. For the Silver-Müller condition of $\mathrm{curl}\,\mathrm{curl}\,E - k^2 E$, use `factor = 1j * k`. Works for any degree, any face orientation, and real or complex, constant or function `factor`.

## WaveguideInput (H(curl), 3D)

Prescribes the tangential field of a waveguide mode on a port. `u_in` `(Np, 2)` are samples of the transverse field at the points `x` `(Np, 2)` in the port plane (by default the x-y plane, `axes=(0, 1)`). The field at a mesh point is the average of the `k` nearest samples (KD tree); the third component is zero. The resulting field is then set like `DirichletEdge`, by the L2 projection of its tangential trace.

## Implementation

### Class hierarchy

```
BoundaryCondition         collects cells, nodes, edges, faces of the boundary
├── FixedBoundary         load_vector() returns DOF values and fixes them
│   ├── Dirichlet
│   ├── DirichletEdge ─── WaveguideInput
│   └── NormalTrace
├── NaturalBoundary       load_vector() returns a right-hand side
│   └── Neumann
└── MixedBoundary         load_vector() + assemble_mass()
    ├── Robin
    └── AbsorbingBoundaryCondition
```

The constructor finds the boundary by name, sorts and de-duplicates its cells, and looks up the indices of its nodes, edges (`edge_index`) and faces (`face_index`, `fa2ed`). `assemble()` dispatches on the base class: fixed conditions add to `u`, natural ones to `b`, mixed ones to `b` and `M_robin`.

### Boundary integration without a boundary element

oFEM integrated over boundaries with a separate lower-dimensional element (`feBd`). ofempy instead evaluates the **volume basis of the adjacent element** at the quadrature points of each boundary cell (`boundary/integration.py: BoundaryQuadrature`):

1. For every boundary cell, find one element that contains it (`owners`, from `el2ed` / `el2fa`).
2. Compute the cell's tangents, its unit normal (oriented away from the element's centroid), its measure and the Jacobian of the map from the reference cell.
3. Map the cell's quadrature points into the reference coordinates of the adjacent element with `DinvT`.
4. Evaluate the element's basis there, with the element's `refTet` variant. Basis functions that do not live on the cell vanish there automatically.
5. Use `el2DOF` of the adjacent element as the global DOFs.

This gives the exact trace space with the correct global DOFs and orientation, for any polynomial degree and element family, with no boundary element. The H(curl) tangential trace is computed as $\phi - (\phi\cdot n)\,n$ in 3D (whose inner products equal those of $n\times\phi$) and $\phi\cdot t$ in 2D; the H(div) normal trace as $\phi\cdot n$ after the contravariant Piola map.

### Fixes compared with oFEM

The port found several bugs in the MATLAB boundary conditions. They are fixed in both versions (oFEM branch PagedArrays):

| MATLAB | Problem | Fix |
|---|---|---|
| `DirichletEdge.m` | only correct for zero data (summed `value · t` per quadrature point without weights, basis or edge length) | L2 projection of the tangential trace |
| `WaveguideInput.m` | same assignment; wrong sign for the Whitney DOFs | mode interpolation as before, set by the projection |
| `Robin.m` | equal row and column indices lumped the boundary mass matrix; one point per edge; areas and face edges mixed up in 3D | trace integration through the adjacent elements; `lumped=True` reproduces the old matrix |
| `AbsorbingBoundaryCondition.m` | lowest order on faces in the x-y plane only | any degree and face orientation |
| `Neumann.m` | lowest order only in 3D | any degree |
