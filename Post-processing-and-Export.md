After solving, ofempy offers values and derivatives of the solution at vertices, element centroids or any reference points, L2 recovery of vector fields to the nodes, fluxes through surfaces, point location, and export to ParaView.

## H1 solutions

> `phys.u` holds the coefficients of the hierarchical basis, not nodal values: the higher-order DOFs of a constant field are 0. Do not use `u` directly as "the solution at points".

| Method | Returns |
|---|---|
| `phys.vertex_values(u=None)` | values at the mesh vertices `(Nco,)` (the vertex DOFs) |
| `phys.grad_cell(u=None)` | gradient at each element centroid `(Nint, dim)` |
| `phys.gradu(u=None)` | gradient at the nodes `(Nco, dim)`, by a local least-squares fit |

```python
E = -phys.grad_cell()                          # electric field per element
phys.export_vtu("export/capacitor", "U", cell_data={"E": E})
```

For values at arbitrary points, evaluate the basis yourself:

```python
l = np.array([0.2, 0.3](0.2,-0.3))                      # reference point(s)
phi = fe.phi(l)[:, 0, 0, :]                     # (2, Ns), per basis variant
ue = phys.u[dofs.el2DOF]                        # (Ne, Ns)
values = np.einsum("es,es->e", ue, phi[mesh.refTet])
```

### `gradu`: nodal gradients

For every node, a quadratic is fitted to the values at its n nearest nodes (2D: 10, 3D: 30, including the node itself), and its gradient is evaluated at the node. The neighbours come from a KD tree (`scipy.spatial.cKDTree`). The fit is centred at the node, which gives the same polynomial as MATLAB's fit in absolute coordinates but is better conditioned. Nodes are processed in blocks of 50,000 to bound memory.

## H(curl) and H(div) solutions

`fe.evaluate(phys, u, l=None)` evaluates the solution at reference points `l` `(Np, dim)` in every element (default: the centroid):

| Element | Returns |
|---|---|
| `HCurlElement` | `X` `(Ne, Np, dim)`, field `U` `(Ne, Np, dim)`, curl `(Ne, Np)` in 2D or `(Ne, Np, 3)` in 3D |
| `HDivElement` | `X`, field `U`, divergence `(Ne, Np)` |

`HCurlElement.curl(phys, u, l)` returns only `X` and the curl.

`ofempy.tools` adds:

| Function | Returns |
|---|---|
| `reconstruct(phys, u, order=1)` | `X`, `U` at the quadrature points of `order` |
| `reconstruct_curl(phys, u, order=1)` | `X`, curl at the quadrature points |
| `nodal_recovery(phys, u)` | L2 projection of the field onto continuous P1: `(Nco, dim)` |
| `nodal_curl_recovery(phys, u)` | L2 projection of the curl onto P1: `(Nco, 3)` in 3D, `(Nco, 1)` in 2D |

```python
from ofempy import tools

B = tools.nodal_curl_recovery(phys, A)          # magnetic flux density at the nodes
mesh.export_vtu("export/coil", point_data={"B": B})
```

### Implementation of the recovery

`_p1_projection` solves $Mc = b$ with the P1 mass matrix $M$ and $b_i = \int f\,\lambda_i$, using a quadrature of order $2p+1$. The P1 mass matrix is spectrally equivalent to its diagonal (condition number of $D^{-1}M$ below 10 for any mesh size), so Jacobi-preconditioned CG converges in a few dozen iterations, which is much faster than an LU factorisation on large 3D meshes. Each component is solved separately.

MATLAB's `nodalRecovery` was fixed to 3D lowest-order Nédélec; this works for every H(curl)/H(div) element in 2D and 3D. `matrixCurlRecovery.m` omitted the factor $\mathrm{sign}(\det D_k)$ of the Piola map; it is included here.

## Flux through a surface

```python
flux, elems, areas = tools.integrate_over_roi(phys, "Electrode", u, direction=[0, 0, 1], param="kappa")
```

Computes $\int_\text{ROI} (-\mathrm{param}\,\nabla u)\cdot d\,dA$ through a surface region of interest (3D, H1), for example the current through an electrode cross-section.

Of the two elements at each ROI face, the one with the smaller centroid coordinate along `direction` is used, as in MATLAB. The material parameter comes from that element's part (MATLAB took it from the first part). The gradient is evaluated at face quadrature points with the boundary quadrature of the [Boundary Conditions](Boundary-Conditions#boundary-integration-without-a-boundary-element) page, so higher-order fields are integrated exactly (MATLAB used the P1 gradient at the centroid). Scalar and tensor materials and material functions are supported.

## Point location

```python
idx, locator, bary = tools.point_location(mesh, xq)            # first call builds the locator
idx2, _, bary2 = tools.point_location(mesh, xq2, locator)       # reuse it
```

Returns the element containing each point (-1 if outside; MATLAB: NaN) and the barycentric coordinates `(Nq, dim+1)`. `parts=[...]` restricts the search. With `bary[:, 1:]` as reference coordinates you can evaluate a solution at the points:

```python
e, _, bary = tools.point_location(mesh, np.array([0.2, 0.33](0.2,-0.33)))
U = fe.evaluate(phys, u, bary[:, 1:])[1][e[0], 0]
```

### Implementation

`PointLocator` puts the element centroids in a KD tree. An element can only contain a point within the largest centroid-vertex distance (`radius`) of its centroid. For each batch of points:

1. Query the k nearest centroids (starting with k = 8) within that radius.
2. Test all new candidates of all points at once with barycentric coordinates (tolerance 1e-12).
3. Points with a hit, or with fewer than k candidates within the radius (all tested), are done. For the rest, k grows by a factor of 4.

Points outside the mesh therefore cost a few candidate rounds, not a test of every element. Queries are processed in batches of 65,536 points to bound memory. MATLAB used an AABB tree.

## Export to ParaView

| Function | Writes |
|---|---|
| `phys.export_vtu(path, name="u", u=None, cell_data=None)` | `u` at the vertices plus optional cell fields |
| `mesh.export_vtu(path, point_data=None, cell_data=None)` | any point fields `(Nco,)`/`(Nco, k)` and cell fields `(Nint,)`/`(Nint, k)` |
| `tools.export_points(path, X, point_data)` | values at arbitrary points as a point cloud |

```python
X, U = tools.reconstruct(phys, u, order=2)
tools.export_points("export/E_quad", X.reshape(-1, 3), {"E": U.reshape(-1, 3)})
```

Every `.vtu` file has a cell field `part` with the part number (1-based, 0 for elements in no part). Two-component vectors are padded to three for ParaView. Complex fields are written as `<name>_re` and `<name>_im`. Missing folders are created.

### Implementation of the VTU writer

`ofempy/io/vtu.py` writes VTK XML unstructured grids directly: binary data arrays, zlib-compressed in 32 KiB blocks with a UInt64 header, in the layout of VTK's `vtkZLibDataCompressor` (the format meshio writes too). It uses compression level 1 instead of zlib's default 6: for FE fields the files are about as small (ratio about 2 either way), and writing is about 3x faster than at level 6 (1.6x faster than meshio overall). This matters for examples that export every time step. Connectivity is written as `int32` when it fits.

## Plots

* `tools.plot(mesh, u, name="u")`: 2D solution plot of nodal values with matplotlib (`tripcolor`, Gouraud shading)
* `mesh.show()`: the mesh itself (2D triangles, 3D edges)

Both need matplotlib (`pip install ofempy[plot]`).
