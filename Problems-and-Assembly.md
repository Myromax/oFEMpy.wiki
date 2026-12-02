A simulation is set up from four objects: a `DOFHandler` that numbers the unknowns, `Material`s and `VolumeForce`s attached to the mesh parts, and a `PhysicalProblem` that assembles and solves the system.

```python
fe = H1Element(2, 2).compute_basis()
dofs = DOFHandler(mesh)
dofs.attach(fe)

mesh.set_material("Plate", Material(k=50.0, rho_c=3.6e6))
VolumeForce(1e4, "Plate", mesh)

phys = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=True)
phys.attach_dof_handler(dofs)
phys.set_para_s("k")        # material parameter of the stiffness matrix
phys.set_para_m("rho_c")    # material parameter of the mass matrix
phys.set_boundary_condition(Dirichlet(100.0, "Hot", mesh))

dofs.generate_dofs()
phys.assemble()
```

The order matters in two places: materials, forces and boundary conditions must be set before `assemble()`, and `generate_dofs()` must be called before `assemble()` (otherwise `RuntimeError`).

## Materials

`Material(**props)` is a container of named parameters. The names are free; the problem picks the one it needs through `set_para_s` / `set_para_m`.

```python
Material(epsilon=1e-4)                                  # scalar
Material(k=np.diag([1.0, 10.0]))                        # constant tensor (d, d)
Material(k=values_per_element)                          # (Ne,) or (Ne, d, d), Ne = elements of the part
Material(k=lambda X: 1 + X[:, 0])                       # function of the points X (N, dim)
Material(**{"lambda": 48.0})                            # names that are Python keywords
```

`Material.eps0` and `Material.mu0` hold the vacuum permittivity and permeability.

## Volume forces

`VolumeForce(value, part, mesh)` registers a source term on a part when it is created (it sets `part.force`):

| Element | `value` |
|---|---|
| H1 | scalar, `(Nint,)` per element of the whole mesh (sliced to the part), `(Ne,)` per element of the part, or `f(X)` → `(N,)` |
| H(curl), H(div) | vector `(dim,)`, `(Ne, dim)`, values at the quadrature points `(Ne, Nq, dim)`, or `f(X)` → `(N, dim)` |

## The DOF handler

`DOFHandler.generate_dofs()` numbers the DOFs as oFEM does: first all vertex DOFs, then edge DOFs, then face DOFs, then interior DOFs.

| Attribute | Shape | Numbering |
|---|---|---|
| `n2DOF` | `(Nco, nodeDOFs)` | `n * nodeDOFs + j` |
| `e2DOF` | `(Ned, edgeDOFs)` | `offset + e + j * Ned` (polynomial degree first) |
| `f2DOF` | `(Nfa, faceDOFs)` | `offset + f * faceDOFs + j` |
| `i2DOF` | `(Nint, interiorDOFs)` | `offset + e * interiorDOFs + j` |
| `el2DOF` | `(Nint, DOFsPerElement)` | global DOF of every local basis function |

The edge DOFs are numbered degree-major: all lowest-order edge DOFs come first. For H(curl) this puts the Whitney DOFs at `0..Ned-1`, which the preconditioners rely on.

Other members:

* `Nd`: number of DOFs
* `fixed`: boolean mask of the DOFs fixed by essential boundary conditions; `freeDOFs` and `fixedDOFs` are derived from it
* `entity_dofs(nodes=, edges=, faces=, interiors=)`: the DOFs of the given entities
* `ams_dofs(phys)`: the gradient columns that vanish on fixed boundaries (see [Preconditioners](Preconditioners))

## Results of `assemble()`

| Attribute | Content |
|---|---|
| `S`, `M` | stiffness and mass matrices (CSR), or `None` if not requested |
| `SPart`, `MPart` | the same per part, in `mesh.parts` order |
| `M_robin` | boundary mass matrix of Robin and absorbing conditions |
| `b` | right-hand side: volume forces, Neumann and Robin data, minus the Dirichlet lifting |
| `u` | the Dirichlet values on the fixed DOFs, zero elsewhere |
| `F` | volume force vector per part |
| `system_matrix()` | `S + M + D + M_robin`, the terms that exist |

## Implementation

### Element matrices through reference tensors

For a constant material on affine elements, every element matrix is a linear function of a small per-element "geometry factor". For the H1 stiffness matrix:

$$S^e_{ij} = |\det D_k| \sum_q w_q\, (\hat\nabla\hat\phi_i)^T\, \underbrace{D_k^{-1}\,\mathrm{mat}\,D_k^{-T}}_{G^e}\, \hat\nabla\hat\phi_j$$

`geometry_factor()` computes $G^e = T^T \,\mathrm{mat}\, T \cdot \mathrm{fac}$ for all elements at once (`T` is `DinvT`, `Dk`, or nothing, depending on the element and the matrix). `ref_tensor_matrices()` then precomputes, once per basis variant, the reference tensor

$$R_{ab,ij} = \sum_q w_q\, \hat B_q[a, i]\, \hat B_q[b, j]$$

and gets all element matrices with one matrix product per variant: `Me = G.reshape(Ne, nc*nc) @ R.T`. There is no loop over quadrature points or elements in Python. This is a port of `refTensorMatrices.m` and `geometryFactor.m`.

For **function materials** (`callable(mat)`), the material changes inside the element, so the elements loop over the quadrature points instead. Each step is still vectorised over all elements: `matmul(B^T, mat(X_q) B)`.

### From element matrices to a sparse matrix

`to_sparse(Me, el2DOF, Nd)` builds row and column indices by broadcasting `el2DOF` and creates a COO matrix, which SciPy converts to CSR, summing duplicates. Indices are `int32` when they fit. `to_vector` uses `numpy.bincount` (real and imaginary parts separately for complex data).

### Chunked assembly

For large meshes or high degrees, the element matrices and the triplets would need a lot of memory at once. `_assemble_chunked` therefore assembles in chunks of at most `assembly_chunk` = 1,000,000 elements and `assembly_entries` = 2²⁵ element matrix entries (about 36 bytes per entry with the triplets).

The chunk matrices are summed like a binary counter: two partial sums of the same "level" are added and moved up a level. This keeps the cost of the sums at O(nnz log(chunks)) instead of O(nnz · chunks). Per-element materials are sliced along with the chunks.

### Dirichlet lifting

Essential conditions set `u` on the fixed DOFs. `assemble()` then subtracts their effect from the right-hand side with every existing matrix:

$$b \leftarrow b - (S + M + D + M_\text{robin})\,u_D$$

without forming the sum. `solve()` redoes the lifting if it is given a different matrix (see [Solvers and Time Stepping](Solvers-and-Time-Stepping)).

### Boundaries that share nodes

Two Dirichlet boundaries that meet at a node (for the H(curl)/H(div) trace conditions: at an edge) would both set its value. `check_boundaries()`, called by `assemble()`, removes the shared entities from the later boundary and warns. With `assemble(interactive=True)` you choose which one keeps them. Natural and Robin boundaries never take nodes from a Dirichlet boundary (MATLAB removed shared nodes from whichever came later, which could free a Dirichlet node).

### Performance

Unit cube with 560,380 tetrahedra, MATLAB R2026a against ofempy:

| Stage | MATLAB | ofempy |
|---|---|---|
| DOF numbering, degree 1 / 2 | 0.02 s / 0.05 s | 0.00 s / 0.02 s |
| Assemble S + M, degree 1 (98k DOFs) | 0.7 s | 0.6 s |
| Assemble S + M, degree 2 (774k DOFs) | 5.9 s | 3.7 s |
