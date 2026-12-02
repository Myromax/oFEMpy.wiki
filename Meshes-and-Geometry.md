The `Geometry` class (`ofempy/geometry.py`) holds a mesh of triangles (2D) or tetrahedra (3D) together with its topology (edges, faces), the Jacobians of the element maps, and the named parts, boundaries and regions of interest.

## Loading a mesh

| Method | Source |
|---|---|
| `Geometry.from_gmsh(dim=None)` | the current gmsh model, without a file |
| `Geometry.from_msh(path)` | a `.msh` file, read through gmsh |
| `Geometry.from_geo(path, dim=None, **numbers)` | a `.geo` file, meshed through the gmsh API |
| `Geometry.from_inp(path)` | an Abaqus `.inp` file from Cubit / Trelis |
| `Geometry.hypercube(x0, extent=1.0, symmetric=False)` | the unit square (2 or 4 triangles) or cube (6 tetrahedra) |

### From the gmsh API

```python
import gmsh
from ofempy import Geometry

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
try:
    s = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [s], name="M:Plate")
    gmsh.model.addPhysicalGroup(1, [4], name="BD:Hot")
    gmsh.model.addPhysicalGroup(1, [2], name="BD:Cooled")
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.05)
    gmsh.model.mesh.generate(2)
    mesh = Geometry.from_gmsh()
finally:
    gmsh.finalize()
```

`from_gmsh` needs an initialised gmsh with a meshed model of linear simplices. If the model has `M:` groups, only their elements form the mesh (like a `.msh` file that stores physical groups only). Otherwise every element of dimension `dim` is used.

### From a `.geo` file with parameters

```python
mesh = Geometry.from_geo("coil.geo", h=0.02, radius=0.1)
```

The keyword arguments set gmsh parser variables before the file is read, like `gmsh -setnumber`. To be overridable, a variable has to be declared in the `.geo` file with `DefineConstant[h = 0.05];`. Merged files (`Merge "part.brep"`) are found relative to the `.geo` file. No `.msh` file is written.

> After a parse error in a `.geo` file, gmsh 4.15 cannot parse another `.geo` file in the same process. Restart Python.

### From Cubit / Trelis

`from_inp` reads the Abaqus keywords Cubit writes, with a pure Python parser (`ofempy/io/inp.py`):

* `*NODE`, and `*ELEMENT` with one element set per part
* `*ELSET`, including `GENERATE`
* `*SURFACE` side sets (an element set or element id plus a face label `E1`..`E3` / `S1`..`S4`), which become boundaries
* `*SOLID SECTION` / `*SHELL SECTION` (part → material) and `*MATERIAL` with its property keywords

When a part has a section, its material is attached to the part as a `Material` with the Abaqus property names (`ELASTIC`, `DENSITY`, `CONDUCTIVITY`, `SPECIFIC_HEAT`, ...) and the material `name`.

### Structured meshes

```python
mesh = Geometry.hypercube([0, 0, 0], 1.0)   # 6 tetrahedra
for _ in range(3):
    mesh.uniform_refine()                    # 6 * 8^3 = 3072 tetrahedra
```

The hypercube has one part, `hypercube`, and one boundary, `boundary`. This is useful for tests and convergence studies.

## Parts, boundaries and regions

gmsh physical groups are named with a prefix:

| Prefix | Becomes | Contains |
|---|---|---|
| `M:<name>` | `mesh.parts` (`Part`) | indices of the top-dimension elements; carries `material` and `force` |
| `BD:<name>` | `mesh.bd` (`Boundary`) | node tuples of the boundary cells (edges in 2D, triangles in 3D); carries `condition` |
| `ROI:`, `ROI1:`, `ROI2:` | `mesh.roi` (`Region`) | node tuples of the group's elements, of any dimension |

Groups without one of these prefixes are ignored. In the code you refer to parts and boundaries without the prefix:

```python
mesh.set_material("Plate", Material(k=50.0))
mesh.boundary("Hot")          # the Boundary object
```

Materials, forces and boundary conditions are stored **on the mesh**, not on the problem. To build a second problem on the same mesh, reset them first:

```python
for p in mesh.parts:
    p.material = None
    p.force = None
for b in mesh.bd:
    b.condition = None
```

## Mesh data

After loading, `prepare_mesh()` has built:

| Attribute | Shape | Meaning |
|---|---|---|
| `co` | `(Nco, dim)` | node coordinates |
| `el` | `(Nint, dim+1)` | element nodes, reordered (see below) |
| `ed`, `el2ed` | `(Ned, 2)`, `(Nint, 3 or 6)` | edges (sorted node pairs) and the edges of each element |
| `fa`, `el2fa`, `fa2ed` | `(Nfa, 3)`, `(Nint, 4)`, `(Nfa, 3)` | faces (3D) |
| `refTet` | `(Nint,)` | basis variant, 0 or 1 |
| `Dk`, `DinvT`, `detD` | `(Nint, d, d)`, `(Nint, d, d)`, `(Nint,)` | Jacobian, its inverse transpose, signed determinant |

`Nco`, `Nint`, `Ned` and `Nfa` are properties.

## Implementation

### Vertex order and `refTet`

The hierarchical bases of higher order need a consistent orientation of every edge and face shared by two elements. ofempy uses the same approach as oFEM (`reorderAC`):

1. Rotate the vertices of each element until the smallest global vertex index is local vertex 0. In 3D only cyclic permutations of three vertices are used, so the orientation of the tetrahedron is preserved.
2. Rotate local vertices 1..n-1 until the largest global index is the last local vertex.

After this, only the relative order of local vertices 1 and 2 is unknown. `refTet[e] = 1` if `el[e, 1] > el[e, 2]`. The element classes build two variants of their basis, and each element uses the one its `refTet` selects. In 1D and 2D both variants are identical; in 3D variant 1 swaps the roles of local vertices 1 and 2 for edges and faces.

Both steps are vectorised: each loop rotates all elements that are not yet in order at once, and needs at most 3 passes.

### Edges and faces

Edges are found by sorting the local node pairs of every element and taking unique rows. To avoid a slow `unique(..., axis=0)`, each pair is encoded as one int64 key, `a * Nco + b`. The resulting `ed` is sorted lexicographically, as in MATLAB's `unique(..., 'rows')`.

Faces use the key `edge_index(a, b) * Nco + c` (the edge of the two smallest vertices, then the largest vertex). This keeps the lexicographic order without int64 overflow, even for large meshes.

`edge_index`, `face_index` and `element_index` look up node tuples in any vertex order with a binary search on these sorted keys. They return -1 for tuples that are not mesh entities.

### Jacobians

For an element with vertices $x_0, \dots, x_d$, the affine map from the reference simplex is $F(\hat x) = x_0 + D_k \hat x$ with $D_k = [x_1 - x_0, \dots, x_d - x_0]$. `jacobian_data()` stores `Dk`, the signed `detD`, and `DinvT` $= D_k^{-T}$ (batched `numpy.linalg.inv`).

### Uniform refinement

`uniform_refine()` splits every triangle into 4 and every tetrahedron into 8 (red refinement). The new nodes are the edge midpoints, numbered `Nco + e` for edge `e`. Child `k` of element `e` is element `e + k*Ne`, as in MATLAB. Parts, boundaries and regions of interest are refined along.

The inner octahedron of a tetrahedron is split along the diagonal between the midpoints of edges (0,2) and (1,3). MATLAB's `uniform_refine.m` used a child that does not contain this diagonal and overlaps its neighbours, which makes the mesh non-conforming. That bug is fixed here and in oFEM.

### Other helpers

* `boundary_cells()`: the edges (2D) or faces (3D) that belong to exactly one element
* `face_elements()`: the two elements of every face (3D) or edge (2D), -1 on the boundary
* `barycentric_coordinates(x, idx)`: barycentric coordinates of points in given elements
* `show()`: matplotlib plot (2D triangles, 3D edges)
* `export_vtu(path, point_data, cell_data)`: see [Post-processing and Export](Post-processing-and-Export)

### Memory

Connectivity arrays are `int32` (MATLAB stores doubles), which halves their memory. Loading a 560k-tetrahedra mesh takes 1.5 s (MATLAB: 2.9 s).

### Meshes for MATLAB

oFEM's MEX reader only reads MSH 2.2 and hangs on MSH 4.1 files. To write a mesh that MATLAB will read:

```python
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write("mesh.msh")
```
