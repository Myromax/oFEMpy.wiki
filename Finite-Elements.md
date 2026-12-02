ofempy has three families of finite elements on triangles and tetrahedra, all with hierarchical bases of arbitrary polynomial degree:

| Class | Space | Degrees | Dimensions | Typical use |
|---|---|---|---|---|
| `H1Element(dim, p)` | $H^1$, continuous | p ≥ 1 | 1, 2, 3 | potentials, temperature, diffusion |
| `HCurlElement(dim, p)` | $H(\mathrm{curl})$, tangentially continuous (Nédélec) | p ≥ 0 | 2, 3 | electric field, vector potential, eddy currents, Maxwell eigenvalues |
| `HDivElement(dim, p)` | $H(\mathrm{div})$, normally continuous | p ≥ 0 | 2, 3 | fluxes, Darcy velocity, mixed formulations |

```python
from ofempy import H1Element, HCurlElement, HDivElement

fe = H1Element(3, 2).compute_basis()
fe.DOFsPerElement   # 10
```

## Degrees of freedom per element

The bases are hierarchical: the DOFs belong to vertices, edges, faces and the element interior, and raising the degree adds functions without changing the lower ones.

**H1** (`nodeDOFs` = 1, `edgeDOFs` = p-1, `faceDOFs` = (p-1)(p-2)/2 in 3D):

| p | 2D total | 3D total |
|---|---|---|
| 1 | 3 | 4 |
| 2 | 6 | 10 |
| 3 | 10 | 20 |
| 4 | 15 | 35 |

**H(curl)** (`edgeDOFs` = p+1). Degree 0 are the Whitney functions (lowest-order Nédélec); degree p ≥ 1 spans the complete polynomials of degree p.

| p | 2D: edge / interior / total | 3D: edge / face / interior / total |
|---|---|---|
| 0 | 1 / 0 / 3 | 1 / 0 / 0 / 6 |
| 1 | 2 / 0 / 6 | 2 / 0 / 0 / 12 |
| 2 | 3 / 3 / 12 | 3 / 3 / 0 / 30 |
| 3 | 4 / 8 / 20 | 4 / 8 / 4 / 60 |

**H(div)**. In 2D the DOFs sit on edges (the basis is the rotated H(curl) basis); in 3D on faces.

| p | 2D: edge / interior / total | 3D: face / interior / total |
|---|---|---|
| 0 | 1 / 0 / 3 | 1 / 0 / 4 |
| 1 | 2 / 0 / 6 | 3 / 0 / 12 |
| 2 | 3 / 3 / 12 | 6 / 6 / 30 |
| 3 | 4 / 8 / 20 | 10 / 20 / 60 |

## Evaluating the basis

All bases are evaluated at many reference points at once. The first axis is the `refTet` variant (see [Meshes and Geometry](Meshes-and-Geometry#vertex-order-and-reftet)):

| Method | Shape |
|---|---|
| `H1Element.phi(l)` | `(2, Nq, 1, Ns)` |
| `H1Element.dphi(l)` | `(2, Nq, dim, Ns)` |
| `HCurlElement.N(l)` | `(2, Nq, dim, Ns)` |
| `HCurlElement.curlN(l)` | `(2, Nq, 1, Ns)` in 2D, `(2, Nq, 3, Ns)` in 3D |
| `HDivElement.N(l)` | `(2, Nq, dim, Ns)` |
| `HDivElement.divN(l)` | `(2, Nq, 1, Ns)` |

`l` has shape `(Nq, dim)`: reference coordinates, with the barycentric coordinate of vertex 0 being `1 - l.sum(axis=1)`. The symbolic forms are also kept (`phi_sym`, `dphi_sym` for H1, `basis.fields` and `basis.ops` for the vector elements).

To evaluate a solution in physical coordinates, use `fe.evaluate(phys, u, l)` (H(curl) and H(div)), which returns the points, the field, and its curl or divergence in every element. See [Post-processing and Export](Post-processing-and-Export).

## Implementation

### Building the bases with sympy

oFEM loads precomputed element files. ofempy builds the bases symbolically with sympy on the first `compute_basis()` call and turns them into vectorised NumPy functions with `sympy.lambdify`. This takes from a fraction of a second up to a few seconds (H1 degree 6, or H(curl) degree 4 in 3D).

The result is cached per `(class, dim, degree)` for the life of the process (`elements/base.py: cached_basis`). Later `compute_basis()` calls on a new element of the same kind copy the cached attributes, so a parameter study that builds many problems pays the cost once.

### Legendre polynomials

`ofempy/legendre.py` (port of `LegPoly.m`) generates, symbolically in `x` and `t`:

* `leg[n]`: Legendre polynomials $P_n(x)$, by Bonnet's recursion
* `legS[n]`: scaled Legendre polynomials $t^n P_n(x/t)$
* `legInt[n]`: integrated Legendre polynomials, vanishing at $x = \pm 1$
* `legIntS[n]`: scaled integrated Legendre polynomials, vanishing at $x = \pm t$

The scaled versions are the building blocks of the edge, face and interior functions: substituting barycentric coordinates, for example $x = \lambda_b - \lambda_a$ and $t = \lambda_a + \lambda_b$, gives a polynomial that vanishes on every edge and face not containing that edge.

### H1 basis

With barycentric coordinates $\lambda_0, \dots, \lambda_d$, the basis is (Schöberl / Zaglmayr type):

* **Vertex functions**: $\lambda_i$
* **Edge functions** on edge (a, b), degree i: $\mathrm{legIntS}_{i+1}(\lambda_b - \lambda_a, \lambda_a + \lambda_b)$, i = 0..p-2
* **Face functions** (3D) on face (a, b, c): an edge function of (a, b) times $\lambda_c \cdot \mathrm{legS}_j(2\lambda_c - s, s)$, with $s = \lambda_a + \lambda_b + \lambda_c$
* **Interior functions**: products of the edge, face and $\lambda_3\, P_k(2\lambda_3 - 1)$ factors

The order per element is vertices, edges (degree first, then edge), faces (face first, then degree), interior, as in `H1Element.m`.

### H(curl) basis

* **Edge functions**: the Whitney functions $\lambda_b \nabla\lambda_a - \lambda_a \nabla\lambda_b$, followed by the gradients of the H1 edge functions, so `edgeDOFs` = p + 1
* **Face and interior functions**: gradients of H1 face and interior functions, plus non-gradient combinations such as $\nabla m \cdot n - m \nabla n$

While building the basis, every function that is a gradient is marked (`_face_grad`, `_interior_grad`). `ams(phys)` uses these marks to build the discrete gradient $G$ that maps H1 into H(curl) (see [Preconditioners](Preconditioners)). MATLAB's `AMS.m` derived the gradient columns from a stencil, which has the wrong size for 2D interior functions of degree ≥ 3; marking them during construction avoids that.

### H(div) basis

* **2D**: the H(curl) basis rotated by $R = \begin{pmatrix}0 & 1\\ -1 & 0\end{pmatrix}$. The divergence of the rotated field is the curl of the original.
* **3D**: face functions (the lowest-order Raviart-Thomas function $\lambda_a \nabla\lambda_b \times \nabla\lambda_c + \dots$, then cross products of gradients and curls of higher-order terms), and interior functions as in `HDivElement.m`.

### Piola maps

The reference functions are mapped to each element as follows:

| Element | Field | Derivative |
|---|---|---|
| H1 | $\hat\phi$ | $\nabla\phi = D_k^{-T}\hat\nabla\hat\phi$ |
| H(curl) (covariant) | $N = D_k^{-T}\hat N$ | 2D: $\mathrm{curl}\,N = \widehat{\mathrm{curl}}\,\hat N / \det D_k$; 3D: $D_k\,\widehat{\mathrm{curl}}\,\hat N / \det D_k$ |
| H(div) (contravariant) | $N = D_k \hat N / \det D_k$ | $\mathrm{div}\,N = \widehat{\mathrm{div}}\,\hat N / \det D_k$ |

The signed determinant keeps the orientation right for elements with negative orientation.

### Element integrals

Each element class implements:

| Method | Integral |
|---|---|
| `assemble_stiffness(phys, pIdx, mat)` | H1: $\int \mathrm{mat}\,\nabla\phi_j\cdot\nabla\phi_i$; H(curl): $\int \mathrm{mat}\,\mathrm{curl}\,\phi_j\cdot\mathrm{curl}\,\phi_i$; H(div): $\int \mathrm{mat}\,\mathrm{div}\,\phi_j\,\mathrm{div}\,\phi_i$ |
| `assemble_mass(phys, pIdx, mat)` | $\int \mathrm{mat}\,\phi_j\cdot\phi_i$ |
| `volume_force(phys, f, pIdx)` | $\int f\cdot\phi_i$ |
| `HCurlElement.assemble_velocity_term(phys, pIdx, mat, vel)` | $\int \phi_i\cdot\mathrm{mat}\,(v\times\mathrm{curl}\,\phi_j)$ for a constant velocity $v$ |
| `HCurlElement.derivative_force(phys, f, pIdx)` | $\int f\cdot\mathrm{curl}\,\phi_i$ |

The quadrature orders `degreeStiff` (2p-2) and `degreeMass` (2p) are exact for constant materials on affine elements. How these integrals become global matrices is described in [Problems and Assembly](Problems-and-Assembly).

## Quadrature

`gauss_simplex(dim, order)` (`ofempy/quadrature.py`, port of `gaussSimplex.m`) returns weights `w` `(Nq,)` and points `l` `(Nq, dim)` on the reference simplex, exact for polynomials of degree ≤ `order`:

```python
from ofempy import gauss_simplex
import numpy as np

w, l = gauss_simplex(2, 4)    # 6 points, exact up to degree 4
w.sum()                        # 0.5, the area of the reference triangle

# integrate f over the mesh: f has shape (Ne, Nq)
total = np.einsum("q,eq,e->", w, f, np.abs(mesh.detD))
```

| dim | Rules | Maximum order |
|---|---|---|
| 1 | Gauss-Legendre with ⌈(order+1)/2⌉ points | 50 |
| 2 | symmetric rules (orbits `c3`, `s21`, `s111`) | 12 |
| 3 | symmetric rules (orbits `c4`, `s31`, `s22`, `s211`, `s1111`) | 12 |

The 2D and 3D rules are those of `gaussSimplex.m`, mostly from PHG. They are stored as symmetry orbits of barycentric coordinates and expanded with all distinct permutations, then cached (`lru_cache`).

Two differences from MATLAB: `l` has points as rows, and in 1D `order` is the polynomial degree (as in 2D and 3D), not the number of points.
