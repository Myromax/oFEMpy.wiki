`ofempy.solvers.lobpcg_mod_proj` computes the smallest eigenvalues of Maxwell-type problems

$$S\,x = \lambda\,M\,x$$

where $S$ is the curl-curl matrix and $M$ the mass matrix of an H(curl) discretisation. The curl-curl operator has a huge null space (all gradients), so a plain eigensolver would return many zero eigenvalues. `lobpcg_mod_proj` projects the gradients out in every iteration.

## Example: 2D PEC resonator

The square $[-\pi/2, \pi/2]^2$ with $n\times E = 0$ has the eigenvalues $m^2 + n^2 = 1, 1, 2, 4, 4, 5, 5, 8, \dots$ (from `examples/HCurl/FullWave/MaxwellEigenvalue2D/rect.py`):

```python
import numpy as np
import scipy.sparse as sps
from ofempy import DirichletEdge, DOFHandler, HCurlElement, Material, PhysicalProblem
from ofempy.solvers import lobpcg_mod_proj

fe = HCurlElement(2, 2).compute_basis()
dofs = DOFHandler(mesh)
dofs.attach(fe)
mesh.set_material("Domain", Material(stiff=1.0, mass=1.0))
resonator = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=True)
resonator.set_para_s("stiff")
resonator.set_para_m("mass")
resonator.set_boundary_condition(DirichletEdge(0, "PEC", mesh))
resonator.attach_dof_handler(dofs)
dofs.generate_dofs()
resonator.assemble()

Y = sps.csc_array(fe.ams(resonator))[:, dofs.ams_dofs(resonator)]      # discrete gradients
X = np.random.default_rng(0).standard_normal((dofs.Nd, 14))  # 14 search vectors
x, lam, errors, lam_history = lobpcg_mod_proj(
    X, resonator.S, resonator.M, 7, 50, 1e-9, Y, dofs.freeDOFs, Y.T @ resonator.M @ Y)
```

## Arguments

```python
X, l, Wn, lh = lobpcg_mod_proj(X, S, M, n, maxit, tol, Y, dofs, YMY=None,
                               preconditioner="chol", drop_tol=1e-3, verbose=True)
```

| Argument | Meaning |
|---|---|
| `X` | initial block, on all DOFs or only the free ones; its m columns are the search space |
| `S`, `M` | stiffness and mass matrix on all DOFs |
| `n` | number of wanted eigenpairs, n ≤ m |
| `maxit`, `tol` | maximum iterations; tolerance on the relative backward error $\lVert Sx - \lambda Mx\rVert / ((\lVert S\rVert + \lvert\lambda\rvert\lVert M\rVert)\lVert x\rVert)$ |
| `Y` | discrete gradients, columns vanishing on the non-free DOFs |
| `dofs` | free DOFs |
| `YMY` | $Y^TMY$, computed if `None` |
| `preconditioner` | `"chol"` (exact solve with $S + M$), `"ict"` (ILU of $S + M$), or a callable applying an approximation of $(S+M)^{-1}$ on the free DOFs to a block, for example `HiptmairXu.from_problem(phys, S + M).apply` for large problems |

Returns the M-orthonormal Ritz vectors on the free DOFs, the Ritz values `l` `(m,)`, the backward errors per iteration `Wn` `(iterations, m)` and the Ritz values per iteration `lh`.

The argument order differs from MATLAB's `(X, S, M, C, n, maxit, tol, Y, YMY, dofs)`: the unused `C` is dropped and `dofs` comes before `YMY`.

## Practical notes

* Use more search vectors than wanted eigenpairs (for example 14 for 7) for faster convergence.
* On coarse meshes, use degree ≥ 2. If the search space is larger than the number of non-gradient DOFs, LOBPCG returns spurious zero eigenvalues (as in MATLAB).
* For 3D problems with many DOFs, pass a Hiptmair-Xu preconditioner instead of `"chol"`.

## Implementation

The solver is a port of `lobpcgModProj.m`:

1. **Projection** onto the M-orthogonal complement of the gradients: $U \leftarrow U - Y\,(Y^TMY)^{-1}\,Y^TMU$. $Y^TMY$ is factorised once (`spd_factor`). Zero gradient columns are removed first; they would make $Y^TMY$ singular.
2. **Initial block**: M-orthonormalise, project, M-orthonormalise again, Rayleigh-Ritz.
3. **Each iteration**:
   * residuals $W = SX - MX\Lambda$ and their backward errors
   * **soft locking in order**: eigenpairs that converged, in ascending order, are removed from the active set; convergence is only accepted with freshly computed products $SX$, $MX$
   * the carried products $SX$, $MX$, $SP$, $MP$ are recomputed every 10 iterations to limit drift
   * precondition the active residuals, project out gradients, M-orthogonalise against $[X, P]$ and drop dependent columns
   * **Rayleigh-Ritz** on the M-orthonormal basis $[X, W, P]$; the new search directions $P$ come from the $W$ and $P$ parts of the Ritz vectors
4. **Orthonormalisation** with SVQB (eigendecomposition of the scaled Gram matrix), repeated until $\lVert U^TMU - I\rVert \le \tau$ or the error stops halving. Small Gram eigenvalues are clamped, or the columns dropped.

Matrix 2-norms of tall blocks are computed from their small Gram matrices. The norms $\lVert S\rVert$ and $\lVert M\rVert$ for the backward error are estimated once with `eigsh`.

The whole iteration runs inside `krylov_threads()` (one BLAS thread), which saved 20-40 % on the cavity example.

## Verification

For MaxwellEigenvalue2D at degree 0 to 2, the eigenvalues are identical to those of MATLAB's `lobpcgModProj` and of a dense eigensolver. Convergence studies in mesh size and degree are in `examples/HCurl/FullWave/MaxwellEigenvalue2D/run_convergence.py` and `examples/HCurl/FullWave/RectangularCavityConvergence/`.
