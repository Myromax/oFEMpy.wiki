`ofempy.preconditioners` has three preconditioners for SciPy's Krylov solvers:

| Class | For | Idea |
|---|---|---|
| `SmoothedAggregationAMG` | symmetric positive definite H1 / mass-type matrices | algebraic multigrid V-cycle |
| `HiptmairXu` | H(curl): curl-curl + mass | auxiliary space method, like hypre's AMS |
| `AdditiveJacobi` | H(curl), especially frequency sweeps | element-block Jacobi plus gradient correction |

All of them have `apply(r)` and `aslinearoperator()`, which gives the `M=` argument of `scipy.sparse.linalg.cg`, `bicgstab`, `gmres` and so on. They accept blocks of right-hand sides and complex vectors (preconditioned by real and imaginary part).

Always run SciPy's solvers inside `blas_threads()` (see [BLAS threads](#blas-threads)):

```python
from ofempy.linalg import blas_threads

with blas_threads():
    x, info = spla.cg(A, b, rtol=1e-8, M=amg.aslinearoperator())
```

## Smoothed aggregation AMG

```python
from ofempy.preconditioners import SmoothedAggregationAMG

amg = SmoothedAggregationAMG(A, theta=0.08, max_coarse=2000, max_levels=15,
                             storage="tril", improve_candidates=4)
amg.complexity()   # operator complexity sum(nnz(A_k)) / nnz(A_1)
```

### Implementation

The setup (Vaněk, Mandel, Brezina), level by level until at most `max_coarse` rows remain:

1. **Strength of connection**: $|a_{ij}| \ge \theta\sqrt{|a_{ii}a_{jj}|}$, made symmetric.
2. **Aggregation**: PyAMG's C++ `standard_aggregation`, the same three-phase greedy algorithm as `SmoothedAggregationAMG.m` (a Python version is the fallback). Nodes without strong connections are not aggregated; they are left to the smoother, as in PyAMG and the SA literature.
3. **Near null space**: the candidate $B$ starts as the constants and is smoothed by `improve_candidates` symmetric Gauss-Seidel sweeps on $AB = 0$ on every level. The aggregate norms of $B$ become the next level's candidate.
4. **Tentative prolongation** $T$: $B$ restricted to each aggregate and normalised.
5. **Smoothed prolongation**: $P = (I - \omega D^{-1}A)\,T$ with $\omega = 4/(3\rho(D^{-1}A))$. The spectral radius is estimated by 15 steps of power iteration from a seeded random vector, so the hierarchy is reproducible.
6. **Galerkin coarse matrix**: $A_c = P^TAP$ (symmetrised).

The coarsest matrix is factorised (`spd_factor`: CHOLMOD if scikit-sparse is installed, otherwise SuperLU with COLAMD ordering).

The V-cycle uses a forward Gauss-Seidel sweep before and a backward sweep after the coarse correction, so it is symmetric and can be used with CG.

**Differences from MATLAB**, both of which reduce the setup cost and iterations at higher degree:

* MATLAB made each node without strong connections a one-node aggregate. At H1 degree 4 this gave an operator complexity of 4.2 instead of 1.3 and a setup of 13 s instead of 1.5 s, with the same iteration count.
* MATLAB used the constants on every level (`improve_candidates=0`). Smoothing the candidate reduces CG iterations with coefficient jumps at degree 2 from 97 to 56 (EQSSolvers example); P1 and the Hiptmair-Xu iteration counts are unchanged.

## Hiptmair-Xu

```python
from ofempy.preconditioners import HiptmairXu

hx = HiptmairXu.from_problem(phys, (phys.S + phys.M).tocsr(),
                             cycle="multiplicative", aux_solver="amg", storage="tril")
with blas_threads():
    x, info = spla.cg(Af, bf, rtol=1e-8, M=hx.aslinearoperator())
```

`from_problem` builds everything from the H(curl) problem and restricts it to the free DOFs; `A` is given on all DOFs and must be real symmetric positive definite. For a complex system $S + i\omega M$, build the preconditioner from $S + \omega M$ and apply it to complex vectors. The lower-level constructor is `HiptmairXu(A, G, Pi)` with everything on the free DOFs.

### Implementation

The preconditioner (Hiptmair & Xu 2007) is

$$B = \text{smoother} + G\,B_G\,G^T + \sum_{d} \Pi_d\,B_d\,\Pi_d^T$$

* $G$ is the **discrete gradient** from H1 into H(curl) (`HCurlElement.ams`). Its first `Nco` columns are the gradients of the nodal hat functions, expressed in the Whitney DOFs (-1 at the first edge node, +1 at the second). Then there is one identity column for each higher-order DOF whose basis function is a gradient; these are marked while the basis is built. Only the columns that vanish on fixed boundaries are kept (`DOFHandler.ams_dofs`), since otherwise $G^TAG$ is singular.
* $\Pi_d$ interpolates the d-th component of continuous piecewise linear vector fields into the Whitney DOFs: the DOF of a linear field $u$ on edge $e$ is $t_e\cdot(u_a + u_b)/2$ (with a factor -1 for the sign convention of the basis). Components that are round-off (edges perpendicular to an axis) are dropped.
* $B_G \approx (G^TAG)^{-1}$ and $B_d \approx (\Pi_d^TA\Pi_d)^{-1}$ are scalar H1-type problems, solved with smoothed aggregation AMG (`aux_solver="amg"`), a factorisation (`"chol"`) or ILU (`"ict"`/`"ilu"`).
* Higher-order modes that are not gradients are handled by the smoother: symmetric Gauss-Seidel on $A$.

With AMG on the auxiliary problems, the iteration count does not grow with the mesh.

Two cycles:

* `"multiplicative"` (default, symmetric): smooth, correct with G, correct with Π, correct with G, smooth backward.
* `"additive"`: symmetric Gauss-Seidel plus both corrections, independently.

Zero columns of $G$ and $\Pi$ are dropped before the auxiliary matrices are formed (`drop_zero_columns`). Transposes are kept as CSC views instead of CSR copies, which would cost 2/3 of $A$'s memory for 0-10 % speed.

### Results

PEC cube with lowest-order H(curl), PCG on $S + M$ to 1e-8:

| | MATLAB (941k free DOFs) | ofempy (978k), `"tril"` | ofempy (978k), `"full"` |
|---|---|---|---|
| iterations | 11 | 11 | 11 |
| setup | 5.6 s | 7.4 s | 6.4 s |
| PCG solve | 3.2 s (0.29 s/it) | 2.9 s (0.27 s/it) | 2.0 s (0.18 s/it) |

PCG iterations under refinement (h = 2, 4, 6, 8), MATLAB in brackets: multiplicative 9/10/11/11 (9/10/11/10), additive 17/21/21/23 (same).

## Additive Jacobi

A two-level additive preconditioner for H(curl):

$$B = \sum_K R_K^T\,(R_K A R_K^T)^{-1}\,R_K + G\,L^{-1}\,G^T, \qquad L = G^TAG$$

The first term inverts the blocks of $A$ on the DOFs of every element (overlapping block Jacobi); the second corrects on the gradient space.

**Single matrix:**

```python
from ofempy.preconditioners import AdditiveJacobi

G = fe.ams(phys)
p = AdditiveJacobi(dofs, A)
p.nodal_solve(G, G.T @ A @ G, dofs.freeDOFs, dofs.ams_dofs(phys))
y = p.preconditioner(r)
```

**Frequency sweep** for $A = S + i\omega M$ (eddy currents). Since $G^TSG = 0$, $L = i\omega\,G^TMG$, which is factorised once for all frequencies; only the element blocks change:

```python
p = AdditiveJacobi(dofs, S, M)
p.gradient_correction(G, M, free, dofs.ams_dofs(phys), solver="ict")
for omega in omegas:
    p.set_frequency(omega)     # blocks of S + omega M, L scaled by 1/(1j omega)
    Af = (S + 1j * omega * M).tocsr()[free][:, free]
    with blas_threads():
        x, info = spla.bicgstab(Af, bf, M=p.aslinearoperator())
```

`gradient_correction` solvers: `"chol"` (factorisation), `"ict"` (ILU; SciPy has no incomplete Cholesky) or `"amg"`. `gradient_solve(rhs)` solves $Lx = \text{rhs}$ accurately, for example to remove the gradient part of a right-hand side (see `examples/HCurl/QuasiStatic/EddyCurrentPreconditioners/eddy_current_sweep.py`).

### Implementation

`extract_blocks` gets all element blocks $A[E_e, E_e]$ at once by binary search in the sorted keys `row * Nd + col` of the CSR nonzeros, one local row at a time to bound the temporary memory. In sweep mode the blocks of $S + iM$ are extracted once and stored as the real part (S) and imaginary part (M); `set_frequency` forms $S + \omega M$ blockwise. The block inverses (`numpy.linalg.inv` batched) are scattered into one sparse matrix on the free DOFs with `bincount` over precomputed keys.

The accurate `gradient_solve` uses CG with AMG when no factorisation is used: PCG with the non-symmetric ILU stagnated at a relative residual of 1e-2 in the eddy-current sweep (MATLAB's `ichol` is symmetric).

## Gauss-Seidel storage

The smoothers of the AMG and Hiptmair-Xu are `ofempy.linalg.SymmetricGaussSeidel` objects. They support two storage modes, chosen with `storage=`:

| | `"tril"` (default) | `"full"` |
|---|---|---|
| Stored | $\mathrm{tril}(A)$ with unit diagonal (CSC) and $\mathrm{diag}(A)$ | $A$ in CSR, not copied if already float64 CSR |
| Sweep | SuperLU's sparse triangular solve, called directly | PyAMG's compiled Gauss-Seidel kernel |
| Speed | baseline | sweeps about 2x, Hiptmair-Xu cycle about 20 % faster |
| Memory | half of $A$ per level, as in MATLAB | the finest matrix is shared with the Krylov solver: less memory in total (H1 degree 2: half) |

In `"tril"` mode the triangular solves call SuperLU's `gstrs` directly on the stored factor. The public `spsolve_triangular` resets the diagonal, checks the format and converts the matrix on every call, which doubles the time. If the private SciPy interface changes, ofempy falls back to `spsolve_triangular` (checked on a small system at import).

## BLAS threads

OpenBLAS starts one thread per core. After every BLAS call of a Krylov loop (vector operations, which are memory-bound), its idle threads keep spinning and slow down the single-threaded sparse kernels (Gauss-Seidel, CSR products) by 10 to 40 %.

`ofempy.linalg.blas_threads(limit=1)` limits the BLAS threads inside a `with` block (threadpoolctl). ofempy uses it for its own Krylov loops: `solve` and `parabolic_solve` with `method="cg"`, `gradient_solve`, the P1 projections in `tools`, and `lobpcg_mod_proj`. The limit is `ofempy.linalg.KRYLOV_BLAS_THREADS` (default 1; `None` turns it off).

Wrap your own solver calls the same way. Limiting inside the preconditioner would not help: the spinning comes from the solver's own BLAS calls.

Measured on 32 cores, without the limit: Hiptmair-Xu PCG 3.2 s instead of 2.9 s (`"tril"`) and 2.4 s instead of 2.0 s (`"full"`); CG with AMG on a 54k-DOF 3D heat problem 0.41 s instead of 0.27 s; LOBPCG for the degree-2 cavity 4.8 s instead of 2.9 s.

## Other helpers in `ofempy.linalg`

* `spd_factor(A)`: CHOLMOD if scikit-sparse is installed, otherwise SuperLU with COLAMD (far less fill than MMD on 3D FEM matrices: H(curl) degree 2 has 4x less fill and factorises 15x faster)
* `ilu_factor(A, drop_tol)`: ILUT as a stand-in for MATLAB's `ichol(..., 'ict')`
* `real_matvec(A, x)`: real matrix times complex vector as two real products. SciPy converts the matrix to complex on every such product; this is about twice as fast.
* `symmetrize`, `is_symmetric`, `drop_zero_columns`
