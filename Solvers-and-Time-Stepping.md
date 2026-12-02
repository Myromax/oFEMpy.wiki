`PhysicalProblem` solves static problems with `solve()` and parabolic (diffusion-type) problems with `parabolic_solve()`. For other systems, such as complex frequency-domain H(curl) problems with a preconditioner, you solve on the free DOFs yourself.

## Static problems: `solve()`

```python
u = phys.solve(matrix=None, method="direct", tol=1e-10, maxiter=5000)
```

| Argument | Meaning |
|---|---|
| `matrix` | the system matrix; default `S` |
| `method` | `"direct"` (SuperLU) or `"cg"` (conjugate gradients with smoothed aggregation AMG) |
| `tol`, `maxiter` | for CG |

`solve` restricts the system to the free DOFs, solves, and writes the result into `phys.u`, which keeps the Dirichlet values on the fixed DOFs.

### Which matrix

By default only `S` is used, as in MATLAB. Pass a different matrix when the problem has other terms:

```python
phys.solve(matrix=phys.system_matrix())         # S + M + D + M_robin
phys.solve(matrix=phys.S + phys.M_robin)         # static with Robin, ignoring M
phys.solve(matrix=phys.S + 1j * omega * phys.M)  # time-harmonic: u becomes complex
```

### Direct or CG

SuperLU is fine in 2D and for small 3D problems. In 3D and at higher degree its fill-in grows quickly: 54k DOFs in 3D take about 40 s. `method="cg"` runs CG with a smoothed aggregation AMG preconditioner, which needs a symmetric positive definite matrix and scales much better. The AMG uses `storage="full"` and shares the finest matrix with CG (see [Preconditioners](Preconditioners)).

## Time stepping: `parabolic_solve()`

```python
from ofempy import InitialCondition

phys = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=True)
...
phys.assemble()
u = phys.parabolic_solve(InitialCondition(20.0), timesteps=100, dt=60.0,
                         folder="export/heat", file="step", name="T",
                         callback=lambda i, t, u: print(i, t, u.max()))
```

This runs implicit Euler for

$$M\,\frac{du}{dt} + (S + M_\text{robin})\,u = b$$

* `init`: an `InitialCondition` or its value: a constant, or a full DOF vector. For H1 a constant sets only the vertex DOFs, which represents a constant exactly in the hierarchical basis.
* `folder`: if given, `u` is exported after every step to `folder/<file><i>.vtu` (i = 0 is the initial value).
* `callback(i, t, u)`: called after every step, including step 0.
* `method`: `"direct"` factorises once for all steps; `"cg"` sets up the AMG once and starts each step from the previous solution.

The problem needs a mass matrix (`has_mass=True`). Dirichlet values stay constant in time.

## Solving yourself

For systems `solve()` does not cover, such as a complex eddy-current problem with a Hiptmair-Xu preconditioner, restrict to the free DOFs and write back into a full vector:

```python
import scipy.sparse.linalg as spla
from ofempy.linalg import blas_threads
from ofempy.preconditioners import HiptmairXu

free = dofs.freeDOFs
Af = (phys.S + 1j * omega * phys.M).tocsr()[free][:, free]
hx = HiptmairXu.from_problem(phys, (phys.S + omega * phys.M).tocsr())
with blas_threads():
    x, info = spla.bicgstab(Af, phys.b[free].astype(complex), rtol=1e-8,
                            M=hx.aslinearoperator(dtype=complex))
u = np.zeros(dofs.Nd, dtype=complex)
u[free] = x
```

If the problem has nonzero Dirichlet values, use `phys.b` (already lifted with `system_matrix()`) only if your matrix is `system_matrix()`. Otherwise lift with your own matrix: `b = phys.b + phys.system_matrix() @ uD - A @ uD`, with `uD` the Dirichlet values (`phys.u` with the free entries set to 0).

## Implementation

### Lifting with the solved matrix

`assemble()` lifts the Dirichlet values with `system_matrix()`. If `solve()` is given a different matrix `A` (including the default `S` while a mass or Robin matrix exists), `_lifted_rhs` redoes the lifting:

$$b_A = b + (S + M + D + M_\text{robin})\,u_D - A\,u_D$$

MATLAB's `Physical_Problem` lifted with `S + M + D + M_robin` but solved with `S`, which gives wrong Dirichlet contributions when other terms exist.

### Complex systems

The type of `u` follows the matrix and the right-hand side (`numpy.result_type`), so `solve(matrix=S + 1j*omega*M)` returns a complex `u`.

### Time stepping

`parabolic_solve` first removes the Dirichlet lifting from `b` to get the natural right-hand side $b_\text{nat} = b + (S+M+D+M_\text{robin})u_D$. With $A = S + M/\Delta t + M_\text{robin}$ it precomputes $b_\text{nat} - A\,u_D$ and in every step solves

$$A_{ff}\,u_f = \left(b_\text{nat} - A u_D + \tfrac{M}{\Delta t} u^{n}\right)_f$$

With `method="direct"` the factorisation (`splu`) is computed once; with `"cg"` the AMG hierarchy is built once and every step starts from the previous solution, so later steps need few iterations.

### CG with AMG

`_amg_cg` builds `SmoothedAggregationAMG(A, storage="full")` and runs SciPy's `cg` inside `krylov_threads()`, which limits BLAS to one thread (see [Preconditioners](Preconditioners#blas-threads)). It warns if CG does not converge.
