`ofempy.gpu` runs the AMG and Hiptmair-Xu cycles on a GPU with CuPy, on AMD (ROCm) or NVIDIA (CUDA) hardware. The hierarchies are set up on the CPU and copied to the device once; only the cycles run on the GPU.

CuPy is not a dependency of ofempy; install the CuPy build that matches your GPU platform.

## Usage

```python
import cupy
import cupyx.scipy.sparse.linalg as cla
import ofempy.gpu
from ofempy.preconditioners import HiptmairXu

hx = HiptmairXu.from_problem(phys, A)                    # setup on the CPU
dhx = ofempy.gpu.DeviceHiptmairXu(hx, smoother="chebyshev", cycle="multiplicative")

free = phys.DOFs.freeDOFs
Af = ofempy.gpu.device_csr(A.tocsr()[free][:, free])
b = cupy.asarray(phys.b[free])
x, info = cla.cg(Af, b, M=dhx.aslinearoperator())
u_free = cupy.asnumpy(x)
```

For H1 problems, `ofempy.gpu.DeviceAMG(amg, smoother="chebyshev")` does the same with a `SmoothedAggregationAMG`.

| Class / function | Purpose |
|---|---|
| `DeviceAMG(amg, smoother="chebyshev", **options)` | V-cycle of a CPU `SmoothedAggregationAMG` |
| `DeviceHiptmairXu(hx, smoother="chebyshev", cycle="additive", **options)` | Hiptmair-Xu cycle; `hx` must use `aux_solver="amg"` |
| `device_csr(M)` | a SciPy matrix as a CuPy CSR matrix with 32-bit indices |
| `color_rows(A)` | row colouring for multicolour Gauss-Seidel |

`xp=numpy` runs the same code on the CPU with NumPy and SciPy, which is useful for tests and comparisons.

## Smoothers

Gauss-Seidel, the smoother of the CPU versions, updates one row after another and cannot run in parallel. On the GPU it is replaced by one of three parallel smoothers. All of them keep the cycles symmetric, so they can be used with CG.

| `smoother=` | Method |
|---|---|
| `"l1jacobi"` | Jacobi with the l1 row sums $\sum_j \lvert a_{ij}\rvert$ as the diagonal; converges without damping (Baker, Falgout, Kolev, Yang 2011) |
| `"chebyshev"` | Chebyshev polynomial of degree `degree` (default 2) in $D^{-1}A$ on $[0.3, 1.1]\cdot\lambda_\max(D^{-1}A)$, as in hypre's AMS; $\lambda_\max$ by 20 steps of power iteration |
| `"mcgs"` | multicolour Gauss-Seidel: rows of one colour do not couple, so each colour is one parallel update; forward sweep before, backward sweep after the coarse correction |

The row colouring (`color_rows`) is Jones-Plassmann: in each round, the uncoloured rows whose random weight is larger than that of all their uncoloured neighbours form an independent set and get the next colour.

## Cycles

* `DeviceAMG`: the CPU hierarchy (matrices, prolongations), the chosen smoother on every level, and the coarsest level solved with its dense inverse (at most `max_coarse` rows).
* `DeviceHiptmairXu`, `cycle="additive"`: smoother + G-correction + Π-corrections, all independent.
* `DeviceHiptmairXu`, `cycle="multiplicative"`: smooth, G, Π, G, smooth, as on the CPU. The auxiliary problems are `DeviceAMG` V-cycles with the same smoother.

## Results

PEC cube with lowest-order H(curl), 978k free DOFs, CG to 1e-8. Radeon RX 7900 GRE, ROCm 7.0, CuPy 14 (`examples/HCurl/QuasiStatic/EddyCurrentPreconditioners/gpu_hiptmair_xu.py`):

| Preconditioner | Iterations | Solve | Per iteration |
|---|---|---|---|
| CPU, multiplicative, Gauss-Seidel | 11 | 3.13 s | 285 ms |
| GPU, Jacobi only | 1456 | 1.35 s | 1 ms |
| GPU, additive, l1-Jacobi | 31 | 0.19 s | 6 ms |
| GPU, additive, Chebyshev | 21 | 0.19 s | 9 ms |
| GPU, additive, multicolour GS | 23 | 11.9 s | 519 ms |
| GPU, multiplicative, l1-Jacobi | 18 | 0.18 s | 10 ms |
| **GPU, multiplicative, Chebyshev** | **9** | **0.14 s** | 15 ms |
| GPU, multiplicative, multicolour GS | 11 | 7.2 s | 651 ms |

The CPU setup (7.9 s) is shared. Copying to the device and setting up the smoothers adds 2-4 s (multicolour Gauss-Seidel: 22 s for the colouring).

**Recommendation**: Chebyshev in the multiplicative cycle, 22x faster than the CPU solve. Multicolour Gauss-Seidel needs as few iterations as Gauss-Seidel, but launches small kernels for every colour and is slow.

## Pitfalls

* **64-bit indices**: CuPy's sparse products silently return wrong results with 64-bit indices (seen with ROCm and CuPy 14 for the discrete gradient). `device_csr` and the classes above convert to 32-bit indices and raise an error if a matrix is too large for them. Use `device_csr` for your own matrices too.
* **Kernel compilation**: ROCm compiles every kernel at first use, about 20 s each. Keep CuPy's kernel cache between runs.

## Example

`examples/H1/Static/PlanarCapacitorCUDA` solves an H1 problem with CG on the GPU (CPU if CuPy or a device is missing). `examples/H1/QuasiStatic/EQSSolvers` compares SuperLU, CG with Jacobi, ofempy's AMG and PyAMG, in float64, float32 and mixed precision, on the CPU and with CuPy.
