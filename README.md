# so-kernels

`so-kernels` is the Python-facing operator and sampling package used by the
RSRS workflow. It composes two independent native backends:

- [Bempp-rs](https://github.com/ignacia-fp/bempp-rs-for-rsrs) for boundary
  spaces, quadrature maps, singular terms, and near-field corrections;
- [KiFMM-rs](https://github.com/ignacia-fp/kifmm) for reusable
  particle FMM evaluations.
- [Optimized Bempp-cl](https://github.com/ignacia-fp/bempp-cl) for the
  Python boundary operators with KiFMM or ExaFMM used by `rsrs-exps`.

The backends remain separate repositories. This package owns their stable
Python API, matrix-free operator composition, sample generation, validation,
and cache-facing conventions.

## Local development

The expected sibling layout is:

```text
WIP/
  bempp-rs/
  kifmm/
  bempp-cl/
  so-kernels/
  rsrs/
  rsrs-exps/
```

Clone KiFMM at `3c0328a354e452af3890fb1ddf4d0751b1c536ff` and Bempp-cl at
`9ac86a1bad593a41e7c810cac6e3d25041f6ef92`. These are the tested optimized
revisions. Using a Python environment supported by the selected backends, run:

```bash
bash scripts/install-backends.sh \
    --python /path/to/venv/bin/python \
    --editable
```

This builds the low-level Bempp-rs wrappers, the optimized native KiFMM shared
library with SLEEF and OpenBLAS, the optimized Bempp-cl checkout, and this
façade. Set the printed `BEMPP_KIFMM_LIBRARY` environment variable before
starting a sampling process. The installer accepts `--bempp-cl PATH` to
select a different checkout. The native build uses pinned dependencies and
host SIMD instructions. Set `KIFMM_FEATURES` to override Cargo features or
`KIFMM_RUSTFLAGS` to override native CPU compilation flags.

The optimized particle and boundary operators use Bempp-cl's C API adapter
and do not require the legacy `kifmm_py` wrapper. For users of the legacy
Python 3.10 wrapper, `pip install .[legacy-kifmm]` installs that compatibility
package separately; `--legacy-kifmm` is also available in the install script.
The existing `load_backends()` helper expects the legacy wrapper to be
installed. All native optimized operators use double precision by default
and support batched applications of up to six vectors.

The complete Bempp-rs Laplace single-layer operator can be constructed and
used without moving its grids, spaces, near corrections or FMM state into
Python:

```python
from so_kernels import BemppRsLaplaceSingleLayer

A = BemppRsLaplaceSingleLayer(
    refinement_level=5,
    function_space_degree=0,
    quadrature_degree=6,
    singular_quadrature_degree=4,
    expansion_order=8,
)
y = A @ x
Y = A @ omega
Z = A.transpose_matmat(eta)
scipy_operator = A.aslinearoperator()
```

The matching Bempp-cl operators use the same interface:

```python
from so_kernels import (
    bempp_cl_helmholtz_combined,
    bempp_cl_laplace_single_layer,
)

laplace = bempp_cl_laplace_single_layer(
    "grid.msh", assembler="kifmm", expansion_order=8
)
combined = bempp_cl_helmholtz_combined(
    "grid.msh",
    kappa=2.0,
    assembler="kifmm",
    precision="double",
    expansion_order=8,
    ncrit=400,
    near_field_representation="evaluate",
)

Y = combined @ omega_y
Z = combined.transpose_operator @ omega_z
```

For the complex combined operator, `transpose_operator` is the explicit
non-conjugating transpose required by RSRS, not SciPy's adjoint convention.

Bempp-cl constructor defaults match Bempp-cl itself: double precision,
expansion order 5, `ncrit=400`, near fields evaluated directly, FMM depth 4,
and regular/singular quadrature order 4. All are JSON-serializable operator
parameters and can be overridden per experiment.

The direct KiFMM particle constructor retains the defaults used by this
project: expansion order 6, `n_crit=150`, FFT block size 32, automatic depth,
and empty-tree pruning. It exposes `expansion_order`, `n_crit` or `depth`,
`block_size`, `prune_empty`, and `dtype` as operator parameters.

The native object owns one persistent Rust worker. Arrays cross the boundary,
but the operator and KiFMM evaluator are built once and reused. The initial
native constructor supports real-valued Laplace single-layer operators on a
regular sphere; arbitrary meshes and complex Helmholtz operators are the next
backend extensions.

A normal published/Git installation can instead use the `backends` extra.

## Sample convention

One sample is stored per row:

```text
y_test[i, :]   = omega_i
y_sketch[i, :] = A @ omega_i
z_test[i, :]   = eta_i
z_sketch[i, :] = A.T @ eta_i
```

`A.T` is the non-conjugating transpose. For complex nonsymmetric operators the
transpose operator must therefore be supplied explicitly; this package never
silently substitutes the Hermitian adjoint.

## Experimental Tetraleaf backend

See [native backend selection and isolated installation](docs/TETRALEAF.md) for the published Bempp-cl bridge, regularised point and CFIE operators, explicit precision/accuracy/thread settings, and transpose/adjoint conventions. KiFMM remains the default.
