"""Bempp-cl operators exposed through the common so-kernels interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _apply_block(operator: Any, values: NDArray, rows: int) -> NDArray:
    """Apply a Bempp weak form while preserving a block's column ordering."""

    try:
        result = operator @ values
    except (TypeError, ValueError):
        result = operator * values
    output = np.asarray(result)
    columns = 1 if values.ndim == 1 else values.shape[1]
    expected = rows * columns
    if output.size != expected:
        raise RuntimeError(
            f"Bempp-cl returned {output.size} entries, expected {expected}"
        )
    if values.ndim == 1:
        return output.reshape(rows)
    if output.shape != (rows, columns):
        output = output.reshape((rows, columns), order="F")
    return output


class BemppClDiscreteOperator:
    """A Bempp-cl weak form with an explicit algebraic transpose.

    ``transpose_operator`` must represent :math:`A^T`, not :math:`A^*`.
    Keeping it explicit prevents complex RSRS Z samples from accidentally
    using the Hermitian adjoint.
    """

    def __init__(
        self,
        operator: Any,
        transpose_operator: Any,
        *,
        dimension: int,
        dtype: Any,
        points: ArrayLike | None = None,
        symmetric: bool = False,
        right_hand_side_provider: Any | None = None,
    ) -> None:
        self._operator = operator
        self._transpose_operator = transpose_operator
        self.shape = (int(dimension), int(dimension))
        self.dtype = np.dtype(dtype)
        self.symmetric = bool(symmetric)
        self._right_hand_side_provider = right_hand_side_provider
        if points is not None:
            coordinates = np.asarray(points, dtype=np.float64)
            if coordinates.shape != (self.shape[0], 3):
                raise ValueError(
                    f"points must have shape ({self.shape[0]}, 3), got {coordinates.shape}"
                )
            self.points = coordinates

    @property
    def dimension(self) -> int:
        return self.shape[0]

    @property
    def transpose_operator(self) -> "_BemppClTranspose":
        """Return the explicit non-conjugating transpose as an operator."""

        return _BemppClTranspose(self)

    def matvec(self, vector: ArrayLike) -> NDArray:
        if self.dtype.kind != 'c' and np.iscomplexobj(vector):
            values = np.asarray(vector)
            return self.matvec(values.real) + 1j*self.matvec(values.imag)
        values = np.asarray(vector, dtype=self.dtype)
        if values.shape != (self.dimension,):
            raise ValueError(
                f"vector must have shape ({self.dimension},), got {values.shape}"
            )
        return _apply_block(self._operator, values, self.dimension)

    def matmat(self, vectors: ArrayLike) -> NDArray:
        if self.dtype.kind != 'c' and np.iscomplexobj(vectors):
            values = np.asarray(vectors)
            return self.matmat(values.real) + 1j*self.matmat(values.imag)
        values = np.asarray(vectors, dtype=self.dtype)
        if values.ndim != 2 or values.shape[0] != self.dimension:
            raise ValueError(
                f"vectors must have shape ({self.dimension}, n_vectors), got {values.shape}"
            )
        return _apply_block(self._operator, values, self.dimension)

    def transpose_matvec(self, vector: ArrayLike) -> NDArray:
        if self.dtype.kind != 'c' and np.iscomplexobj(vector):
            values = np.asarray(vector)
            return self.transpose_matvec(values.real) + 1j*self.transpose_matvec(values.imag)
        values = np.asarray(vector, dtype=self.dtype)
        if values.shape != (self.dimension,):
            raise ValueError(
                f"vector must have shape ({self.dimension},), got {values.shape}"
            )
        return _apply_block(self._transpose_operator, values, self.dimension)

    def transpose_matmat(self, vectors: ArrayLike) -> NDArray:
        if self.dtype.kind != 'c' and np.iscomplexobj(vectors):
            values = np.asarray(vectors)
            return self.transpose_matmat(values.real) + 1j*self.transpose_matmat(values.imag)
        values = np.asarray(vectors, dtype=self.dtype)
        if values.ndim != 2 or values.shape[0] != self.dimension:
            raise ValueError(
                f"vectors must have shape ({self.dimension}, n_vectors), got {values.shape}"
            )
        return _apply_block(self._transpose_operator, values, self.dimension)

    def __matmul__(self, value: ArrayLike) -> NDArray:
        values = np.asarray(value)
        if values.ndim == 1:
            return self.matvec(values)
        if values.ndim == 2:
            return self.matmat(values)
        raise ValueError("right operand must be a vector or matrix")

    def aslinearoperator(self):
        from scipy.sparse.linalg import LinearOperator

        # SciPy's rmatvec convention is the adjoint, so it must not be wired to
        # our algebraic transpose for complex operators.
        return LinearOperator(
            self.shape,
            matvec=self.matvec,
            matmat=self.matmat,
            rmatvec=lambda values: np.conjugate(self.transpose_matvec(np.conjugate(np.asarray(values).reshape(-1)))),
            rmatmat=lambda values: np.conjugate(self.transpose_matmat(np.conjugate(values))),
            dtype=self.dtype,
        )

    def right_hand_sides(self, *, count: int) -> NDArray:
        """Return physical right-hand sides supplied by the operator family."""

        if self._right_hand_side_provider is None:
            raise NotImplementedError("this Bempp-cl operator has no physical RHS provider")
        values = np.asarray(self._right_hand_side_provider(int(count)), dtype=self.dtype)
        if values.shape != (self.dimension, int(count)):
            raise RuntimeError(
                "right-hand-side provider returned "
                f"{values.shape}, expected ({self.dimension}, {int(count)})"
            )
        return values


class _BemppClTranspose:
    def __init__(self, parent: BemppClDiscreteOperator) -> None:
        self._parent = parent
        self.shape = parent.shape
        self.dtype = parent.dtype

    def matvec(self, vector: ArrayLike) -> NDArray:
        return self._parent.transpose_matvec(vector)

    def matmat(self, vectors: ArrayLike) -> NDArray:
        return self._parent.transpose_matmat(vectors)

    def __matmul__(self, value: ArrayLike) -> NDArray:
        values = np.asarray(value)
        if values.ndim == 1:
            return self.matvec(values)
        return self.matmat(values)


def _configure_bempp(
    *,
    precision: str,
    expansion_order: int,
    ncrit: int,
    near_field_representation: str,
    fmm_backend: str,
    fmm_depth: int,
    fmm_debug: bool,
    fmm_dense_evaluation: bool,
    native_precision: str = "double",
    fmm_batch_size: int = 6,
    regular_quadrature: int,
    singular_quadrature: int,
    tetraleaf_tolerance: float | None = None,
    tetraleaf_laplace_degree: int | None = None,
    tetraleaf_leaf_size: int = 0,
    tetraleaf_threads: int | None = None,
) -> Any:
    from .backends import load_bempp_cl

    if precision not in {"single", "double"}:
        raise ValueError("precision must be 'single' or 'double'")
    if native_precision not in {"single", "double"}:
        raise ValueError("native_precision must be 'single' or 'double'")
    if not 1 <= fmm_batch_size <= 6:
        raise ValueError("fmm_batch_size must be between 1 and 6")
    if expansion_order < 1 or ncrit < 1 or fmm_depth < 0:
        raise ValueError("expansion_order and ncrit must be positive; fmm_depth must be nonnegative")
    if near_field_representation not in {"evaluate", "sparse", "cached"}:
        raise ValueError("near_field_representation must be 'evaluate', 'sparse' or 'cached'")
    if near_field_representation == "cached":
        from importlib import import_module
        if not hasattr(import_module("bempp_cl.api.fmm.helpers"), "get_cached_local_interaction_evaluator"):
            raise ValueError("cached near-field evaluation requires the newer optimized Bempp-cl backend")
    from .point_backend import backend_options
    if fmm_backend not in {'auto', 'exafmm', 'kifmm', 'tetraleaf'}:
        raise ValueError('unknown fmm_backend')
    options = backend_options('tetraleaf' if fmm_backend == 'tetraleaf' else 'kifmm',
        tetraleaf_tolerance, tetraleaf_laplace_degree, tetraleaf_leaf_size, tetraleaf_threads)
    if fmm_backend == 'tetraleaf':
        from .point_backend import interface_class
        interface_class('tetraleaf')  # Fail explicitly if the installed Bempp lacks this backend.
    api = load_bempp_cl().api
    api.GLOBAL_PARAMETERS.fmm.tetraleaf_tolerance = options['tolerance']
    api.GLOBAL_PARAMETERS.fmm.tetraleaf_laplace_degree = options['laplace_degree']
    api.GLOBAL_PARAMETERS.fmm.tetraleaf_leaf_size = options['leaf_size']
    api.GLOBAL_PARAMETERS.fmm.tetraleaf_threads = options['threads']
    api.GLOBAL_PARAMETERS.fmm.tetraleaf_precision = native_precision
    api.GLOBAL_PARAMETERS.fmm.tetraleaf_batch_size = fmm_batch_size
    api.DEFAULT_PRECISION = precision
    api.GLOBAL_PARAMETERS.fmm.expansion_order = int(expansion_order)
    api.GLOBAL_PARAMETERS.fmm.ncrit = int(ncrit)
    api.GLOBAL_PARAMETERS.fmm.near_field_representation = near_field_representation
    api.GLOBAL_PARAMETERS.fmm.backend = str(fmm_backend)
    api.GLOBAL_PARAMETERS.fmm.kifmm_precision = native_precision
    import os
    os.environ["BEMPP_KIFMM_BATCH"] = str(fmm_batch_size)
    api.GLOBAL_PARAMETERS.fmm.depth = int(fmm_depth)
    api.GLOBAL_PARAMETERS.fmm.debug = bool(fmm_debug)
    api.GLOBAL_PARAMETERS.fmm.dense_evaluation = bool(fmm_dense_evaluation)
    api.GLOBAL_PARAMETERS.quadrature.regular = int(regular_quadrature)
    api.GLOBAL_PARAMETERS.quadrature.singular = int(singular_quadrature)
    return api


def _load_grid(api: Any, grid: Any) -> Any:
    if isinstance(grid, (str, Path)):
        return api.import_grid(str(grid))
    return grid


def _grid_centroids(grid: Any, dimension: int) -> NDArray[np.float64]:
    points = np.asarray(grid.centroids, dtype=np.float64)
    if points.shape == (dimension, 3):
        return points
    if points.shape == (3, dimension):
        return points.T
    raise ValueError(
        f"grid centroids must have shape ({dimension}, 3) or (3, {dimension}), "
        f"got {points.shape}"
    )


def _fibonacci_directions(count: int) -> NDArray[np.float64]:
    """Reproduce the historical rsrs-exps incident-field directions."""

    if count < 1:
        raise ValueError("right-hand-side count must be positive")
    if count == 1:
        return np.array([[1.0, 0.0, 0.0]])
    indices = np.arange(count, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / count)
    theta = np.pi * (1.0 + np.sqrt(5.0)) * indices
    directions = np.column_stack(
        (
            np.cos(theta) * np.sin(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(phi),
        )
    )
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    return directions


def _helmholtz_combined_rhs_provider(api: Any, space: Any, kappa: float, dtype: Any):
    """Build the original combined-field plane-wave right-hand sides."""

    def provider(count: int) -> NDArray:
        columns = []
        for direction in _fibonacci_directions(count):
            direction = np.asarray(direction, dtype=np.float64)

            @api.complex_callable
            def combined_data(x, n, domain_index, result):
                result[0] = (
                    1j
                    * kappa
                    * np.exp(1j * kappa * np.dot(direction, x))
                    * (np.dot(n, direction) - 1.0)
                )

            grid_function = api.GridFunction(space, fun=combined_data)
            columns.append(np.asarray(grid_function.projections(space)).ravel())
        return np.column_stack(columns).astype(dtype, copy=False)

    return provider


def bempp_cl_laplace_single_layer(
    grid: Any,
    *,
    assembler: str = "exafmm",
    precision: str = "double",
    expansion_order: int = 5,
    ncrit: int = 400,
    near_field_representation: str = "evaluate",
    fmm_backend: str = "auto",
    fmm_depth: int = 4,
    fmm_debug: bool = False,
    fmm_dense_evaluation: bool = False,
    native_precision: str = "double",
    fmm_batch_size: int = 6,
    regular_quadrature: int = 4,
    singular_quadrature: int = 4,
    tetraleaf_tolerance: float | None = None,
    tetraleaf_laplace_degree: int | None = None,
    tetraleaf_leaf_size: int = 0,
    tetraleaf_threads: int | None = None,
) -> BemppClDiscreteOperator:
    """Build the DP0 Laplace single-layer operator used by rsrs-exps."""

    api = _configure_bempp(
        precision=precision,
        expansion_order=expansion_order,
        ncrit=ncrit,
        near_field_representation=near_field_representation,
        fmm_backend=fmm_backend,
        fmm_depth=fmm_depth,
        fmm_debug=fmm_debug,
        fmm_dense_evaluation=fmm_dense_evaluation,
        native_precision=native_precision,
        fmm_batch_size=fmm_batch_size,
        regular_quadrature=regular_quadrature,
        singular_quadrature=singular_quadrature,
        tetraleaf_tolerance=tetraleaf_tolerance,
        tetraleaf_laplace_degree=tetraleaf_laplace_degree,
        tetraleaf_leaf_size=tetraleaf_leaf_size,
        tetraleaf_threads=tetraleaf_threads,
    )
    if assembler in {'fmm', 'exafmm', 'kifmm', 'tetraleaf'} and fmm_backend != 'auto':
        assembler = fmm_backend
    grid = _load_grid(api, grid)
    space = api.function_space(grid, "DP", 0)
    operator = api.operators.boundary.laplace.single_layer(
        space, space, space, assembler=assembler
    ).weak_form()
    dtype = np.float32 if precision == "single" else np.float64
    return BemppClDiscreteOperator(
        operator,
        operator.T,
        dimension=space.global_dof_count,
        dtype=dtype,
        points=_grid_centroids(grid, space.global_dof_count),
        symmetric=True,
    )


def bempp_cl_helmholtz_combined(
    grid: Any,
    kappa: float,
    *,
    assembler: str = "exafmm",
    precision: str = "double",
    expansion_order: int = 5,
    ncrit: int = 400,
    near_field_representation: str = "evaluate",
    fmm_backend: str = "auto",
    fmm_depth: int = 4,
    fmm_debug: bool = False,
    fmm_dense_evaluation: bool = False,
    native_precision: str = "double",
    fmm_batch_size: int = 6,
    regular_quadrature: int = 4,
    singular_quadrature: int = 4,
    tetraleaf_tolerance: float | None = None,
    tetraleaf_laplace_degree: int | None = None,
    tetraleaf_leaf_size: int = 0,
    tetraleaf_threads: int | None = None,
) -> BemppClDiscreteOperator:
    """Build ``0.5 I + D' - i k S`` and its algebraic transpose.

    This matches ``BemppClHelmholtzCombined`` in rsrs-exps. In particular,
    ``A.T = 0.5 I + (D').T - i k S.T``: the scalar is not conjugated.
    """

    api = _configure_bempp(
        precision=precision,
        expansion_order=expansion_order,
        ncrit=ncrit,
        near_field_representation=near_field_representation,
        fmm_backend=fmm_backend,
        fmm_depth=fmm_depth,
        fmm_debug=fmm_debug,
        fmm_dense_evaluation=fmm_dense_evaluation,
        native_precision=native_precision,
        fmm_batch_size=fmm_batch_size,
        regular_quadrature=regular_quadrature,
        singular_quadrature=singular_quadrature,
        tetraleaf_tolerance=tetraleaf_tolerance,
        tetraleaf_laplace_degree=tetraleaf_laplace_degree,
        tetraleaf_leaf_size=tetraleaf_leaf_size,
        tetraleaf_threads=tetraleaf_threads,
    )
    if assembler in {'fmm', 'exafmm', 'kifmm', 'tetraleaf'} and fmm_backend != 'auto':
        assembler = fmm_backend
    grid = _load_grid(api, grid)
    space = api.function_space(grid, "DP", 0)
    identity = api.operators.boundary.sparse.identity(space, space, space).weak_form()
    single_layer = api.operators.boundary.helmholtz.single_layer(
        space, space, space, kappa, assembler=assembler
    ).weak_form()
    adjoint_double_layer = api.operators.boundary.helmholtz.adjoint_double_layer(
        space, space, space, kappa, assembler=assembler
    ).weak_form()
    operator = 0.5 * identity + adjoint_double_layer - 1j * kappa * single_layer
    transpose = (
        0.5 * identity
        + adjoint_double_layer.T
        - 1j * kappa * single_layer.T
    )
    dtype = np.complex64 if precision == "single" else np.complex128
    return BemppClDiscreteOperator(
        operator,
        transpose,
        dimension=space.global_dof_count,
        dtype=dtype,
        points=_grid_centroids(grid, space.global_dof_count),
        right_hand_side_provider=_helmholtz_combined_rhs_provider(
            api, space, kappa, dtype
        ),
    )


def bempp_cl_helmholtz_combined_optimized(
    grid: Any,
    kappa: float,
    *,
    assembler: str = "fmm",
    precision: str = "double",
    expansion_order: int = 8,
    ncrit: int = 4,
    near_field_representation: str = "evaluate",
    fmm_backend: str = "kifmm",
    fmm_depth: int = 0,
    fmm_debug: bool = False,
    fmm_dense_evaluation: bool = False,
    native_precision: str = "double",
    fmm_batch_size: int = 6,
    regular_quadrature: int = 2,
    singular_quadrature: int = 4,
    tetraleaf_tolerance: float | None = None,
    tetraleaf_laplace_degree: int | None = None,
    tetraleaf_leaf_size: int = 0,
    tetraleaf_threads: int | None = None,
) -> BemppClDiscreteOperator:
    """Build the fused DP0 combined Helmholtz action used by the F-16 RSRS case.

    The generic Bempp weak form creates separate single and double layer FMM
    evaluations. This path combines their smooth action and assembles their
    touching-panel correction once. It supports double precision KiFMM and Tetraleaf.
    """

    if assembler != "fmm" or precision != "double" or native_precision != "double":
        raise ValueError("the optimized combined operator requires double-precision FMM")
    if fmm_backend not in {"kifmm", "tetraleaf"}:
        raise ValueError("the optimized combined operator requires KiFMM or Tetraleaf")
    if near_field_representation == "cached":
        raise ValueError("the fused DP0 combined operator uses its own near-field correction; cached applies to generic Bempp operators")
    api = _configure_bempp(
        precision=precision,
        expansion_order=expansion_order,
        ncrit=ncrit,
        near_field_representation=near_field_representation,
        fmm_backend=fmm_backend,
        fmm_depth=fmm_depth,
        fmm_debug=fmm_debug,
        fmm_dense_evaluation=fmm_dense_evaluation,
        native_precision=native_precision,
        # KiFMM's fused action is scalar; Tetraleaf can batch the transpose
        # potential contribution while its gradient/dipole actions stay scalar.
        fmm_batch_size=fmm_batch_size if fmm_backend == "tetraleaf" else 1,
        regular_quadrature=regular_quadrature,
        singular_quadrature=singular_quadrature,
        tetraleaf_tolerance=tetraleaf_tolerance,
        tetraleaf_laplace_degree=tetraleaf_laplace_degree,
        tetraleaf_leaf_size=tetraleaf_leaf_size,
        tetraleaf_threads=tetraleaf_threads,
    )
    from .optimized_dirichlet import CombinedDirichlet
    from .optimized_dp0_near import combined_near

    # The tuned F-16 tree is sparse. Leaving empty octants allocated makes
    # this custom evaluator's workspace much larger without affecting results.
    api.GLOBAL_PARAMETERS.fmm.kifmm_prune_empty = True
    if assembler in {'fmm', 'exafmm', 'kifmm', 'tetraleaf'} and fmm_backend != 'auto':
        assembler = fmm_backend
    grid = _load_grid(api, grid)
    space = api.function_space(grid, "DP", 0, scatter=False)
    near = combined_near(grid, float(kappa), singular_quadrature)
    operator = CombinedDirichlet(grid, float(kappa), api.GLOBAL_PARAMETERS, near=near)
    return operator.as_rsrs(space)
