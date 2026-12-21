"""Regularized Helmholtz particle operator using Bempp-cl's optimized KiFMM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .backends import load_optimized_kifmm
from .laplace import _points


@dataclass(frozen=True)
class _Config:
    wavenumber: float
    expansion_order: int
    n_crit: int | None
    depth: int | None
    block_size: int
    batch_size: int
    native_precision: str
    diagonal_shift: complex
    prune_empty: bool


class HelmholtzParticleFmm:
    """Apply ``exp(i*k*r)/r`` on a reusable KiFMM tree.

    A complex diagonal shift can regularize the collocated particle matrix.
    The kernel itself and the off-diagonal entries are unmodified.
    """

    def __init__(
        self,
        sources: ArrayLike,
        targets: ArrayLike,
        *,
        wavenumber: float,
        expansion_order: int = 8,
        n_crit: int | None = 150,
        depth: int | None = None,
        block_size: int = 32,
        batch_size: int = 6,
        native_precision: str = "double",
        diagonal_shift: complex = 0.0,
        prune_empty: bool = True,
        dtype: Any = np.complex128,
    ) -> None:
        self._dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise TypeError("HelmholtzParticleFmm supports complex64 and complex128")
        if expansion_order < 2:
            raise ValueError("expansion_order must be at least 2")
        if (n_crit is None) == (depth is None):
            raise ValueError("set exactly one of n_crit and depth")
        if not 1 <= batch_size <= 6:
            raise ValueError("batch_size must be between 1 and 6")
        if native_precision not in {"single", "double"}:
            raise ValueError("native_precision must be 'single' or 'double'")
        self.real_dtype = np.dtype(
            np.float32 if self.dtype == np.dtype(np.complex64) else np.float64
        )
        self._sources = _points(sources, "sources", self.real_dtype)
        self._targets = _points(targets, "targets", self.real_dtype)
        self._shape = (self._targets.size // 3, self._sources.size // 3)
        same_points = self._sources.shape == self._targets.shape and np.array_equal(
            self._sources, self._targets
        )
        if same_points:
            self.points = self._targets.reshape(3, -1).T.copy()
            self.symmetric = True
        self._config = _Config(
            float(wavenumber), expansion_order, n_crit, depth, block_size, batch_size,
            native_precision,
            complex(diagonal_shift), bool(prune_empty)
        )
        self._fmm: Any | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def _construct(self, charges: NDArray) -> None:
        backend = load_optimized_kifmm()
        source_points = self._sources.reshape(3, -1).T.copy()
        same_points = self._sources.shape == self._targets.shape and np.array_equal(
            self._sources, self._targets
        )
        target_points = (
            source_points if same_points else self._targets.reshape(3, -1).T.copy()
        )
        self._fmm = backend.KifmmInterface(
            source_points,
            target_points,
            mode="helmholtz",
            wavenumber=self._config.wavenumber,
            depth=0 if self._config.depth is None else self._config.depth,
            expansion_order=self._config.expansion_order,
            ncrit=0 if self._config.n_crit is None else self._config.n_crit,
            precision="single" if self.dtype == np.dtype(np.complex64) else "double",
            singular_correction=None,
            prune_empty=self._config.prune_empty,
            native_precision=self._config.native_precision,
        )
        self._fmm.batch_size = self._config.batch_size

    def _apply_one(self, vector: NDArray) -> NDArray:
        charges = np.ascontiguousarray(vector, dtype=self.dtype)
        if self._fmm is None:
            self._construct(charges)
        result = np.array(
            self._fmm.evaluate_values(charges, apply_singular_correction=False),
            dtype=self.dtype,
            copy=True,
        )
        if self._config.diagonal_shift:
            if not hasattr(self, "points"):
                raise ValueError(
                    "diagonal_shift requires identical source and target points"
                )
            result += self._config.diagonal_shift * vector
        return result

    def matvec(self, vector: ArrayLike) -> NDArray:
        values = np.asarray(vector, dtype=self.dtype)
        if values.shape != (self.shape[1],):
            raise ValueError(
                f"vector must have shape ({self.shape[1]},), got {values.shape}"
            )
        return self._apply_one(values)

    def matmat(self, vectors: ArrayLike) -> NDArray:
        values = np.asarray(vectors, dtype=self.dtype)
        if values.ndim != 2 or values.shape[0] != self.shape[1]:
            raise ValueError(
                f"vectors must have shape ({self.shape[1]}, n_vectors), got {values.shape}"
            )
        if values.shape[1] == 0:
            raise ValueError("vectors must contain at least one column")
        if self._fmm is None:
            self._construct(values[:, 0])
        charges = np.ascontiguousarray(values.T, dtype=self.dtype)
        result = np.asarray(
            self._fmm.evaluate_batch(charges, apply_singular_correction=False),
            dtype=self.dtype,
        ).T.copy()
        if self._config.diagonal_shift:
            if not hasattr(self, "points"):
                raise ValueError(
                    "diagonal_shift requires identical source and target points"
                )
            result += self._config.diagonal_shift * values
        return result

    def __matmul__(self, value: ArrayLike) -> NDArray:
        values = np.asarray(value)
        if values.ndim == 1:
            return self.matvec(values)
        if values.ndim == 2:
            return self.matmat(values)
        raise ValueError("right operand must be a vector or matrix")

    def aslinearoperator(self):
        from scipy.sparse.linalg import LinearOperator

        return LinearOperator(
            self.shape, matvec=self.matvec, matmat=self.matmat, dtype=self.dtype
        )


def helmholtz_particle_fmm(
    sources: ArrayLike, targets: ArrayLike, **kwargs: Any
) -> HelmholtzParticleFmm:
    return HelmholtzParticleFmm(sources, targets, **kwargs)


# The diagonal shift regularizes the collocated complex Helmholtz system;
# the Helmholtz kernel remains exp(i*k*r)/r away from the diagonal.
RegularizedHelmholtzParticleFmm = HelmholtzParticleFmm
