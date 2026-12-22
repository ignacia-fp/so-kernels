"""Explicit native point-backend selection and shared transpose actions."""
from dataclasses import asdict
from importlib import import_module
import numpy as np


def backend_options(backend, tolerance, degree, leaf_size, threads):
    if backend not in {'kifmm', 'tetraleaf'}:
        raise ValueError("fmm_backend must be 'kifmm' or 'tetraleaf'")
    if tolerance is not None and not 0 < tolerance < 1:
        raise ValueError('tetraleaf_tolerance must be between zero and one')
    if degree is not None and not 1 <= degree <= 20:
        raise ValueError('tetraleaf_laplace_degree must be between 1 and 20')
    if leaf_size < 0 or (threads is not None and threads < 1):
        raise ValueError('invalid Tetraleaf leaf size or thread budget')
    return dict(tolerance=tolerance, laplace_degree=degree, leaf_size=leaf_size,
                threads=threads)


def interface_class(backend):
    module = import_module('bempp_cl.api.fmm.' + backend)
    return module.KifmmInterface if backend == 'kifmm' else module.TetraleafInterface


class PointTransposeActions:
    """Reuse collocated symmetric trees; swap points for rectangular operators."""
    def _transpose(self):
        if self.symmetric:
            return self
        if not hasattr(self, '_transpose_instance'):
            options = asdict(self._config)
            options.update(dtype=self.dtype, fmm_backend=self.fmm_backend,
                tetraleaf_tolerance=self._tetraleaf_options['tolerance'],
                tetraleaf_laplace_degree=self._tetraleaf_options['laplace_degree'],
                tetraleaf_leaf_size=self._tetraleaf_options['leaf_size'],
                tetraleaf_threads=self._tetraleaf_options['threads'])
            self._transpose_instance = type(self)(self._targets.reshape(3,-1).T,
                self._sources.reshape(3,-1).T, **options)
        return self._transpose_instance

    def transpose_matvec(self, vector):
        return self._transpose().matvec(vector)

    def transpose_matmat(self, vectors):
        return self._transpose().matmat(vectors)

    def adjoint_matvec(self, vector):
        return self.transpose_matvec(np.asarray(vector).conj()).conj()

    def adjoint_matmat(self, vectors):
        return self.transpose_matmat(np.asarray(vectors).conj()).conj()

    def close(self):
        if self._fmm is not None:
            close = getattr(self._fmm, 'close', None)
            if close is not None:
                close()
            self._fmm = None
        transpose = getattr(self, '_transpose_instance', None)
        if transpose is not None:
            transpose.close()
