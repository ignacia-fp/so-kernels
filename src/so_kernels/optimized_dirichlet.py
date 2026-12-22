"""DP0 combined Dirichlet weak form used by the RSRS F-16 sampler."""
import ctypes as ct
from time import perf_counter
import numpy as np
from scipy.sparse import diags
import bempp_cl.api as api
from numba import njit, prange
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator
from bempp_cl.api.integration.triangle_gauss import rule
from .optimized_dp0_near import combined_near


def mesh(path):
    with np.load(path) as d:
        return api.Grid(d["vertices"], d["elements"], domain_indices=d["domains"])


def singular(space, k, parameters, report=None):
    """Assemble the frequency-dependent mass and Duffy contributions once."""
    ops = api.operators.boundary.helmholtz
    near = diags(0.5*space.grid.volumes, format="csr", dtype=np.complex128)
    for op, factor in ((ops.single_layer, -1j*k), (ops.adjoint_double_layer, 1.0)):
        start = perf_counter()
        block = op(space, space, space, k, parameters=parameters, assembler="only_singular_part",
                   device_interface="numba").weak_form().to_sparse()
        near = near + factor * block
        if report:
            report(stage=op.__name__, seconds=perf_counter()-start, nnz=near.nnz)
    return near


@njit(inline="always")
def _pair(x, y, nx, ny, w, k):
    # Compute both orientations using the same radial function.
    a = b = 0j
    for i in range(len(w)):
        for j in range(len(w)):
            u = x[i, 0]-y[j, 0]
            v = x[i, 1]-y[j, 1]
            z = x[i, 2]-y[j, 2]
            r2 = u*u + v*v + z*z
            if r2 == 0:
                continue
            r = np.sqrt(r2)
            value = np.exp(1j*k*r) * (w[i]*w[j]/(4*np.pi*r))
            grad = value * ((1j*k*r-1)/r2)
            a += grad*(nx[0]*u+nx[1]*v+nx[2]*z) - 1j*k*value
            b -= grad*(ny[0]*u+ny[1]*v+ny[2]*z) + 1j*k*value
    return a, b


@njit(parallel=True, cache=True)
def _local(points, normals, jac, weights, k, ptr, indices):
    values = np.empty(len(indices), dtype=np.complex128)
    for t in prange(len(jac)):
        for pos in range(ptr[t], ptr[t+1]):
            s = indices[pos]
            value, _ = _pair(points[t], points[s], normals[t], normals[s], weights, k)
            values[pos] = value*jac[t]*jac[s]
    return values


@njit(parallel=True, cache=True)
def _sample(points, normals, jac, weights, k, rows, x, indices, indptr):
    # Independent direct summation over non-neighbours. Skip touching panels
    # entirely so no near-field cancellation is shared with the FMM path.
    out = np.zeros((2, len(rows)), dtype=np.complex128)
    for pos in prange(len(rows)):
        t = rows[pos]
        a = b = 0j
        for s in range(len(jac)):
            if s in indices[indptr[t]:indptr[t+1]]:
                continue
            f, g = _pair(points[t], points[s], normals[t], normals[s], weights, k)
            a += f*jac[s]*x[s]
            b += g*jac[s]*x[s]
        out[0, pos] = a*jac[t]
        out[1, pos] = b*jac[t]
    return out


class CombinedDirichlet(LinearOperator):
    """Full-grid, double precision DP0 Helmholtz weak form 0.5 M + K' - ik S.

    A single FMM session is owned by this operator. Apply serially. Pass the
    preassembled singular plus mass matrix only for this grid, k and ordering.
    """
    def __init__(self, grid, k, p, *, near=None):
        if not np.isrealobj(k) or not np.isfinite(k) or k <= 0:
            raise ValueError("Expected positive real k")
        self.k = float(k)
        n = grid.number_of_elements
        super().__init__(dtype=np.dtype(np.complex128), shape=(n, n))
        self.grid = grid
        q = p.quadrature.regular
        self.w = np.ascontiguousarray(rule(q)[1])
        self.jac = grid.integration_elements
        self.normals = grid.normals
        self.points = np.ascontiguousarray(grid.map_to_point_cloud(q))
        self.xyz = self.points.reshape(n, len(self.w), 3)
        self.neighbours = grid.element_neighbors
        if near is None:
            near = singular(api.function_space(grid, "DP", 0, scatter=False), k, p)
        if near.shape != self.shape:
            raise ValueError("Incorrect size of singular block")
        ptr, idx = self.neighbours.indexptr, self.neighbours.indices
        correction = _local(self.xyz, self.normals, self.jac, self.w, self.k, ptr, idx)
        self.local = near - csr_matrix((correction, idx, ptr), shape=self.shape)
        self.local.sort_indices()
        options = dict(wavenumber=self.k, expansion_order=p.fmm.expansion_order, ncrit=p.fmm.ncrit)
        if p.fmm.backend == "kifmm":
            from bempp_cl.api.fmm.kifmm import KifmmInterface as Interface
            options["prune_empty"] = p.fmm.kifmm_prune_empty
        elif p.fmm.backend == "tetraleaf":
            from bempp_cl.api.fmm.tetraleaf import TetraleafInterface as Interface
            options.update(Interface._backend_options(p))
        elif p.fmm.backend == "exafmm":
            from bempp_cl.api.fmm.exafmm import ExafmmInterface as Interface
        else:
            raise ValueError("Set backend to kifmm, tetraleaf or exafmm")
        self.fmm = Interface(self.points, self.points, "helmholtz", **options)

        self.source_normals = np.ascontiguousarray(np.repeat(self.normals, len(self.w), axis=0),
                                                  dtype=np.float64)
        self.combined = getattr(getattr(self.fmm, "_lib", None), "kifmm_helmholtz_combined_into", None)
        if self.combined is not None:
            self.combined.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p,
                                      ct.c_size_t, ct.c_void_p, ct.c_size_t]
            self.combined.restype = ct.c_bool

    def _charges(self, x):
        return ((x*self.jac)[:, None]*self.w).ravel()

    def _project(self, y):
        return (y.reshape(-1, len(self.w)) @ self.w)*self.jac

    def _potential(self, c):
        if hasattr(self.fmm, "evaluate_values"):
            return self.fmm.evaluate_values(c)
        return self.fmm.evaluate(c)[:, 0]

    def forward(self, x, split=False):
        x = np.asarray(x, dtype=np.complex128).reshape(-1)
        c = self._charges(x)
        vals = self.fmm.evaluate(c)
        pot = self._potential(c) if split else vals[:, 0]
        gradient = np.einsum("nqd,nd->nq", vals[:, 1:].reshape(self.xyz.shape), self.normals)
        return self.local @ x + self._project(gradient.ravel() - 1j*self.k*pot)

    def _matvec(self, x):
        return self.forward(x)

    def transpose_action(self, x, split=False):
        if split or self.combined is None:
            return self._separate_transpose(x)
        x = np.asarray(x, dtype=np.complex128).reshape(-1)
        c = self._charges(x)
        y = np.empty_like(c)
        normal = self.source_normals
        with self.fmm._apply_lock:
            if not self.combined(self.fmm._fmm, c.ctypes.data, c.size, normal.ctypes.data,
                                 normal.size, y.ctypes.data, y.size):
                raise RuntimeError("Combined Helmholtz application failed")
        return self.local.T @ x + self._project(y)

    def _separate_transpose(self, x):
        x = np.asarray(x, dtype=np.complex128).reshape(-1)
        y = -1j*self.k*self._potential(self._charges(x))
        if hasattr(self.fmm, 'evaluate_dipoles'):
            y += self.fmm.evaluate_dipoles(self._charges(x), self.source_normals, False)
            return self.local.T @ x + self._project(y)
        for axis in range(3):
            charges = self._charges(x*self.normals[:, axis])
            y -= self.fmm.evaluate(charges)[:, axis+1]
        return self.local.T @ x + self._project(y)

    def _rmatvec(self, x):
        return self.transpose_action(x.conj()).conj()

    def _matmat(self, x):
        return np.column_stack([self.forward(x[:, j]) for j in range(x.shape[1])])

    def _rmatmat(self, x):
        if not hasattr(self.fmm, 'evaluate_dipoles'):
            return np.column_stack([self._rmatvec(x[:, j]) for j in range(x.shape[1])])
        values = np.asarray(x, dtype=np.complex128).conj()
        charges = np.ascontiguousarray(np.stack([self._charges(values[:, j])
                                                 for j in range(values.shape[1])]))
        potential = self.fmm.evaluate_batch(charges, False)
        result = np.empty_like(values)
        for j in range(values.shape[1]):
            smooth = -1j*self.k*potential[j] + self.fmm.evaluate_dipoles(charges[j], self.source_normals, False)
            result[:, j] = self.local.T @ values[:, j] + self._project(smooth)
        return result.conj()

    def as_rsrs(self, p0):
        """Adapt to so-kernels including its physical RHS and centroid ordering."""
        from so_kernels.bempp_cl import (BemppClDiscreteOperator, _grid_centroids,
                                         _helmholtz_combined_rhs_provider)
        if p0.grid is not self.grid or p0.identifier != "p0_discontinuous" or not np.all(p0.support):
            raise ValueError("Expected the full DP0 space on this grid")
        return BemppClDiscreteOperator(self, self.T, dimension=self.shape[0], dtype=self.dtype,
            points=_grid_centroids(self.grid, self.shape[0]),
            right_hand_side_provider=_helmholtz_combined_rhs_provider(api, p0, self.k, self.dtype))

    def sample(self, rows, x, near):
        """Reference for a small set of rows of A and its algebraic transpose."""
        y = _sample(self.xyz, self.normals, self.jac, self.w, self.k, rows, x,
                    self.neighbours.indices, self.neighbours.indexptr)
        y[0] += near[rows] @ x
        y[1] += near.T.tocsr()[rows] @ x
        return y
