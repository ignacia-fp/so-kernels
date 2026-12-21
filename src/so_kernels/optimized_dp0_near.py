"""Joint integration of the singular Helmholtz terms on affine DP0 triangles."""
from time import perf_counter
import numpy as np
from numba import njit, prange, get_num_threads
from scipy.sparse import csr_matrix
from bempp_cl.core.singular_assembler import _SingularQuadratureRuleInterfaceGalerkin


@njit(parallel=True, cache=True)
def _assemble(workers, base, J, jac, normals, k, test, trial, weights, rows, cols, ti, si, wi, count):
    result = np.empty(len(rows), dtype=np.complex128)
    # Duffy rules are grouped by cost. Distribute consecutive blocks
    # cyclically so each worker gets a similar mixture of rule lengths.
    for worker in prange(workers):
        for start in range(16 * worker, len(rows), 16 * workers):
            for pair in range(start, min(start + 16, len(rows))):
                t, s = rows[pair], cols[pair]
                dx = base[t, 0] - base[s, 0]
                dy = base[t, 1] - base[s, 1]
                dz = base[t, 2] - base[s, 2]
                total = 0j
                for j in range(count[pair]):
                    u, v = test[0, ti[pair]+j], test[1, ti[pair]+j]
                    a, b = trial[0, si[pair]+j], trial[1, si[pair]+j]
                    x = dx + (J[t, 0, 0]*u+J[t, 0, 1]*v) - (J[s, 0, 0]*a+J[s, 0, 1]*b)
                    y = dy + (J[t, 1, 0]*u+J[t, 1, 1]*v) - (J[s, 1, 0]*a+J[s, 1, 1]*b)
                    z = dz + (J[t, 2, 0]*u+J[t, 2, 1]*v) - (J[s, 2, 0]*a+J[s, 2, 1]*b)
                    r = np.sqrt(x*x+y*y+z*z)
                    inv = 1./r
                    # The normal derivative on the same planar element is exactly zero.
                    cosine = 0. if s == t else (x*normals[t, 0]+y*normals[t, 1]+z*normals[t, 2])*inv
                    factor = -cosine*inv + 1j*k*(cosine-1.)
                    total += np.exp(1j*k*r) * (weights[wi[pair]+j]*inv) * factor
                result[pair] = total*(jac[t]*jac[s]/(4*np.pi))
                if s == t:
                    result[pair] += 0.25*jac[t]
    return result


def combined_near(grid, k, order, report=None):
    """Integrate one coefficient per touching pair with Bempp's original Duffy rules."""
    start = perf_counter()
    n = grid.number_of_elements
    support = np.ones(n, dtype=bool)
    rules = _SingularQuadratureRuleInterfaceGalerkin(grid, order, support, support)
    args = rules.get_arrays()
    base = np.ascontiguousarray(grid.vertices[:, grid.elements[0]].T)
    vals = _assemble(get_num_threads(), base, grid.jacobians, grid.integration_elements, grid.normals, float(k), *args)
    if not np.isfinite(vals).all():
        raise FloatingPointError("Non-finite Duffy integral")
    near = csr_matrix((vals, (args[3], args[4])), shape=(n, n))
    if report:
        report(stage="combined_near", seconds=perf_counter()-start, nnz=near.nnz)
    return near
