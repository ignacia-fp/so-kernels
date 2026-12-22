import numpy as np
import pytest
from so_kernels import create_operator


@pytest.mark.parametrize('backend', ['kifmm', 'tetraleaf'])
@pytest.mark.parametrize('kernel', ['laplace', 'helmholtz'])
def test_rectangular_point_transpose_adjoint_and_batches(monkeypatch, backend, kernel):
    calls = []
    class Direct:
        def __init__(self, sources, targets, mode, wavenumber=0, **kw):
            calls.append((sources.shape, targets.shape, kw))
            distance = np.linalg.norm(targets[:,None]-sources[None,:], axis=2)
            self.matrix = np.exp(1j*wavenumber*distance)/(4*np.pi*distance)
            if mode == 'laplace':
                self.matrix = self.matrix.real
        def evaluate_values(self, q, **kw):
            return self.matrix @ q
        def evaluate_batch(self, q, **kw):
            return q @ self.matrix.T
    monkeypatch.setattr('so_kernels.laplace.interface_class',lambda name: Direct)
    monkeypatch.setattr('so_kernels.helmholtz.interface_class',lambda name: Direct)
    rng=np.random.default_rng(20)
    s=rng.random((19,3)); t=rng.random((13,3))+2
    params=dict(sources=s, targets=t, fmm_backend=backend, tetraleaf_threads=3)
    if kernel=='helmholtz':
        params['wavenumber']=2.1
    op=create_operator(f'regularized_{kernel}_fmm',**params)
    r=np.linalg.norm(t[:,None]-s[None,:],axis=2)
    a=np.exp((2.1j if kernel=='helmholtz' else 0)*r)/(4*np.pi*r)
    x=rng.normal(size=(19,7))+1j*rng.normal(size=(19,7))
    z=rng.normal(size=(13,7))+1j*rng.normal(size=(13,7))
    np.testing.assert_allclose(op.matmat(x), a@x)
    np.testing.assert_allclose(op.transpose_matmat(z), a.T@z)
    np.testing.assert_allclose(op.aslinearoperator().H@z, a.conj().T@z)
    np.testing.assert_allclose(op.matvec(x[:,0]), a@x[:,0])
    assert calls[0][0:2]==((19,3),(13,3))
    assert calls[1][0:2]==((13,3),(19,3))
    if backend=='tetraleaf':
        assert calls[0][2]['threads']==3
        assert calls[0][2]['batch_size']==6


def test_backend_selection_does_not_silently_fallback():
    with pytest.raises(ValueError, match='fmm_backend'):
        create_operator('regularized_laplace_fmm',sources=np.ones((2,3)),
                        targets=np.zeros((3,3)),fmm_backend='unknown')
