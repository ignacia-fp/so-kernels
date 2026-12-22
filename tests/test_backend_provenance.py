import hashlib
from types import SimpleNamespace
import pytest
from so_kernels import backends


def test_actual_library_is_reported_and_stale_library_selection_is_rejected(tmp_path,monkeypatch):
    lib=tmp_path/'libkifmm.so'
    lib.write_bytes(b'test ABI library')
    functions=('kifmm_fft_apply_into','kifmm_fft_batch_into','kifmm_fft_apply_f32_into',
               'kifmm_modified_helmholtz_fft_apply_into','kifmm_helmholtz_combined_into')
    native=SimpleNamespace(_name=str(lib),**{name:object() for name in functions})
    monkeypatch.setattr(backends,'load_bempp_cl',lambda:SimpleNamespace(__file__=str(tmp_path/'bempp_cl/__init__.py')))
    monkeypatch.setattr(backends,'load_optimized_kifmm',lambda:SimpleNamespace(__file__=str(tmp_path/'kifmm.py'),_load_kifmm_library=lambda:native))
    monkeypatch.setattr(backends,'import_module',lambda name:SimpleNamespace(get_cached_local_interaction_evaluator=object()))
    monkeypatch.setenv('BEMPP_KIFMM_LIBRARY',str(lib))
    result=backends.optimized_backend_provenance()
    assert result['kifmm_sha256']==hashlib.sha256(lib.read_bytes()).hexdigest()
    assert result['cached_near_field_supported']
    monkeypatch.setenv('BEMPP_KIFMM_LIBRARY',str(tmp_path/'different.so'))
    with pytest.raises(RuntimeError,match='fresh process'):
        backends.optimized_backend_provenance()


def test_fused_dp0_does_not_silently_claim_generic_cached_corrections():
    from so_kernels.bempp_cl import bempp_cl_helmholtz_combined_optimized
    with pytest.raises(ValueError,match='own near-field correction'):
        bempp_cl_helmholtz_combined_optimized(None,1.3,near_field_representation='cached')
