import pytest

from so_kernels import OperatorSpec, available_operators, create_operator


def test_biegrid_operator_spec_round_trip():
    spec = OperatorSpec("biegrid_complex_nonsymmetric", {"cells_per_axis": 6})
    restored = OperatorSpec.from_dict(spec.to_dict())
    operator = create_operator(restored)
    assert operator.shape == (49, 49)
    assert operator.dtype.name == "complex128"
    assert not operator.symmetric


def test_unknown_operator_reports_choices():
    with pytest.raises(ValueError, match="unknown operator type"):
        create_operator("missing")
    assert "biegrid_real_symmetric" in available_operators()


def test_versioned_python_operator_is_reconstructible(tmp_path,monkeypatch):
    import hashlib
    module=tmp_path/'example_operator.py'
    module.write_text('def create_operator(dimension):\n    return (dimension, "constructed")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    spec=dict(operator_type='python_operator',parameters=dict(module='example_operator',
        source_sha256=hashlib.sha256(module.read_bytes()).hexdigest(),parameters=dict(dimension=17)))
    assert create_operator(spec)==(17,'constructed')
    spec['parameters']['source_sha256']='0'*64
    with pytest.raises(ValueError,match='checksum mismatch'):
        create_operator(spec)
