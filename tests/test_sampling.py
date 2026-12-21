import numpy as np

from so_kernels.sampling import generate_samples


class MatrixOperator:
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix)
        self.shape = self.matrix.shape

    def matmat(self, values):
        return self.matrix @ values


def test_complex_samples_use_explicit_nonconjugating_transpose():
    matrix = np.array([[1 + 2j, 3], [4j, 5 - 1j]])
    samples = generate_samples(
        MatrixOperator(matrix),
        transpose_operator=MatrixOperator(matrix.T),
        sample_count=4,
        seed=17,
        dtype=np.complex128,
    )
    np.testing.assert_allclose(samples.y_sketch, (matrix @ samples.y_test.T).T)
    np.testing.assert_allclose(samples.z_sketch, (matrix.T @ samples.z_test.T).T)


def test_seed_reproduces_samples_and_different_seed_changes_them():
    operator = MatrixOperator(np.eye(3))
    first = generate_samples(operator, sample_count=5, seed=3)
    repeated = generate_samples(operator, sample_count=5, seed=3)
    different = generate_samples(operator, sample_count=5, seed=4)
    np.testing.assert_array_equal(first.y_test, repeated.y_test)
    assert not np.array_equal(first.y_test, different.y_test)



def test_operator_dtype_selects_unit_variance_complex_probes():
    op = MatrixOperator(np.eye(4, dtype=np.complex64))
    op.dtype = op.matrix.dtype
    samples = generate_samples(op, sample_count=4096, seed=3, transpose_operator=op)
    for probes in (samples.y_test, samples.z_test):
        assert probes.dtype == np.complex64
        assert probes.flags.c_contiguous
        np.testing.assert_allclose(
            [np.mean(probes.real**2), np.mean(probes.imag**2)], [0.5, 0.5], atol=0.03
        )


def test_complex_probes_through_real_backend():
    class RealOnly(MatrixOperator):
        dtype = np.dtype("float64")

        def matmat(self, values):
            assert not np.iscomplexobj(values)
            return self.matrix @ values

    a = np.array([[2., 3.], [-1., 4.]])
    s = generate_samples(RealOnly(a), transpose_operator=RealOnly(a.T),
                         dtype=np.complex128, sample_count=9, seed=9)
    np.testing.assert_allclose(s.y_sketch, s.y_test @ a.T)
    np.testing.assert_allclose(s.z_sketch, s.z_test @ a)
