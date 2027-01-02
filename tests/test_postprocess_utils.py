import numpy as np
import pytest

from fastembed.postprocess.utils import compute_center, fingerprint, validate_center


def test_compute_center():
    rng = np.random.default_rng(0)
    multivectors = [rng.standard_normal((n, 8)).astype(np.float32) for n in (3, 5, 7)]

    center = compute_center(iter(multivectors))
    assert center.dtype == np.float32
    np.testing.assert_allclose(center, np.concatenate(multivectors).mean(axis=0), rtol=1e-6)

    with pytest.raises(ValueError, match="without token vectors"):
        compute_center([])


def test_compute_center_with_padding_and_low_precision():
    # Summing in float16 would overflow the first column.
    tokens = np.array([[40000, 0], [0, 0], [40000, 3]], dtype=np.float16)
    padding = np.zeros((2, 2), dtype=np.float16)
    center = compute_center(iter([tokens, padding, np.array([[1, -3]], dtype=np.float32)]))
    np.testing.assert_array_equal(center, np.array([26667, 0], dtype=np.float32))

    with pytest.raises(ValueError, match="without token vectors"):
        compute_center([padding])


def test_validate_center():
    assert validate_center(None, 4) is None
    assert validate_center([1, 2, 3, 4], 4).dtype == np.float32
    for center in (np.zeros(3), np.zeros((1, 4))):
        with pytest.raises(ValueError, match="shape"):
            validate_center(center, 4)


def test_fingerprint():
    matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert len(fingerprint(matrix)) == 16
    # hashed as float32 in C order, so dtype and memory layout don't change it
    assert fingerprint(matrix) == fingerprint(np.asfortranarray(matrix.astype(np.float64)))
    assert fingerprint(matrix) != fingerprint(matrix + 1)
