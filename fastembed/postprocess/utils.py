"""Helpers shared by the multi-vector encoders in fastembed.postprocess."""

import hashlib
from collections.abc import Iterable

import numpy as np

from fastembed.common.types import NumpyArray


def compute_center(multivectors: Iterable[NumpyArray]) -> NumpyArray:
    """
    Compute the mean of all token vectors of the multi-vectors.

    All-zero rows, such as padding, are skipped: the encoders don't center them either.

    Args:
        multivectors (Iterable[NumpyArray]): Multi-vectors of shape (n_tokens, dim)

    Returns:
        NumpyArray: Mean token vector of shape (dim,)

    Raises:
        ValueError: If there are no token vectors or token dimensions differ
    """
    total: np.ndarray | None = None
    count = 0
    for vectors in multivectors:
        token_vectors = np.asarray(vectors, dtype=np.float64)
        token_vectors = token_vectors[token_vectors.any(axis=1)]
        token_sum = token_vectors.sum(axis=0)
        if total is not None and token_sum.shape != total.shape:
            raise ValueError(f"Expected token dimension {total.size}, got {token_sum.size}")
        total = token_sum if total is None else total + token_sum
        count += len(token_vectors)
    if total is None or count == 0:
        raise ValueError("Cannot compute a center without token vectors")
    return _finite_center((total / count).astype(np.float32))


def _finite_center(center: NumpyArray) -> NumpyArray:
    if not np.isfinite(center).all():
        raise ValueError("Center must contain only finite values")
    return center


def validate_center(center: NumpyArray | None, dim: int) -> NumpyArray | None:
    """
    Check the shape of a center and return a float32 copy of it.

    Args:
        center (NumpyArray | None): Vector of shape (dim,), or None for no centering
        dim (int): Dimensionality of the token vectors

    Returns:
        NumpyArray | None: The center as a float32 array, or None

    Raises:
        ValueError: If center does not have shape (dim,)
    """
    if center is None:
        return None
    if np.shape(center) != (dim,):
        raise ValueError(f"Expected center of shape ({dim},), got {np.shape(center)}")
    return _finite_center(np.array(center, dtype=np.float32, copy=True))


def fingerprint(*arrays: np.ndarray) -> str:
    """Short hash of random matrices, to tell whether a seed still generates the same numbers.

    numpy does not promise the same random numbers for a seed across its versions. The values are
    hashed as float32, so that last-bit differences between platforms don't count.
    """
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype="<f4").tobytes())
    return digest.hexdigest()[:16]
