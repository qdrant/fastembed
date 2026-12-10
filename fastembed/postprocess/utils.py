"""Helpers shared by the multi-vector encoders in fastembed.postprocess."""

import hashlib
from collections.abc import Iterable

import numpy as np

from fastembed.common.types import NumpyArray


def compute_center(multivectors: Iterable[NumpyArray]) -> NumpyArray:
    """
    Compute the mean token vector over document multi-vectors.

    Take the documents from the corpus that will be searched: a sample of a few hundred is
    enough, while a center from another corpus loses part of the recall. The mean is taken
    over all tokens, so longer documents weigh more.

    Args:
        multivectors (Iterable[NumpyArray]): Document multi-vectors of shape (n_tokens, dim)

    Returns:
        NumpyArray: Mean token vector of shape (dim,)

    Raises:
        ValueError: If there are no token vectors
    """
    total: np.ndarray | None = None
    count = 0
    for vectors in multivectors:
        token_sum = np.asarray(vectors, dtype=np.float64).sum(axis=0)
        total = token_sum if total is None else total + token_sum
        count += len(vectors)
    if total is None or count == 0:
        raise ValueError("Cannot compute a center without token vectors")
    return (total / count).astype(np.float32)


def validate_center(center: NumpyArray | None, dim: int) -> NumpyArray | None:
    """
    Check the shape of a center and convert it to float32.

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
    return np.asarray(center, dtype=np.float32)


def fingerprint(*arrays: np.ndarray) -> str:
    """Short hash of random matrices, to tell whether a seed still generates the same numbers.

    numpy does not promise the same random numbers for a seed across its versions. The values are
    hashed as float32, so that last-bit differences between platforms don't count.
    """
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype="<f4").tobytes())
    return digest.hexdigest()[:16]
