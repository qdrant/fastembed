import numpy as np
import pytest

from fastembed.sparse.sparse_embedding_base import SparseEmbedding


@pytest.mark.parametrize("indices, values", [([4, 9], [0.5]), ([4], [0.5, 0.25])])
def test_as_dict_rejects_mismatched_lengths(indices, values):
    embedding = SparseEmbedding(indices=np.array(indices), values=np.array(values))
    with pytest.raises(ValueError):
        embedding.as_dict()


@pytest.mark.parametrize("data", [{}, {4: 0.5, 9: 0.25}])
def test_sparse_dict_round_trip(data):
    assert SparseEmbedding.from_dict(data).as_dict() == data
