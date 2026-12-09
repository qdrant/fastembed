import json
import pickle

import numpy as np
import pytest

from fastembed import LateInteractionTextEmbedding
from fastembed.postprocess import SMVE, Muvera
from fastembed.postprocess.muvera import MAX_HAMMING_DISTANCE, hamming_distance_matrix
from fastembed.postprocess.smve import TOKEN_CHUNK_SIZE

CANONICAL_VALUES = [-2.61810007e-04, 1.89005750e00, -2.32070747e00]
CANONICAL_QUERY_VALUES = [
    -0.85783903,
    1.1077204,
    -0.09522747,
]  # part of the values are zeros, should be compared with the result of nonzero mask
# Stored configs fail to load if the fingerprint of the default random matrices changes.
CANONICAL_FINGERPRINT = "1d8fd152b2868392"

DIM = 128
K_SIM = 5
DIM_PROJ = 16
R_REPS = 20


def test_single_input():
    model = LateInteractionTextEmbedding("colbert-ir/colbertv2.0", lazy_load=True)
    random_generator = np.random.default_rng(42)
    multivector = random_generator.random((10, 128))

    for muvera in (
        Muvera(dim=DIM, k_sim=K_SIM, dim_proj=DIM_PROJ, r_reps=R_REPS, random_seed=42),
        Muvera.from_multivector_model(model, k_sim=K_SIM, dim_proj=DIM_PROJ, r_reps=R_REPS),
    ):
        fde = muvera.process(multivector)
        assert fde.shape[0] == muvera.embedding_size
        assert np.allclose(fde[:3], CANONICAL_VALUES)
        assert muvera.to_dict()["fingerprint"] == CANONICAL_FINGERPRINT

        fde_doc = muvera.process_document(multivector)
        assert fde_doc.shape[0] == muvera.embedding_size
        assert np.allclose(fde, fde_doc)

        fde_query = muvera.process_query(multivector)
        assert fde_query.shape[0] == muvera.embedding_size
        assert np.allclose(fde_query[np.nonzero(fde_query)][:3], CANONICAL_QUERY_VALUES)


def test_empty_multivectors_raise_value_error():
    muvera = Muvera(dim=4, k_sim=2, dim_proj=2, r_reps=3)
    empty = np.empty((0, 4))

    with pytest.raises(ValueError, match="Cannot encode an empty multivector"):
        muvera.process_document(empty)

    with pytest.raises(ValueError, match="Cannot encode an empty multivector"):
        muvera.process_query(empty)


def test_muvera_fills_from_nearest_occupied_cluster():
    muvera = Muvera(dim=2, k_sim=2, dim_proj=2, r_reps=1)
    muvera.simhash_projections[0].get_cluster_ids = lambda vectors: np.array([0, 3])
    vectors = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(
        muvera.process_document(vectors).reshape(4, 2),
        [vectors[0], vectors[0], vectors[0], vectors[1]],
    )


@pytest.mark.parametrize("k_sim", [1, 5, 8])
def test_muvera_fills_match_full_matrix_reference(k_sim):
    n = 2**k_sim
    ids = np.random.default_rng(0).integers(0, 256, size=20) % n
    empty = np.bincount(ids, minlength=n) == 0
    full = hamming_distance_matrix(np.arange(n))
    full[:, empty] = MAX_HAMMING_DISTANCE
    expected_source_ids = np.argmin(full, axis=1)[empty]
    vectors = np.arange(len(ids), dtype=np.float64)[:, None] + 1
    muvera = Muvera(dim=1, k_sim=k_sim, dim_proj=1, r_reps=1)
    muvera.simhash_projections[0].get_cluster_ids = lambda vectors: ids
    result = muvera.process_document(vectors).reshape(n, 1)
    for empty_id, nearest in zip(np.flatnonzero(empty), expected_source_ids):
        assert result[empty_id, 0] == vectors[np.flatnonzero(ids == nearest)[0], 0]


def test_muvera_accumulates_interleaved_clusters():
    muvera = Muvera(dim=2, k_sim=2, dim_proj=2, r_reps=1)
    muvera.simhash_projections[0].get_cluster_ids = lambda vectors: np.array([3, 0, 3, 0])
    vectors = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float32)
    np.testing.assert_array_equal(
        muvera.process_query(vectors).reshape(4, 2), [[10, 12], [0, 0], [0, 0], [6, 8]]
    )
    # Both empty clusters tie between 0 and 3 and take the first vector assigned to 0.
    np.testing.assert_array_equal(
        muvera.process_document(vectors).reshape(4, 2), [[5, 6], [3, 4], [3, 4], [3, 4]]
    )


def test_muvera_center_equals_encoding_shifted_vectors():
    model = LateInteractionTextEmbedding("colbert-ir/colbertv2.0", lazy_load=True)
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((30, DIM)).astype(np.float32)
    center = rng.standard_normal(DIM).astype(np.float32)
    plain = Muvera(dim=DIM)

    for centered in (
        Muvera(dim=DIM, center=center),
        Muvera.from_multivector_model(model, center=center),
    ):
        np.testing.assert_array_equal(
            centered.process_document(vectors), plain.process_document(vectors - center)
        )
        np.testing.assert_array_equal(
            centered.process_query(vectors), plain.process_query(vectors - center)
        )


def test_muvera_dict_round_trip():
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((20, 16)).astype(np.float32)

    for center in (None, rng.standard_normal(16).astype(np.float32)):
        muvera = Muvera(dim=16, k_sim=3, dim_proj=8, r_reps=4, random_seed=7, center=center)
        config = json.loads(json.dumps(muvera.to_dict()))
        restored = Muvera.from_dict(config)
        assert restored.to_dict() == config
        np.testing.assert_array_equal(
            restored.process_document(vectors), muvera.process_document(vectors)
        )
        np.testing.assert_array_equal(
            restored.process_query(vectors), muvera.process_query(vectors)
        )

        with pytest.raises(ValueError, match="fingerprint"):
            Muvera.from_dict({**config, "fingerprint": "0" * 16})


# Stored document vectors only match new queries while the anchors stay the same, so these pin them.
SMVE_CANONICAL_INDICES = [2548, 2977, 4056]
SMVE_CANONICAL_DOCUMENT_VALUES = [2.0736816, 2.0441308, 1.9088527]
SMVE_CANONICAL_QUERY_VALUES = [6.221045, 6.1323924, 7.6354108]
# Stored configs fail to load if the fingerprint of the default anchors changes.
SMVE_CANONICAL_FINGERPRINT = "8c48b8a857076e75"


def smve_reference(vectors: np.ndarray, anchors: np.ndarray, k: int, is_query: bool) -> np.ndarray:
    """Dense version of the SMVE transform from the TopK blog post."""
    projections = vectors @ anchors
    top = np.argsort(-projections, axis=1)[:, :k]
    sparse = np.zeros_like(projections)
    np.put_along_axis(sparse, top, np.take_along_axis(projections, top, axis=1), axis=1)
    pooled = sparse.sum(axis=0)
    if is_query:
        return pooled
    return pooled / np.maximum((sparse != 0).sum(axis=0), 1)


def test_smve_canonical_values():
    model = LateInteractionTextEmbedding("colbert-ir/colbertv2.0", lazy_load=True)
    multivector = np.random.default_rng(42).random((10, 128))

    for smve in (SMVE(dim=DIM), SMVE.from_multivector_model(model)):
        assert smve.embedding_size == 65536
        assert smve.to_dict()["fingerprint"] == SMVE_CANONICAL_FINGERPRINT
        document = smve.process_document(multivector)
        query = smve.process_query(multivector)
        np.testing.assert_array_equal(document.indices, query.indices)
        positions = np.searchsorted(document.indices, SMVE_CANONICAL_INDICES)
        np.testing.assert_array_equal(document.indices[positions], SMVE_CANONICAL_INDICES)
        np.testing.assert_allclose(
            document.values[positions], SMVE_CANONICAL_DOCUMENT_VALUES, rtol=1e-5
        )
        np.testing.assert_allclose(query.values[positions], SMVE_CANONICAL_QUERY_VALUES, rtol=1e-5)


@pytest.mark.parametrize("width,k", [(128, 2), (256, 4), (1000, 8), (2048, 8), (4096, 32)])
def test_smve_matches_dense_reference(width, k):
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((TOKEN_CHUNK_SIZE + 44, 16)).astype(np.float32)
    center = rng.standard_normal(16).astype(np.float32)

    for smve_center in (None, center):
        smve = SMVE(dim=16, width=width, k=k, center=smve_center)
        shifted = vectors if smve_center is None else vectors - smve_center
        for is_query, encode in ((True, smve.process_query), (False, smve.process_document)):
            result = encode(vectors)
            assert np.all(np.diff(result.indices) > 0)
            dense = np.zeros(width)
            dense[result.indices] = result.values
            np.testing.assert_allclose(
                dense, smve_reference(shifted, smve.anchors, k, is_query), rtol=1e-5, atol=1e-6
            )


def test_smve_compute_center():
    rng = np.random.default_rng(0)
    multivectors = [rng.standard_normal((n, 8)) for n in (3, 10, 1)]
    np.testing.assert_allclose(
        SMVE.compute_center(iter(multivectors)),
        np.concatenate(multivectors).mean(axis=0),
        rtol=1e-6,
    )
    with pytest.raises(ValueError, match="without token vectors"):
        SMVE.compute_center([])


def test_smve_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError, match="k must be between"):
        SMVE(dim=4, width=8, k=9)
    with pytest.raises(ValueError, match="k must be between"):
        SMVE(dim=4, width=8, k=0)
    with pytest.raises(ValueError, match="center of shape"):
        SMVE(dim=4, center=np.zeros(3))

    smve = SMVE(dim=4, width=64, k=2)
    with pytest.raises(ValueError, match="empty multivector"):
        smve.process_document(np.empty((0, 4)))
    with pytest.raises(ValueError, match="empty multivector"):
        smve.process_query(np.empty((0, 4)))
    with pytest.raises(ValueError, match="Expected vectors of shape"):
        smve.process_document(np.zeros((2, 5)))


def test_smve_dict_and_pickle_round_trip():
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((20, 16)).astype(np.float32)

    for center in (None, rng.standard_normal(16).astype(np.float32)):
        smve = SMVE(dim=16, width=1024, k=8, center=center, random_seed=7)
        config = json.loads(json.dumps(smve.to_dict()))
        pickled = pickle.dumps(smve)
        assert len(pickled) < smve.anchors.nbytes  # the anchors are rebuilt, not pickled

        for restored in (SMVE.from_dict(config), pickle.loads(pickled)):
            assert restored.to_dict() == config
            for name in ("process_document", "process_query"):
                expected = getattr(smve, name)(vectors)
                result = getattr(restored, name)(vectors)
                np.testing.assert_array_equal(result.indices, expected.indices)
                np.testing.assert_array_equal(result.values, expected.values)


def test_smve_from_dict_rejects_other_configs():
    config = SMVE(dim=4, width=64, k=2).to_dict()
    with pytest.raises(ValueError, match="fingerprint"):
        SMVE.from_dict({**config, "fingerprint": "0" * 16})
    with pytest.raises(ValueError, match="Expected an SMVE config"):
        SMVE.from_dict({**config, "type": "muvera"})
    with pytest.raises(ValueError, match="Expected an SMVE config"):
        SMVE.from_dict({**config, "version": 2})
