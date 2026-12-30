import numpy as np
import pytest
from py_rust_stemmers import SnowballStemmer

from fastembed.sparse.utils.minicoil_encoder import Encoder
from fastembed.sparse.utils.sparse_vectors_converter import SparseVectorConverter, WordEmbedding


def test_minicoil_averages_repeated_words_per_document(monkeypatch) -> None:
    unique = np.unique

    def unique_numpy_2_0_0(*args, **kwargs):
        words, inverse = unique(*args, **kwargs)
        return words, inverse.reshape(-1, 1)

    monkeypatch.setattr(np, "unique", unique_numpy_2_0_0)
    vocab_ids = np.array([[1, 1, 2], [2, 2, 1]])
    embeddings = np.arange(12, dtype=np.float32).reshape(2, 3, 2)

    words, averages = Encoder.avg_by_vocab_ids(vocab_ids, embeddings)

    np.testing.assert_array_equal(words, [[1, 0], [1, 1], [2, 0], [2, 1]])
    np.testing.assert_array_equal(averages, [[1, 2], [10, 11], [4, 5], [7, 8]])


@pytest.mark.parametrize("query", [False, True])
def test_minicoil_merges_colliding_oov_indices(query: bool) -> None:
    converter = SparseVectorConverter(set(), SnowballStemmer("english"), k=1.0, b=0.0)
    # Distinct alphanumeric words with a real MurmurHash collision, not a mocked hash.
    words = [
        WordEmbedding("token49516", ["token49516"], 1, -1, [1.0]),
        WordEmbedding("token56101", ["token56101"], 2, -1, [1.0]),
    ]
    sentence = {word.word: word for word in words}
    convert = converter.embedding_to_vector_query if query else converter.embedding_to_vector

    vector = convert(sentence, embedding_size=4, vocab_size=10000)

    assert vector.indices.tolist() == [1433340619]
    # documents sum the words' tf, queries keep 1.0 so the shared index is not counted twice
    assert vector.values.tolist() == pytest.approx([1.0 if query else 7 / 3])
    assert vector.indices.dtype == np.int32
    assert vector.values.dtype == np.float32


@pytest.mark.parametrize("query", [False, True])
def test_minicoil_merges_colliding_oov_indices_among_other_words(query: bool) -> None:
    converter = SparseVectorConverter(set(), SnowballStemmer("english"), k=1.0, b=0.0)
    words = [
        WordEmbedding("cat", ["cat"], 1, 7, [3.0, 4.0]),
        WordEmbedding("token49516", ["token49516"], 1, -1, [1.0]),
        WordEmbedding("screech", ["screech"], 1, -1, [1.0]),
        WordEmbedding("token56101", ["token56101"], 2, -1, [1.0]),
    ]
    sentence = {word.word: word for word in words}
    convert = converter.embedding_to_vector_query if query else converter.embedding_to_vector

    vector = convert(sentence, embedding_size=2, vocab_size=10000)

    # the merged index keeps the first colliding word's position, other coordinates are unchanged
    assert vector.indices.tolist() == [14, 15, 1433308619, 671613512]
    assert vector.values.tolist() == pytest.approx(
        [0.6, 0.8, 1.0, 1.0] if query else [0.6, 0.8, 7 / 3, 1.0]
    )


@pytest.mark.parametrize("query", [False, True])
def test_minicoil_preserves_empty_vectors(query: bool) -> None:
    converter = SparseVectorConverter({"the"}, SnowballStemmer("english"))
    # the only word is a stopword, so nothing is left after cleaning
    sentence = {"the": WordEmbedding("the", ["the"], 1, -1, [1.0])}
    convert = converter.embedding_to_vector_query if query else converter.embedding_to_vector

    vector = convert(sentence, embedding_size=4, vocab_size=10000)

    assert vector.indices.size == vector.values.size == 0
    assert vector.indices.dtype == np.int32
    assert vector.values.dtype == np.float32
