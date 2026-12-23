import numpy as np
import pytest
from py_rust_stemmers import SnowballStemmer

from fastembed.sparse.utils.sparse_vectors_converter import SparseVectorConverter, WordEmbedding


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


def test_minicoil_clean_words_merges_known_and_oov_order_independently() -> None:
    converter = SparseVectorConverter(set(), SnowballStemmer("english"), k=1.0, b=0.0)
    known = WordEmbedding("cat", ["cat"], 2, 7, [3.0, 4.0])
    oov = WordEmbedding("cat^dog", ["cat^dog"], 1, -1, [1.0])

    known_first = {"cat": known, "cat^dog": oov}
    oov_first = {"cat^dog": oov, "cat": known}

    vec_known_first = converter.embedding_to_vector(known_first, embedding_size=2, vocab_size=100)
    vec_oov_first = converter.embedding_to_vector(oov_first, embedding_size=2, vocab_size=100)
    vec_repeat = converter.embedding_to_vector(known_first, embedding_size=2, vocab_size=100)

    cleaned_known_first = converter.clean_words(known_first)
    cleaned_oov_first = converter.clean_words(oov_first)
    assert cleaned_known_first["cat"].count == 3
    assert cleaned_known_first["cat"].forms == ["cat", "cat^dog"]
    assert cleaned_oov_first["cat"].count == 3
    assert cleaned_oov_first["cat"].forms == ["cat", "cat^dog"]

    assert known.count == 2
    assert known.forms == ["cat"]
    assert vec_known_first.indices.tolist() == vec_oov_first.indices.tolist()
    assert vec_known_first.values.tolist() == pytest.approx(vec_oov_first.values.tolist())
    assert vec_repeat.values.tolist() == pytest.approx(vec_known_first.values.tolist())


def test_minicoil_query_treats_unk_word_id_zero_as_oov() -> None:
    converter = SparseVectorConverter(set(), SnowballStemmer("english"), k=1.0, b=0.0)
    sentence = {"unk": WordEmbedding("unk", ["unk"], 1, 0, [1.0, 0.0])}

    doc_vec = converter.embedding_to_vector(sentence, embedding_size=2, vocab_size=100)
    query_vec = converter.embedding_to_vector_query(sentence, embedding_size=2, vocab_size=100)

    assert query_vec.indices.tolist() == doc_vec.indices.tolist()
    assert query_vec.values.tolist() == pytest.approx([1.0])
