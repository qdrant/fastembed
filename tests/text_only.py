"""Smoke test the default installation before CI installs the image extra."""

from importlib.util import find_spec
from tempfile import TemporaryDirectory

from fastembed import (
    ImageEmbedding,
    LateInteractionMultimodalEmbedding,
    SparseTextEmbedding,
    TextEmbedding,
    list_supported_models,
)

assert find_spec("PIL") is None

# Exercise the constructors without downloading model files.
with TemporaryDirectory() as model_dir:
    dense = TextEmbedding("BAAI/bge-small-en-v1.5", lazy_load=True, specific_model_path=model_dir)
    assert dense.embedding_size == 384
    sparse = SparseTextEmbedding("Qdrant/bm25", specific_model_path=model_dir)
    assert next(iter(sparse.embed("hello world"))).indices.size == 2

# Integrations such as qdrant-client inspect all model families, even for text.
models = list_supported_models()
for encoder in (ImageEmbedding, LateInteractionMultimodalEmbedding):
    model_name = models[encoder.__name__][0]["model"]
    try:
        encoder(model_name, local_files_only=True)
    except ImportError as exc:
        assert "fastembed[image]" in str(exc)
    else:
        raise AssertionError(f"{encoder.__name__} should require Pillow")
