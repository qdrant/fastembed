import itertools
import json
import sys
import warnings
from collections.abc import Iterable
from multiprocessing import get_all_start_methods
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer

from fastembed.common._tokenizers_compat import TOKENIZERS_V1, CompatTokenizer, wrap_tokenizer
from fastembed.common.model_description import DenseModelDescription, ModelSource
from fastembed.common.safetensors_utils import load_safetensors
from fastembed.common.types import Device, NumpyArray
from fastembed.common.utils import available_cpu_count, define_cache_dir, iter_batch, normalize
from fastembed.parallel_processor import ParallelWorkerPool, Worker
from fastembed.text.text_embedding_base import TextEmbeddingBase

# Same cap as the onnx exports of these models and model2vec's default `max_length`.
MAX_LENGTH = 512


supported_static_models: list[DenseModelDescription] = [
    DenseModelDescription(
        model="minishlab/potion-base-8M",
        dim=256,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: not necessary, 2024 year."
        ),
        license="mit",
        size_in_GB=0.030,
        sources=ModelSource(hf="minishlab/potion-base-8M"),
        model_file="model.safetensors",
    ),
    DenseModelDescription(
        model="minishlab/potion-retrieval-32M",
        dim=512,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: not necessary, 2025 year."
        ),
        license="mit",
        size_in_GB=0.129,
        sources=ModelSource(hf="minishlab/potion-retrieval-32M"),
        model_file="model.safetensors",
    ),
    DenseModelDescription(
        model="minishlab/potion-multilingual-128M",
        dim=256,
        description=(
            "Text embeddings, Unimodal (text), Multilingual, 512 input tokens truncation, "
            "Prefixes for queries/documents: not necessary, 2025 year."
        ),
        license="mit",
        size_in_GB=0.512,
        sources=ModelSource(hf="minishlab/potion-multilingual-128M"),
        model_file="model.safetensors",
    ),
    DenseModelDescription(
        model="minishlab/blink-8M",
        dim=256,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: not necessary, 2025 year."
        ),
        license="mit",
        size_in_GB=0.031,
        sources=ModelSource(hf="minishlab/blink-8M"),
        model_file="model.safetensors",
    ),
]

supported_sqrt_tf_models: list[DenseModelDescription] = [
    DenseModelDescription(
        model="Qdrant/constella-zero",
        dim=1024,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, Query encoder"
            " for stella_en_400M_v5, Prefixes for queries/documents: not necessary, 2026 year."
        ),
        license="mit",
        size_in_GB=0.031,
        sources=ModelSource(hf="Qdrant/constella-zero"),
        model_file="model.safetensors",
    ),
]


def load_static_tokenizer(model_dir: Path) -> tuple[CompatTokenizer, int | None]:
    """Load the tokenizer of a static model: truncated to MAX_LENGTH, without padding.

    Returns the tokenizer and the id of its unknown token, if it has one. Unknown tokens carry no
    meaning in a static model, so they are left out of the mean, as model2vec does.
    """
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        raise ValueError(f"Could not find tokenizer.json in {model_dir}")

    tokenizer = wrap_tokenizer(Tokenizer.from_file(str(tokenizer_path)))
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    tokenizer.no_padding()
    # tokenizers 1.x compiles the tokenizer on its first use: do it here, not in the first embed
    tokenizer.encode("")

    with open(tokenizer_path, encoding="utf-8") as f:
        tokenizer_model = json.load(f)["model"]
    if tokenizer_model.get("type") == "Unigram":
        unk_token_id = tokenizer_model.get("unk_id")
    else:
        unk_token = tokenizer_model.get("unk_token")
        vocab = tokenizer_model.get("vocab")
        unk_token_id = vocab.get(unk_token) if unk_token and isinstance(vocab, dict) else None
    return tokenizer, unk_token_id


# off macOS numpy's BLAS is OpenBLAS, whose threads keep spinning and slow the next tokenization
POOL_WITH_BLAS = sys.platform == "darwin"


class StaticTextEmbedding(TextEmbeddingBase):
    """Static (model2vec) embeddings: the mean of the token vectors, computed with numpy.

    There is no network to run, so tokenization dominates the cost. The vectors are read straight
    from `model.safetensors` and pooled without the padding an onnx graph needs.
    """

    # Cells of the (documents x distinct tokens) count matrix pooled per matrix product. It bounds
    # the temporary memory of pooling to about 60 MiB, however long, diverse or many the documents
    # are.
    POOLING_CELLS = 4_000_000

    # without BLAS, texts averaging this many tokens sum each distinct token once, times its count
    GROUP_REPEATS_FROM_TOKENS = 128

    # How tokens are pooled. The defaults are model2vec's: no special tokens, [UNK] left out of
    # the mean, and a token seen c times in a text (its term frequency) weighs c. With
    # SQRT_TERM_FREQUENCY it weighs sqrt(c), and a `weights` tensor still scales each token's
    # row, which lets an int8 table carry its per-row scales.
    ADD_SPECIAL_TOKENS = False
    SKIP_UNKNOWN_TOKENS = True
    SQRT_TERM_FREQUENCY = False

    @classmethod
    def _list_supported_models(cls) -> list[DenseModelDescription]:
        return supported_static_models

    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
        threads: int | None = None,
        lazy_load: bool = False,
        specific_model_path: str | None = None,
        mmap: bool = False,
        **kwargs: Any,
    ):
        """
        Args:
            model_name (str): The name of the model to use.
            cache_dir (str, optional): The path to the cache directory.
                Can be set using the `FASTEMBED_CACHE_PATH` env variable.
                Defaults to `fastembed_cache` in the system's temp directory.
            threads (int, optional): Not supported, a warning is raised if set. Tokenization runs on
                the thread pool of the tokenizers library, which `TOKENIZERS_PARALLELISM=false`
                turns off (`tokenizers.set_max_threads(1)` on tokenizers 1.x).
            lazy_load (bool, optional): Whether to load the model during class initialization or
                on demand. Defaults to False.
            specific_model_path (str, optional): A local directory with `model.safetensors` and
                `tokenizer.json` to load instead of downloading the model.
            mmap (bool, optional): Whether to memory-map the embedding matrix instead of reading it
                into memory. Memory-mapping loads instantly, takes memory only for the rows in use
                and lets parallel workers share one copy; reading it into memory embeds a few
                percent faster and keeps no file open. Defaults to False.
        """
        # TextEmbedding passes its onnx runtime options to every model class. Static models run
        # on the CPU with numpy and ignore them, so only options set to something else than their
        # default are reported.
        ignored = {"threads": threads} if threads is not None else {}
        if kwargs.get("cuda") in (False, Device.CPU):  # qdrant-client passes cuda=False
            kwargs.pop("cuda")
        for option, default in (
            ("providers", None),
            ("cuda", Device.AUTO),
            ("device_ids", None),
            ("enable_cpu_mem_arena", None),
        ):
            value = kwargs.pop(option, default)
            if value != default:
                ignored[option] = value
        kwargs.pop("device_id", None)  # set by parallel workers, not by users
        if ignored:
            warnings.warn(
                f"{model_name} is a static model computed with numpy on the CPU, "
                f"so these options have no effect: {', '.join(sorted(ignored))}",
                UserWarning,
                stacklevel=3,
            )
        super().__init__(model_name, cache_dir, threads, **kwargs)
        self.lazy_load = lazy_load
        self.model_description = self._get_model_description(model_name)
        self.cache_dir = str(define_cache_dir(cache_dir))
        self._specific_model_path = specific_model_path
        self.mmap = mmap
        self._model_dir = self.download_model(
            self.model_description,
            self.cache_dir,
            local_files_only=self._local_files_only,
            specific_model_path=self._specific_model_path,
        )

        self.embeddings: NumpyArray | None = None
        self.weights: NumpyArray | None = None
        self.token_mapping: NumpyArray | None = None
        self.tokenizer: CompatTokenizer | None = None
        self.unk_token_id: int | None = None
        if not self.lazy_load:
            self.load_model()

    def load_model(self) -> None:
        tensors = load_safetensors(
            self._model_dir / self.model_description.model_file, mmap=self.mmap
        )
        if "embeddings" not in tensors:
            raise ValueError(f"No `embeddings` tensor in {self._model_dir}")
        self.embeddings = tensors["embeddings"]
        # Vocabulary-quantized model2vec models map token ids to shared rows and reweight them.
        self.weights = tensors.get("weights")
        self.token_mapping = tensors.get("mapping")
        self.tokenizer, self.unk_token_id = load_static_tokenizer(self._model_dir)

    def _ensure_model(self) -> None:
        if self.embeddings is None or self.tokenizer is None:
            self.load_model()

    def _token_ids(self, documents: list[str]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Tokenize a batch into one flat id array plus the number of ids of each document."""
        assert self.tokenizer is not None
        # encode_batch_fast skips the character offsets, which are not needed here.
        encodings = self.tokenizer.encode_batch_fast(
            documents, add_special_tokens=self.ADD_SPECIAL_TOKENS
        )
        if TOKENIZERS_V1 and encodings:
            # reads the ids without building Python lists
            arrays = [np.from_dlpack(e.ids_dlpack) for e in encodings]  # type: ignore[attr-defined]
            return np.concatenate(arrays), np.array([len(a) for a in arrays], dtype=np.int64)
        id_lists = [encoding.ids for encoding in encodings]
        lengths = np.fromiter(map(len, id_lists), dtype=np.int64, count=len(documents))
        ids = np.fromiter(
            itertools.chain.from_iterable(id_lists), dtype=np.int64, count=int(lengths.sum())
        )
        return ids, lengths

    def raw_embed(self, documents: list[str]) -> NumpyArray:
        """Embed one batch of documents, without batching or parallelism."""
        self._ensure_model()
        assert self.embeddings is not None
        ids, lengths = self._token_ids(documents)

        if self.unk_token_id is not None and self.SKIP_UNKNOWN_TOKENS:
            known = ids != self.unk_token_id
            if not known.all():
                doc_index = np.repeat(np.arange(len(documents)), lengths)
                lengths = np.bincount(doc_index[known], minlength=len(documents))
                ids = ids[known]

        sums = self._sum_rows(ids, lengths)
        # The mean and the sum point the same way, so normalizing the sum gives the mean's
        # direction. Empty documents stay zero vectors. Float32 like every other model, also for
        # float64 tables, which the batched sums would otherwise keep.
        return normalize(sums.astype(np.float32, copy=False))

    def _sum_rows(self, ids: NDArray[np.int64], lengths: NDArray[np.int64]) -> NumpyArray:
        """Sum the vectors of each document's tokens.

        The sums are a product of a (documents x distinct tokens) count matrix with the rows of
        those tokens: one matrix multiplication, several times faster than segment sums with
        np.add.reduceat or a loop over the documents. Documents whose count matrix would exceed
        POOLING_CELLS are halved until it fits, which bounds the temporary memory. A single
        document skips the count matrix.
        Without POOL_WITH_BLAS, `_sum_rows_per_document` sums them without BLAS.
        """
        assert self.embeddings is not None
        if not ids.size:
            return np.zeros((len(lengths), self.embeddings.shape[1]), dtype=np.float32)
        rows = ids if self.token_mapping is None else self.token_mapping[ids]
        sqrt_term_frequency = self.SQRT_TERM_FREQUENCY
        if len(lengths) == 1:
            # A single text, typically a query, skips the fixed cost of building a count matrix,
            # which dominates for short texts: it sums its rows, or with sqrt term frequency its
            # distinct rows scaled by the square roots of their counts.
            if sqrt_term_frequency:
                distinct_rows, term_frequency = np.unique(rows, return_counts=True)
                scales = np.sqrt(term_frequency, dtype=np.float32)
                if self.weights is not None:  # rows are token ids: no sqrt model has a `mapping`
                    scales *= self.weights[distinct_rows]
                return np.einsum("i,ij->j", scales, self.embeddings[distinct_rows])[None]
            vectors = self.embeddings[rows]
            if self.weights is not None:
                # float32, as in the count matrix: float16 products round, underflow and overflow.
                vectors = np.multiply(vectors, self.weights[ids, None], dtype=np.float32)
            return vectors.sum(axis=0, keepdims=True, dtype=np.float32)
        if not POOL_WITH_BLAS:
            return self._sum_rows_per_document(ids, rows, lengths)
        distinct_rows, row_index = np.unique(rows, return_inverse=True)
        if len(lengths) > 1 and len(lengths) * len(distinct_rows) > self.POOLING_CELLS:
            half = len(lengths) // 2
            split = int(lengths[:half].sum())
            return np.concatenate(
                [
                    self._sum_rows(ids[:split], lengths[:half]),
                    self._sum_rows(ids[split:], lengths[half:]),
                ]
            )
        doc_index = np.repeat(np.arange(len(lengths)), lengths)
        counts = (
            np.bincount(
                doc_index * len(distinct_rows) + row_index,
                weights=None if self.weights is None or sqrt_term_frequency else self.weights[ids],
                minlength=len(lengths) * len(distinct_rows),
            )
            .astype(np.float32)
            .reshape(len(lengths), len(distinct_rows))
        )
        if sqrt_term_frequency:
            np.sqrt(counts, out=counts)
            if self.weights is not None:  # rows are token ids: no sqrt model has a `mapping`
                counts *= self.weights[distinct_rows]
        return counts @ self.embeddings[distinct_rows]

    def _sum_rows_per_document(
        self, ids: NDArray[np.int64], rows: NDArray[Any], lengths: NDArray[np.int64]
    ) -> NumpyArray:
        """`_sum_rows` without BLAS, one document at a time."""
        assert self.embeddings is not None
        embeddings = self.embeddings
        sums = np.zeros((len(lengths), embeddings.shape[1]), dtype=np.float32)
        # weights are per token id, and a `mapping` may share rows between ids
        group = self.weights is None and len(ids) >= self.GROUP_REPEATS_FROM_TOKENS * len(lengths)
        if self.SQRT_TERM_FREQUENCY or group:
            vocabulary = embeddings.shape[0]
            doc_index = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
            pairs, counts = np.unique(doc_index * vocabulary + rows, return_counts=True)
            rows = pairs % vocabulary
            lengths = np.bincount(pairs // vocabulary, minlength=len(lengths))
            if not self.SQRT_TERM_FREQUENCY:
                scales: NumpyArray | None = counts.astype(np.float32)
            else:
                scales = np.sqrt(counts, dtype=np.float32)
                if self.weights is not None:
                    scales *= self.weights[rows]
        else:
            scales = None if self.weights is None else self.weights[ids]
        start = 0
        for i, end in enumerate(np.cumsum(lengths).tolist()):
            vectors = embeddings.take(rows[start:end], axis=0)
            if scales is None:
                vectors.sum(axis=0, dtype=np.float32, out=sums[i])
            else:
                np.einsum(
                    "i,ij->j",
                    scales[start:end],
                    vectors,
                    dtype=np.float32,
                    casting="same_kind",
                    out=sums[i],
                )
            start = end
        return sums

    def embed(
        self,
        documents: str | Iterable[str],
        batch_size: int = 256,
        parallel: int | None = None,
        **kwargs: Any,
    ) -> Iterable[NumpyArray]:
        """
        Encode a list of documents into list of embeddings.

        Args:
            documents: Iterator of documents or single document to embed
            batch_size: Batch size for encoding
            parallel:
                If > 1, data-parallel encoding will be used, recommended for offline encoding of large datasets.
                If 0, use all available cores.
                If None, don't use data-parallel processing.

        Returns:
            List of embeddings, one per document
        """
        yield from self._embed_documents(
            model_name=self.model_name,
            cache_dir=str(self.cache_dir),
            documents=documents,
            batch_size=batch_size,
            parallel=parallel,
            local_files_only=self._local_files_only,
            specific_model_path=self._specific_model_path,
            mmap=self.mmap,
        )

    def _embed_documents(
        self,
        model_name: str,
        cache_dir: str,
        documents: str | Iterable[str],
        batch_size: int = 256,
        parallel: int | None = None,
        local_files_only: bool = False,
        specific_model_path: str | None = None,
        mmap: bool = False,
    ) -> Iterable[NumpyArray]:
        is_small = False

        if isinstance(documents, str):
            documents = [documents]
            is_small = True

        if isinstance(documents, list) and len(documents) < batch_size:
            is_small = True

        if parallel is None or is_small:
            for batch in iter_batch(documents, batch_size):
                yield from self.raw_embed(batch)
        else:
            if parallel == 0:
                parallel = available_cpu_count()

            start_method = "forkserver" if "forkserver" in get_all_start_methods() else "spawn"
            params = {
                "model_name": model_name,
                "cache_dir": cache_dir,
                "local_files_only": local_files_only,
                "specific_model_path": specific_model_path,
                "mmap": mmap,
            }
            pool = ParallelWorkerPool(
                num_workers=parallel or 1,
                worker=self._get_worker_class(),
                start_method=start_method,
            )
            for batch in pool.ordered_map(iter_batch(documents, batch_size), **params):
                yield from batch

    @classmethod
    def _get_worker_class(cls) -> type["StaticTextEmbeddingWorker"]:
        return StaticTextEmbeddingWorker

    def token_count(
        self, texts: str | Iterable[str], batch_size: int = 1024, **kwargs: Any
    ) -> int:
        """Returns the number of tokens after truncation, unknown tokens included."""
        self._ensure_model()
        texts = [texts] if isinstance(texts, str) else texts
        return sum(int(self._token_ids(batch)[1].sum()) for batch in iter_batch(texts, batch_size))


class StaticTextEmbeddingWorker(Worker):
    def __init__(
        self,
        model_name: str,
        cache_dir: str,
        **kwargs: Any,
    ):
        self.model = self.init_embedding(model_name, cache_dir, **kwargs)

    @classmethod
    def start(cls, model_name: str, cache_dir: str, **kwargs: Any) -> "StaticTextEmbeddingWorker":
        return cls(model_name=model_name, cache_dir=cache_dir, **kwargs)

    def process(self, items: Iterable[tuple[int, Any]]) -> Iterable[tuple[int, NumpyArray]]:
        for idx, batch in items:
            yield idx, self.model.raw_embed(batch)

    @staticmethod
    def init_embedding(model_name: str, cache_dir: str, **kwargs: Any) -> StaticTextEmbedding:
        return StaticTextEmbedding(model_name=model_name, cache_dir=cache_dir, **kwargs)


class SqrtTfStaticEmbedding(StaticTextEmbedding):
    """Static embeddings that weigh tokens by the square root of their term frequency.

    A token seen c times in a text (its term frequency) weighs sqrt(c) instead of c. Special
    tokens and [UNK] stay in the bag.
    """

    ADD_SPECIAL_TOKENS = True
    SKIP_UNKNOWN_TOKENS = False
    SQRT_TERM_FREQUENCY = True

    @classmethod
    def _list_supported_models(cls) -> list[DenseModelDescription]:
        return supported_sqrt_tf_models

    @classmethod
    def _get_worker_class(cls) -> type[StaticTextEmbeddingWorker]:
        return SqrtTfStaticEmbeddingWorker


class SqrtTfStaticEmbeddingWorker(StaticTextEmbeddingWorker):
    @staticmethod
    def init_embedding(model_name: str, cache_dir: str, **kwargs: Any) -> StaticTextEmbedding:
        return SqrtTfStaticEmbedding(model_name=model_name, cache_dir=cache_dir, **kwargs)
