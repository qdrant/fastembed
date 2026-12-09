import functools
import hashlib
import os
from collections.abc import Iterable
from typing import Any

import numpy as np
import onnxruntime as ort

from fastembed.common.onnx_model import default_intra_op_threads
from fastembed.common.types import NumpyArray
from fastembed.postprocess.muvera import MultiVectorModel
from fastembed.sparse.sparse_embedding_base import SparseEmbedding

# Bounds the (tokens, width) projection buffer, which onnxruntime keeps between calls:
# 256 x 65536 float32 = 64 MiB
TOKEN_CHUNK_SIZE = 256


def _fingerprint(*arrays: np.ndarray) -> str:
    """Short hash of random matrices, to tell whether a seed still generates the same numbers.

    numpy does not promise the same random numbers for a seed across its versions. The values are
    hashed as float32, so that last-bit differences between platforms don't count.
    """
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype="<f4").tobytes())
    return digest.hexdigest()[:16]


class TopKProjection:
    """
    Projects token vectors onto the anchors and keeps the k largest projections of each token.

    This is most of SMVE's work, and it runs in onnxruntime: numpy picks the top k on one thread,
    which made SMVE encoding 15 to 19 times slower on x86.

    onnxruntime cannot run a single operator from Python, only a whole ONNX model, given as a file
    or as bytes. Such a model is usually built with the onnx package, which fastembed does not
    depend on. The model needed here is tiny (MatMul, then TopK), and an ONNX model is a protobuf
    message, whose wire format is simple: each field is a tag (the field number and the wire type)
    followed by a varint or a length-prefixed payload. So `model` writes the bytes directly, with
    the field numbers of https://github.com/onnx/onnx/blob/main/onnx/onnx.proto

    The anchors and k are inputs, so the model has no weights, and one session per thread count
    serves every SMVE instance. SMVE instances hold no session and can be pickled. Each process
    builds its own session: a forked process still has its parent's, but that one lost its worker
    threads in the fork and runs many times slower there.
    """

    @classmethod
    def run(
        cls, tokens: np.ndarray, anchors: np.ndarray, k: int, threads: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the k largest values of tokens @ anchors in each row and their column indices,
        in no particular order."""
        values, indices = cls._session(threads, os.getpid()).run(
            None, {"tokens": tokens, "anchors": anchors, "k": np.array([k], dtype=np.int64)}
        )
        return values, indices

    @staticmethod
    @functools.lru_cache
    def _session(threads: int | None, process_id: int) -> ort.InferenceSession:
        options = ort.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
        return ort.InferenceSession(
            TopKProjection.model(), options, providers=["CPUExecutionProvider"]
        )

    @classmethod
    def model(cls) -> bytes:
        """ONNX model taking tokens (n, dim), anchors (dim, width) and k (1,), returning values
        and indices of shape (n, k)."""
        # TensorProto.FLOAT, TensorProto.INT64, AttributeProto.INT
        float_type, int64_type, int_attribute = 1, 7, 2
        message, tensor_info = cls._message, cls._tensor_info
        matmul = message([(1, "tokens"), (1, "anchors"), (2, "projections"), (4, "MatMul")])
        top_k = message(
            [
                (1, "projections"),
                (1, "k"),
                (2, "values"),
                (2, "indices"),
                (4, "TopK"),
                (5, message([(1, "axis"), (3, 1), (20, int_attribute)])),
                (5, message([(1, "sorted"), (3, 0), (20, int_attribute)])),
            ]
        )
        graph = message(
            [
                (1, matmul),
                (1, top_k),
                (2, "smve"),
                (11, tensor_info("tokens", float_type, ["tokens", "dim"])),
                (11, tensor_info("anchors", float_type, ["dim", "width"])),
                (11, tensor_info("k", int64_type, [1])),
                (12, tensor_info("values", float_type, ["tokens", "k"])),
                (12, tensor_info("indices", int64_type, ["tokens", "k"])),
            ]
        )
        # ModelProto: IR version 7, the graph, opset 11 of the default domain
        return message([(1, 7), (7, graph), (8, message([(2, 11)]))])

    @classmethod
    def _tensor_info(cls, name: str, elem_type: int, dims: list[int | str]) -> bytes:
        # ValueInfoProto(name, TypeProto(tensor_type(elem_type, TensorShapeProto(dim...))))
        message = cls._message
        shape = message([(1, message([(2 if isinstance(dim, str) else 1, dim)])) for dim in dims])
        return message([(1, name), (2, message([(1, message([(1, elem_type), (2, shape)]))]))])

    @classmethod
    def _message(cls, fields: list[tuple[int, int | str | bytes]]) -> bytes:
        """Serialize a protobuf message given as (field number, value) pairs.

        Ints (non-negative) are written as varints, strings and nested messages length-delimited.
        """
        out = bytearray()
        for number, value in fields:
            if isinstance(value, int):
                out += cls._varint(number << 3) + cls._varint(value)
            else:
                data = value.encode() if isinstance(value, str) else value
                out += cls._varint(number << 3 | 2) + cls._varint(len(data)) + data
        return bytes(out)

    @staticmethod
    def _varint(value: int) -> bytes:
        out = bytearray()
        while value > 0x7F:
            out.append(value & 0x7F | 0x80)
            value >>= 7
        out.append(value)
        return bytes(out)


class SMVE:
    """
    Sparse Multi-Vector Encoding (SMVE).

    Turns a multi-vector (token-level) embedding into one sparse vector, so that the dot product of
    a query's and a document's sparse vectors approximates their MaxSim score. The sparse vectors
    can be stored in a sparse vector index to fetch candidates, which are then reranked with
    MaxSim over the original multi-vectors.

    The process:
    1. Project each token vector onto `width` random unit vectors (anchors)
    2. Keep the `k` largest projections of each token, zero the rest
    3. Pool the tokens: sum for queries, average of the non-zero values per dimension for documents

    Storage and search cost depend on `k` and the number of tokens, not on `width`: a document
    with n tokens has at most k * n non-zero values.

    Late-interaction models whose token vectors all point in a similar direction (most models
    newer than colbertv2.0) need `center`: the mean token vector of the corpus, see
    `compute_center`. Without it, every token lands on the same anchors and candidates are
    close to random. colbertv2.0 does slightly better without it.

    SMVE does not hold a model: embed with the model yourself and pass the multi-vectors to
    `process_document` and `process_query`. `from_multivector_model` only reads the model's
    `embedding_size`. Queries must be encoded with the same settings as the documents, usually in
    another process: `to_dict` exports them as a JSON-compatible dict to store with the documents,
    and `from_dict` rebuilds the same encoder from it. The dict does not name the model, so store
    the model name next to it.

    Example:
        >>> # indexing
        >>> model = LateInteractionTextEmbedding("answerdotai/answerai-colbert-small-v1")
        >>> documents = list(model.embed(texts))
        >>> center = SMVE.compute_center(documents[:1000])
        >>> smve = SMVE.from_multivector_model(model, center=center)
        >>> sparse_documents = [smve.process_document(document) for document in documents]
        >>> config = {"model": model.model_name, "smve": smve.to_dict()}
        >>> # store config with the documents: Qdrant collection metadata, a JSON file, ...
        >>> # querying, possibly in another process
        >>> model = LateInteractionTextEmbedding(config["model"])
        >>> smve = SMVE.from_dict(config["smve"])
        >>> sparse_query = smve.process_query(next(model.query_embed("a question")))

    Based on https://www.topk.io/blog/20260311-smve-multi-vector-retrieval

    Attributes:
        dim (int): Dimensionality of the input token vectors
        width (int): Number of anchors, the dimensionality of the sparse vectors
        k (int): Number of non-zero values kept per token
        center (NumpyArray | None): Vector subtracted from every token vector before projecting
        random_seed (int): Seed of the random anchors
        anchors (np.ndarray): Random unit anchor vectors of shape (dim, width)
        threads (int | None): Number of threads of the onnxruntime session that projects the
            tokens and picks the top k
    """

    def __init__(
        self,
        dim: int,
        width: int = 65536,
        k: int = 32,
        center: NumpyArray | None = None,
        random_seed: int = 42,
        threads: int | None = None,
    ):
        """
        Initialize SMVE with random anchors.

        Args:
            dim (int): Dimensionality of the input token vectors
            width (int, optional): Number of anchors, i.e. the dimensionality of the sparse
                vectors. Defaults to 65536.
            k (int, optional): Number of non-zero values kept per token. Defaults to 32.
            center (NumpyArray | None, optional): Vector of shape (dim,) subtracted from every
                query and document token vector, usually the mean document token vector from
                `compute_center`. Queries and documents must use the same center.
                Defaults to None (no centering).
            random_seed (int, optional): Seed for the random anchors. Queries and documents must
                be encoded with the same seed. Defaults to 42.
            threads (int | None, optional): Number of threads used to project the tokens and pick
                the top k. Defaults to None, the same number as fastembed's models use.

        Raises:
            ValueError: If k is not in [1, width] or center has the wrong shape
        """
        if not 1 <= k <= width:
            raise ValueError(f"k must be between 1 and width ({width}), got {k}")
        if center is not None and np.shape(center) != (dim,):
            raise ValueError(f"Expected center of shape ({dim},), got {np.shape(center)}")

        self.dim = dim
        self.width = width
        self.k = k
        self.center = None if center is None else np.asarray(center, dtype=np.float32)
        self.random_seed = random_seed
        # an explicit bit generator, since default_rng may switch to another one in a future numpy
        generator = np.random.Generator(np.random.PCG64(random_seed))
        anchors = generator.standard_normal((dim, width)).astype(np.float32)
        self.anchors = anchors / np.linalg.norm(anchors, axis=0, keepdims=True)
        self.threads = threads if threads is not None else default_intra_op_threads()

    def __reduce__(self) -> tuple[Any, ...]:
        # pickle the settings, not the anchors: they take 4 * dim * width bytes (32 MiB for
        # dim 128) and are rebuilt from the seed
        return type(self).from_dict, (self.to_dict(), self.threads)

    def to_dict(self) -> dict[str, Any]:
        """
        Export the settings that queries and documents must share as a JSON-compatible dict.

        Store it with the encoded documents and rebuild the encoder with `from_dict` wherever
        queries are encoded. The fingerprint identifies the random anchors, since numpy does not
        promise to generate the same numbers for a seed in its later versions.

        Returns:
            dict[str, Any]: The type, dim, width, k, random_seed, center (a list of floats or
                None) and fingerprint
        """
        return {
            "type": "smve",
            "dim": int(self.dim),
            "width": int(self.width),
            "k": int(self.k),
            "random_seed": int(self.random_seed),
            "center": None if self.center is None else self.center.tolist(),
            "fingerprint": _fingerprint(self.anchors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], threads: int | None = None) -> "SMVE":
        """
        Rebuild an encoder from the settings exported by `to_dict`.

        No model is needed: the dict holds the dimensionality. The query side still loads the same
        model to embed the queries.

        Args:
            data (dict[str, Any]): The dict returned by `to_dict`, possibly after a JSON round
                trip
            threads (int | None, optional): Number of threads used to project the tokens and pick
                the top k. Defaults to None, the same number as fastembed's models use.

        Returns:
            SMVE: An encoder producing the same sparse vectors as the exported one

        Raises:
            ValueError: If data is not an SMVE config, or the anchors generated from its seed
                differ from the exported ones
        """
        if data.get("type") != "smve":
            raise ValueError(f"Expected an SMVE config, got type {data.get('type')!r}")
        smve = cls(
            dim=data["dim"],
            width=data["width"],
            k=data["k"],
            center=data["center"],
            random_seed=data["random_seed"],
            threads=threads,
        )
        if _fingerprint(smve.anchors) != data["fingerprint"]:
            raise ValueError(
                f"The anchors generated from random_seed {data['random_seed']} do not match the "
                "config's fingerprint: this numpy version generates other numbers for the seed. "
                "Use the numpy version the documents were encoded with, or encode them again."
            )
        return smve

    @classmethod
    def from_multivector_model(
        cls,
        model: MultiVectorModel,
        width: int = 65536,
        k: int = 32,
        center: NumpyArray | None = None,
        random_seed: int = 42,
        threads: int | None = None,
    ) -> "SMVE":
        """
        Create an SMVE instance for the token vectors of a multi-vector embedding model.

        Only the model's `embedding_size` is read; the model itself is not kept.

        Args:
            model (MultiVectorModel): A late interaction text or multimodal embedding model,
                its `embedding_size` is used as the token vector dimensionality
            width (int, optional): Number of anchors. Defaults to 65536.
            k (int, optional): Number of non-zero values kept per token. Defaults to 32.
            center (NumpyArray | None, optional): Vector subtracted from every token vector, see
                `compute_center`. Defaults to None.
            random_seed (int, optional): Seed for the random anchors. Defaults to 42.
            threads (int | None, optional): Number of threads used to project the tokens and pick
                the top k. Defaults to None, the same number as fastembed's models use.

        Returns:
            SMVE: An instance ready to encode the model's embeddings

        Example:
            >>> from fastembed import LateInteractionTextEmbedding
            >>> model = LateInteractionTextEmbedding("answerdotai/answerai-colbert-small-v1")
            >>> documents = list(model.embed(["first document", "second document"]))
            >>> smve = SMVE.from_multivector_model(model, center=SMVE.compute_center(documents))
            >>> sparse_document = smve.process_document(documents[0])
            >>> sparse_query = smve.process_query(next(model.query_embed("a query")))
        """
        return cls(
            dim=model.embedding_size,
            width=width,
            k=k,
            center=center,
            random_seed=random_seed,
            threads=threads,
        )

    @staticmethod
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

    @property
    def embedding_size(self) -> int:
        """Dimensionality of the sparse vectors (their indices are in [0, width))."""
        return self.width

    def process_document(self, vectors: NumpyArray) -> SparseEmbedding:
        """
        Encode a document's token vectors into a sparse vector.

        Each dimension holds the average of the non-zero token values that landed on it.

        Args:
            vectors (NumpyArray): Document token vectors of shape (n_tokens, dim)

        Returns:
            SparseEmbedding: Sparse vector with indices in [0, width)

        Raises:
            ValueError: If the multi-vector is empty or has the wrong dimensionality
        """
        return self.process(vectors, average_by_count=True)

    def process_query(self, vectors: NumpyArray) -> SparseEmbedding:
        """
        Encode a query's token vectors into a sparse vector.

        Each dimension holds the sum of the token values that landed on it.

        Args:
            vectors (NumpyArray): Query token vectors of shape (n_tokens, dim)

        Returns:
            SparseEmbedding: Sparse vector with indices in [0, width)

        Raises:
            ValueError: If the multi-vector is empty or has the wrong dimensionality
        """
        return self.process(vectors, average_by_count=False)

    def process(self, vectors: NumpyArray, average_by_count: bool = True) -> SparseEmbedding:
        """
        Core encoding method: project, keep the top k per token, pool.

        Args:
            vectors (NumpyArray): Token vectors of shape (n_tokens, dim). All-zero rows, such as
                padding, are skipped
            average_by_count (bool): Whether to divide each dimension's sum by the number of
                tokens that contributed to it (documents) or keep the sum (queries)

        Returns:
            SparseEmbedding: Sparse vector with sorted indices in [0, width)

        Raises:
            ValueError: If the multi-vector is empty or has the wrong dimensionality
        """
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(vectors) == 0:
            raise ValueError("Cannot encode an empty multivector")
        # skip zero token vectors (such as padding): centered, they would count as -center
        vectors = vectors[vectors.any(axis=1)]
        if self.center is not None:
            vectors = vectors - self.center

        sums = np.zeros(self.width, dtype=np.float64)
        counts = np.zeros(self.width, dtype=np.int64)
        for start in range(0, len(vectors), TOKEN_CHUNK_SIZE):
            values, indices = TopKProjection.run(
                vectors[start : start + TOKEN_CHUNK_SIZE], self.anchors, self.k, self.threads
            )
            sums += np.bincount(indices.ravel(), weights=values.ravel(), minlength=self.width)
            counts += np.bincount(indices.ravel(), minlength=self.width)

        nonzero = np.flatnonzero(counts)
        pooled = sums[nonzero]
        if average_by_count:
            pooled /= counts[nonzero]
        return SparseEmbedding(values=pooled.astype(np.float32), indices=nonzero)
