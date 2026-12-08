from collections.abc import Iterable

import numpy as np

from fastembed.common.types import NumpyArray
from fastembed.postprocess.muvera import MultiVectorModel
from fastembed.sparse.sparse_embedding_base import SparseEmbedding

BLOCK_SIZE = 64
# Bounds the (tokens, width) projection buffer: 256 x 65536 float32 = 64 MiB
TOKEN_CHUNK_SIZE = 256


def top_k_per_row(projections: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k indices and values of each row, in no particular order.

    Picks the k blocks with the largest maxima first and then the top k inside them. Each of the
    top k values is the maximum of its block or shares a block with a larger one, so at most k
    blocks hold them all, and those blocks have the k largest maxima.
    """
    n, width = projections.shape
    num_blocks = width // BLOCK_SIZE
    if width % BLOCK_SIZE or num_blocks <= k:
        indices = np.argpartition(projections, width - k, axis=1)[:, width - k :]
        return indices, np.take_along_axis(projections, indices, axis=1)

    blocks = projections.reshape(n, num_blocks, BLOCK_SIZE)
    top_blocks = np.argpartition(blocks.max(axis=2), num_blocks - k, axis=1)[:, num_blocks - k :]
    candidates = np.take_along_axis(blocks, top_blocks[:, :, None], axis=1).reshape(n, -1)
    local = np.argpartition(candidates, candidates.shape[1] - k, axis=1)[:, -k:]
    values = np.take_along_axis(candidates, local, axis=1)
    indices = (
        np.take_along_axis(top_blocks, local // BLOCK_SIZE, axis=1) * BLOCK_SIZE
        + local % BLOCK_SIZE
    )
    return indices, values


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

    Based on https://www.topk.io/blog/20260311-smve-multi-vector-retrieval

    Attributes:
        dim (int): Dimensionality of the input token vectors
        width (int): Number of anchors, the dimensionality of the sparse vectors
        k (int): Number of non-zero values kept per token
        center (NumpyArray | None): Vector subtracted from every token vector before projecting
        anchors (np.ndarray): Random unit anchor vectors of shape (dim, width)
    """

    def __init__(
        self,
        dim: int,
        width: int = 65536,
        k: int = 32,
        center: NumpyArray | None = None,
        random_seed: int = 42,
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
        generator = np.random.default_rng(random_seed)
        anchors = generator.standard_normal((dim, width)).astype(np.float32)
        self.anchors = anchors / np.linalg.norm(anchors, axis=0, keepdims=True)

    @classmethod
    def from_multivector_model(
        cls,
        model: MultiVectorModel,
        width: int = 65536,
        k: int = 32,
        center: NumpyArray | None = None,
        random_seed: int = 42,
    ) -> "SMVE":
        """
        Create an SMVE instance for the token vectors of a multi-vector embedding model.

        Args:
            model (MultiVectorModel): A late interaction text or multimodal embedding model,
                its `embedding_size` is used as the token vector dimensionality
            width (int, optional): Number of anchors. Defaults to 65536.
            k (int, optional): Number of non-zero values kept per token. Defaults to 32.
            center (NumpyArray | None, optional): Vector subtracted from every token vector, see
                `compute_center`. Defaults to None.
            random_seed (int, optional): Seed for the random anchors. Defaults to 42.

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
            vectors (NumpyArray): Token vectors of shape (n_tokens, dim)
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
        if self.center is not None:
            vectors = vectors - self.center

        sums = np.zeros(self.width, dtype=np.float64)
        counts = np.zeros(self.width, dtype=np.int64)
        for start in range(0, len(vectors), TOKEN_CHUNK_SIZE):
            projections = vectors[start : start + TOKEN_CHUNK_SIZE] @ self.anchors
            indices, values = top_k_per_row(projections, self.k)
            sums += np.bincount(indices.ravel(), weights=values.ravel(), minlength=self.width)
            counts += np.bincount(indices.ravel(), minlength=self.width)

        nonzero = np.flatnonzero(counts)
        pooled = sums[nonzero]
        if average_by_count:
            pooled /= counts[nonzero]
        return SparseEmbedding(values=pooled.astype(np.float32), indices=nonzero)
