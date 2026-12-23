from collections.abc import Iterable
from typing import Any

import numpy as np

from fastembed.common.types import NumpyArray
from fastembed.late_interaction.late_interaction_embedding_base import (
    LateInteractionTextEmbeddingBase,
)
from fastembed.late_interaction_multimodal.late_interaction_multimodal_embedding_base import (
    LateInteractionMultimodalEmbeddingBase,
)
from fastembed.postprocess import utils

MultiVectorModel = LateInteractionTextEmbeddingBase | LateInteractionMultimodalEmbeddingBase
MAX_HAMMING_DISTANCE = 65  # 64 bits + 1
POPCOUNT_LUT = np.array([x.bit_count() for x in range(256)], dtype=np.uint8)


def hamming_distance_matrix(ids: np.ndarray) -> np.ndarray:
    """Compute full Hamming distance matrix

    Args:
    ids: shape (n,) - array of ids, only size of the array matters

    Return:
        np.ndarray (n, n) - hamming distance matrix
    """
    n = len(ids)
    xor_vals = np.bitwise_xor(ids[:, None], ids[None, :])  # (n, n) uint64
    bytes_view = xor_vals.view(np.uint8).reshape(n, n, 8)  # (n, n, 8)
    return POPCOUNT_LUT[bytes_view].sum(axis=2)


class SimHashProjection:
    """
    SimHash projection component for MUVERA clustering.

    This class implements locality-sensitive hashing using random hyperplanes
    to partition the vector space into 2^k_sim clusters. Each vector is assigned
    to a cluster based on which side of k_sim random hyperplanes it falls on.

    Attributes:
        k_sim (int): Number of SimHash functions (hyperplanes)
        dim (int): Dimensionality of input vectors
        simhash_vectors (np.ndarray): Random hyperplane normal vectors of shape (dim, k_sim)
    """

    def __init__(self, k_sim: int, dim: int, random_generator: np.random.Generator):
        """
        Initialize SimHash projection with random hyperplanes.

        Args:
            k_sim (int): Number of SimHash functions, determines 2^k_sim clusters
            dim (int): Dimensionality of input vectors
            random_generator (np.random.Generator): Random number generator for reproducibility
        """
        self.k_sim = k_sim
        self.dim = dim
        # Generate k_sim random hyperplanes (normal vectors) from standard normal distribution
        self.simhash_vectors = random_generator.normal(size=(dim, k_sim))

    def get_cluster_ids(self, vectors: np.ndarray) -> np.ndarray:
        """
        Compute the cluster IDs for a given vector using SimHash.

        The cluster ID is determined by computing the dot product of the vector
        with each hyperplane normal vector, taking the sign, and interpreting
        the resulting binary string as an integer.

        Args:
            vectors (np.ndarray): Input vectors of shape (n, dim,)

        Returns:
            np.ndarray: Cluster IDs in range [0, 2^k_sim - 1]

        Raises:
            AssertionError: If a vector shape doesn't match expected dimensionality
        """
        dot_product = (
            vectors @ self.simhash_vectors
        )  # (token_num, dim) x (dim, k_sim) -> (token_num, k_sim)
        cluster_ids = (dot_product > 0) @ (1 << np.arange(self.k_sim))
        return cluster_ids


class Muvera:
    """
    MUVERA (Multi-Vector Retrieval Architecture) algorithm implementation.

    This class creates Fixed Dimensional Encodings (FDEs) from variable-length
    sequences of vectors by using SimHash clustering and random projections.
    The process involves:
    1. Clustering vectors using multiple SimHash projections
    2. Computing cluster centers (with different strategies for docs vs queries)
    3. Applying random projections for dimensionality reduction
    4. Concatenating results from all projections

    Late-interaction models whose token vectors all point in a similar direction (most models
    newer than colbertv2.0) need `center`: the mean token vector of the corpus, see
    `compute_center`. Without it, almost every token falls into the same few SimHash clusters and
    candidates are close to random. Leave it unset for colbertv2.0: centering makes it worse.

    Muvera does not hold a model: embed with the model yourself and pass the multi-vectors to
    `process_document` and `process_query`. `from_multivector_model` only reads the model's
    `embedding_size`. Queries must be encoded with the same settings as the documents, usually in
    another process: `to_dict` exports them as a JSON-compatible dict to store with the documents,
    and `from_dict` rebuilds the same encoder from it. The dict does not name the model, so store
    the model name next to it.

    Example:
        >>> # indexing
        >>> model = LateInteractionTextEmbedding("answerdotai/answerai-colbert-small-v1")
        >>> documents = list(model.embed(texts))
        >>> center = Muvera.compute_center(documents[:1000])
        >>> muvera = Muvera.from_multivector_model(model, center=center)
        >>> encoded_documents = [muvera.process_document(document) for document in documents]
        >>> config = {"model": model.model_name, "muvera": muvera.to_dict()}
        >>> # store config with the documents: Qdrant collection metadata, a JSON file, ...
        >>> # querying, possibly in another process
        >>> model = LateInteractionTextEmbedding(config["model"])
        >>> muvera = Muvera.from_dict(config["muvera"])
        >>> encoded_query = muvera.process_query(next(model.query_embed("a question")))

    Attributes:
        k_sim (int): Number of SimHash functions per projection
        dim (int): Input vector dimensionality
        dim_proj (int): Output dimensionality after random projection
        r_reps (int): Number of random projection repetitions
        random_seed (int): Random seed for consistent random matrix generation
        center (NumpyArray | None): Vector subtracted from every token vector before encoding
        simhash_projections (List[SimHashProjection]): SimHash instances for clustering
        dim_reduction_projections (np.ndarray): Random projection matrices of shape (R_reps, d, d_proj)
    """

    def __init__(
        self,
        dim: int,
        k_sim: int = 5,
        dim_proj: int = 16,
        r_reps: int = 20,
        random_seed: int = 42,
        center: NumpyArray | None = None,
    ):
        """
        Initialize MUVERA algorithm with specified parameters.

        Args:
            dim (int): Dimensionality of individual input vectors
            k_sim (int, optional): Number of SimHash functions (creates 2^k_sim clusters).
                                   Defaults to 5.
            dim_proj (int, optional): Dimensionality after random projection (must be <= dim).
                                    Defaults to 16.
            r_reps (int, optional): Number of random projection repetitions for robustness.
                                    Defaults to 20.
            random_seed (int, optional): Seed for random number generator to ensure
                                         reproducible results. Defaults to 42.
            center (NumpyArray | None, optional): Vector of shape (dim,) subtracted from every
                query and document token vector, usually the mean document token vector from
                `compute_center`. Queries and documents must use the same center. All-zero
                token vectors, such as padding, are skipped when it is set.
                Defaults to None (no centering).

        Raises:
            ValueError: If dim_proj > dim (cannot project to higher dimensionality) or center
                        has the wrong shape
        """
        if dim_proj > dim:
            raise ValueError(
                f"Cannot project to a higher dimensionality (dim_proj={dim_proj} > dim={dim})"
            )

        self.k_sim = k_sim
        self.dim = dim
        self.dim_proj = dim_proj
        self.r_reps = r_reps
        self.center = utils.validate_center(center, dim)
        self.random_seed = random_seed
        # Create r_reps independent SimHash projections for robustness. The bit generator is
        # explicit, since default_rng may switch to another one in a future numpy
        generator = np.random.Generator(np.random.PCG64(random_seed))
        self.simhash_projections = [
            SimHashProjection(k_sim=self.k_sim, dim=self.dim, random_generator=generator)
            for _ in range(r_reps)
        ]
        # Random projection matrices with entries from {-1, +1} for each repetition
        self.dim_reduction_projections = generator.choice([-1, 1], size=(r_reps, dim, dim_proj))
        # Hamming distance between two cluster ids is the popcount of their XOR, which is
        # itself a cluster id, so per-id popcounts are enough to get any pairwise distance
        cluster_ids = np.arange(2**k_sim, dtype=np.uint64)
        self._cluster_id_popcounts = POPCOUNT_LUT[cluster_ids.view(np.uint8).reshape(-1, 8)].sum(
            axis=1
        )

    def _random_matrices_fingerprint(self) -> str:
        return utils.fingerprint(
            *(simhash.simhash_vectors for simhash in self.simhash_projections),
            self.dim_reduction_projections,
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Export the settings that queries and documents must share as a JSON-compatible dict.

        Store it with the encoded documents and rebuild the encoder with `from_dict` wherever
        queries are encoded. The fingerprint identifies the random matrices, since numpy does not
        promise to generate the same numbers for a seed in its later versions.

        Returns:
            dict[str, Any]: The type, dim, k_sim, dim_proj, r_reps, random_seed, center (a list
                of floats or None) and fingerprint
        """
        return {
            "type": "muvera",
            "dim": int(self.dim),
            "k_sim": int(self.k_sim),
            "dim_proj": int(self.dim_proj),
            "r_reps": int(self.r_reps),
            "random_seed": int(self.random_seed),
            "center": None if self.center is None else self.center.tolist(),
            "fingerprint": self._random_matrices_fingerprint(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Muvera":
        """
        Rebuild an encoder from the settings exported by `to_dict`.

        No model is needed: the dict holds the dimensionality. The query side still loads the same
        model to embed the queries.

        Args:
            data (dict[str, Any]): The dict returned by `to_dict`, possibly after a JSON round
                trip

        Returns:
            Muvera: An encoder producing the same encodings as the exported one

        Raises:
            ValueError: If data is not a Muvera config, or the random matrices generated from its
                seed differ from the exported ones
        """
        if data.get("type") != "muvera":
            raise ValueError(f"Expected a Muvera config, got type {data.get('type')!r}")
        muvera = cls(
            dim=data["dim"],
            k_sim=data["k_sim"],
            dim_proj=data["dim_proj"],
            r_reps=data["r_reps"],
            random_seed=data["random_seed"],
            center=data["center"],
        )
        if muvera._random_matrices_fingerprint() != data["fingerprint"]:
            raise ValueError(
                f"The random matrices generated from random_seed {data['random_seed']} do not "
                "match the config's fingerprint: this numpy version generates other numbers for "
                "the seed. Use the numpy version the documents were encoded with, or encode them "
                "again."
            )
        return muvera

    @classmethod
    def from_multivector_model(
        cls,
        model: MultiVectorModel,
        k_sim: int = 5,
        dim_proj: int = 16,
        r_reps: int = 20,
        random_seed: int = 42,
        center: NumpyArray | None = None,
    ) -> "Muvera":
        """
        Create a Muvera instance from a multi-vector embedding model.

        This class method provides a convenient way to initialize a MUVERA
        that is compatible with a given multi-vector model by automatically extracting
        the embedding dimensionality from the model. The model itself is not kept.

        Args:
            model (MultiVectorModel): A late interaction text or multimodal embedding model
                                    that provides multi-vector embeddings. Must have an
                                    `embedding_size` attribute specifying the dimensionality
                                    of individual vectors.
            k_sim (int, optional): Number of SimHash functions (creates 2^k_sim clusters).
                                   Defaults to 5.
            dim_proj (int, optional): Dimensionality after random projection (must be <= model's
                                    embedding_size). Defaults to 16.
            r_reps (int, optional): Number of random projection repetitions for robustness.
                                    Defaults to 20.
            random_seed (int, optional): Seed for random number generator to ensure
                                         reproducible results. Defaults to 42.
            center (NumpyArray | None, optional): Vector subtracted from every token vector, see
                                                  `compute_center`. Defaults to None.

        Returns:
            Muvera: A configured MUVERA instance ready to process embeddings from the given model.

        Raises:
            ValueError: If dim_proj > model.embedding_size (cannot project to higher dimensionality)
                        or center has the wrong shape

        Example:
            >>> from fastembed import LateInteractionTextEmbedding
            >>> model = LateInteractionTextEmbedding(model_name="colbert-ir/colbertv2.0")
            >>> muvera = Muvera.from_multivector_model(
            ...     model=model,
            ...     k_sim=6,
            ...     dim_proj=32
            ... )
            >>> # Now use postprocessor with embeddings from the model
            >>> embeddings = np.array(list(model.embed(["sample text"])))
            >>> fde = muvera.process_document(embeddings[0])
            >>> # Newer models need a center computed from documents of the searched corpus
            >>> model = LateInteractionTextEmbedding("answerdotai/answerai-colbert-small-v1")
            >>> documents = list(model.embed(["first document", "second document"]))
            >>> muvera = Muvera.from_multivector_model(
            ...     model=model,
            ...     center=Muvera.compute_center(documents)
            ... )
        """
        return cls(
            dim=model.embedding_size,
            k_sim=k_sim,
            dim_proj=dim_proj,
            r_reps=r_reps,
            random_seed=random_seed,
            center=center,
        )

    @staticmethod
    def compute_center(multivectors: Iterable[NumpyArray]) -> NumpyArray:
        """
        Compute the mean token vector of document multi-vectors, to pass as `center`.

        Take the documents from the corpus that will be searched: a few hundred are enough, while a
        center from another corpus loses part of the recall. All-zero rows, such as padding, are
        skipped.

        Args:
            multivectors (Iterable[NumpyArray]): Document multi-vectors of shape (n_tokens, dim)

        Returns:
            NumpyArray: Mean token vector of shape (dim,)

        Raises:
            ValueError: If there are no token vectors
        """
        return utils.compute_center(multivectors)

    def _get_output_dimension(self) -> int:
        """
        Get the output dimension of the MUVERA algorithm.

        Returns:
            int: Output dimension (r_reps * num_partitions * dim_proj) where b = 2^k_sim
        """
        num_partitions = 2**self.k_sim
        return self.r_reps * num_partitions * self.dim_proj

    @property
    def embedding_size(self) -> int:
        return self._get_output_dimension()

    def _nearest_occupied(self, cluster_ids: np.ndarray, empty_mask: np.ndarray) -> np.ndarray:
        """Return the nearest occupied ID for each empty cluster, preferring smaller IDs."""
        n = len(cluster_ids)
        num_empty = np.count_nonzero(empty_mask)
        # For small or sparse assignments, a direct lookup is cheaper than k passes
        # over all n IDs (one neighbor lookup and one minimum per ID per pass).
        if num_empty * (n - num_empty) <= 2 * n * self.k_sim:
            empty = cluster_ids[empty_mask]
            occupied = cluster_ids[~empty_mask]
            distances = self._cluster_id_popcounts[empty[:, None] ^ occupied]
            return occupied[np.argmin(distances, axis=1)]

        # Encode (Hamming distance, source ID) as distance * n + ID so a single
        # minimum also breaks ties. No two IDs are more than k flips apart.
        costs = np.where(empty_mask, (self.k_sim + 1) * n, cluster_ids)
        for bit in range(self.k_sim):
            # Extend the best paths so far by either keeping or flipping this bit.
            costs = np.minimum(costs, costs[cluster_ids ^ (1 << bit)] + n)
        return costs[empty_mask] % n

    def process_document(self, vectors: NumpyArray) -> NumpyArray:
        """
        Encode a document's vectors into a Fixed Dimensional Encoding (FDE).

        Uses document-specific settings: normalizes cluster centers by vector count
        and fills empty clusters using Hamming distance-based selection.

        Args:
            vectors (NumpyArray): Document vectors of shape (n_tokens, dim)

        Returns:
            NumpyArray: Fixed dimensional encodings of shape (r_reps * b * dim_proj,)

        Raises:
            ValueError: If the document multivector is empty
        """
        return self.process(vectors, fill_empty_clusters=True, normalize_by_count=True)

    def process_query(self, vectors: NumpyArray) -> NumpyArray:
        """
        Encode a query's vectors into a Fixed Dimensional Encoding (FDE).

        Uses query-specific settings: no normalization by count and no empty
        cluster filling to preserve query vector magnitudes.

        Args:
            vectors (NumpyArray]): Query vectors of shape (n_tokens, dim)

        Returns:
            NumpyArray: Fixed dimensional encoding of shape (r_reps * b * dim_proj,)

        Raises:
            ValueError: If the query multivector is empty
        """
        return self.process(vectors, fill_empty_clusters=False, normalize_by_count=False)

    def process(
        self,
        vectors: NumpyArray,
        fill_empty_clusters: bool = True,
        normalize_by_count: bool = True,
    ) -> NumpyArray:
        """
        Core encoding method that transforms variable-length vector sequences into FDEs.

        The encoding process:
        1. For each of r_reps random projections:
           a. Assign vectors to clusters using SimHash
           b. Compute cluster centers (sum of vectors in each cluster)
           c. Optionally normalize by cluster size
           d. Fill empty clusters using Hamming distance if requested
           e. Apply random projection for dimensionality reduction
           f. Flatten cluster centers into a vector
        2. Concatenate all projection results

        Args:
            vectors (np.ndarray): Input vectors of shape (n_vectors, dim)
            fill_empty_clusters (bool): Whether to fill empty clusters using nearest
                                      vectors based on Hamming distance of cluster IDs
            normalize_by_count (bool): Whether to normalize cluster centers by the
                                     number of vectors assigned to each cluster

        Returns:
            np.ndarray: Fixed dimensional encoding of shape (r_reps * b * dim_proj)
                        where B = 2^k_sim is the number of clusters

        Raises:
            AssertionError: If input vectors don't have expected dimensionality
            ValueError: If the input multivector is empty, or has only zero vectors while a
                        center is set
        """
        assert vectors.shape[1] == self.dim, (
            f"Expected vectors of shape (n, {self.dim}), got {vectors.shape}"
        )

        if self.center is not None:
            # skip zero token vectors (such as padding): centered, they would count as -center
            vectors = vectors[vectors.any(axis=1)]
        if len(vectors) == 0:
            raise ValueError("Cannot encode an empty multivector")
        if self.center is not None:
            vectors = vectors - self.center

        # Store results from each random projection
        output_vectors = []

        # num of space partitions in SimHash
        num_partitions = 2**self.k_sim
        cluster_center_ids = np.arange(num_partitions)
        coordinates = np.arange(self.dim)
        weights = vectors.ravel().astype(np.float64, copy=False)

        for projection_index, simhash in enumerate(self.simhash_projections):
            cluster_vector_counts = None
            empty_mask = None

            # Treat each (cluster, coordinate) pair as a bin in the flattened centers.
            vector_cluster_ids = simhash.get_cluster_ids(vectors)
            offsets = vector_cluster_ids[:, None] * self.dim
            cluster_centers: np.ndarray = np.bincount(
                (offsets + coordinates).ravel(),
                weights=weights,
                minlength=num_partitions * self.dim,
            ).reshape(num_partitions, self.dim)

            if normalize_by_count or fill_empty_clusters:
                cluster_vector_counts = np.bincount(vector_cluster_ids, minlength=num_partitions)
                empty_mask = cluster_vector_counts == 0

            if normalize_by_count:
                assert cluster_vector_counts is not None
                # A singleton's sum is already its mean.
                multiple = cluster_vector_counts > 1
                cluster_centers[multiple] /= cluster_vector_counts[multiple, None]

            # Fill empty clusters using vectors with minimum Hamming distance
            if fill_empty_clusters:
                assert empty_mask is not None
                if empty_mask.any():
                    # Use the first token assigned to each occupied cluster.
                    first_indices = np.full(num_partitions, len(vectors))
                    np.minimum.at(first_indices, vector_cluster_ids, np.arange(len(vectors)))
                    nearest = self._nearest_occupied(cluster_center_ids, empty_mask)
                    cluster_centers[empty_mask] = vectors[first_indices[nearest]]

            # Apply random projection for dimensionality reduction if needed
            if self.dim_proj < self.dim:
                dim_reduction_projection = self.dim_reduction_projections[
                    projection_index
                ]  # Get projection matrix for this repetition
                projected_centers = (1 / np.sqrt(self.dim_proj)) * (
                    cluster_centers @ dim_reduction_projection
                )

                # Flatten cluster centers into a single vector and add to output
                output_vectors.append(projected_centers.flatten())
                continue

            # If no projection needed (dim_proj == dim), use original cluster centers
            output_vectors.append(cluster_centers.flatten())

        # Concatenate results from all R_reps projections into final FDE
        return np.concatenate(output_vectors)


if __name__ == "__main__":
    v_arrs = np.random.randn(10, 100, 128)
    muvera = Muvera(128, 4, 8, 20, 42)

    for v_arr in v_arrs:
        muvera.process(v_arr)  # type: ignore
