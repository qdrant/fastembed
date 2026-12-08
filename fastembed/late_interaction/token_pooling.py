from typing import cast

import numpy as np
import numpy.typing as npt

from fastembed.common.types import NumpyArray

# Pooling needs at least this many unprotected tokens, since a single token has nothing to merge with
MINIMUM_NONPROTECTED_TOKENS = 2


def ward_groups(X: NumpyArray, n_clusters: int) -> list[list[int]]:
    """Group the rows of `X` with Ward linkage until `n_clusters` groups remain.

    Same partition as SciPy's `linkage(method="ward")` + `fcluster(criterion="maxclust")`.

    Args:
        X (NumpyArray): Observations, shape (n, m).
        n_clusters (int): Number of groups to stop at.

    Returns:
        list[list[int]]: Sorted row indices per group, groups ordered by their first index.

    Raises:
        ValueError: If `n_clusters` is smaller than 1.
    """
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be at least 1, got {n_clusters}")

    n = X.shape[0]
    gram = X @ X.T
    sq = gram.diagonal()
    # D[a, b] is twice the Ward cost of merging clusters a and b. Initially every cluster
    # is a single row, so that is just the squared euclidean distance between rows a and b.
    # The factor 2 is kept by the Lance-Williams update and does not change which pair is closest.
    # Rounding can push tiny entries below zero, hence the clip.
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * gram, 0)
    # a cluster is never merged with itself
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    members: list[list[int]] = [[i] for i in range(n)]

    for _ in range(n - n_clusters):
        # 1. Decide: the smallest entry of D is the cheapest pair to merge. `argmin` is flat
        # (no axis), so it returns an index into the n*n matrix, which we turn back into (row, col).
        i, j = np.unravel_index(np.argmin(D), D.shape)
        # D is symmetric, so every pair shows up as (i, j) and (j, i). Order them so that
        # the rule is always the same: keep the lower index i, drop j.
        if i > j:
            i, j = j, i

        # 2. Update costs: i now stands for the merged cluster i + j. `merge_cost[k]` is the
        # cost of merging it with every other cluster k, computed for all k at once with the
        # Lance-Williams update for Ward. `size` is the vector of cluster sizes.
        merge_cost = ((size[i] + size) * D[i] + (size[j] + size) * D[j] - size * D[i, j]) / (
            size[i] + size[j] + size
        )

        D[i, :] = merge_cost
        D[:, i] = merge_cost  # keep D symmetric
        # j has been merged into i, so it can never be picked again
        D[j, :] = np.inf
        D[:, j] = np.inf
        D[i, i] = np.inf

        # 3. Bookkeeping: i absorbs j
        size[i] += size[j]
        members[i] += members[j]
        members[j] = []

    groups = [m for m in members if len(m) > 0]
    # `members[i]` is built by concatenation, so sort each group
    return sorted((sorted(m) for m in groups), key=lambda m: m[0])


def pool_tokens_hierarchical(
    embeddings: NumpyArray, pool_factor: int, protected_tokens: int
) -> NumpyArray:
    """Pool the token vectors of one document: cluster them, then average each cluster.

    See https://www.answer.ai/posts/colbert-pooling.html. Pooled vectors are not re-normalized.

    Args:
        embeddings (NumpyArray): L2-normalized token embeddings, shape (n_tokens, dim).
        pool_factor (int): Keeps about `1 / pool_factor` of the vectors. <= 1 disables pooling.
        protected_tokens (int): Number of leading tokens (e.g. [CLS], [D]) to keep as they are.

    Returns:
        NumpyArray: At most `n_tokens // pool_factor + protected_tokens` vectors.
    """
    n = embeddings.shape[0]
    if pool_factor <= 1:
        return embeddings

    if n - protected_tokens < MINIMUM_NONPROTECTED_TOKENS:
        return embeddings

    protected = embeddings[:protected_tokens]
    rest = embeddings[protected_tokens:]

    n_clusters = max(1, n // pool_factor)
    if n_clusters >= rest.shape[0]:
        return embeddings

    # rows are unit length, so the dot product is the cosine similarity
    similarity = rest @ rest.T
    distance = 1 - similarity

    # the article runs Ward on the rows of this distance matrix, not on the embeddings
    groups = ward_groups(distance, n_clusters=n_clusters)
    pooled: list[NumpyArray] = [np.mean(rest[g], axis=0) for g in groups]
    return cast(NumpyArray, np.concatenate((protected, np.stack(pooled))))


def similarity_groups(similarity: NumpyArray, threshold: float) -> list[list[int]]:
    """Group rows so that every two rows of a group are at least `threshold` similar.

    Complete-linkage clustering cut at `threshold`. It stays fast because rows with no partner
    above the threshold are set aside early, and all mutually closest pairs merge in one round.

    Args:
        similarity (NumpyArray): Pairwise similarities, shape (n, n).
        threshold (float): Smallest similarity that allows two groups to merge.

    Returns:
        list[list[int]]: Sorted row indices per group, groups ordered by their first index.
    """
    n = similarity.shape[0]
    # working copy, one row and column per group still in play. `ids[r]` names the group of row r
    sim: npt.NDArray[np.float64] = np.array(similarity, dtype=np.float64)
    np.fill_diagonal(sim, -np.inf)
    ids: list[int] = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    final: list[list[int]] = []

    while ids:
        # 1. Set aside the groups with no partner at or above the threshold: they are done
        has_partner: npt.NDArray[np.bool_] = sim.max(axis=1) >= threshold
        if not has_partner.all():
            final.extend(members.pop(i) for i, ok in zip(ids, has_partner.tolist()) if not ok)
            ids = [i for i, ok in zip(ids, has_partner.tolist()) if ok]
            sim = sim[np.ix_(has_partner, has_partner)]
            if not ids:
                break

        # 2. Pick the pairs that are each other's most similar group. Ties go to the lowest index,
        # which guarantees there is always one: follow "most similar group" from a row of the best
        # pair, and its index keeps going down, so the walk ends on two groups pointing at each other
        nearest: npt.NDArray[np.int64] = sim.argmax(axis=1)
        rows: npt.NDArray[np.int64] = np.arange(len(ids))
        keep: npt.NDArray[np.int64] = rows[(nearest[nearest] == rows) & (rows < nearest)]
        drop: npt.NDArray[np.int64] = nearest[keep]

        # 3. Merge: `keep` absorbs `drop`. In complete linkage the merged group is as similar to
        # another group as the lower of its parts, so take the lower of the two rows and columns
        for a, b in zip(keep.tolist(), drop.tolist()):
            members[ids[int(a)]] += members.pop(ids[int(b)])
        sim[keep] = np.minimum(sim[keep], sim[drop])
        sim[:, keep] = np.minimum(sim[:, keep], sim[:, drop])
        remaining: npt.NDArray[np.bool_] = np.ones(len(ids), dtype=np.bool_)
        remaining[drop] = False
        sim = sim[np.ix_(remaining, remaining)]
        ids = [i for i, ok in zip(ids, remaining.tolist()) if ok]

    return sorted((sorted(m) for m in final), key=lambda m: m[0])


def pool_tokens_by_similarity(
    embeddings: NumpyArray, threshold: float, protected_tokens: int
) -> NumpyArray:
    """Pool the token vectors of one document: merge tokens that are alike, then average them.

    Where `pool_tokens_hierarchical` keeps a fixed share of the vectors, this keeps as many as the
    document needs: a repetitive text shrinks a lot, a varied one hardly at all. Every two tokens
    averaged together have a cosine similarity of at least `threshold` (see `similarity_groups`).
    Pooled vectors are not re-normalized.

    Args:
        embeddings (NumpyArray): L2-normalized token embeddings, shape (n_tokens, dim).
        threshold (float): Cosine similarity, in (0, 1], from which tokens are merged. A higher
            value merges less. 1 merges only identical tokens.
        protected_tokens (int): Number of leading tokens (e.g. [CLS], [D]) to keep as they are.

    Returns:
        NumpyArray: Between 1 + `protected_tokens` and `n_tokens` vectors. The input itself when
            nothing is merged.

    Raises:
        ValueError: If `threshold` is not in (0, 1].
    """
    if not 0 < threshold <= 1:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")

    rest = embeddings[protected_tokens:]
    if rest.shape[0] < MINIMUM_NONPROTECTED_TOKENS:
        return embeddings

    # rows are unit length, so the dot product is the cosine similarity
    groups = similarity_groups(rest @ rest.T, threshold)
    if len(groups) == rest.shape[0]:
        return embeddings

    pooled: list[NumpyArray] = [np.mean(rest[g], axis=0) for g in groups]
    return cast(NumpyArray, np.concatenate((embeddings[:protected_tokens], np.stack(pooled))))
