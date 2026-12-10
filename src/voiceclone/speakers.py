"""Speaker-embedding helpers used to keep only the notes of one speaker.

Embeddings come from the Qwen3-TTS speaker encoder (``x_vector_only_mode``).
All functions here are pure NumPy so they can be tested without the model.

Caveat: these embeddings are *relatively* clustered, not sharply separated.
In practice the same speaker scores ~0.98-0.99 and different speakers
~0.94-0.96, so thresholds must be chosen from your own data and every kept
note should still be checked by ear.
"""

from __future__ import annotations

import numpy as np


def normalize(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize each row. Raises ``ValueError`` on a zero vector."""
    arr = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("cannot normalize a zero-length embedding")
    return arr / norms


def cosine_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity of the rows."""
    unit = normalize(embeddings)
    return unit @ unit.T


def centroid(embeddings: np.ndarray) -> np.ndarray:
    """Unit-norm mean direction of the rows."""
    mean = normalize(embeddings).mean(axis=0)
    return mean / np.linalg.norm(mean)


def group_by_similarity(embeddings: np.ndarray, threshold: float) -> list[list[int]]:
    """Greedy grouping: each item joins the first group whose centroid is close enough.

    Returns groups of indices, largest first (ties keep creation order).
    Use it to discover how many distinct speakers a chat contains.
    """
    unit = normalize(embeddings)
    groups: list[list[int]] = []
    for idx, vec in enumerate(unit):
        for group in groups:
            if float(vec @ centroid(unit[group])) >= threshold:
                group.append(idx)
                break
        else:
            groups.append([idx])
    return sorted(groups, key=len, reverse=True)


def select_by_centroid(
    seed_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
    threshold: float,
    return_scores: bool = False,
):
    """Keep candidates whose similarity to the seed centroid is ``>= threshold``.

    ``seed_embeddings`` are notes you verified by ear as the target speaker.
    Returns the kept indices, plus all scores when ``return_scores`` is true.
    """
    target = centroid(seed_embeddings)
    scores = (normalize(candidate_embeddings) @ target).tolist()
    kept = [i for i, s in enumerate(scores) if s >= threshold]
    return (kept, scores) if return_scores else kept
