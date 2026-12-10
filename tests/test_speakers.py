import numpy as np
import pytest

from voiceclone.speakers import (
    centroid,
    cosine_matrix,
    group_by_similarity,
    normalize,
    select_by_centroid,
)


def test_normalize_gives_unit_vectors():
    out = normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)


def test_normalize_rejects_zero_vector():
    with pytest.raises(ValueError):
        normalize(np.array([[0.0, 0.0]]))


def test_cosine_matrix_is_symmetric_with_unit_diagonal():
    emb = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    sim = cosine_matrix(emb)
    assert np.allclose(sim, sim.T)
    assert np.allclose(np.diag(sim), 1.0)
    assert sim[0, 2] == pytest.approx(0.0)


def test_centroid_is_unit_norm_mean_direction():
    c = centroid(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.allclose(c, [2**-0.5, 2**-0.5])


def test_group_by_similarity_separates_two_clusters():
    emb = np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]])
    groups = group_by_similarity(emb, threshold=0.9)
    assert sorted(sorted(g) for g in groups) == [[0, 1], [2, 3]]


def test_group_by_similarity_largest_group_first():
    emb = np.array([[0.0, 1.0], [1.0, 0.0], [0.99, 0.1], [0.98, 0.2]])
    groups = group_by_similarity(emb, threshold=0.9)
    assert groups[0] == [1, 2, 3]
    assert groups[1] == [0]


def test_select_by_centroid_keeps_close_notes_only():
    seed = np.array([[1.0, 0.0], [0.98, 0.1]])
    candidates = np.array([[0.99, 0.05], [0.0, 1.0], [0.7, 0.7]])
    kept = select_by_centroid(seed, candidates, threshold=0.95)
    assert kept == [0]


def test_select_by_centroid_returns_scores_when_asked():
    seed = np.array([[1.0, 0.0]])
    candidates = np.array([[1.0, 0.0], [0.0, 1.0]])
    kept, scores = select_by_centroid(seed, candidates, threshold=0.5, return_scores=True)
    assert kept == [0]
    assert scores == pytest.approx([1.0, 0.0])
