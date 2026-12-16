import pytest

from nsa.cognition.geometry import GeometricCognitiveSubstrate


def embed(texts):
    vectors = {
        "engine": (1.0, 0.0, 0.0),
        "motor": (0.9, 0.1, 0.0),
        "garden": (0.0, 1.0, 0.0),
        "first": (1.0, 0.0, 0.0),
        "second": (0.0, 1.0, 0.0),
        "third": (-1.0, 0.0, 0.0),
        "query": (1.0, 0.0, 0.0),
    }
    return [vectors[text] for text in texts]


def test_cosine_geometry_ranks_related_points_and_is_bounded():
    space = GeometricCognitiveSubstrate(embed)
    space.add("m1", "engine", source_id="source-1", confidence=0.8)
    space.add("m2", "motor", source_id="source-2")
    space.add("m3", "garden", source_id="source-3")
    matches = space.query("query", top_k=2)
    assert [item.record_id for item in matches] == ["m1", "m2"]
    assert matches[0].score == pytest.approx(1.0)
    assert matches[1].score == pytest.approx(0.9938837)
    assert matches[0].confidence == 0.8


def test_euclidean_metric_uses_higher_is_better_negative_distance():
    space = GeometricCognitiveSubstrate(embed, metric="euclidean")
    space.add("near", "motor")
    space.add("far", "garden")
    assert space.query("query")[0].record_id == "near"
    assert space.query("query")[0].score > space.query("query")[1].score


def test_trajectory_reports_observable_path_and_directional_coherence():
    space = GeometricCognitiveSubstrate(embed)
    space.observe("o1", "first")
    space.observe("o2", "second")
    space.observe("o3", "third")
    trajectory = space.trajectory()
    assert trajectory is not None
    assert trajectory.steps == 3
    assert trajectory.dimension == 3
    assert trajectory.path_length > 0
    assert 0.0 <= trajectory.directional_coherence <= 1.0


def test_source_removal_clears_derived_points_and_trajectory():
    space = GeometricCognitiveSubstrate(embed)
    space.add("derived", "engine", source_id="shared-source")
    space.observe("shared-source", "first")
    space.add("other", "garden", source_id="other-source")
    assert space.remove_source("shared-source") == 2
    assert space.size == 1
    assert space.query("query")[0].record_id == "other"


def test_invalid_dimensions_and_non_finite_vectors_are_rejected():
    space = GeometricCognitiveSubstrate(
        lambda texts: [(1.0, 2.0) if text == "a" else (1.0, 2.0, 3.0) for text in texts]
    )
    space.add("one", "a")
    with pytest.raises(ValueError, match="dimension"):
        space.add("two", "b")
    invalid = GeometricCognitiveSubstrate(lambda texts: [(float("nan"), 1.0)])
    with pytest.raises(ValueError, match="finite"):
        invalid.add("bad", "text")


def test_cosine_geometry_rejects_zero_vectors():
    space = GeometricCognitiveSubstrate(lambda texts: [(0.0, 0.0)])
    with pytest.raises(ValueError, match="zero vectors"):
        space.add("zero", "text")


def test_geometric_analogy_applies_vector_offset():
    vectors = {
        "king": (1.0, 0.0, 0.0),
        "queen": (1.0, 1.0, 0.0),
        "man": (0.0, 0.0, 1.0),
        "woman": (0.0, 1.0, 1.0),
    }
    space = GeometricCognitiveSubstrate(lambda texts: [vectors[text] for text in texts])
    space.add("answer", "woman")

    matches = space.analogy("king", "queen", "man")

    assert matches[0].record_id == "answer"
    assert matches[0].score == pytest.approx(1.0)


def test_add_vector_indexes_precomputed_representation_without_embedding():
    calls = []
    space = GeometricCognitiveSubstrate(lambda texts: calls.append(tuple(texts)) or [(1.0, 0.0)])
    point = space.add_vector("precomputed", (0.0, 1.0), source_id="source")

    assert point.vector == (0.0, 1.0)
    assert point.source_id == "source"
    assert calls == []


def test_add_vector_enforces_space_dimension_and_cosine_validity():
    space = GeometricCognitiveSubstrate(embed)
    space.add_vector("first", (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="dimension"):
        space.add_vector("wrong", (1.0, 0.0))
    with pytest.raises(ValueError, match="zero vectors"):
        GeometricCognitiveSubstrate(embed).add_vector("zero", (0.0, 0.0, 0.0))
