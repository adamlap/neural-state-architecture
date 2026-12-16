from nsa.residency.geometric import GeometricResidencyPredictor
from nsa.residency.predictor import HeuristicResidencyPredictor
from nsa.residency.types import NeuralRegion


def embed(texts):
    result = []
    for text in texts:
        lowered = text.lower()
        if any(term in lowered for term in ("vision", "visual", "image")):
            result.append((1.0, 0.0, 0.0))
        elif any(term in lowered for term in ("language", "spoken", "dialogue")):
            result.append((0.0, 1.0, 0.0))
        else:
            result.append((0.0, 0.0, 1.0))
    return result


def test_task_geometry_prioritises_semantically_relevant_regions():
    predictor = GeometricResidencyPredictor(embed, geometry_weight=1.0)
    regions = [
        NeuralRegion("vision", parameter_prefixes=("image encoder",), semantic_tags=("vision",)),
        NeuralRegion("language", parameter_prefixes=("text decoder",), semantic_tags=("language",)),
    ]

    scores = predictor.predict(regions, {"task": "vision"})

    assert scores["vision"] > scores["language"]
    assert abs(sum(scores.values()) - 1.0) < 1e-9


def test_geometry_blends_with_execution_transition_evidence():
    baseline = HeuristicResidencyPredictor()
    baseline.observe_transition("layer.0", "language")
    predictor = GeometricResidencyPredictor(
        embed, baseline=baseline, geometry_weight=0.25,
    )
    regions = [
        NeuralRegion("vision", semantic_tags=("vision",)),
        NeuralRegion("language", semantic_tags=("language",)),
    ]

    scores = predictor.predict(regions, {"task": "vision"}, current_region="layer.0")

    assert scores["language"] > scores["vision"]
    assert abs(sum(scores.values()) - 1.0) < 1e-9


def test_missing_semantic_context_falls_back_to_baseline():
    baseline = HeuristicResidencyPredictor()
    baseline.observe_transition("a", "language")
    predictor = GeometricResidencyPredictor(embed, baseline=baseline)
    regions = [NeuralRegion("a"), NeuralRegion("b")]

    scores = predictor.predict(regions, {}, current_region="a")

    assert scores == {"a": 0.0, "b": 1.0}


def test_region_descriptor_changes_refresh_geometry_cache():
    predictor = GeometricResidencyPredictor(embed, geometry_weight=1.0)
    regions = [NeuralRegion("region", semantic_tags=("vision",))]

    predictor.predict(regions, {"task": "vision"})
    first = predictor._region_signatures["region"]
    predictor.predict(
        [NeuralRegion("region", semantic_tags=("language",))],
        {"task": "vision"},
    )

    assert predictor._region_signatures["region"] != first
    assert predictor.geometry.size == 1


def test_region_removal_drops_stale_geometric_points():
    predictor = GeometricResidencyPredictor(embed, geometry_weight=1.0)
    predictor.predict(
        [NeuralRegion("vision", semantic_tags=("vision",)),
         NeuralRegion("language", semantic_tags=("language",))],
        {"task": "vision"},
    )
    predictor.predict([NeuralRegion("vision", semantic_tags=("vision",))], {"task": "vision"})

    assert predictor.geometry.size == 1


def test_neural_residency_manager_uses_geometric_task_relevance_in_its_plan():
    from nsa.residency.manager import NeuralResidencyManager
    from nsa.residency.policy import ResidencyPolicy

    predictor = GeometricResidencyPredictor(embed, geometry_weight=1.0)
    manager = NeuralResidencyManager(
        ResidencyPolicy(vram_budget_bytes=1024, ram_budget_bytes=4096),
        predictor=predictor,
    )
    manager.register([
        NeuralRegion("vision", size_bytes=100, semantic_tags=("vision",)),
        NeuralRegion("language", size_bytes=100, semantic_tags=("language",)),
    ])

    plan = manager.plan({"semantic_context": "vision"})
    scores = {decision.region_id: decision.score for decision in plan}

    assert scores["vision"] > scores["language"]


def test_predictor_rejects_non_finite_configuration():
    import pytest

    with pytest.raises(ValueError, match="geometry_weight"):
        GeometricResidencyPredictor(embed, geometry_weight=float("nan"))
    with pytest.raises(ValueError, match="temperature"):
        GeometricResidencyPredictor(embed, temperature=float("inf"))


def test_execution_feedback_still_trains_transition_baseline():
    baseline = HeuristicResidencyPredictor()
    predictor = GeometricResidencyPredictor(embed, baseline=baseline)
    predictor.observe("layer.0", "language", {"tags": ["language"]})

    scores = predictor.predict(
        [NeuralRegion("vision"), NeuralRegion("language")],
        {},
        current_region="layer.0",
    )

    assert scores["language"] == 1.0


def test_cognitive_features_preserve_task_text_without_turning_it_into_tags():
    from nsa.residency.cognitive import cognitive_state_features

    features = cognitive_state_features(
        {"goal": "inspect images", "tags": ["vision"]},
        semantic_context="classify this photograph",
    )

    assert features["semantic_context"] == "classify this photograph inspect images"
    assert features["tags"] == ["vision"]


def test_selective_storage_backend_can_opt_into_prompt_conditioned_geometry():
    from nsa.residency.geometric import GeometricResidencyPredictor
    from nsa.runtime.inference.resident_transformers import SelectiveStorageTransformersBackend

    backend = SelectiveStorageTransformersBackend(
        mode="mock", device="cpu", geometry_embedder=embed,
    )

    assert isinstance(backend.residency.predictor, GeometricResidencyPredictor)
    assert backend.geometry_enabled is True
    backend.close()


def test_moe_and_dense_substrate_backend_can_opt_into_prompt_conditioned_geometry():
    from nsa.residency.geometric import GeometricResidencyPredictor
    from nsa.runtime.inference.resident_moe import SubstrateTransformersBackend

    backend = SubstrateTransformersBackend(
        model_name="test-moe", mode="mock", device="cpu", geometry_embedder=embed,
    )

    assert isinstance(backend.residency.predictor, GeometricResidencyPredictor)
    assert backend.geometry_enabled is True
    backend.close()


def test_active_prompt_is_passed_as_semantic_context_by_feature_adapter():
    from nsa.residency.cognitive import cognitive_state_features

    features = cognitive_state_features(None, semantic_context="summarize the image")

    assert features["semantic_context"] == "summarize the image"
    assert features["tags"] == []
    assert features["uncertainty"] == 0.5


def test_region_descriptors_are_embedded_in_one_batch_and_cached():
    batches = []

    def recording_embed(texts):
        batches.append(tuple(texts))
        return embed(texts)

    predictor = GeometricResidencyPredictor(recording_embed, geometry_weight=1.0)
    regions = [
        NeuralRegion("vision", semantic_tags=("vision",)),
        NeuralRegion("language", semantic_tags=("language",)),
    ]

    predictor.predict(regions, {"task": "vision"})
    assert len(batches) == 2  # one batch for regions, one for the active task
    assert len(batches[0]) == 2

    predictor.predict(regions, {"task": "language"})
    assert len(batches) == 3  # cached region descriptors; only task is re-embedded
    assert len(batches[-1]) == 1


def test_natural_language_region_description_controls_semantic_match():
    predictor = GeometricResidencyPredictor(embed, geometry_weight=1.0)
    regions = [
        NeuralRegion(
            "expert.0",
            semantic_description="understands visual scenes and image features",
        ),
        NeuralRegion(
            "expert.1",
            semantic_description="understands spoken language and dialogue",
        ),
    ]

    scores = predictor.predict(regions, {"semantic_context": "vision"})

    assert scores["expert.0"] > scores["expert.1"]


def test_zero_geometry_weight_disables_semantic_relevance():
    baseline = HeuristicResidencyPredictor()
    baseline.observe_transition("a", "b")
    predictor = GeometricResidencyPredictor(
        embed, baseline=baseline, geometry_weight=0.0,
    )

    scores = predictor.predict(
        [NeuralRegion("vision"), NeuralRegion("language")],
        {"task": "vision"},
        current_region="a",
    )

    assert scores == {"vision": 0.0, "language": 1.0}
