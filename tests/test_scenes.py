import numpy as np
import pytest

from polytope3d.algos import ALGORITHMS
from polytope3d.metrics import containment_rate
from polytope3d.pipeline import PipelineConfig, run_pipeline
from polytope3d.scenes import SCENES, get_scene


def test_registry_and_unknown_name():
    assert {"simple", "stress"} <= set(SCENES)
    with pytest.raises(KeyError):
        get_scene("nope")


@pytest.mark.parametrize("name", sorted(SCENES))
def test_scene_renders_the_same_way_twice_and_has_content(name):
    scene = get_scene(name)
    a, b = scene.render(seed=3), scene.render(seed=3)
    np.testing.assert_array_equal(a.depth, b.depth)
    assert np.nanmax(a.depth) <= scene.max_depth * 1.5
    assert a.valid_mask.sum() > 1000


@pytest.mark.parametrize("name", sorted(SCENES))
def test_every_algorithm_contains_every_obstacle(name):
    scene = get_scene(name)
    config = PipelineConfig(**scene.pipeline, algorithms=(*ALGORITHMS, "split_obb"))
    result = run_pipeline(scene.render(seed=1), config)
    assert result.warnings == []
    assert result.obstacles
    for obstacle in result.obstacles:
        assert obstacle.failures == {}
        for parts in obstacle.polytopes.values():
            assert containment_rate(parts, obstacle.points) == 1.0


def test_stress_scene_is_harder_than_simple():
    simple, stress = get_scene("simple"), get_scene("stress")
    assert len(stress.objects) > 3 * len(simple.objects)
    result = run_pipeline(stress.render(seed=1), PipelineConfig(**stress.pipeline))
    assert result.counts["clusters"] >= 6
