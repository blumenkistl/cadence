"""The compiled update of a learner with per-synapse rates, frozen synapses, or a lesson of one row:
the same bits as the passes written in NumPy."""

from __future__ import annotations

import copy

import numpy as np
import pytest

import cadence as cd
import cadence.learning as learning
from cadence.blocks import block_contrast

fused = pytest.importorskip("cadence.fused")
pytestmark = pytest.mark.skipif(not fused.available(), reason="needs the compiled kernels")


def taught(rates: bool, frozen: bool, rows: int) -> cd.Learner:
    graph = cd.layered(5, 12, 3, density=0.7, seed=4)
    learner = cd.Learner(
        cd.NeuralGraph(graph, cd.NeuronModel()),
        graph.populations["output"],
        config=cd.LearnerConfig(momentum=0.9, normalize=0.99, scale_cap=0.6, eta=0.2),
    )
    rng = np.random.default_rng(1)
    if rates:
        learner.synapse_rate = rng.choice([0.0, 0.25, 1.0, 3.0], graph.synapses)
    if frozen:  # some with a tied partner that goes on moving
        learner.plastic_synapses = rng.random(graph.synapses) > 0.3
    for _ in range(6):
        x = np.zeros((rows, graph.n))
        x[:, graph.populations["input"]] = rng.random((rows, 5))
        learner.step(x, rng.integers(0, 3, rows))
    return learner


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("rates", [False, True])
def test_the_compiled_update_is_the_written_one(rates, frozen, rows, monkeypatch) -> None:
    fast = taught(rates, frozen, rows)
    monkeypatch.setattr(learning, "_compiled_passes", lambda: False)
    slow = taught(rates, frozen, rows)
    for name in ("efficacy", "bias", "weights"):
        assert np.array_equal(getattr(fast.brain, name), getattr(slow.brain, name)), name
    for name in ("velocity", "second_moment", "velocity_bias", "second_moment_bias"):
        assert np.array_equal(getattr(fast, name), getattr(slow, name)), name


def test_a_frozen_synapse_is_neither_moved_nor_bounded() -> None:
    learner = taught(True, True, 1)
    still = ~learner.plastic_synapses
    wide = learner.brain.efficacy.copy()
    wide[still] = 5.0  # beyond the cap
    learner.brain = learner.brain.with_parameters(efficacy=wide)
    learner.apply(np.full(len(wide), 0.5), np.zeros(learner.brain.connectome.n))
    assert np.all(learner.brain.efficacy[still] == 5.0)
    assert np.all(np.abs(learner.brain.efficacy[~still]) <= 0.6)


def test_a_refused_step_changes_nothing() -> None:
    learner = taught(True, False, 1)
    learner.synapse_rate = np.full(len(learner.synapse_rate), 1e300)
    before = copy.deepcopy(learner.brain.efficacy)
    with pytest.raises(ValueError, match="scaled and tied"):
        learner.apply(np.full(len(before), 1e300), np.zeros(learner.brain.connectome.n))
    assert np.array_equal(learner.brain.efficacy, before)


def test_the_contrast_of_one_row_is_the_block_contrast() -> None:
    brain = taught(False, False, 1).brain
    rng, w = np.random.default_rng(2), brain.connectome
    plus, minus = rng.normal(size=(1, w.n)), rng.normal(size=(1, w.n))
    minus[:, w.populations["input"]] = plus[:, w.populations["input"]]
    assert np.array_equal(
        fused.lone_contrast(plus[0], minus[0], w.pre, w.post, 0.2),
        block_contrast(brain.layout, plus, minus, 0.2))
