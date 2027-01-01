"""``Brain.grow(association=n)``: a living brain with a wider association region.

The new neurons hear from the start and say nothing until lessons give their synapses weight, so the
grown brain answers as the brain it came from, with its records, frozen synapses and rates.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_grow import LAYOUTS, check_identical, taught

from cadence import Brain

TELLING = dict(
    message=32, message_fan_in=8, longterm=64, longterm_turn=39, longterm_motor=0.05,
    longterm_distinct=0.1, longterm_missing=True, code=64, bound=16,
    cortex_reads="observation", bound_scene=("eyes",), modules=(80,), seed=2,
)


def telling(lessons: int = 6) -> tuple[Brain, np.random.Generator]:
    """A brain with everything a held message and bound records bring, taught and told."""
    brain = Brain.compose(senses={"ear": 40, "eyes": {"hue": 4, "shape": 6}}, actions=4, **TELLING)
    rng = np.random.default_rng(3)
    for _ in range(lessons):
        brain.act(moment(rng), greedy=True)
        brain.lesson(moment(rng), targets=np.eye(4)[rng.integers(0, 4, 1)])
    return brain, rng


def moment(rng: np.random.Generator) -> dict:
    return {"ear": (rng.random((1, 40)) > 0.8).astype(float),
            "eyes": {"hue": rng.random((1, 4)), "shape": rng.random((1, 6))}}


@pytest.mark.parametrize("name", sorted(set(LAYOUTS) - {"deep", "observers", "episodic"}))
def test_the_wider_brain_acts_as_the_trained_brain(name):
    brain = taught(**LAYOUTS[name])
    check_identical(brain, brain.grow(association=8), atol=1e-4)


@pytest.mark.parametrize("name", ["deep", "observers", "episodic"])
def test_what_it_cannot_widen_is_refused(name):
    with pytest.raises(ValueError, match="takes no brain with"):
        taught(lessons=1, **LAYOUTS[name]).grow(association=8)


@pytest.mark.parametrize("parts", [{"association": 0}, {"association": True}, {"association": 2.5},
                                   {"association": 8, "slots": (4, 2)}])
def test_a_wrong_width_is_refused(parts):
    with pytest.raises(ValueError, match="association"):
        taught(lessons=1).grow(**parts)


def test_records_frozen_synapses_and_rates_come_along(tmp_path):
    brain, rng = telling()
    learner = brain.learner
    frozen = np.flatnonzero(np.isin(brain.connectome.post, brain.connectome.populations["association"]))[::5]
    efficacy = np.array(learner.brain.efficacy)
    efficacy[frozen] = 0.0
    learner.brain.efficacy = efficacy
    learner.plastic_synapses[frozen] = False
    learner.synapse_rate = np.array(learner.synapse_rate) * 0.5
    said, synapses = np.array(learner.brain.efficacy), brain.connectome.synapses
    once = brain.grow(association=16)
    grown = once.grow(association=16)
    assert np.array_equal(said, learner.brain.efficacy) and brain.connectome.synapses == synapses
    assert len(grown.connectome.populations["association"]) == 80 + 32
    assert (~grown.learner.plastic_synapses).sum() == len(frozen)
    assert set(np.unique(grown.learner.synapse_rate)) == set(np.unique(learner.synapse_rate))
    assert grown.carried_gains == brain.carried_gains
    brain.reset()
    path = grown.save(tmp_path / "grown.npz")
    for other in (grown, Brain.load(path, backend="cpu")):
        brain.reset()
        words = np.random.default_rng(9)
        for _ in range(6):
            x = moment(words)
            np.testing.assert_array_equal(brain.act(x, greedy=True), other.act(x, greedy=True))
            np.testing.assert_array_equal(brain.longterm.read_slots, other.longterm.read_slots)
            a, b = (np.asarray(k.basal_ganglia.state.activation)[:, k.connectome.populations["motor"]]
                    for k in (brain, other))
            np.testing.assert_allclose(a, b, atol=1e-3)


def test_lessons_give_the_new_neurons_weight():
    brain, rng = telling()
    grown = brain.grow(association=16)
    connectome = grown.connectome
    new = np.asarray(connectome.populations["association"])[80:]
    speaks = np.isin(connectome.pre, new) & np.isin(connectome.post, connectome.populations["motor"])
    assert speaks.any() and not grown.brain.efficacy[speaks].any()
    for _ in range(3):
        grown.act(moment(rng), greedy=True)
        grown.lesson(moment(rng), targets=np.eye(4)[rng.integers(0, 4, 1)])
    assert grown.brain.efficacy[speaks].any()
