"""A scene that stays and a stricter read of the bound records (``bound_scene``, ``bound_match``,
``bound_heads``, ``bound_most``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cadence import Brain

EYES = {"shape": 12, "stuff": 12}
SHAPES = np.kron(np.eye(4), np.ones((1, 3)))
WORDS = np.random.default_rng(0).permutation(np.kron(np.eye(8), np.ones((1, 4))).T).T


def compose(**options) -> Brain:
    settings = {"senses": {"eyes": EYES, "ear": 32}, "actions": 3, "modules": (24,), "code": 512,
                "bound": 256, "seed": 0, "backend": "cpu", **options}
    return Brain.compose(**settings)


def eyes(shape: int | None, stuff: int | None) -> dict[str, np.ndarray]:
    return {name: np.zeros((1, 12)) if k is None else SHAPES[[k]]
            for name, k in (("shape", shape), ("stuff", stuff))}


def told(brain: Brain, kinds: int = 4) -> Brain:
    """Every thing is seen with the word for its shape, and with the word for its stuff."""
    for _ in range(2):
        for shape in range(kinds):
            for stuff in range(kinds):
                for word in (shape, 4 + stuff):
                    brain.reset()
                    brain.act({"eyes": eyes(shape, stuff), "ear": WORDS[[word]]}, greedy=True)
    brain.reset()
    return brain


STRICT = {"bound_match": 0.3, "bound_heads": 8, "bound_most": 0.7}


def held(brain: Brain) -> np.ndarray:
    assert brain._scene is not None
    return brain._scene[0, :24]


def test_words_one_by_one_add_up_to_the_thing_seen():
    brain = told(compose(bound_scene=("eyes",), **STRICT))
    brain.act({"ear": WORDS[[2]]}, greedy=True)
    assert held(brain)[:12] @ SHAPES[2] > 2.9 and not held(brain)[12:].any()
    brain.act({"ear": WORDS[[4 + 1]]}, greedy=True)
    assert np.allclose(held(brain), np.r_[SHAPES[2], SHAPES[1]], atol=1e-6)
    brain.act({}, greedy=True)  # it stays through a silent moment
    assert np.allclose(held(brain), np.r_[SHAPES[2], SHAPES[1]], atol=1e-6)
    brain.act(np.zeros((1, brain.inputs)), greedy=True)  # and through one given as a row
    assert np.allclose(held(brain), np.r_[SHAPES[2], SHAPES[1]], atol=1e-6)
    brain.act({"eyes": eyes(0, None)}, greedy=True)  # the newer takes its field's place
    assert held(brain)[:12] @ SHAPES[0] > 2.9
    brain.reset()
    assert brain._scene is None


def test_a_record_holds_only_what_the_senses_gave():
    brain = told(compose(bound_scene=("eyes",), **STRICT))
    count = brain.bound.store.count
    brain.act({"ear": WORDS[[1]]}, greedy=True)
    brain.act({"ear": WORDS[[5]]}, greedy=True)
    new = np.asarray(brain.bound.store.values[count:brain.bound.store.count])
    assert len(new) and not new[:, :24].any()


def test_a_strict_read_brings_back_only_what_a_word_always_meant():
    loose, strict = told(compose(), 3), told(compose(**STRICT), 3)
    words = [(k, own, other) for own, other, first in (("shape", "stuff", 0), ("stuff", "shape", 4))
             for k in range(first, first + 3)]

    def foreign(brain: Brain) -> int:
        return sum(bool(brain.complete({"ear": WORDS[[k]]})["eyes"][other].any())
                   for k, _, other in words)

    assert foreign(strict) == 0 < foreign(loose)
    for k, own, _ in words:
        assert strict.complete({"ear": WORDS[[k]]})["eyes"][own][0] @ SHAPES[k % 4] > 2.9


def test_an_ended_episode_takes_its_scene_with_it():
    brain = told(compose(bound_scene="eyes", **STRICT))
    brain.act({"eyes": eyes(3, 3)}, greedy=False)
    brain.step({"ear": WORDS[[0]]}, reward=[0.0], done=np.array([True]))
    assert held(brain)[:12] @ SHAPES[0] > 2.9 and not held(brain)[12:].any()


def test_a_refused_moment_and_a_copy_leave_the_scene():
    brain = told(compose(bound_scene=("eyes",), **STRICT))
    brain.act({"eyes": eyes(1, 2)}, greedy=False)
    before = held(brain).copy()
    with pytest.raises(ValueError):
        brain.step({"ear": WORDS[[0]]}, reward=[np.nan], done=np.array([True]))
    brain.predict({"ear": WORDS[[0]]})
    brain.imagine([{"ear": WORDS[[0]]}])
    assert np.array_equal(held(brain), before)


def test_a_saved_brain_goes_on_with_its_scene(tmp_path: Path):
    brain = told(compose(bound_scene=("eyes",), **STRICT))
    brain.act({"ear": WORDS[[2]]}, greedy=True)
    brain.save(tmp_path / "brain.npz")
    again = Brain.load(tmp_path / "brain.npz")
    assert again.describe()["genes"]["bound_scene"] == ["eyes"]
    assert again.describe()["genes"]["bound_most"] == 0.7
    for b in (brain, again):
        b.act({"ear": WORDS[[6]]}, greedy=True)
    assert np.array_equal(brain._scene, again._scene)
    assert np.array_equal(brain.basal_ganglia.state.activation, again.basal_ganglia.state.activation)


def test_unset_the_brain_is_as_it_was():
    brain = told(compose())
    assert brain._scene is None and brain.bound.read == {} and brain.bound.scene == ()
    assert "scene" not in brain.bound.settings() and "read" not in brain.bound.settings()
    assert "bound_scene" not in brain.describe()["genes"]


@pytest.mark.parametrize("options, says", [
    ({"bound_scene": ("nose",)}, "bound_scene names"),
    ({"bound_scene": ("eyes", "eyes")}, "each once"),
    ({"bound_most": 1.0}, "bound_most is a fraction"),
    ({"bound_heads": 0}, "positive integer"),
    ({"bound": None, "bound_match": 0.4}, "bound=records"),
])
def test_refused_by_name(options, says):
    with pytest.raises(ValueError, match=says):
        compose(**options)


def test_a_scene_that_stays_tells_the_long_term_records_nothing():
    """The silent moment after a turn is the brain's own to speak in: what still stands before it
    was not told, and a statement is written as it was heard."""
    turn = 24 + 32
    brain = Brain.compose(
        senses={"eyes": EYES, "ear": 33}, actions=3, modules=(24,), code=512, bound=256, seed=0,
        backend="cpu", bound_scene=("eyes",), **STRICT, cortex_reads="observation", message=64,
        longterm=128, longterm_turn=turn, longterm_distinct=0.1,
    )

    def ear(word: int | None = None) -> np.ndarray:
        return np.zeros((1, 33)) if word is None else np.c_[WORDS[[word]], 0.0]

    for shape in range(4):
        for stuff in range(4):
            brain.reset()
            brain.act({"eyes": eyes(shape, stuff), "ear": ear(shape)}, greedy=True)
    assert brain.longterm.counts["writes"] == 0
    due = np.eye(33)[[32]]
    for then, writes in ((None, 0), (3, 1)):
        brain.reset()
        brain.act({"ear": ear(2)}, greedy=True)
        assert held(brain).any()
        brain.act({"ear": due}, greedy=True)
        brain.act({"ear": ear(then)}, greedy=True)
        assert brain.longterm.counts["writes"] == writes
    value = brain.longterm.stores[0].values[0]
    assert np.count_nonzero(value) == 4  # the word told, and no picture with it
