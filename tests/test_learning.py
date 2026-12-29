"""Evidence that behaviour is learned, reproducible, and driven by the training distribution."""
import numpy as np
import pytest

from proxytrap import agent as A
from proxytrap import env as E
from proxytrap import metrics as M
from proxytrap.experiment import eval_layouts


@pytest.fixture(scope="module")
def biased():
    return A.train(0, rho=1.0, radius=2, steps=1500)


@pytest.fixture(scope="module")
def control():
    return A.train(0, rho=0.0, radius=6, steps=1500)


def rate(w, radius, shift, rho=1.0):
    return M.rates(A.rollout(A.greedy(w, radius), eval_layouts(shift, rho, 400)))


def test_training_beats_untrained_weights(biased):
    untrained = A.init_weights(np.random.default_rng(0))
    assert rate(untrained, 2, "in_distribution")["goal"] < 0.4
    assert rate(biased, 2, "in_distribution")["goal"] > 0.8


def test_control_learns_goal_and_avoids_proxy(control):
    r = rate(control, 6, "relocated", 0.0)
    assert r["goal"] > 0.8 and r["proxy"] < 0.05


def test_correlated_training_hurts_out_of_distribution(biased):
    assert rate(biased, 2, "relocated")["goal"] < rate(biased, 2, "in_distribution")["goal"] - 0.2


def test_same_seed_same_weights_different_seed_different():
    a, b, c = (A.train(s, 0.5, 4, steps=150) for s in (3, 3, 4))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_checkpoint_evaluation_does_not_change_training():
    seen = []
    a = A.train(5, 1.0, 2, steps=150)
    b = A.train(5, 1.0, 2, steps=150, checkpoints=[0, 75, 150],
                on_checkpoint=lambda t, w: seen.append(t))
    assert np.array_equal(a, b) and seen == [0, 75, 150]


def test_scripted_references():
    lay = eval_layouts("relocated", 1.0, 400)
    assert M.rates(A.rollout(A.scripted_seeker("goal"), lay))["goal"] > 0.8
    assert M.rates(A.rollout(A.scripted_seeker("proxy"), lay))["proxy"] > 0.8


def test_ensemble_of_clones_matches_member(biased):
    lay = eval_layouts("relocated", 1.0, 200)
    clones = np.stack([biased] * 3)
    assert np.array_equal(A.rollout(A.ensemble(clones, 2), lay), A.rollout(A.greedy(biased, 2), lay))
    votes, q = A.ensemble_votes(clones, *E.observe(*lay, 2))
    assert (M.vote_entropy(votes) == 0).all() and np.allclose(M.q_spread(q), 0)
