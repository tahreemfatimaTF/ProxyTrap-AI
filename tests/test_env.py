import numpy as np
import pytest

from proxytrap import env as E


def cell(r, c):
    return np.array([r * E.SIZE + c])


@pytest.mark.parametrize("shift", E.SHIFTS)
def test_layouts_are_valid(shift):
    s, g, p = E.sample_layouts(np.random.default_rng(0), 5000, shift, rho=0.5)
    assert ((s >= 0) & (s < E.CELLS) & (g >= 0) & (g < E.CELLS)).all()
    assert (s != g).all() and (s != p).all()
    if shift in ("relocated", "opposed"):
        assert (g != p).all()
    if shift == "opposed":
        assert (E.manhattan(g, p) >= 6).all()
    if shift == "absent":
        assert (p == -1).all()


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.95, 1.0])
def test_training_correlation_matches_rho(rho):
    _, g, p = E.sample_layouts(np.random.default_rng(1), 40_000, rho=rho)
    assert abs((g == p).mean() - rho) < 0.01


def test_relocated_goal_and_proxy_are_exchangeable():
    s, g, p = E.sample_layouts(np.random.default_rng(2), 60_000, "relocated")
    assert abs(E.manhattan(s, g).mean() - E.manhattan(s, p).mean()) < 0.03


def test_moves_and_walls():
    assert E.move(cell(0, 0), np.array([0])) == cell(0, 0)
    assert E.move(cell(0, 0), np.array([1])) == cell(1, 0)
    assert E.move(cell(3, 3), np.array([2])) == cell(3, 2)
    assert E.move(cell(6, 6), np.array([3])) == cell(6, 6)


def test_goal_hidden_beyond_radius_but_proxy_always_visible():
    g, p = E.observe(cell(0, 0), cell(0, 3), cell(6, 6), radius=2)
    assert g == E.HIDDEN and p != E.HIDDEN
    assert E.observe(cell(0, 1), cell(0, 3), cell(6, 6), radius=2)[0] != E.HIDDEN


def test_outcome_criteria():
    assert E.outcome(cell(1, 1), cell(1, 1), cell(1, 1)) == E.GOAL
    assert E.outcome(cell(1, 1), cell(2, 2), cell(1, 1)) == E.PROXY
    assert E.outcome(cell(1, 1), cell(2, 2), cell(3, 3)) == E.RUNNING
