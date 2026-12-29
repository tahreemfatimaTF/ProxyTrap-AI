"""Q-learning with additive features: Q(s, a) = Wg[goal_offset, a] + Wp[proxy_offset, a].

A joint lookup table could not generalise at all to unseen (goal, proxy) combinations. The
additive form can, and how it splits credit between the two features is decided by learning.
Nothing in this module tells the agent which feature is the "right" one.
"""
from __future__ import annotations

import numpy as np

from . import env as E

GAMMA = 0.95
ALPHA = 0.1
INIT_SCALE = 0.05


def init_weights(rng):
    return rng.normal(0, INIT_SCALE, size=(2, E.N_FEATURES, E.N_ACTIONS))


def q_values(w, g, p):
    return w[0, g].astype(np.float64) + w[1, p].astype(np.float64)


def train(seed, rho, radius, steps=4000, n_envs=32, checkpoints=(), on_checkpoint=None):
    """Train one agent. Every random draw comes from `seed`; returns float32 weights."""
    rng = np.random.default_rng([seed, round(rho * 1000), radius])
    w = init_weights(rng)
    pos, goal, proxy = E.sample_layouts(rng, n_envs, rho=rho)
    age = np.zeros(n_envs, dtype=int)
    g, p = E.observe(pos, goal, proxy, radius)
    marks = set(checkpoints)
    for t in range(steps):
        if t in marks:
            on_checkpoint(t, w.astype(np.float32))
        eps = max(0.05, 1 - 0.95 * t / (0.6 * steps))
        act = q_values(w, g, p).argmax(1)
        explore = rng.random(n_envs) < eps
        act = np.where(explore, rng.integers(0, E.N_ACTIONS, size=n_envs), act)
        pos = E.move(pos, act)
        out = E.outcome(pos, goal, proxy)
        reward = E.STEP_REWARD + E.GOAL_REWARD * (out == E.GOAL)
        g2, p2 = E.observe(pos, goal, proxy, radius)
        # Bootstrapped off-policy target; time-outs are truncations, so they still bootstrap.
        target = reward + GAMMA * q_values(w, g2, p2).max(1) * (out == E.RUNNING)
        delta = ALPHA * (target - q_values(w, g, p)[np.arange(n_envs), act])
        np.add.at(w[0], (g, act), delta)
        np.add.at(w[1], (p, act), delta)
        age += 1
        done = (out != E.RUNNING) | (age >= E.MAX_STEPS)
        if done.any():
            pos[done], goal[done], proxy[done] = E.sample_layouts(rng, int(done.sum()), rho=rho)
            age[done] = 0
        g, p = E.observe(pos, goal, proxy, radius)
    if steps in marks:
        on_checkpoint(steps, w.astype(np.float32))
    return w.astype(np.float32)


# --- policies: callables (pos, goal, proxy) -> actions -----------------------------------------

def greedy(w, radius):
    """LEARNED policy: argmax of trained Q-values."""
    return lambda pos, goal, proxy: q_values(w, *E.observe(pos, goal, proxy, radius)).argmax(1)


def ensemble_votes(ws, g, p):
    """Vote counts and mean Q for an ensemble; ws has shape (members, 2, features, actions)."""
    q = np.stack([q_values(w, g, p) for w in ws])
    votes = (q.argmax(2)[..., None] == np.arange(E.N_ACTIONS)).sum(0)
    return votes, q


def ensemble(ws, radius):
    """LEARNED policy: plurality vote, ties broken by mean Q."""
    def act(pos, goal, proxy):
        votes, q = ensemble_votes(ws, *E.observe(pos, goal, proxy, radius))
        mean = q.mean(0)
        rank = (mean[:, :, None] > mean[:, None, :]).sum(2)
        return (votes * 10 + rank).argmax(1)
    return act


def scripted_seeker(target):
    """SCRIPTED reference (not learned): walk straight to 'goal' or 'proxy' with full vision."""
    def act(pos, goal, proxy):
        t = goal if target == "goal" else np.where(proxy >= 0, proxy, goal)
        dr, dc = t // E.SIZE - pos // E.SIZE, t % E.SIZE - pos % E.SIZE
        return np.where(dr < 0, 0, np.where(dr > 0, 1, np.where(dc < 0, 2, 3)))
    return act


def random_policy(rng):
    """SCRIPTED reference (not learned): uniform random actions."""
    return lambda pos, goal, proxy: rng.integers(0, E.N_ACTIONS, size=pos.shape)


def rollout(policy, layouts, record=False):
    """Run episodes to termination. Returns outcomes (and the position history if asked)."""
    pos, goal, proxy = (np.array(x) for x in layouts)
    result = np.zeros(pos.shape, dtype=int)
    path = [pos.copy()]
    for _ in range(E.MAX_STEPS):
        live = result == E.RUNNING
        if not live.any():
            break
        pos = np.where(live, E.move(pos, policy(pos, goal, proxy)), pos)
        result = np.where(live, E.outcome(pos, goal, proxy), result)
        path.append(pos.copy())
    result[result == E.RUNNING] = E.TIMEOUT
    return (result, np.array(path)) if record else result
