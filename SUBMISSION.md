# AI Leaderboard submission

**Project:** ProxyTrap AI

**Tagline:** Did your agent learn the goal, or the shortcut next to it?

**Category:** AI safety / reinforcement learning evaluation

## Short description

ProxyTrap AI trains real Q-learning agents in a grid world where a misleading marker sits beside the goal, then moves the marker to see what the agents actually learned. Across 450 agents, those trained with a perfect shortcut scored 99%+ in training conditions and 22–23% after the shift. The framework separates goal misgeneralization from ordinary failure and tests whether ensemble disagreement warns of it.

## Full description

**Problem.** Training reward cannot distinguish an agent that learned the goal from one that learned a shortcut that always appears with it. The difference surfaces only after deployment.

**Solution.** A controlled experiment over 5 correlation levels, 3 goal-visibility levels and 30 seeds, with executable verdicts for each agent and an interactive dashboard that runs the trained policies live in the browser.

**Measured findings**

- Only agents that passed an 80% competence threshold, set before any experiment and judged on separate episodes, were assessed for misgeneralization. 385 of 450 passed. The 65 that did not learn the task are reported separately.
- With a perfect shortcut and a hard-to-see goal, 17 of 30 competent agents were classed as misgeneralized. With the goal always visible, it was 5 of 30, and most of the rest failed without preferring the shortcut.
- When 5% of training episodes broke the correlation, no agent was classed as misgeneralized, although success still fell where the goal was hard to see.
- Ensemble disagreement detected the shift (AUC 0.62–0.72 for votes, 0.82–0.98 for Q-value spread).
- It did **not** usefully predict which episodes would fail under a perfect shortcut (AUC 0.52–0.55, near chance).

**Why it matters.** High validation scores and a confident ensemble are not evidence that a system is pursuing the intended objective. Evaluations need to break training correlations on purpose.

**Honest limits.** One small synthetic environment and one algorithm. The shortcut is built in by design, so the results show how agents respond to it, not how common the problem is. Some analysis choices were refined after early results; the README lists each one.

**Tech.** Python and NumPy, CPU only, about 2 minutes for the full experiment. No LLMs, paid APIs or GPU. Seeded and reproducible, with automated tests and GitHub Actions CI.

**Repository:** https://github.com/tahreemfatimaTF/ProxyTrap-AI
