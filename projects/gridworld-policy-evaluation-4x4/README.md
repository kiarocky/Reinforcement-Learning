# 4×4 Gridworld: Policy Evaluation

This project turns the supplied Colab exercise into a small, reusable implementation of iterative policy evaluation. It estimates the value of each state when the agent chooses up, down, left, and right with equal probability.

## Environment and assumptions

- The grid is 4×4. The top-left and bottom-right cells are terminal states with value zero.
- Every action taken from a nonterminal state gives reward −1, including an action that would leave the grid.
- An action that would cross a boundary leaves the agent in its current cell.
- At terminal states the agent stays put and receives reward zero.
- Updates are synchronous: every state's new value is computed from the values at the start of that sweep.
- The default discount factor is 1.0, matching the source exercise. Convergence is stopped when the largest value change is below `1e-10`, with a 10,000-sweep safety limit.

For each nonterminal state, the update is

\[
V_{k+1}(s)=\frac{1}{4}\sum_{a\in\{up,down,left,right\}}\left[r(s,a)+\gamma V_k(s')\right].
\]

## Result

With the default settings, the values converge to approximately:

```text
[[  0. -14. -20. -22.]
 [-14. -18. -20. -20.]
 [-20. -20. -18. -14.]
 [-22. -20. -14.   0.]]
```

The exact number of sweeps and the final change are recorded in `results/summary.json`. The plots and CSV tables are also in `results/`.

## Run locally

```bash
python -m pip install -r requirements.txt
python gridworld_policy_eval.py
```

Optional parameters:

```bash
python gridworld_policy_eval.py --gamma 1.0 --tolerance 1e-10 --max-iterations 10000 --output-dir results
```

## Notebook

Open the [executed notebook in Google Colab](https://colab.research.google.com/github/kiarocky/Reinforcement-Learning/blob/main/projects/gridworld-policy-evaluation-4x4/policy_evaluation_4x4.ipynb). If the module is not present in the Colab working directory, its first code cell downloads this project's Python module from the repository.
