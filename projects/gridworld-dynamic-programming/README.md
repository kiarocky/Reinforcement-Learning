# Gridworld Dynamic Programming

A runnable 5×5 Gridworld example comparing **iterative policy evaluation** with **value iteration**. It uses the classic special states A and B, which teleport to A′ and B′ with rewards of +10 and +5.

## Results

With discount factor `γ = 0.9` and convergence tolerance `1e-10`, the equiprobable policy converges in **177 synchronous sweeps**. Value iteration converges in **242 sweeps**. Both final update sizes are below the requested tolerance.

The random-policy value at A is **8.8**; the optimal value at A is **24.4**. At B, those values are **5.3** and **19.4**. Values are rounded to one decimal in the grids below.

![Policy-evaluation and optimal state values](results/value_grids.png)

![Greedy policy from value iteration](results/greedy_policy.png)

![Bellman update convergence](results/convergence.png)

The numerical grids and convergence trace are also stored in `results/` as CSV files; `summary.json` records the parameters and final residuals.

## Gridworld rules

- The grid has 5 rows and 5 columns. An action is left, up, right, or down.
- At A `(0, 1)`, every action gives +10 and moves to A′ `(4, 1)`.
- At B `(0, 3)`, every action gives +5 and moves to B′ `(2, 3)`.
- A move that leaves the grid keeps the agent in the same cell and gives −1. Other ordinary moves give 0.
- The random policy chooses each action with probability 0.25.

The policy evaluator applies the Bellman expectation backup. Value iteration applies the Bellman optimality backup and the resulting greedy policy marks every action tied for best.

## Run locally

From the repository root:

```bash
cd projects/gridworld-dynamic-programming
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux), then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the analysis and regenerate the figures and data:

```bash
python gridworld.py
```

Run the notebook:

```bash
jupyter notebook gridworld_dynamic_programming.ipynb
```

The default parameters are `γ = 0.9`, tolerance `1e-10`, and a maximum of 10,000 sweeps. They can be changed from the command line:

```bash
python gridworld.py --gamma 0.9 --tolerance 1e-8 --max-iterations 10000
```

## Run in Google Colab

Open the notebook with the [Colab link](https://colab.research.google.com/github/kiarocky/Reinforcement-Learning/blob/main/projects/gridworld-dynamic-programming/gridworld_dynamic_programming.ipynb). If `gridworld.py` is not present beside the notebook, its first setup cell downloads that file from this repository.
