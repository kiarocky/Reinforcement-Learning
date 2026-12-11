"""Dynamic-programming solutions for the classic 5x5 Gridworld MDP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np


ROWS = 5
COLS = 5
ACTION_DELTAS = {
    "left": (0, -1),
    "up": (-1, 0),
    "right": (0, 1),
    "down": (1, 0),
}
ACTION_SYMBOLS = {"left": "←", "up": "↑", "right": "→", "down": "↓"}
ACTION_ORDER = tuple(ACTION_DELTAS)

SPECIAL_STATES = {
    (0, 1): ((4, 1), 10.0),  # A -> A'
    (0, 3): ((2, 3), 5.0),   # B -> B'
}
STATE_MARKERS = {
    (0, 1): "A",
    (4, 1): "A′",
    (0, 3): "B",
    (2, 3): "B′",
}


class Transition(NamedTuple):
    next_state: tuple[int, int]
    reward: float


def transition(state: tuple[int, int], action: str) -> Transition:
    """Return the deterministic next state and reward for one state/action.

    From A or B, every action teleports to the matching destination for +10
    or +5. An action that would leave the grid instead leaves the agent in
    place and gives -1; all other moves give 0.
    """
    row, col = state
    if not (0 <= row < ROWS and 0 <= col < COLS):
        raise ValueError(f"state must be inside the {ROWS}x{COLS} grid: {state}")
    if action not in ACTION_DELTAS:
        raise ValueError(f"unknown action {action!r}; choose from {ACTION_ORDER}")

    if state in SPECIAL_STATES:
        next_state, reward = SPECIAL_STATES[state]
        return Transition(next_state, reward)

    dr, dc = ACTION_DELTAS[action]
    next_row, next_col = row + dr, col + dc
    if not (0 <= next_row < ROWS and 0 <= next_col < COLS):
        return Transition(state, -1.0)
    return Transition((next_row, next_col), 0.0)


def _validate(gamma: float, tolerance: float, max_iterations: int) -> None:
    if not 0.0 <= gamma < 1.0:
        raise ValueError("gamma must be in [0, 1) for discounted convergence")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")


def action_values(
    values: np.ndarray, state: tuple[int, int], gamma: float
) -> np.ndarray:
    """Calculate one-step Bellman action values in ACTION_ORDER."""
    return np.array(
        [
            result.reward + gamma * values[result.next_state]
            for result in (transition(state, action) for action in ACTION_ORDER)
        ],
        dtype=np.float64,
    )


def policy_evaluation(
    gamma: float = 0.9,
    tolerance: float = 1e-10,
    max_iterations: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the equiprobable random policy using synchronous Bellman backups.

    Returns the converged value grid and the maximum update size from each
    sweep. The policy chooses each of the four actions with probability 1/4.
    """
    _validate(gamma, tolerance, max_iterations)
    values = np.zeros((ROWS, COLS), dtype=np.float64)
    deltas: list[float] = []

    for _ in range(max_iterations):
        updated = np.empty_like(values)
        for row in range(ROWS):
            for col in range(COLS):
                updated[row, col] = action_values(values, (row, col), gamma).mean()
        delta = float(np.max(np.abs(updated - values)))
        deltas.append(delta)
        values = updated
        if delta < tolerance:
            break
    else:
        raise RuntimeError("policy evaluation did not converge before max_iterations")

    return values, np.asarray(deltas)


def value_iteration(
    gamma: float = 0.9,
    tolerance: float = 1e-10,
    max_iterations: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Find optimal state values with synchronous Bellman optimality backups."""
    _validate(gamma, tolerance, max_iterations)
    values = np.zeros((ROWS, COLS), dtype=np.float64)
    deltas: list[float] = []

    for _ in range(max_iterations):
        updated = np.empty_like(values)
        for row in range(ROWS):
            for col in range(COLS):
                updated[row, col] = action_values(values, (row, col), gamma).max()
        delta = float(np.max(np.abs(updated - values)))
        deltas.append(delta)
        values = updated
        if delta < tolerance:
            break
    else:
        raise RuntimeError("value iteration did not converge before max_iterations")

    return values, np.asarray(deltas)


def greedy_policy(
    values: np.ndarray, gamma: float = 0.9, tie_tolerance: float = 1e-9
) -> np.ndarray:
    """Return all optimal actions at each state as arrow strings."""
    policy = np.empty((ROWS, COLS), dtype=object)
    for row in range(ROWS):
        for col in range(COLS):
            q_values = action_values(values, (row, col), gamma)
            best = float(q_values.max())
            best_actions = [
                action
                for action, q_value in zip(ACTION_ORDER, q_values)
                if best - float(q_value) <= tie_tolerance
            ]
            policy[row, col] = "".join(ACTION_SYMBOLS[action] for action in best_actions)
    return policy


def analyze(
    gamma: float = 0.9,
    tolerance: float = 1e-10,
    max_iterations: int = 10_000,
) -> dict[str, object]:
    """Run both algorithms and derive the greedy policy from optimal values."""
    policy_values, policy_deltas = policy_evaluation(
        gamma=gamma, tolerance=tolerance, max_iterations=max_iterations
    )
    optimal_values, optimal_deltas = value_iteration(
        gamma=gamma, tolerance=tolerance, max_iterations=max_iterations
    )
    return {
        "gamma": gamma,
        "tolerance": tolerance,
        "policy_values": policy_values,
        "policy_deltas": policy_deltas,
        "optimal_values": optimal_values,
        "optimal_deltas": optimal_deltas,
        "greedy_policy": greedy_policy(optimal_values, gamma),
    }


def plot_value_comparison(results: dict[str, object]):
    """Plot policy-evaluation and optimal state values as annotated grids."""
    matrices = (results["policy_values"], results["optimal_values"])
    titles = ("Equiprobable policy value", "Optimal state value")
    markers = STATE_MARKERS
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)

    for axis, matrix, title in zip(axes, matrices, titles):
        image = axis.imshow(matrix, cmap="YlGnBu", origin="upper")
        axis.set(title=title, xlabel="Column", ylabel="Row")
        axis.set_xticks(range(COLS), labels=range(COLS))
        axis.set_yticks(range(ROWS), labels=range(ROWS))
        axis.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.5)
        axis.tick_params(which="minor", bottom=False, left=False)
        midpoint = float((matrix.min() + matrix.max()) / 2.0)
        for row in range(ROWS):
            for col in range(COLS):
                label = markers.get((row, col), "")
                text = f"{label}\n{matrix[row, col]:.1f}" if label else f"{matrix[row, col]:.1f}"
                color = "white" if matrix[row, col] > midpoint else "black"
                axis.text(col, row, text, ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(image, ax=axis, shrink=0.78, label="State value")

    fig.suptitle(f"5×5 Gridworld state values (γ = {results['gamma']:g})", fontsize=14)
    return fig


def plot_greedy_policy(results: dict[str, object]):
    """Plot the greedy action or tied optimal actions at each state."""
    fig, axis = plt.subplots(figsize=(6, 5.5), constrained_layout=True)
    image = axis.imshow(results["optimal_values"], cmap="YlGnBu", origin="upper")
    axis.set(title="Greedy policy from value iteration", xlabel="Column", ylabel="Row")
    axis.set_xticks(range(COLS), labels=range(COLS))
    axis.set_yticks(range(ROWS), labels=range(ROWS))
    axis.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="minor", bottom=False, left=False)
    for row in range(ROWS):
        for col in range(COLS):
            action_text = results["greedy_policy"][row, col]
            marker = STATE_MARKERS.get((row, col))
            label = f"{marker}\n{action_text}" if marker else action_text
            axis.text(col, row, label, ha="center", va="center", fontsize=12, weight="bold")
    fig.colorbar(image, ax=axis, shrink=0.82, label="Optimal state value")
    return fig


def plot_convergence(results: dict[str, object]):
    """Compare maximum Bellman update size across sweeps."""
    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    policy_sweeps = np.arange(1, len(results["policy_deltas"]) + 1)
    optimal_sweeps = np.arange(1, len(results["optimal_deltas"]) + 1)
    axis.semilogy(policy_sweeps, results["policy_deltas"], label="Policy evaluation", color="#1879A8")
    axis.semilogy(optimal_sweeps, results["optimal_deltas"], label="Value iteration", color="#D97706")
    axis.axhline(results["tolerance"], color="#555555", linestyle="--", label="Tolerance")
    axis.set(
        title="Convergence by synchronous Bellman sweeps",
        xlabel="Sweep",
        ylabel="Maximum absolute update",
    )
    axis.grid(alpha=0.25, which="both")
    axis.legend(frameon=False)
    return fig


def save_results(results: dict[str, object], output_dir: Path) -> None:
    """Write plots, value grids, convergence data, and a compact summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in (
        ("policy_values", "policy_values.csv"),
        ("optimal_values", "optimal_values.csv"),
        ("greedy_policy", "greedy_policy.csv"),
    ):
        with (output_dir / filename).open("w", encoding="utf-8", newline="") as csv_file:
            np.savetxt(
                csv_file,
                results[key],
                delimiter=",",
                fmt="%s" if key == "greedy_policy" else "%.6f",
            )

    np.savetxt(
        output_dir / "convergence.csv",
        np.column_stack(
            (
                np.arange(1, max(len(results["policy_deltas"]), len(results["optimal_deltas"])) + 1),
                np.pad(results["policy_deltas"], (0, max(0, len(results["optimal_deltas"]) - len(results["policy_deltas"]))), constant_values=np.nan),
                np.pad(results["optimal_deltas"], (0, max(0, len(results["policy_deltas"]) - len(results["optimal_deltas"]))), constant_values=np.nan),
            )
        ),
        delimiter=",",
        header="sweep,policy_evaluation_delta,value_iteration_delta",
        comments="",
    )

    summary = {
        "grid_shape": [ROWS, COLS],
        "gamma": results["gamma"],
        "tolerance": results["tolerance"],
        "policy_evaluation_sweeps": len(results["policy_deltas"]),
        "policy_evaluation_final_delta": float(results["policy_deltas"][-1]),
        "value_iteration_sweeps": len(results["optimal_deltas"]),
        "value_iteration_final_delta": float(results["optimal_deltas"][-1]),
        "policy_value_at_A": float(results["policy_values"][0, 1]),
        "optimal_value_at_A": float(results["optimal_values"][0, 1]),
        "policy_value_at_B": float(results["policy_values"][0, 3]),
        "optimal_value_at_B": float(results["optimal_values"][0, 3]),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for key, filename, plotter in (
        ("values", "value_grids.png", plot_value_comparison),
        ("policy", "greedy_policy.png", plot_greedy_policy),
        ("convergence", "convergence.png", plot_convergence),
    ):
        fig = plotter(results)
        fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--max-iterations", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()

    results = analyze(args.gamma, args.tolerance, args.max_iterations)
    save_results(results, args.output_dir)
    print(f"Grid: {ROWS}x{COLS}; gamma={args.gamma:g}; tolerance={args.tolerance:g}")
    print(f"Policy evaluation: {len(results['policy_deltas'])} sweeps, final delta={results['policy_deltas'][-1]:.3e}")
    print(f"Value iteration:   {len(results['optimal_deltas'])} sweeps, final delta={results['optimal_deltas'][-1]:.3e}")
    print("\nState values under the equiprobable policy (rounded to 1 decimal):")
    print(np.array2string(results["policy_values"], formatter={"float_kind": lambda x: f"{x:5.1f}"}))
    print("\nOptimal state values (rounded to 1 decimal):")
    print(np.array2string(results["optimal_values"], formatter={"float_kind": lambda x: f"{x:5.1f}"}))
    print(f"\nSaved plots and data to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
