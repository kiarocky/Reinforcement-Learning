"""Synchronous policy evaluation for the classic 4x4 Gridworld."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

GRID_SIZE = 4
TERMINAL_STATES = ((0, 0), (3, 3))
ACTIONS = {
    "up": (-1, 0),
    "down": (1, 0),
    "right": (0, 1),
    "left": (0, -1),
}


def transition(state: tuple[int, int], action: str) -> tuple[tuple[int, int], float]:
    """Return (next_state, reward); boundary moves stay in place."""
    row, col = state
    if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
        raise ValueError(f"State {state} is outside the {GRID_SIZE}x{GRID_SIZE} grid")
    if action not in ACTIONS:
        raise ValueError(f"Unknown action {action!r}; choose from {tuple(ACTIONS)}")
    if state in TERMINAL_STATES:
        return state, 0.0

    dr, dc = ACTIONS[action]
    candidate = (row + dr, col + dc)
    if not (0 <= candidate[0] < GRID_SIZE and 0 <= candidate[1] < GRID_SIZE):
        candidate = state
    return candidate, -1.0


def policy_evaluation(
    gamma: float = 1.0,
    tolerance: float = 1e-10,
    max_iterations: int = 10_000,
) -> tuple[np.ndarray, list[float]]:
    """Evaluate the uniform random policy using synchronous Bellman sweeps.

    Returns the state-value matrix and maximum absolute change per sweep.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1 inclusive")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    values = np.zeros((GRID_SIZE, GRID_SIZE), dtype=float)
    deltas: list[float] = []
    terminal_set = set(TERMINAL_STATES)

    for _ in range(max_iterations):
        updated = values.copy()
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                state = (row, col)
                if state in terminal_set:
                    updated[state] = 0.0
                    continue
                action_values = []
                for action in ACTIONS:
                    next_state, reward = transition(state, action)
                    action_values.append(reward + gamma * values[next_state])
                updated[state] = float(np.mean(action_values))

        delta = float(np.max(np.abs(updated - values)))
        deltas.append(delta)
        values = updated
        if delta < tolerance:
            return values, deltas

    raise RuntimeError(
        f"Policy evaluation did not converge within {max_iterations} sweeps "
        f"(last delta={deltas[-1]:.3g}, tolerance={tolerance:.3g})"
    )


def save_results(
    values: np.ndarray,
    deltas: Iterable[float],
    output_dir: str | Path,
    gamma: float,
    tolerance: float,
    max_iterations: int,
) -> dict[str, object]:
    """Write reproducible tables, plots, and a short run summary."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    delta_list = list(deltas)

    np.savetxt(output / "state_values.csv", values, delimiter=",", fmt="%.10f")
    with (output / "convergence.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("sweep", "max_absolute_change"))
        writer.writerows((index, f"{delta:.12g}") for index, delta in enumerate(delta_list, 1))

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(values, cmap="viridis")
    fig.colorbar(image, ax=ax, label="State value")
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            label = "T" if (row, col) in TERMINAL_STATES else f"{values[row, col]:.2f}"
            ax.text(col, row, label, ha="center", va="center", color="white", fontsize=11)
    ax.set(title="State values under the uniform random policy", xlabel="Column", ylabel="Row")
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    fig.tight_layout()
    fig.savefig(output / "state_values.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(range(1, len(delta_list) + 1), delta_list, color="#247ba0", linewidth=2)
    ax.axhline(tolerance, color="#d1495b", linestyle="--", label=f"Tolerance = {tolerance:g}")
    ax.set(title="Convergence by sweep", xlabel="Sweep", ylabel="Maximum absolute change")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "convergence.png", dpi=160)
    plt.close(fig)

    summary: dict[str, object] = {
        "grid_size": GRID_SIZE,
        "terminal_states": [list(state) for state in TERMINAL_STATES],
        "policy": "uniform random over up, down, right, and left",
        "reward_per_nonterminal_action": -1,
        "gamma": gamma,
        "tolerance": tolerance,
        "max_iterations": max_iterations,
        "sweeps": len(delta_list),
        "final_delta": delta_list[-1],
        "state_values": np.round(values, 6).tolist(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--max-iterations", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()

    values, deltas = policy_evaluation(args.gamma, args.tolerance, args.max_iterations)
    summary = save_results(
        values, deltas, args.output_dir, args.gamma, args.tolerance, args.max_iterations
    )
    print("State values:")
    print(np.array2string(values, precision=4, suppress_small=True))
    print(f"Converged in {summary['sweeps']} sweeps; final delta={summary['final_delta']:.3g}")
    print(f"Results saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
