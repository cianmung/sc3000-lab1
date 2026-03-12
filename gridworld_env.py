# gridworld_env.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

State = Tuple[int, int]
Action = str  # "UP", "DOWN", "LEFT", "RIGHT"


@dataclass(frozen=True)
class StepResult:
    next_state: State
    reward: float
    done: bool


class GridWorldEnv:
    def __init__(
            self,
            grid_size: int = 5,
            start_state: State = (0, 0),
            goal_state: State = (4, 4),
            obstacle_states: Optional[set[State]] = None,
            step_cost: float = -1.0,
            goal_reward: float = 10.0,
            stochastic: bool = False,
    ):
        self.grid_size = grid_size
        self.start_state = start_state
        self.goal_state = goal_state
        self.obstacle_states = obstacle_states if obstacle_states is not None else {(1, 2), (3, 2)}
        self.step_cost = step_cost
        self.goal_reward = goal_reward
        self.stochastic = stochastic

        self.action_space: List[Action] = ["UP", "DOWN", "LEFT", "RIGHT"]

    def is_within_bounds(self, state: State) -> bool:
        x, y = state
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def is_valid_state(self, state: State) -> bool:
        return self.is_within_bounds(state) and state not in self.obstacle_states

    def is_terminal_state(self, state: State) -> bool:
        return state == self.goal_state

    def get_all_states(self) -> List[State]:
        states: List[State] = []
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                state = (x, y)
                if state not in self.obstacle_states:
                    states.append(state)
        return states

    def _move(self, current_state: State, action: Action) -> State:
        if self.is_terminal_state(current_state):
            return current_state

        x, y = current_state

        if action == "UP":
            candidate_state = (x, y + 1)
        elif action == "DOWN":
            candidate_state = (x, y - 1)
        elif action == "LEFT":
            candidate_state = (x - 1, y)
        elif action == "RIGHT":
            candidate_state = (x + 1, y)
        else:
            raise ValueError(f"Unknown action: {action}")

        if not self.is_valid_state(candidate_state):
            return current_state

        return candidate_state

    def _build_step_result(self, next_state: State) -> StepResult:
        if next_state == self.goal_state:
            return StepResult(next_state=next_state, reward=self.goal_reward, done=True)

        return StepResult(next_state=next_state, reward=self.step_cost, done=False)

    def step(self, current_state: State, action: Action) -> StepResult:
        """
        Single sampled transition.
        Deterministic use: for Tasks 2/3 if needed.
        For stochastic planning in Task 1, use get_transition_outcomes().
        """
        next_state = self._move(current_state, action)
        return self._build_step_result(next_state)

    def get_transition_outcomes(self, current_state: State, action: Action) -> List[Tuple[float, StepResult]]:
        """
        Returns a list of (probability, StepResult).

        Deterministic:
            [(1.0, outcome)]

        Stochastic:
            Intended direction: 0.8
            Perpendicular directions: 0.1, 0.1
        """
        if self.is_terminal_state(current_state):
            return [(1.0, StepResult(next_state=current_state, reward=0.0, done=True))]

        if not self.stochastic:
            next_state = self._move(current_state, action)
            return [(1.0, self._build_step_result(next_state))]

        perpendicular_actions = {
            "UP": ["LEFT", "RIGHT"],
            "DOWN": ["LEFT", "RIGHT"],
            "LEFT": ["UP", "DOWN"],
            "RIGHT": ["UP", "DOWN"],
        }

        candidate_actions = [
            (0.8, action),
            (0.1, perpendicular_actions[action][0]),
            (0.1, perpendicular_actions[action][1]),
        ]

        outcome_probabilities: Dict[State, float] = {}

        for probability, actual_action in candidate_actions:
            next_state = self._move(current_state, actual_action)
            outcome_probabilities[next_state] = outcome_probabilities.get(next_state, 0.0) + probability

        outcomes: List[Tuple[float, StepResult]] = []
        for next_state, probability in outcome_probabilities.items():
            outcomes.append((probability, self._build_step_result(next_state)))

        return outcomes

    def print_policy(self, policy: Dict[State, List[Action]], title: str = "Policy") -> None:
        arrow_map = {"UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→"}

        print(f"\n=== {title} ===\n")
        for y in reversed(range(self.grid_size)):
            row_cells: List[str] = []
            for x in range(self.grid_size):
                state = (x, y)

                if state in self.obstacle_states:
                    cell = " X "
                elif state == self.goal_state:
                    cell = " G "
                else:
                    actions = policy.get(state, [])
                    if not actions:
                        cell = " . "
                    else:
                        arrows = "".join(arrow_map[action] for action in actions)
                        cell = f"{arrows:^3}"

                row_cells.append(cell)
            print("".join(row_cells))
        print()

    def print_value_function(
            self,
            value_function: Dict[State, float],
            decimals: int = 4,
            title: str = "Value Function",
    ) -> None:
        print(f"\n=== {title} ===\n")
        for y in reversed(range(self.grid_size)):
            row_cells: List[str] = []
            for x in range(self.grid_size):
                state = (x, y)
                if state in self.obstacle_states:
                    row_cells.append("   X    ")
                elif state == self.goal_state:
                    row_cells.append(f"  G({value_function.get(state, 0.0):.{decimals}f})")
                else:
                    row_cells.append(f"{value_function.get(state, 0.0):8.{decimals}f}")
            print(" ".join(row_cells))
        print()