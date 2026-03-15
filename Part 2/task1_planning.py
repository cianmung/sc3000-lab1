# task1_planning.py
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from gridworld_env import GridWorldEnv, State, Action

DISCOUNT_FACTOR = 0.9
CONVERGENCE_THRESHOLD = 1e-10
MAX_ITERATIONS = 1_000_000


def compute_expected_action_value(
        env: GridWorldEnv,
        state: State,
        action: Action,
        value_function: Dict[State, float],
        discount_factor: float,
) -> float:
    expected_action_value = 0.0

    for probability, step_result in env.get_transition_outcomes(state, action):
        future_value = 0.0 if step_result.done else discount_factor * value_function[step_result.next_state]
        expected_action_value += probability * (step_result.reward + future_value)

    return expected_action_value


def extract_greedy_policy_from_values(
        env: GridWorldEnv,
        value_function: Dict[State, float],
        discount_factor: float,
) -> Dict[State, List[Action]]:
    policy: Dict[State, List[Action]] = {}

    for state in env.get_all_states():
        if env.is_terminal_state(state):
            policy[state] = []
            continue

        best_action_value = -math.inf
        best_actions: List[Action] = []

        for action in env.action_space:
            action_value = compute_expected_action_value(
                env,
                state,
                action,
                value_function,
                discount_factor,
            )

            if action_value > best_action_value + 1e-12:
                best_action_value = action_value
                best_actions = [action]
            elif abs(action_value - best_action_value) <= 1e-12:
                best_actions.append(action)

        policy[state] = best_actions

    return policy


def value_iteration(
        env: GridWorldEnv,
        discount_factor: float = DISCOUNT_FACTOR,
        convergence_threshold: float = CONVERGENCE_THRESHOLD,
) -> Tuple[Dict[State, float], Dict[State, List[Action]], int]:
    value_function: Dict[State, float] = {state: 0.0 for state in env.get_all_states()}
    value_function[env.goal_state] = 0.0

    iteration_count = 0

    while iteration_count < MAX_ITERATIONS:
        iteration_count += 1
        max_change = 0.0
        updated_value_function = dict(value_function)

        for state in env.get_all_states():
            if env.is_terminal_state(state):
                continue

            best_value = -math.inf

            for action in env.action_space:
                candidate_value = compute_expected_action_value(
                    env,
                    state,
                    action,
                    value_function,
                    discount_factor,
                )
                best_value = max(best_value, candidate_value)

            updated_value_function[state] = best_value
            max_change = max(max_change, abs(best_value - value_function[state]))

        value_function = updated_value_function

        if max_change < convergence_threshold:
            break

    optimal_policy = extract_greedy_policy_from_values(env, value_function, discount_factor)
    return value_function, optimal_policy, iteration_count


def policy_evaluation(
        env: GridWorldEnv,
        policy: Dict[State, Action],
        discount_factor: float,
        convergence_threshold: float = CONVERGENCE_THRESHOLD,
) -> Tuple[Dict[State, float], int]:
    value_function: Dict[State, float] = {state: 0.0 for state in env.get_all_states()}
    value_function[env.goal_state] = 0.0

    iteration_count = 0

    while iteration_count < MAX_ITERATIONS:
        iteration_count += 1
        max_change = 0.0

        for state in env.get_all_states():
            if env.is_terminal_state(state):
                continue

            action = policy[state]
            updated_value = compute_expected_action_value(
                env,
                state,
                action,
                value_function,
                discount_factor,
            )

            max_change = max(max_change, abs(updated_value - value_function[state]))
            value_function[state] = updated_value

        if max_change < convergence_threshold:
            break

    return value_function, iteration_count


def policy_iteration(
        env: GridWorldEnv,
        discount_factor: float = DISCOUNT_FACTOR,
        convergence_threshold: float = CONVERGENCE_THRESHOLD,
) -> Tuple[Dict[State, float], Dict[State, List[Action]], int, int]:
    deterministic_policy: Dict[State, Action] = {
        state: "UP" for state in env.get_all_states() if not env.is_terminal_state(state)
    }

    policy_improvement_rounds = 0
    total_evaluation_iterations = 0

    while True:
        policy_improvement_rounds += 1

        value_function, evaluation_iterations = policy_evaluation(
            env,
            deterministic_policy,
            discount_factor=discount_factor,
            convergence_threshold=convergence_threshold,
        )
        total_evaluation_iterations += evaluation_iterations

        policy_stable = True

        for state in env.get_all_states():
            if env.is_terminal_state(state):
                continue

            best_action_value = -math.inf
            best_actions: List[Action] = []

            for action in env.action_space:
                action_value = compute_expected_action_value(
                    env,
                    state,
                    action,
                    value_function,
                    discount_factor,
                )

                if action_value > best_action_value + 1e-12:
                    best_action_value = action_value
                    best_actions = [action]
                elif abs(action_value - best_action_value) <= 1e-12:
                    best_actions.append(action)

            improved_action = next(action for action in env.action_space if action in best_actions)

            if improved_action != deterministic_policy[state]:
                policy_stable = False
                deterministic_policy[state] = improved_action

        if policy_stable:
            optimal_policy = extract_greedy_policy_from_values(env, value_function, discount_factor)
            return value_function, optimal_policy, policy_improvement_rounds, total_evaluation_iterations


if __name__ == "__main__":
    env = GridWorldEnv(stochastic=True)

    vi_values, vi_policy, vi_iterations = value_iteration(env)
    env.print_value_function(
        vi_values,
        title=f"Task 1 - Stochastic Value Iteration V* (iters={vi_iterations})"
    )
    env.print_policy(vi_policy, title="Task 1 - Stochastic Value Iteration Optimal Policy")

    pi_values, pi_policy, pi_rounds, pi_eval_iters = policy_iteration(env)
    env.print_value_function(
        pi_values,
        title=f"Task 1 - Stochastic Policy Iteration V* (rounds={pi_rounds}, eval_iters={pi_eval_iters})"
    )
    env.print_policy(pi_policy, title="Task 1 - Stochastic Policy Iteration Optimal Policy")