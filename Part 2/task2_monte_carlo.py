# task2_monte_carlo.py
from __future__ import annotations

import random
from collections import defaultdict
from typing import DefaultDict, Dict, List, Tuple

from gridworld_env import GridWorldEnv, State, Action

DISCOUNT_FACTOR = 0.9
EPSILON = 0.1
TOTAL_EPISODES = 5000


def select_action_epsilon_greedy(
        env: GridWorldEnv,
        action_value_function: Dict[Tuple[State, Action], float],
        state: State,
        epsilon: float = EPSILON,
) -> Action:
    if random.random() < epsilon:
        return random.choice(env.action_space)

    max_value = max(action_value_function[(state, action)] for action in env.action_space)
    best_actions = [
        action
        for action in env.action_space
        if action_value_function[(state, action)] == max_value
    ]
    return random.choice(best_actions)


def generate_episode(
        env: GridWorldEnv,
        action_value_function: Dict[Tuple[State, Action], float],
        epsilon: float = EPSILON,
) -> List[Tuple[State, Action, float]]:
    episode: List[Tuple[State, Action, float]] = []
    current_state = env.start_state

    while True:
        action = select_action_epsilon_greedy(
            env,
            action_value_function,
            current_state,
            epsilon=epsilon,
        )
        step_result = env.step(current_state, action)

        episode.append((current_state, action, step_result.reward))

        if step_result.done:
            break

        current_state = step_result.next_state

    return episode


def monte_carlo_control_first_visit(
        env: GridWorldEnv,
        total_episodes: int = TOTAL_EPISODES,
        discount_factor: float = DISCOUNT_FACTOR,
        epsilon: float = EPSILON,
) -> Dict[Tuple[State, Action], float]:
    action_value_function: DefaultDict[Tuple[State, Action], float] = defaultdict(float)
    returns_memory: DefaultDict[Tuple[State, Action], List[float]] = defaultdict(list)

    for _episode_index in range(total_episodes):
        episode = generate_episode(env, action_value_function, epsilon=epsilon)

        return_G = 0.0
        visited_state_actions = set()

        for time_step in reversed(range(len(episode))):
            state, action, reward = episode[time_step]
            return_G = discount_factor * return_G + reward

            if (state, action) not in visited_state_actions:
                visited_state_actions.add((state, action))

                returns_memory[(state, action)].append(return_G)
                action_value_function[(state, action)] = (
                        sum(returns_memory[(state, action)]) /
                        len(returns_memory[(state, action)])
                )

    return dict(action_value_function)


def extract_policy_from_action_values(
        env: GridWorldEnv,
        action_value_function: Dict[Tuple[State, Action], float],
) -> Dict[State, List[Action]]:
    policy: Dict[State, List[Action]] = {}

    for state in env.get_all_states():
        if env.is_terminal_state(state):
            policy[state] = []
            continue

        max_value = max(
            action_value_function.get((state, action), 0.0)
            for action in env.action_space
        )

        best_actions = [
            action
            for action in env.action_space
            if action_value_function.get((state, action), 0.0) == max_value
        ]

        policy[state] = best_actions

    return policy


def print_q_values(
        env: GridWorldEnv,
        action_value_function: Dict[Tuple[State, Action], float],
) -> None:
    print("\n=== Task 2 - State-Action Values Q(s,a) ===\n")

    for y in reversed(range(env.grid_size)):
        for x in range(env.grid_size):
            state = (x, y)

            if state in env.obstacle_states:
                print(f"{state} : X")
                continue

            if state == env.goal_state:
                print(f"{state} : GOAL")
                continue

            values_by_action = {
                action: round(action_value_function.get((state, action), 0.0), 3)
                for action in env.action_space
            }

            print(f"{state} -> {values_by_action}")

        print()

def extract_state_values_from_action_values(
        env: GridWorldEnv,
        action_value_function: Dict[Tuple[State, Action], float],
) -> Dict[State, float]:
    state_value_function: Dict[State, float] = {}

    for state in env.get_all_states():
        if env.is_terminal_state(state):
            state_value_function[state] = 0.0
            continue

        best_action_value = max(
            action_value_function.get((state, action), 0.0)
            for action in env.action_space
        )
        state_value_function[state] = best_action_value

    return state_value_function

if __name__ == "__main__":
    env = GridWorldEnv(stochastic=True)

    learned_action_values = monte_carlo_control_first_visit(env)
    learned_policy = extract_policy_from_action_values(env, learned_action_values)
    learned_state_values = extract_state_values_from_action_values(env, learned_action_values)

    env.print_value_function(
        learned_state_values,
        title=f"Task 2 - Monte Carlo State Values (episodes={TOTAL_EPISODES}, eps={EPSILON})"
    )

    #print_q_values(env, learned_action_values)

    env.print_policy(
        learned_policy,
        title=f"Task 2 - Monte Carlo Control Policy (stochastic, episodes={TOTAL_EPISODES}, eps={EPSILON})"
    )