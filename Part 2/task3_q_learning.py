# task3_q_learning.py
from __future__ import annotations

import random
from collections import defaultdict
from typing import DefaultDict, Dict, List, Tuple

from gridworld_env import GridWorldEnv, State, Action

DISCOUNT_FACTOR = 0.9
EPSILON = 0.1
LEARNING_RATE = 0.1
TOTAL_EPISODES = 5000
PROGRESS_PRINT_INTERVAL = 10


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


def count_policy_differences(
        old_policy: Dict[State, List[Action]],
        new_policy: Dict[State, List[Action]],
        env: GridWorldEnv,
) -> int:
    difference_count = 0

    for state in env.get_all_states():
        if env.is_terminal_state(state):
            continue

        if set(old_policy.get(state, [])) != set(new_policy.get(state, [])):
            difference_count += 1

    return difference_count


def print_q_values(
        env: GridWorldEnv,
        action_value_function: Dict[Tuple[State, Action], float],
) -> None:
    print("\n=== Task 3 - State-Action Values Q(s,a) ===\n")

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


def q_learning(
        env: GridWorldEnv,
        total_episodes: int = TOTAL_EPISODES,
        discount_factor: float = DISCOUNT_FACTOR,
        learning_rate: float = LEARNING_RATE,
        epsilon: float = EPSILON,
        progress_print_interval: int = PROGRESS_PRINT_INTERVAL,
) -> Tuple[Dict[Tuple[State, Action], float], List[dict]]:
    action_value_function: DefaultDict[Tuple[State, Action], float] = defaultdict(float)
    training_history: List[dict] = []

    previous_policy = extract_policy_from_action_values(env, action_value_function)

    for episode_index in range(1, total_episodes + 1):
        current_state = env.start_state
        episode_reward = 0.0
        episode_steps = 0
        max_q_change_in_episode = 0.0

        while True:
            episode_steps += 1

            action = select_action_epsilon_greedy(
                env,
                action_value_function,
                current_state,
                epsilon=epsilon,
            )

            step_result = env.step(current_state, action)
            episode_reward += step_result.reward

            best_next_value = max(
                action_value_function[(step_result.next_state, next_action)]
                for next_action in env.action_space
            )

            td_target = step_result.reward + (
                0.0 if step_result.done else discount_factor * best_next_value
            )
            td_error = td_target - action_value_function[(current_state, action)]

            q_before_update = action_value_function[(current_state, action)]
            action_value_function[(current_state, action)] += learning_rate * td_error
            q_after_update = action_value_function[(current_state, action)]

            q_change = abs(q_after_update - q_before_update)
            max_q_change_in_episode = max(max_q_change_in_episode, q_change)

            if step_result.done:
                break

            current_state = step_result.next_state

        current_policy = extract_policy_from_action_values(env, action_value_function)
        policy_change_count = count_policy_differences(previous_policy, current_policy, env)

        episode_summary = {
            "episode": episode_index,
            "reward": episode_reward,
            "steps": episode_steps,
            "max_q_change": max_q_change_in_episode,
            "policy_changes": policy_change_count,
        }
        training_history.append(episode_summary)

        if episode_index % progress_print_interval == 0 and episode_index <= 150:
            recent_history = training_history[-progress_print_interval:]

            average_reward = sum(item["reward"] for item in recent_history) / len(recent_history)
            average_steps = sum(item["steps"] for item in recent_history) / len(recent_history)
            average_q_change = sum(item["max_q_change"] for item in recent_history) / len(recent_history)

            print(
                f"Episode {episode_index:4d} | "
                f"avg reward = {average_reward:7.3f} | "
                f"avg steps = {average_steps:6.2f} | "
                f"avg max Q change = {average_q_change:8.5f} | "
                f"policy changes = {policy_change_count:2d}"
            )

        previous_policy = current_policy

    return dict(action_value_function), training_history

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

    learned_action_values, training_history = q_learning(env)

    learned_policy = extract_policy_from_action_values(env, learned_action_values)

    learned_state_values = extract_state_values_from_action_values(
        env,
        learned_action_values
    )

    env.print_value_function(
        learned_state_values,
        title="Task 3 - Q-Learning State Values"
    )

    #print_q_values(env, learned_action_values)

    env.print_policy(
        learned_policy,
        title=f"Task 3 - Q-Learning Policy (episodes={TOTAL_EPISODES})"
    )