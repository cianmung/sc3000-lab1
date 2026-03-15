# main.py
from gridworld_env import GridWorldEnv

from task1_planning import (
    value_iteration,
    policy_iteration,
)

from task2_monte_carlo import (
    monte_carlo_control_first_visit,
    extract_policy_from_action_values as extract_mc_policy,
    extract_state_values_from_action_values as extract_mc_state_values,
)

from task3_q_learning import (
    q_learning,
    extract_policy_from_action_values as extract_ql_policy,
    extract_state_values_from_action_values as extract_ql_state_values,
)


def run_task_1() -> None:
    print("\n" + "=" * 80)
    print("RUNNING TASK 1: VALUE ITERATION AND POLICY ITERATION")
    print("=" * 80)

    env = GridWorldEnv(stochastic=True)

    # Value Iteration
    value_iteration_values, value_iteration_policy, value_iteration_iterations = value_iteration(env)

    env.print_value_function(
        value_iteration_values,
        title=f"Task 1 - Value Iteration V* (iters={value_iteration_iterations})"
    )
    env.print_policy(
        value_iteration_policy,
        title="Task 1 - Value Iteration Policy"
    )

    # Policy Iteration
    policy_iteration_values, policy_iteration_policy, policy_iteration_rounds, policy_iteration_eval_iters = policy_iteration(env)

    env.print_value_function(
        policy_iteration_values,
        title=(
            f"Task 1 - Policy Iteration V* "
            f"(rounds={policy_iteration_rounds}, eval_iters={policy_iteration_eval_iters})"
        )
    )
    env.print_policy(
        policy_iteration_policy,
        title="Task 1 - Policy Iteration Policy"
    )


def run_task_2() -> None:
    print("\n" + "=" * 80)
    print("RUNNING TASK 2: MONTE CARLO CONTROL")
    print("=" * 80)

    env = GridWorldEnv(stochastic=True)

    learned_action_values = monte_carlo_control_first_visit(env)
    learned_policy = extract_mc_policy(env, learned_action_values)
    learned_state_values = extract_mc_state_values(env, learned_action_values)

    env.print_value_function(
        learned_state_values,
        title="Task 2 - Monte Carlo State Values"
    )
    env.print_policy(
        learned_policy,
        title="Task 2 - Monte Carlo Policy"
    )


def run_task_3() -> None:
    print("\n" + "=" * 80)
    print("RUNNING TASK 3: Q-LEARNING")
    print("=" * 80)

    env = GridWorldEnv(stochastic=True)

    learned_action_values, training_history = q_learning(env)
    learned_policy = extract_ql_policy(env, learned_action_values)
    learned_state_values = extract_ql_state_values(env, learned_action_values)

    env.print_value_function(
        learned_state_values,
        title="Task 3 - Q-Learning State Values"
    )
    env.print_policy(
        learned_policy,
        title="Task 3 - Q-Learning Policy"
    )


def main() -> None:
    run_task_1()
    run_task_2()
    run_task_3()


if __name__ == "__main__":
    main()