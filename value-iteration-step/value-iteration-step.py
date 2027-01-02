def value_iteration_step(
    values: list[float],
    transitions: list[list[list[float]]],
    rewards: list[list[float]],
    gamma: float,
) -> list[float]:
  new_values = []

  for s in range(len(values)):
    best_action_value = float("-inf")

    for a in range(len(rewards[s])):
      expected_future = sum(
          prob * v_next for prob, v_next in zip(transitions[s][a], values)
      )
      action_value = rewards[s][a] + gamma * expected_future

      if action_value > best_action_value:
        best_action_value = action_value

    new_values.append(float(best_action_value))

  return new_values
