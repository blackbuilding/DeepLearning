import numpy as np

# --- Environment Setup ---
# Define grid dimensions and special states
GRID_HEIGHT = 3
GRID_WIDTH = 4
TERMINAL_STATES = {(0, 3): 1, (1, 3): -1}  # State: reward
WALL_STATE = (1, 1)

# Define actions
ACTIONS = {'UP': (-1, 0), 'DOWN': (1, 0), 'LEFT': (0, -1), 'RIGHT': (0, 1)}

# Define parameters
GAMMA = 0.9  # Discount factor
THETA = 1e-6  # Convergence threshold

# --- Value Iteration Algorithm ---
def value_iteration():
    # Initialize value function for all states
    values = np.zeros((GRID_HEIGHT, GRID_WIDTH))

    while True:
        delta = 0
        new_values = np.copy(values)

        # Iterate through all states to update their value
        for i in range(GRID_HEIGHT):
            for j in range(GRID_WIDTH):
                state = (i, j)

                # Skip terminal states and walls
                if state in TERMINAL_STATES or state == WALL_STATE:
                    continue

                # Calculate the value for each possible action
                action_values = []
                for action in ACTIONS:
                    q_value = calculate_q_value(state, action, values)
                    action_values.append(q_value)
                
                # Update the state's value with the maximum Q-value
                max_q_value = max(action_values)
                new_values[i, j] = max_q_value
                delta = max(delta, abs(new_values[i, j] - values[i, j]))

        values = new_values

        # Check for convergence
        if delta < THETA:
            break

    return values

def calculate_q_value(state, action, values):
    """Calculates the expected value (Q-value) of taking a specific action in a state."""
    q_value = 0
    # The intended action has an 80% probability
    q_value += 0.8 * get_successor_value(state, action, values)

    # The two side-slip actions have a 10% probability each
    right_angle_actions = get_right_angle_actions(action)
    for side_action in right_angle_actions:
        q_value += 0.1 * get_successor_value(state, side_action, values)

    return q_value

def get_successor_value(state, action, values):
    """Calculates the reward plus discounted value of the next state."""
    i, j = state
    di, dj = ACTIONS[action]
    next_i, next_j = i + di, j + dj
    
    # Handle collisions with walls or boundaries
    if not (0 <= next_i < GRID_HEIGHT and 0 <= next_j < GRID_WIDTH and (next_i, next_j) != WALL_STATE):
        next_i, next_j = i, j # Agent stays in the same place

    next_state = (next_i, next_j)
    
    reward = TERMINAL_STATES.get(next_state, -0.04)
    next_state_value = values[next_i, next_j]

    return reward + GAMMA * next_state_value

def get_right_angle_actions(action):
    """Returns the two actions at a right angle to the given action."""
    if action in ['UP', 'DOWN']:
        return ['LEFT', 'RIGHT']
    else:
        return ['UP', 'DOWN']

def get_optimal_policy(values):
    """Extracts the optimal policy from the converged value function."""
    policy = [['' for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]
    for i in range(GRID_HEIGHT):
        for j in range(GRID_WIDTH):
            state = (i, j)
            if state in TERMINAL_STATES:
                policy[i][j] = 'T'
            elif state == WALL_STATE:
                policy[i][j] = 'W'
            else:
                best_action = None
                best_q_value = -np.inf
                for action in ACTIONS:
                    q_value = calculate_q_value(state, action, values)
                    if q_value > best_q_value:
                        best_q_value = q_value
                        best_action = action
                policy[i][j] = best_action
    return policy

# --- Main execution ---
if __name__ == '__main__':
    optimal_values = value_iteration()
    optimal_policy = get_optimal_policy(optimal_values)

    print("Optimal Value Function:")
    print(np.round(optimal_values, 2))

    print("\nOptimal Policy:")
    # Print the policy grid
    action_symbols = {'UP': '↑', 'DOWN': '↓', 'LEFT': '←', 'RIGHT': '→', 'T': '•', 'W': '█'}
    for row in optimal_policy:
        print([action_symbols.get(a, a) for a in row])

