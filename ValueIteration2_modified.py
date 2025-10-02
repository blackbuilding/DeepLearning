import numpy as np

states = [0, 1, 2]  
actions = [0, 1]     

def transition_model(s, a, s_next):
    if (s == 0 and a == 0 and s_next == 1) or (s == 1 and a == 0 and s_next == 0):
        print(f"Transition from state {s} to state {s_next} with action index {a} output value 1")
        return 1
    elif (s == 0 and a == 1 and s_next == 2) or (s == 2 and a == 1 and s_next == 1):
        print(f"Transition from state {s} to state {s_next} with action index {a} output value 1")
        return 1
    print(f"Transition from state {s} to state {s_next} with action index {a} output value 0")
    return 0

def reward_function(s, a, s_next):
    if s == 0 and a == 0 and s_next == 1:
        print(f"Reward for transition from {s} to {s_next} with action {a} is 10")
        return 10
    elif s == 0 and a == 1 and s_next == 2:
        print(f"Reward for transition from {s} to {s_next} with action {a} is 5")
        return 5
    return 0
gamma = 0.9  
epsilon = 0.01

def value_iteration(states, actions, transition_model, reward_function, gamma, epsilon):
    V = {s: 0 for s in states}
    
    while True:
        delta = 0
        for s in states:
            v = V[s]
            V[s] = max(sum(transition_model(s, a, s_next) * 
                           (reward_function(s, a, s_next) + gamma * V[s_next])
                           for s_next in states) for a in actions)
            delta = max(delta, abs(v - V[s]))
            print(f"State {s}: Value updated from {v} to {V[s]} ")
        if delta < epsilon:
            break
    policy = {}
    for s in states:
        policy[s] = max(actions, 
                        key=lambda a: sum(
                          transition_model(s, a, s_next) *
                                                   (reward_function(
                                                     s, a, s_next) + gamma * V[s_next])
                                                   for s_next in states))
    return policy, V

# --- Main execution ---
if __name__ == '__main__':
    policy, value_function = value_iteration(states, actions, transition_model, reward_function, gamma, epsilon)

    print("Optimal Policy:", policy)
    print("Value Function:", value_function)