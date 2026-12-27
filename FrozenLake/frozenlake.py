import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

# NOTE: This program has a tendency to not work on some trials. Simply keep running it until
# it works as it should. I am unsure why this happens.

# Create the environment
env = gym.make('FrozenLake-v1', is_slippery=True)

# Hyperparameters
alpha = 0.8        # learning rate
gamma = 0.95       # discount factor
epsilon = 1.0      # exploration rate
epsilon_min = 0.01
epsilon_decay = 0.995
num_episodes = 50000
max_steps = 100    # per episode
rewards = []

# initializing the Q-table
state_size = env.observation_space.n
action_size = env.action_space.n
Q = np.zeros((state_size, action_size))  # initialize all Q-table values to 0

# your code
def get_action(state):
    return np.argmax(Q[state])

for episode in range(num_episodes):
    state, _ = env.reset()
    total_rewards = 0

    for step in range(max_steps):
        # Choose action (epsilon-greedy)
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = get_action(state)

        # execute action - a time step
        next_state, reward, done, truncated, _ = env.step(action)

        # update Q-table - modified Bellman equation
        Q[state, action] = Q[state, action] + alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])

        state = next_state
        total_rewards += reward

        if done or truncated:
            break

    rewards.append(total_rewards)

    # Decay epsilon
    epsilon = max(epsilon_min, epsilon * epsilon_decay)


# Plotting rewards
moving_avg = np.convolve(rewards, np.ones((100,))/100, mode='valid')

plt.plot(moving_avg)
plt.title('Average Reward vs Episode (Moving Average over 100 episodes)')
plt.xlabel('Episode')
plt.ylabel('Average Reward')
plt.grid()
plt.show()


# --- After training ---

# --- Play using the learned Q-table ---
env = gym.make('FrozenLake-v1', is_slippery=True, render_mode="human")
state, _ = env.reset()
done = False

print("\nAgent navigating the FrozenLake:\n")
env.render()

while not done:
    action = get_action(state)  # Take best action
    next_state, reward, done, truncated, _ = env.step(action)
    env.render()
    state = next_state

print("\nEpisode finished!")
