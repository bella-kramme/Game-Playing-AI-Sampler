import numpy as np
import gymnasium as gym
import time
import random
import matplotlib.pyplot as plt

# Create environment
env = gym.make('Taxi-v4') # prev v3 (v3 is now deprecated)

# Initialize Q-table
state_size = env.observation_space.n
action_size = env.action_space.n
Q = np.zeros((state_size, action_size))  # initialize all values to 0

num_episodes = 1000
rewards = []

# hyperparameters
max_steps = 200    # max steps per learning episode, to prevent getting stuck
alpha = 0.8        # learning rate
exploration_rate = 0.2  # exploration rate
gamma = 0.98       # discount factor


# Training loop
for episode in range(num_episodes):
    state, _ = env.reset()
    total_reward = 0

    for step in range(max_steps):
        
        # epsilon-greedy policy - exploration (random) vs. exploitation (using Q-table)
        if np.random.rand() < exploration_rate:  # exploration - exploring other options via sample()
            action = env.action_space.sample()
        else:  # exploitation - getting the action with the highest Q-value
            action = np.argmax(Q[state])
            
        # execute action - a time step
        next_state, reward, done, truncated, _ = env.step(action)

        # update Q-table - modified Bellman equation
        Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])

        state = next_state
        total_reward += reward

        if done or truncated:   # truncated - time limit reached
            break

    rewards.append(total_reward)


# Plot
moving_avg = np.convolve(rewards, np.ones((100,))/100, mode='valid')
plt.plot(moving_avg)
plt.title('Taxi-v3: Moving Average Rewards')
plt.xlabel('Episode')
plt.ylabel('Average Reward')
plt.grid()
plt.show()

# Play using trained Q-table
env = gym.make('Taxi-v4', render_mode="human")
state, _ = env.reset()
done = False
while not done:
    action = np.argmax(Q[state])
    next_state, reward, done, truncated, _ = env.step(action)
    state = next_state
    time.sleep(0.5)
env.close()
