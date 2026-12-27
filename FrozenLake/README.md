## FrozenLake AI Agent Player

This agent is trained using Q-learning to play the simple FrozenLake game from the PLE (Pygame Learning Environment) library. The goal of the agent is to reach the reward state (the gift box) while avoiding end states (holes). The slippery attribute is turned on, meaning the agent must also factor in the possibility of slipping into another space and possibly into an end state.

<img src="../include/images/frozenlake.jpg" alt="FrozenLake Image" width="300">

#### Dependencies required:
- numpy
- gymnasium
- matplotlib
