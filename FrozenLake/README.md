## FrozenLake AI Training & Player

This agent is trained using Q-learning to play the simple FrozenLake game from the PLE (Pygame Learning Environment) library. The goal of the agent is to reach the reward state (the gift box) while avoiding end states (holes). The slippery attribute is turned on, meaning the agent must also factor in the possibility of slipping into another space and possibly into an end state.

<img src="../include/images/frozenlake.jpg" alt="FrozenLake Image" width="300">

<b>Dependencies required:</b> numpy, gymnasium, matplotlib

### Run instructions:
Download `frozenlake.py` from this repository. Install all dependencies as listed above. Open a terminal in directory with `frozenlake.py` and run `python3 frozenlake.py`. After the agent trains (may take several seconds), a graph of the training data will appear displaying a running average of average reward per training episode. Close the graph, and the agent will play the FrozenLake game in a new tab.
