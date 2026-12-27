## Taxi AI Training & Player

This agent is trained using Q-learning to play the Taxi game from the PLE (Pygame Learning Environment) library. The taxi must traverse game tiles to pick up the passenger and then correctly take the passenger to the blue square while avoiding the other non-destination squares.

<img src="../include/images/taxi.png" alt="Taxi Image" width="400">

<b>Dependencies required:</b> numpy, gymnasium, matplotlib

### Run instructions:
Download `taxi.py` from this repository. Install all dependencies as listed above. In local terminal, run `python3 taxi.py`. 
After the agent trains (may take several seconds), a graph will appear displaying a running average of average reward per episode. Close the graph, and the agent will play the Taxi game in a new tab.
