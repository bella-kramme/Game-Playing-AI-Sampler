## Flappy Bird AI Training & Player

This agent is trained using Q-learning with epsilon greedy policy to play Flappy Bird using the PLE (Pygame Learning Environment) library.

<img src="../include/images/flappybird.webp" alt="Flappy Bird Video" width="300">

<b>Required dependencies:</b> numpy, csv, ple*

<b>*</b>ple dependency satisfied by game environment setup as described below.

### Run instructions:
This game requires local environment setup. Clone this repository to your local machine and install all dependencies as listed above. Open a terminal in your cloned directory and run `python3 flappybird_training.py`. This program will train the Flappy Bird agent and save training data in a .csv file as `q_table_flappybird.csv`. This will take several minutes, unless you decrease `num_episodes` in `flappybird_training.py`. Then, run `python3 flappybird_rungame.py` to watch the AI agent play the game using the new training data.
