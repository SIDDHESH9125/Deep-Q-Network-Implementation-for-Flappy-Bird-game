# DQN Flappy Bird

A Deep Q-Network (DQN) agent that learns to play Flappy Bird in Gymnasium using PyTorch and the `flappy_bird_gymnasium` environment.

The project combines:

- A policy network and periodically synchronized target network
- epsilon-greedy exploration
- Experience replay
- GPU acceleration with automatic CUDA, MPS, or CPU selection
- YAML-based hyperparameters
- Saved model checkpoints and a reward log

## Project Structure

| File | Purpose |
|---|---|
| `agent.py` | Training and testing entry point, DQN optimization, epsilon decay, logging, and model checkpointing |
| `dqn.py` | PyTorch neural-network definition for the policy and target networks |
| `experience_replay.py` | Bounded replay-memory buffer implemented with `deque` |
| `game_flappy_bird.py` | Human-play demo for the Flappy Bird environment |
| `params.yaml` | Hyperparameters for the `flappybirdv0` experiment |
| `runs/` | Generated directory for model checkpoints and logs |

## How It Works

At each timestep, the agent receives the environment state and chooses one of two actions:

- `0`: Do not flap
- `1`: Flap

The agent stores `(state, action, reward, next_state, terminated)` transitions in replay memory. During training, it samples a minibatch and minimizes the temporal-difference loss:

$$
L = \left(r + (1-d)\gamma \max_{a'}Q_{target}(s',a') - Q_{policy}(s,a)\right)^2
$$

The target network is synchronized with the policy network after the configured number of training steps.

## Requirements

- Windows 10/11
- Python 3.10 or newer
- NVIDIA GPU with CUDA support for GPU training (optional)
- Apple MPS support (optional)

Install the inferred dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch gymnasium flappy-bird-gymnasium pygame pyyaml
```

## Configuration

The default configuration is stored in `params.yaml`:

```yaml
flappybirdv0:
  env_id: FlappyBird-v0
  epsilon_init: 1
  epsilon_min: 0.05
  epsilon_decay: 0.9995
  replay_memory_size: 20000
  mini_batch_size: 32
  network_sync_rate: 10
  alpha: 0.001
  gamma: 0.99
  reward_threshold: 1000
```

Key settings:

- `epsilon_init` and `epsilon_min`: Initial and final exploration rates
- `epsilon_decay`: Multiplicative decay after each episode
- `replay_memory_size`: Maximum replay-buffer size
- `mini_batch_size`: Number of transitions sampled for each optimization step
- `network_sync_rate`: Policy-to-target network synchronization interval
- `alpha`: Adam optimizer learning rate
- `gamma`: Discount factor
- `reward_threshold`: Optional target reward from the configuration

## Training

Run training with:

```powershell
python agent.py flappybirdv0 --train
```

During training, the script:

1. Creates the `FlappyBird-v0` environment.
2. Initializes separate policy and target networks.
3. Uses random actions with probability `epsilon`.
4. Stores transitions in replay memory.
5. Samples minibatches and updates the policy network.
6. Periodically copies policy weights into the target network.
7. Saves the highest-reward model to `runs/flappybirdv0.pt`.
8. Appends the best-reward information to `runs/flappybirdv0.log`.

Press `Ctrl+C` in the terminal to stop training.

## Testing a Trained Model

Test the saved policy with an environment-rendering window:

```powershell
python agent.py flappybirdv0
```

The test mode loads `runs/flappybirdv0.pt` and switches the network to evaluation mode.

## Human Play

To control Flappy Bird manually, run:

```powershell
python game_flappy_bird.py
```

Press **Space** to flap and close the Pygame window or press the window close button to quit.

## Device Selection

The agent automatically selects a compute device in this order:

1. Apple MPS
2. NVIDIA CUDA
3. CPU

## Output Files

Training generates the following files:

- `runs/flappybirdv0.pt`: Best policy-network weights
- `runs/flappybirdv0.log`: Episode numbers and rewards that set a new best score

`runs/` is created automatically when `agent.py` starts.

## Implementation Notes

- The replay buffer uses a random sample and has no prioritization.
- The network is a fully connected MLP with a 256-unit hidden layer.
- The network output size is the environment's number of discrete actions.
- Bellman targets use the target network, while gradients update the policy network.
- Mean squared error is used as the loss function.
- A model is saved whenever it achieves a new maximum episode reward.

## Troubleshooting

### Environment package is missing

Confirm the package is installed and Gymnasium can recognize the environment:

```powershell
python -c "import gymnasium, flappy_bird_gymnasium; print(gymnasium.spec('FlappyBird-v0'))"
```

### Pygame window is not created

Install Pygame inside the active virtual environment:

```powershell
python -m pip install pygame
```

### CUDA is not being used

Check the detected version and device with:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### Current code may require small compatibility fixes

Before training, the implementation may need correction for common Python/PyTorch API issues, including valid PyTorch activation names, context-manager calls, parameter lookup in `params.yaml`, the `__main__` entry-point guard, and directory creation when `runs/` already exists.
