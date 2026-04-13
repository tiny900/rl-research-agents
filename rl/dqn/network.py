"""DQN Neural Network: 3-layer MLP for Q-value approximation."""

import torch
import torch.nn as nn


class DQNetwork(nn.Module):
    """Deep Q-Network with 3 hidden layers.

    Architecture: Input -> 128 -> 128 -> 64 -> num_actions
    """

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: state -> Q-values for all actions."""
        return self.network(x)
