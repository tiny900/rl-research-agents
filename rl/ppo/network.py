"""PPO Actor-Critic Network."""

import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Shared-backbone Actor-Critic network for PPO.

    Architecture:
        Shared:  Input -> 128 -> ReLU -> 128 -> ReLU
        Actor:   -> 64 -> ReLU -> num_actions -> Softmax
        Critic:  -> 64 -> ReLU -> 1
    """

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 128):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_actions),
        )

        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        """Forward pass returning action distribution and state value."""
        shared_out = self.shared(x)
        logits = self.actor(shared_out)
        value = self.critic(shared_out).squeeze(-1)
        dist = Categorical(logits=logits)
        return dist, value

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        shared_out = self.shared(x)
        return self.critic(shared_out).squeeze(-1)

    def get_action_probs(self, x: torch.Tensor) -> torch.Tensor:
        shared_out = self.shared(x)
        logits = self.actor(shared_out)
        return torch.softmax(logits, dim=-1)
