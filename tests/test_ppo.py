"""Tests for PPO implementation."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pytest

from rl.ppo.network import ActorCritic
from rl.ppo.agent import PPOAgent, RolloutBuffer


class TestActorCritic:
    def test_forward(self):
        net = ActorCritic(state_dim=23, num_actions=6)
        x = torch.randn(1, 23)
        dist, value = net(x)
        assert dist.probs.shape == (1, 6)
        assert value.shape == (1,)

    def test_action_probs_sum_to_one(self):
        net = ActorCritic(state_dim=23, num_actions=6)
        x = torch.randn(1, 23)
        probs = net.get_action_probs(x)
        assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)


class TestRolloutBuffer:
    def test_add_and_clear(self):
        buf = RolloutBuffer()
        buf.add(np.zeros(23), 0, 1.0, False, -0.5, 0.3)
        assert len(buf) == 1
        buf.clear()
        assert len(buf) == 0


class TestPPOAgent:
    def test_select_action(self):
        agent = PPOAgent(state_dim=23, num_actions=6)
        state = np.random.randn(23).astype(np.float32)
        action, log_prob, value = agent.select_action(state)
        assert 0 <= action < 6
        assert isinstance(log_prob, float)
        assert isinstance(value, float)

    def test_gae_computation(self):
        agent = PPOAgent(state_dim=23, num_actions=6)
        for _ in range(10):
            agent.store_transition(np.zeros(23), 0, 1.0, False, -0.5, 0.3)
        advantages, returns = agent.compute_gae(next_value=0.0)
        assert len(advantages) == 10
        assert len(returns) == 10

    def test_update(self):
        agent = PPOAgent(state_dim=23, num_actions=6, batch_size=4)
        for _ in range(20):
            state = np.random.randn(23).astype(np.float32)
            action, log_prob, value = agent.select_action(state)
            agent.store_transition(state, action, 1.0, False, log_prob, value)
        stats = agent.update(next_value=0.0)
        assert "policy_loss" in stats
        assert "value_loss" in stats
        assert "entropy" in stats

    def test_save_load(self, tmp_path):
        agent = PPOAgent(state_dim=23, num_actions=6)
        path = str(tmp_path / "test_ppo.pt")
        agent.save(path)
        agent2 = PPOAgent(state_dim=23, num_actions=6)
        agent2.load(path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
