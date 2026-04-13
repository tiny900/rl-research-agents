"""Tests for DQN implementation."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pytest

from rl.dqn.network import DQNetwork
from rl.dqn.replay_buffer import ReplayBuffer
from rl.dqn.agent import DQNAgent


class TestDQNetwork:
    def test_forward(self):
        net = DQNetwork(state_dim=30, num_actions=12)
        x = torch.randn(1, 30)
        out = net(x)
        assert out.shape == (1, 12)

    def test_batch_forward(self):
        net = DQNetwork(state_dim=30, num_actions=12)
        x = torch.randn(32, 30)
        out = net(x)
        assert out.shape == (32, 12)


class TestReplayBuffer:
    def test_push_and_sample(self):
        buf = ReplayBuffer(capacity=100)
        for i in range(50):
            buf.push(np.zeros(30), i % 12, 1.0, np.zeros(30), False)
        assert len(buf) == 50
        batch = buf.sample(16)
        assert batch["states"].shape == (16, 30)
        assert batch["actions"].shape == (16,)

    def test_capacity_limit(self):
        buf = ReplayBuffer(capacity=10)
        for i in range(20):
            buf.push(np.zeros(30), 0, 0.0, np.zeros(30), False)
        assert len(buf) == 10


class TestDQNAgent:
    def test_select_action(self):
        agent = DQNAgent(state_dim=30, num_actions=12)
        state = np.random.randn(30).astype(np.float32)
        action = agent.select_action(state, evaluate=True)
        assert 0 <= action < 12

    def test_training_step(self):
        agent = DQNAgent(state_dim=30, num_actions=12, batch_size=8)
        # Fill buffer
        for _ in range(20):
            s = np.random.randn(30).astype(np.float32)
            agent.store_transition(s, 0, 1.0, s, False)
        loss = agent.train_step()
        assert loss is not None
        assert loss >= 0

    def test_save_load(self, tmp_path):
        agent = DQNAgent(state_dim=30, num_actions=12)
        path = str(tmp_path / "test_dqn.pt")
        agent.save(path)
        agent2 = DQNAgent(state_dim=30, num_actions=12)
        agent2.load(path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
