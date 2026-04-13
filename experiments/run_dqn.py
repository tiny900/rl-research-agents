"""Experiment: Train DQN on source selection."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from rl.dqn.train import train_dqn


def main():
    print("=" * 60)
    print("DQN Source Selection Training")
    print("=" * 60)

    seeds = [42, 123, 456]
    all_results = []

    for seed in seeds:
        print(f"\n--- Seed {seed} ---")
        result = train_dqn(
            num_episodes=5000,
            eval_freq=50,
            eval_episodes=20,
            seed=seed,
            save_dir=f"outputs/models/dqn_seed{seed}",
            log_callback=lambda ep, reward, eps: print(
                f"  Episode {ep}: eval_reward={reward:.2f}, epsilon={eps:.3f}"
            ),
        )
        all_results.append(result["history"])
        print(f"  Final eval reward: {result['history']['eval_rewards'][-1]:.2f}")

    # Save combined results
    os.makedirs("outputs/logs", exist_ok=True)
    np.savez(
        "outputs/logs/dqn_results.npz",
        **{f"seed{s}_rewards": np.array(r["episode_rewards"]) for s, r in zip(seeds, all_results)},
        **{f"seed{s}_eval": np.array(r["eval_rewards"]) for s, r in zip(seeds, all_results)},
        **{f"seed{s}_losses": np.array(r["losses"]) for s, r in zip(seeds, all_results)},
        eval_episodes=np.array(all_results[0]["eval_episodes"]),
    )
    print("\nResults saved to outputs/logs/dqn_results.npz")


if __name__ == "__main__":
    main()
