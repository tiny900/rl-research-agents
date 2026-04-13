"""Experiment: Train PPO on workflow planning."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from rl.ppo.train import train_ppo


def main():
    print("=" * 60)
    print("PPO Workflow Planning Training")
    print("=" * 60)

    seeds = [42, 123, 456]
    all_results = []

    for seed in seeds:
        print(f"\n--- Seed {seed} ---")
        result = train_ppo(
            num_updates=500,
            rollout_steps=256,
            eval_freq=20,
            eval_episodes=20,
            seed=seed,
            save_dir=f"outputs/models/ppo_seed{seed}",
            log_callback=lambda up, reward, ent: print(
                f"  Update {up}: eval_reward={reward:.2f}, entropy={ent:.3f}"
            ),
        )
        all_results.append(result["history"])
        if result["history"]["eval_rewards"]:
            print(f"  Final eval reward: {result['history']['eval_rewards'][-1]:.2f}")

    # Save combined results
    os.makedirs("outputs/logs", exist_ok=True)
    np.savez(
        "outputs/logs/ppo_results.npz",
        **{f"seed{s}_rewards": np.array(r["episode_rewards"]) for s, r in zip(seeds, all_results)},
        **{f"seed{s}_eval": np.array(r["eval_rewards"]) for s, r in zip(seeds, all_results)},
        **{f"seed{s}_ploss": np.array(r["policy_losses"]) for s, r in zip(seeds, all_results)},
        **{f"seed{s}_vloss": np.array(r["value_losses"]) for s, r in zip(seeds, all_results)},
        **{f"seed{s}_entropy": np.array(r["entropies"]) for s, r in zip(seeds, all_results)},
        eval_episodes=np.array(all_results[0]["eval_episodes"]) if all_results[0]["eval_episodes"] else np.array([]),
    )
    print("\nResults saved to outputs/logs/ppo_results.npz")


if __name__ == "__main__":
    main()
