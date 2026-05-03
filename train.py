"""
train.py — Train a PPO agent on the MEC video offloading environment.
"""

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from env.mec_env import MECEnv


def main():
    # ---- 1. Create and validate environment ----
    env = MECEnv()

    # Run SB3's built-in environment checker (will raise on issues)
    print("Running environment sanity check...")
    check_env(env, warn=True)
    print("Environment check passed!\n")

    # ---- 2. Configure PPO ----
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=3e-4,       # SB3 default; works well for most tasks
        n_steps=2048,             # rollout buffer size
        batch_size=64,            # minibatch size for SGD updates
        n_epochs=10,              # number of SGD passes per rollout
        gamma=0.99,               # discount factor
        gae_lambda=0.95,          # GAE lambda
        clip_range=0.2,           # PPO clip range
        ent_coef=0.01,            # entropy bonus for exploration
        max_grad_norm=0.5,        # gradient clipping
        seed=42,
    )

    # ---- 3. Train ----
    print("Starting training...")
    model.learn(total_timesteps=100_000)

    # ---- 4. Save ----
    model.save("ppo_mec")
    print("\nModel saved to ppo_mec.zip")


if __name__ == "__main__":
    main()