"""
evaluate.py — Evaluate a trained PPO agent on the MEC environment.
"""

from stable_baselines3 import PPO
from env.mec_env import MECEnv


def main():
    # ---- Load model and create environment ----
    model = PPO.load("ppo_mec")
    env = MECEnv()

    obs, _ = env.reset()

    total_reward = 0.0
    num_steps = 20

    print("=" * 60)
    print("  MEC Offloading — PPO Evaluation")
    print("=" * 60)

    for i in range(num_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        print(f"\nStep {i + 1}")
        print(f"  Frame Rate  : {info['frame_rate']:.1f} FPS")
        print(f"  Resolution  : {info['resolution']:.0f} px")
        print(f"  Offload (z) : {info['offload_ratio']:.3f}")
        print(f"  Offload noisy: {info['offload_ratio_noisy']:.3f}")
        print(f"  Accuracy    : {info['accuracy']:.4f}")
        print(f"  Latency     : {info['latency']:.4f} s")
        print(f"  Energy      : {info['energy']:.4f} J")
        print(f"  Privacy Loss: {info['privacy_loss']:.4f}")
        print(f"  Reward      : {reward:.4f}")
        print("-" * 40)

        if terminated or truncated:
            obs, _ = env.reset()

    print(f"\nAverage reward over {num_steps} steps: "
          f"{total_reward / num_steps:.4f}")


if __name__ == "__main__":
    main()