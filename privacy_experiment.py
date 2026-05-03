"""
privacy_experiment.py
=====================
Runs evaluation experiments for different privacy budgets (epsilon).
"""

import os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from env.mec_env import MECEnv
from evaluate_and_plot import collect_ppo_metrics

MODEL_PATH = "ppo_mec"
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
NUM_EVAL_STEPS = 1000

def main():
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    print(f"Loading trained model from: {MODEL_PATH}")
    model = PPO.load(MODEL_PATH)
    
    epsilons = [0.5, 1.0, 2.0]
    results = []
    
    print("\nRunning Privacy Experiment (Epsilon Variations)...")
    for eps in epsilons:
        print(f"Evaluating for epsilon = {eps}...")
        env = MECEnv()
        env.EPSILON = eps  # Override DP noise scale
        
        metrics = collect_ppo_metrics(env, model, NUM_EVAL_STEPS)
        
        avg_reward = np.mean(metrics["reward"])
        avg_privacy = np.mean(metrics["privacy_loss"])
        avg_offload = np.mean(metrics["offload_ratio"])
        
        results.append({
            "epsilon": eps,
            "reward": avg_reward,
            "privacy": avg_privacy,
            "offloading": avg_offload
        })
        
    df = pd.DataFrame(results)
    
    print("\nPrivacy Experiment Results:")
    print("=" * 55)
    print(f"{'epsilon':>10} | {'reward':>10} | {'privacy':>10} | {'offloading':>10}")
    print("-" * 55)
    for r in results:
        print(f"{r['epsilon']:>10.1f} | {r['reward']:>10.4f} | {r['privacy']:>10.4f} | {r['offloading']:>10.4f}")
    print("=" * 55)
    
    csv_path = os.path.join(LOGS_DIR, "privacy_experiment.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results to: {csv_path}")

if __name__ == "__main__":
    main()
