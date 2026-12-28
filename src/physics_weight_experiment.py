"""
AeroTwin: Physics Loss Weight (λ) Experiment
Author: Shubham Malik
Date: 28 December 2026

This script experiments with different physics loss weights (λ)
to understand the trade-off between data fitting and physics consistency.
"""

import torch
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from pathlib import Path

from pinn_model import PINN
from physics_loss import PhysicsLoss
from train import train_pinn


def run_lambda_experiment(lambda_val, train_data, epochs=200, device='cpu'):
    """Run experiment with a specific lambda value."""
    model = PINN(input_dim=3, hidden_dim=64, output_dim=3, num_layers=4).to(device)
    physics_loss = PhysicsLoss(lambda_physics=lambda_val)

    history = train_pinn(
        model=model,
        physics_loss=physics_loss,
        data=train_data,
        epochs=epochs,
        lr=1e-3,
        device=device
    )

    return {
        'lambda': lambda_val,
        'final_total_loss': history['total_loss'][-1],
        'final_data_loss': history['data_loss'][-1],
        'final_physics_loss': history['physics_loss'][-1],
        'history': history
    }


def plot_lambda_comparison(results, save_path='results/lambda_comparison.png'):
    """Plot comparison of different lambda values."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Total loss
    for r in results:
        axes[0].plot(r['history']['total_loss'], label=f"λ={r['lambda']}")
    axes[0].set_title('Total Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Data loss
    for r in results:
        axes[1].plot(r['history']['data_loss'], label=f"λ={r['lambda']}")
    axes[1].set_title('Data Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Physics loss
    for r in results:
        axes[2].plot(r['history']['physics_loss'], label=f"λ={r['lambda']}")
    axes[2].set_title('Physics Loss')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Loss')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Comparison plot saved to: {save_path}")
    plt.close()


def main():
    print("=" * 60)
    print("AeroTwin: Physics Weight (λ) Experiments")
    print("=" * 60)

    # Load processed training data
    train_df = pd.read_csv("data/processed/train.csv")
    train_data = pd.DataFrame({
        'x': train_df['x_coord'].values,
        'y': train_df['y_coord'].values,
        't': np.zeros(len(train_df)),
        'u': train_df['velocity_u'].values,
        'v': train_df['velocity_v'].values,
        'p': train_df['pressure'].values
    })

    # Lambda values to test
    lambda_values = [0.0, 0.01, 0.1, 1.0, 10.0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = []

    for i, lam in enumerate(lambda_values, 1):
        print(f"\n[{i}/{len(lambda_values)}] Testing λ = {lam}")
        result = run_lambda_experiment(lam, train_data, epochs=200, device=device)
        results.append(result)
        print(f"  Total: {result['final_total_loss']:.6f} | "
              f"Data: {result['final_data_loss']:.6f} | "
              f"Physics: {result['final_physics_loss']:.6f}")

    # Save results (without history for JSON size)
    results_summary = [
        {k: v for k, v in r.items() if k != 'history'}
        for r in results
    ]
    Path("results").mkdir(exist_ok=True)
    with open("results/lambda_experiments.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    # Generate comparison plot
    plot_lambda_comparison(results)

    # Find best lambda (lowest total loss)
    best = min(results_summary, key=lambda x: x['final_total_loss'])
    print("\n" + "=" * 60)
    print("BEST LAMBDA")
    print("=" * 60)
    print(f"λ = {best['lambda']}")
    print(f"Total Loss: {best['final_total_loss']:.6f}")

    print("\n✅ Physics weight experiments complete!")


if __name__ == "__main__":
    main()