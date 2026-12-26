"""
AeroTwin: Hyperparameter Tuning Script
Author: Shubham Malik
Date: 27 December 2026

This script performs hyperparameter tuning for the PINN model.
It tests different configurations and logs results.
"""

import torch
import numpy as np
import pandas as pd
import json
import itertools
from pathlib import Path

from pinn_model import PINN
from physics_loss import PhysicsLoss
from train import train_pinn


def run_experiment(config, train_data, device='cpu'):
    """Run a single experiment with given config."""
    model = PINN(
        input_dim=3,
        hidden_dim=config['hidden_dim'],
        output_dim=3,
        num_layers=config['num_layers']
    ).to(device)

    physics_loss = PhysicsLoss(lambda_physics=config['lambda_physics'])

    history = train_pinn(
        model=model,
        physics_loss=physics_loss,
        data=train_data,
        epochs=config['epochs'],
        lr=config['lr'],
        device=device
    )

    final_loss = history['total_loss'][-1]
    return {
        'config': config,
        'final_total_loss': final_loss,
        'final_data_loss': history['data_loss'][-1],
        'final_physics_loss': history['physics_loss'][-1]
    }


def main():
    print("=" * 60)
    print("AeroTwin: Hyperparameter Tuning")
    print("=" * 60)

    # Load processed training data
    train_df = pd.read_csv("data/processed/train.csv")

    # Prepare PINN format
    train_data = pd.DataFrame({
        'x': train_df['x_coord'].values,
        'y': train_df['y_coord'].values,
        't': np.zeros(len(train_df)),
        'u': train_df['velocity_u'].values,
        'v': train_df['velocity_v'].values,
        'p': train_df['pressure'].values
    })

    # Hyperparameter grid
    param_grid = {
        'hidden_dim': [32, 64, 128],
        'num_layers': [3, 4, 5],
        'lr': [1e-3, 5e-4, 1e-4],
        'lambda_physics': [0.01, 0.1, 1.0],
        'epochs': [200]
    }

    # Generate all combinations (subset for speed)
    all_configs = list(itertools.product(
        param_grid['hidden_dim'],
        param_grid['num_layers'],
        param_grid['lr'],
        param_grid['lambda_physics']
    ))

    print(f"Total configurations to test: {len(all_configs)}")
    print("Running a subset (9 configs) for time efficiency...")

    # Select subset for quick tuning
    selected_configs = all_configs[:9]

    results = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for i, (hidden_dim, num_layers, lr, lambda_physics) in enumerate(selected_configs, 1):
        config = {
            'hidden_dim': hidden_dim,
            'num_layers': num_layers,
            'lr': lr,
            'lambda_physics': lambda_physics,
            'epochs': 200
        }
        print(f"\n[{i}/{len(selected_configs)}] Testing: {config}")

        try:
            result = run_experiment(config, train_data, device)
            results.append(result)
            print(f"  -> Final Total Loss: {result['final_total_loss']:.6f}")
        except Exception as e:
            print(f"  -> Failed: {e}")

    # Save results
    Path("results").mkdir(exist_ok=True)
    with open("results/hyperparameter_tuning.json", "w") as f:
        json.dump(results, f, indent=2)

    # Find best config
    best = min(results, key=lambda x: x['final_total_loss'])
    print("\n" + "=" * 60)
    print("BEST CONFIGURATION")
    print("=" * 60)
    print(f"Config: {best['config']}")
    print(f"Final Total Loss: {best['final_total_loss']:.6f}")

    with open("results/best_config.json", "w") as f:
        json.dump(best, f, indent=2)

    print("\n✅ Hyperparameter tuning complete!")


if __name__ == "__main__":
    main()