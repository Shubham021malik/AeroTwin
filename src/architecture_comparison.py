"""
AeroTwin: Architecture Comparison
Author: Shubham Malik
Date: 29 December 2026

This script compares different PINN architectures to find the best one.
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


def run_architecture_experiment(config, train_data, epochs=200, device='cpu'):
    """Run experiment with a specific architecture."""
    model = PINN(
        input_dim=3,
        hidden_dim=config['hidden_dim'],
        output_dim=3,
        num_layers=config['num_layers']
    ).to(device)

    physics_loss = PhysicsLoss(lambda_physics=0.1)

    history = train_pinn(
        model=model,
        physics_loss=physics_loss,
        data=train_data,
        epochs=epochs,
        lr=1e-3,
        device=device
    )

    return {
        'config': config,
        'final_total_loss': history['total_loss'][-1],
        'final_data_loss': history['data_loss'][-1],
        'final_physics_loss': history['physics_loss'][-1],
        'history': history
    }


def main():
    print("=" * 60)
    print("AeroTwin: Architecture Comparison")
    print("=" * 60)

    train_df = pd.read_csv("data/processed/train.csv")
    train_data = pd.DataFrame({
        'x': train_df['x_coord'].values,
        'y': train_df['y_coord'].values,
        't': np.zeros(len(train_df)),
        'u': train_df['velocity_u'].values,
        'v': train_df['velocity_v'].values,
        'p': train_df['pressure'].values
    })

    architectures = [
        {'hidden_dim': 32, 'num_layers': 3},
        {'hidden_dim': 64, 'num_layers': 4},
        {'hidden_dim': 128, 'num_layers': 4},
        {'hidden_dim': 64, 'num_layers': 5},
    ]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = []

    for i, arch in enumerate(architectures, 1):
        print(f"\n[{i}/{len(architectures)}] Testing: {arch}")
        result = run_architecture_experiment(arch, train_data, epochs=200, device=device)
        results.append(result)
        print(f"  Total Loss: {result['final_total_loss']:.6f}")

    results_summary = [
        {k: v for k, v in r.items() if k != 'history'}
        for r in results
    ]
    Path("results").mkdir(exist_ok=True)
    with open("results/architecture_comparison.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    best = min(results_summary, key=lambda x: x['final_total_loss'])
    print("\n" + "=" * 60)
    print("BEST ARCHITECTURE")
    print("=" * 60)
    print(f"Config: {best['config']}")
    print(f"Total Loss: {best['final_total_loss']:.6f}")

    print("\n✅ Architecture comparison complete!")


if __name__ == "__main__":
    main()