"""
AeroTwin: Final Model Training
Author: Shubham Malik
Date: 30 December 2026

This script trains the final PINN model using the best architecture
found during architecture comparison.
"""

import torch
import numpy as np
import pandas as pd
import json
from pathlib import Path

from pinn_model import PINN
from physics_loss import PhysicsLoss
from train import train_pinn
from evaluate import evaluate_model, plot_predictions
from visualize import plot_loss_history


def main():
    print("=" * 60)
    print("AeroTwin: Final Model Training")
    print("=" * 60)

    # Load best architecture from comparison results
    with open("results/architecture_comparison.json") as f:
        arch_results = json.load(f)

    best = min(arch_results, key=lambda x: x['final_total_loss'])
    best_config = best['config']
    print(f"Best architecture: {best_config}")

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

    # Initialize final model with best architecture
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PINN(
        input_dim=3,
        hidden_dim=best_config['hidden_dim'],
        output_dim=3,
        num_layers=best_config['num_layers']
    ).to(device)

    physics_loss = PhysicsLoss(lambda_physics=0.1)
    print(f"Model parameters: {model.count_parameters():,}")

    # Train final model for more epochs
    print("\nTraining final model (500 epochs)...")
    history = train_pinn(
        model=model,
        physics_loss=physics_loss,
        data=train_data,
        epochs=500,
        lr=1e-3,
        device=device
    )

    # Save training history
    with open("results/final_training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Evaluate
    print("\nEvaluating final model...")
    metrics, predictions = evaluate_model(model, train_data, device=device)

    with open("results/final_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nFinal Metrics:")
    for key, value in metrics.items():
        print(f"  {key:15s}: {value:.6f}")

    # Generate plots
    plot_loss_history(history, save_path="results/final_loss_history.png")
    plot_predictions(train_data, predictions, save_path="results/final_predictions.png")

    # Save model weights
    torch.save(model.state_dict(), "results/final_model.pth")
    print("\nModel saved to results/final_model.pth")

    print("\n✅ Final training complete!")


if __name__ == "__main__":
    main()