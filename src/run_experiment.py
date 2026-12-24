"""
AeroTwin: Complete Experiment Runner
Author: Shubham Malik
Date: 15 December 2026

This script runs the complete PINN experiment:
1. Generate synthetic dataset
2. Train PINN model
3. Evaluate model
4. Save results and plots
"""

import torch
import numpy as np
import pandas as pd
import json
import os
from pathlib import Path

from data_generator import generate_aerospace_dataset
from pinn_model import PINN
from physics_loss import PhysicsLoss
from train import train_pinn
from evaluate import evaluate_model, plot_predictions
from visualize import plot_loss_history, plot_velocity_field


def prepare_training_data(df):
    """Convert DataFrame to training format."""
    data = {
        'x': df['x_coord'].values,
        'y': df['y_coord'].values,
        't': np.zeros(len(df)),  # Steady-state: t=0
        'u': df['velocity_u'].values,
        'v': df['velocity_v'].values,
        'p': df['pressure'].values
    }
    return pd.DataFrame(data)


def main():
    print("=" * 60)
    print("AeroTwin: PINN Complete Experiment")
    print("=" * 60)

    # Create output directories
    Path("results").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    # Step 1: Generate dataset
    print("\n[1/5] Generating synthetic dataset...")
    df = generate_aerospace_dataset(n_samples=1000, seed=42)
    df.to_csv("data/aerotwin_synthetic.csv", index=False)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # Step 2: Prepare training data
    print("\n[2/5] Preparing training data...")
    train_df = prepare_training_data(df)
    print(f"Training samples: {len(train_df)}")

    # Step 3: Initialize model and loss
    print("\n[3/5] Initializing PINN model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = PINN(input_dim=3, hidden_dim=64, output_dim=3, num_layers=4).to(device)
    physics_loss = PhysicsLoss(lambda_physics=0.1)
    print(f"Model parameters: {model.count_parameters():,}")

    # Step 4: Train model
    print("\n[4/5] Training PINN model...")
    history = train_pinn(
        model=model,
        physics_loss=physics_loss,
        data=train_df,
        epochs=500,
        lr=1e-3,
        device=device
    )

    # Save training history
    with open("results/training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Training history saved to results/training_history.json")

    # Step 5: Evaluate model
    print("\n[5/5] Evaluating model...")
    metrics, predictions = evaluate_model(model, train_df, device=device)

    # Save metrics
    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Metrics saved to results/metrics.json")

    # Print metrics
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for key, value in metrics.items():
        print(f"{key:15s}: {value:.6f}")

    # Generate plots
    print("\nGenerating plots...")
    plot_loss_history(history, save_path="results/loss_history.png")
    plot_predictions(train_df, predictions, save_path="results/predictions.png")

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE!")
    print("=" * 60)
    print("Results saved in: results/")


if __name__ == "__main__":
    main()