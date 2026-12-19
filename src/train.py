"""
AeroTwin: Training Script for PINN
Author: Shubham Malik (Team Leader)
Date: 12 December 2026

This script handles the training loop for the PINN model.
"""

import torch
import torch.optim as optim
from pinn_model import PINN
from physics_loss import PhysicsLoss
import pandas as pd
import numpy as np


def train_pinn(model, physics_loss, data, epochs=1000, lr=1e-3, device='cpu'):
    """
    Train the PINN model.

    Args:
        model: PINN instance
        physics_loss: PhysicsLoss instance
        data: DataFrame with columns x, y, t, u, v, p
        epochs: Number of training epochs
        lr: Learning rate
        device: Training device (cpu/cuda)

    Returns:
        Training history dictionary
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = {'total_loss': [], 'data_loss': [], 'physics_loss': []}

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        # Prepare batch
        x = torch.tensor(data['x'].values, dtype=torch.float32, device=device).unsqueeze(1)
        y = torch.tensor(data['y'].values, dtype=torch.float32, device=device).unsqueeze(1)
        t = torch.tensor(data['t'].values, dtype=torch.float32, device=device).unsqueeze(1)
        u_true = torch.tensor(data['u'].values, dtype=torch.float32, device=device).unsqueeze(1)
        v_true = torch.tensor(data['v'].values, dtype=torch.float32, device=device).unsqueeze(1)
        p_true = torch.tensor(data['p'].values, dtype=torch.float32, device=device).unsqueeze(1)

        # Forward pass + loss
        total_loss, data_loss_val, physics_loss_val = physics_loss(
            model, x, y, t, u_true, v_true, p_true
        )

        # Backward pass
        total_loss.backward()
        optimizer.step()

        # Logging
        history['total_loss'].append(total_loss.item())
        history['data_loss'].append(data_loss_val.item())
        history['physics_loss'].append(physics_loss_val.item())

        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d}/{epochs} | "
                  f"Total: {total_loss.item():.6f} | "
                  f"Data: {data_loss_val.item():.6f} | "
                  f"Physics: {physics_loss_val.item():.6f}")

    return history


if __name__ == "__main__":
    print("=" * 60)
    print("AeroTwin: PINN Training Pipeline")
    print("=" * 60)

    # Model setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = PINN(input_dim=3, hidden_dim=64, output_dim=3, num_layers=4).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    # Loss setup
    physics_loss = PhysicsLoss(lambda_physics=0.1)

    # Data placeholder (will be loaded from CSV)
    print("Training pipeline initialized successfully")
    print("Ready for dataset loading...")