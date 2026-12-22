"""
AeroTwin: Visualization Utilities
Author: Shubham Malik
Date: 13 December 2026

This module provides plotting utilities for PINN results.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_loss_history(history, save_path='results/loss_history.png'):
    """Plot training loss curves."""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(history['total_loss']) + 1)

    plt.plot(epochs, history['total_loss'], label='Total Loss', linewidth=2)
    plt.plot(epochs, history['data_loss'], label='Data Loss', linewidth=2)
    plt.plot(epochs, history['physics_loss'], label='Physics Loss', linewidth=2)

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('PINN Training Loss History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150)
    print(f"Loss plot saved to: {save_path}")
    plt.close()


def plot_velocity_field(x, y, u, v, save_path='results/velocity_field.png'):
    """Plot velocity vector field."""
    plt.figure(figsize=(10, 6))
    plt.quiver(x, y, u, v, alpha=0.7)
    plt.xlabel('X coordinate')
    plt.ylabel('Y coordinate')
    plt.title('Velocity Vector Field')
    plt.savefig(save_path, dpi=150)
    print(f"Velocity field saved to: {save_path}")
    plt.close()


if __name__ == "__main__":
    print("Visualization utilities initialized")