"""
AeroTwin: Model Evaluation Script
Author: Shubham Malik
Date: 13 December 2026

This script evaluates the trained PINN model using standard metrics.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pinn_model import PINN


def evaluate_model(model, data, device='cpu'):
    """
    Evaluate the PINN model on test data.

    Args:
        model: Trained PINN model
        data: DataFrame with columns x, y, t, u, v, p
        device: Evaluation device

    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    model.to(device)

    with torch.no_grad():
        x = torch.tensor(data['x'].values, dtype=torch.float32, device=device).unsqueeze(1)
        y = torch.tensor(data['y'].values, dtype=torch.float32, device=device).unsqueeze(1)
        t = torch.tensor(data['t'].values, dtype=torch.float32, device=device).unsqueeze(1)

        u_pred, v_pred, p_pred = model(x, y, t)

    u_pred = u_pred.cpu().numpy().flatten()
    v_pred = v_pred.cpu().numpy().flatten()
    p_pred = p_pred.cpu().numpy().flatten()

    u_true = data['u'].values
    v_true = data['v'].values
    p_true = data['p'].values

    metrics = {}
    for name, pred, true in [('u', u_pred, u_true),
                              ('v', v_pred, v_true),
                              ('p', p_pred, p_true)]:
        metrics[f'{name}_mse'] = mean_squared_error(true, pred)
        metrics[f'{name}_mae'] = mean_absolute_error(true, pred)
        metrics[f'{name}_r2'] = r2_score(true, pred)

    return metrics, (u_pred, v_pred, p_pred)


def plot_predictions(data, predictions, save_path='results/predictions.png'):
    """Plot predicted vs actual values for all output variables."""
    u_pred, v_pred, p_pred = predictions

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # u component
    axes[0, 0].scatter(data['u'], u_pred, alpha=0.5, s=10)
    axes[0, 0].plot([data['u'].min(), data['u'].max()],
                    [data['u'].min(), data['u'].max()], 'r--')
    axes[0, 0].set_title('Velocity u: Predicted vs Actual')
    axes[0, 0].set_xlabel('Actual')
    axes[0, 0].set_ylabel('Predicted')

    # v component
    axes[0, 1].scatter(data['v'], v_pred, alpha=0.5, s=10)
    axes[0, 1].plot([data['v'].min(), data['v'].max()],
                    [data['v'].min(), data['v'].max()], 'r--')
    axes[0, 1].set_title('Velocity v: Predicted vs Actual')
    axes[0, 1].set_xlabel('Actual')
    axes[0, 1].set_ylabel('Predicted')

    # p component
    axes[0, 2].scatter(data['p'], p_pred, alpha=0.5, s=10)
    axes[0, 2].plot([data['p'].min(), data['p'].max()],
                    [data['p'].min(), data['p'].max()], 'r--')
    axes[0, 2].set_title('Pressure: Predicted vs Actual')
    axes[0, 2].set_xlabel('Actual')
    axes[0, 2].set_ylabel('Predicted')

    # Error distributions
    axes[1, 0].hist(u_pred - data['u'], bins=30, alpha=0.7)
    axes[1, 0].set_title('u Error Distribution')

    axes[1, 1].hist(v_pred - data['v'], bins=30, alpha=0.7)
    axes[1, 1].set_title('v Error Distribution')

    axes[1, 2].hist(p_pred - data['p'], bins=30, alpha=0.7)
    axes[1, 2].set_title('p Error Distribution')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved to: {save_path}")
    plt.close()


if __name__ == "__main__":
    print("Evaluation module initialized")
    print("Ready for model evaluation")