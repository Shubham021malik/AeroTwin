"""
AeroTwin: Physics-Informed Neural Network (PINN) Model
Author: Shubham Malik (Team Leader)
Date: 12 December 2026

This module defines the PINN architecture for aerospace flow prediction.
"""

import torch
import torch.nn as nn


class PINN(nn.Module):
    """
    Physics-Informed Neural Network for aerospace flow prediction.

    Architecture:
    - Input layer: (x, y, t) coordinates
    - Hidden layers: Fully connected with Tanh activation
    - Output layer: (u, v, p) - velocity components and pressure
    """

    def __init__(self, input_dim=3, hidden_dim=64, output_dim=3, num_layers=4):
        super(PINN, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers

        # Build network layers
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)

        # Initialize weights using Xavier initialization
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, t):
        """
        Forward pass of the PINN.

        Args:
            x: X spatial coordinate tensor
            y: Y spatial coordinate tensor
            t: Time coordinate tensor

        Returns:
            u, v, p: Velocity components and pressure
        """
        inputs = torch.cat([x, y, t], dim=1)
        outputs = self.net(inputs)

        u = outputs[:, 0:1]
        v = outputs[:, 1:2]
        p = outputs[:, 2:3]

        return u, v, p

    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    model = PINN(input_dim=3, hidden_dim=64, output_dim=3, num_layers=4)
    print(f"PINN Model created successfully")
    print(f"Total trainable parameters: {model.count_parameters():,}")

    # Test forward pass
    x = torch.randn(10, 1)
    y = torch.randn(10, 1)
    t = torch.randn(10, 1)
    u, v, p = model(x, y, t)
    print(f"Input shape: {x.shape}")
    print(f"Output shapes: u={u.shape}, v={v.shape}, p={p.shape}")