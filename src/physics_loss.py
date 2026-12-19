"""
AeroTwin: Physics-Informed Loss Functions
Author: Shubham Malik (Team Leader)
Date: 12 December 2026

This module implements the physics-informed loss functions for PINN training.
The physics loss enforces the Navier-Stokes equations as a soft constraint.
"""

import torch
import torch.nn as nn


class PhysicsLoss(nn.Module):
    """
    Physics-informed loss function for Navier-Stokes equations.

    The total loss is a combination of:
    - Data loss: MSE between predicted and actual values
    - Physics loss: PDE residual (Navier-Stokes equations)
    """

    def __init__(self, lambda_physics=0.1):
        super(PhysicsLoss, self).__init__()
        self.lambda_physics = lambda_physics

    def data_loss(self, u_pred, u_true, v_pred, v_true, p_pred, p_true):
        """Compute data-driven loss (MSE)."""
        loss_u = torch.mean((u_pred - u_true) ** 2)
        loss_v = torch.mean((v_pred - v_true) ** 2)
        loss_p = torch.mean((p_pred - p_true) ** 2)
        return loss_u + loss_v + loss_p

    def navier_stokes_residual(self, model, x, y, t, rho=1.225, mu=1.81e-5):
        """
        Compute Navier-Stokes residual for incompressible flow.

        Continuity equation: ∂u/∂x + ∂v/∂y = 0
        Momentum equations:
            ρ(∂u/∂t + u∂u/∂x + v∂u/∂y) = -∂p/∂x + μ(∂²u/∂x² + ∂²u/∂y²)
            ρ(∂v/∂t + u∂v/∂x + v∂v/∂y) = -∂p/∂y + μ(∂²v/∂x² + ∂²v/∂y²)
        """
        x.requires_grad_(True)
        y.requires_grad_(True)
        t.requires_grad_(True)

        u, v, p = model(x, y, t)

        # First derivatives (autograd)
        u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]
        u_y = torch.autograd.grad(u, y, grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]
        u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]
        v_x = torch.autograd.grad(v, x, grad_outputs=torch.ones_like(v),
                                  create_graph=True, retain_graph=True)[0]
        v_y = torch.autograd.grad(v, y, grad_outputs=torch.ones_like(v),
                                  create_graph=True, retain_graph=True)[0]
        v_t = torch.autograd.grad(v, t, grad_outputs=torch.ones_like(v),
                                  create_graph=True, retain_graph=True)[0]
        p_x = torch.autograd.grad(p, x, grad_outputs=torch.ones_like(p),
                                  create_graph=True, retain_graph=True)[0]
        p_y = torch.autograd.grad(p, y, grad_outputs=torch.ones_like(p),
                                  create_graph=True, retain_graph=True)[0]

        # Second derivatives (for viscous terms)
        u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x),
                                   create_graph=True, retain_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, y, grad_outputs=torch.ones_like(u_y),
                                   create_graph=True, retain_graph=True)[0]
        v_xx = torch.autograd.grad(v_x, x, grad_outputs=torch.ones_like(v_x),
                                   create_graph=True, retain_graph=True)[0]
        v_yy = torch.autograd.grad(v_y, y, grad_outputs=torch.ones_like(v_y),
                                   create_graph=True, retain_graph=True)[0]

        # Continuity residual
        continuity = u_x + v_y

        # Momentum residuals
        momentum_u = rho * (u_t + u * u_x + v * u_y) + p_x - mu * (u_xx + u_yy)
        momentum_v = rho * (v_t + u * v_x + v * v_y) + p_y - mu * (v_xx + v_yy)

        # Total physics residual
        residual = (continuity ** 2).mean() + (momentum_u ** 2).mean() + (momentum_v ** 2).mean()
        return residual

    def forward(self, model, x, y, t, u_true=None, v_true=None, p_true=None):
        """
        Compute total loss = data loss + lambda * physics loss.

        Args:
            model: PINN model
            x, y, t: Coordinate tensors
            u_true, v_true, p_true: Ground truth values (optional)

        Returns:
            total_loss, data_loss, physics_loss
        """
        u_pred, v_pred, p_pred = model(x, y, t)

        # Data loss (only if ground truth is available)
        if u_true is not None:
            data_loss_val = self.data_loss(u_pred, u_true, v_pred, v_true, p_pred, p_true)
        else:
            data_loss_val = torch.tensor(0.0)

        # Physics loss
        physics_loss_val = self.navier_stokes_residual(model, x, y, t)

        # Total loss
        total_loss = data_loss_val + self.lambda_physics * physics_loss_val
        return total_loss, data_loss_val, physics_loss_val


if __name__ == "__main__":
    print("PhysicsLoss module initialized")
    print("Navier-Stokes residual function ready")