# Day 3 Notes - PINN Model Architecture

**Date:** 12 December 2026  
**Author:** Shubham Malik (Team Leader)

## 🎯 What was accomplished today

1. **Created PINN Model (`src/pinn_model.py`)**
   - Fully connected neural network architecture
   - Input: (x, y, t) - 3 dimensions
   - Hidden: 64 neurons, 4 layers, Tanh activation
   - Output: (u, v, p) - velocity components and pressure
   - Xavier weight initialization

2. **Created Physics Loss (`src/physics_loss.py`)**
   - Data loss (MSE)
   - Navier-Stokes residual loss
   - Continuity equation: ∂u/∂x + ∂v/∂y = 0
   - Momentum equations (x and y directions)
   - Composite loss: L = L_data + λ * L_physics

3. **Created Training Pipeline (`src/train.py`)**
   - Adam optimizer
   - Learning rate: 1e-3
   - Epoch-wise loss logging
   - Device support (CPU/CUDA)

## 🧠 Key Technical Concepts

### PINN Architecture
- **Input:** Space-time coordinates (x, y, t)
- **Hidden:** 4 layers × 64 neurons (Tanh)
- **Output:** Physical fields (u, v, p)

### Physics Loss
- **Continuity:** Mass conservation
- **Momentum:** Navier-Stokes equations
- **Autograd:** Automatic differentiation for PDE derivatives

### Loss Function