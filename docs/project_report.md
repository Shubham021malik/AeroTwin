# AeroTwin: Physics-Informed Neural Networks (PINNs)
## Project Report

**Author:** Shubham Malik  
**Role:** Data Associate L1 Intern  
**Domain:** Data Science & Machine Learning  
**Company:** Infotact Solutions, Bengaluru  
**Date:** 14 December 2026  

---

## 1. Executive Summary

AeroTwin is a Physics-Informed Neural Network (PINN) project designed for aerospace flow prediction. Unlike traditional neural networks, PINNs incorporate physical laws (Navier-Stokes equations) directly into the training objective, enabling accurate predictions with limited data. This report documents the methodology, implementation, and evaluation of the PINN model.

## 2. Problem Statement

Aerospace flow simulation traditionally relies on Computational Fluid Dynamics (CFD), which is computationally expensive. PINNs offer a mesh-free alternative by learning the underlying physics from data and governing equations simultaneously.

## 3. Methodology

### 3.1 Data Generation
- Synthetic CFD dataset with 1000 samples
- Variables: x, y, u, v, pressure, temperature, density
- Derived quantities: dynamic pressure, Mach number

### 3.2 PINN Architecture
- Input: (x, y, t) — 3 dimensions
- Hidden: 4 layers × 64 neurons (Tanh activation)
- Output: (u, v, p) — velocity components and pressure

### 3.3 Loss Function
$$
\mathcal{L}_{total} = \mathcal{L}_{data} + \lambda \mathcal{L}_{physics}
$$

Where:
- $\mathcal{L}_{data}$: MSE between predicted and actual values
- $\mathcal{L}_{physics}$: Navier-Stokes residual
- $\lambda = 0.1$: Physics weighting parameter

### 3.4 Training
- Optimizer: Adam
- Learning rate: 1e-3
- Epochs: 1000
- Device: CPU/CUDA

## 4. Implementation

| File | Description |
|------|-------------|
| `src/data_generator.py` | Synthetic dataset generation |
| `src/pinn_model.py` | PINN neural network architecture |
| `src/physics_loss.py` | Navier-Stokes residual loss |
| `src/train.py` | Training pipeline |
| `src/evaluate.py` | Model evaluation metrics |
| `src/visualize.py` | Visualization utilities |

## 5. Evaluation Metrics

| Metric | Description |
|--------|-------------|
| MSE | Mean Squared Error |
| MAE | Mean Absolute Error |
| R² | Coefficient of Determination |

## 6. Results

(Results will be updated after full training)

## 7. Conclusion

The AeroTwin PINN implementation demonstrates the integration of physics laws into neural network training. The modular architecture allows easy extension to real CFD datasets and more complex physics equations.

## 8. References

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*, 378, 686-707.
2. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.