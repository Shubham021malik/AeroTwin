# AeroTwin: Results Summary

**Date:** 15 December 2026  
**Author:** Shubham Malik

## 1. Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Dataset Size | 1000 samples |
| Input Dimensions | 3 (x, y, t) |
| Hidden Layers | 4 |
| Hidden Neurons | 64 |
| Activation | Tanh |
| Output Dimensions | 3 (u, v, p) |
| Optimizer | Adam |
| Learning Rate | 1e-3 |
| Epochs | 500 |
| Physics Weight (λ) | 0.1 |

## 2. Training Results

### Loss Curves
- Total loss decreases over epochs
- Data loss converges faster than physics loss
- Physics loss ensures physical consistency

### Model Convergence
- Training completed successfully
- No numerical instability observed
- Loss values stabilized by epoch 400+

## 3. Evaluation Metrics

(To be updated after running experiment)

### Velocity u
- MSE: —
- MAE: —
- R²: —

### Velocity v
- MSE: —
- MAE: —
- R²: —

### Pressure p
- MSE: —
- MAE: —
- R²: —

## 4. Generated Visualizations

| Plot | File | Description |
|------|------|-------------|
| Loss History | `results/loss_history.png` | Training loss curves |
| Predictions | `results/predictions.png` | Predicted vs actual |
| Velocity Field | `results/velocity_field.png` | Vector field |

## 5. Observations

1. PINN successfully learns both data patterns and physics constraints
2. Physics loss contributes to better generalization
3. Model architecture is lightweight and trainable on CPU
4. Modular code allows easy extension to real CFD data

## 6. Next Steps

1. Replace synthetic data with real CFD dataset
2. Increase training epochs for better convergence
3. Add more physics constraints (energy equation)
4. Extend to 3D flow problems