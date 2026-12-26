# Hyperparameter Tuning Report

**Date:** 27 December 2026  
**Author:** Shubham Malik

## 1. Objective
Find the best hyperparameter configuration for the AeroTwin PINN model.

## 2. Hyperparameter Grid

| Parameter | Values Tested |
|-----------|---------------|
| Hidden Dimension | 32, 64, 128 |
| Number of Layers | 3, 4, 5 |
| Learning Rate | 1e-3, 5e-4, 1e-4 |
| Physics Weight (λ) | 0.01, 0.1, 1.0 |
| Epochs | 200 |

## 3. Results

(To be updated after running tuning script)

## 4. Best Configuration

(To be updated)

## 5. Observations

- Higher hidden dimension may improve accuracy but increases training time
- Physics weight (λ) significantly affects convergence
- Learning rate 1e-3 shows stable training