# AeroTwin: PINNs — Presentation Outline

## Slide 1: Title Slide
- Project: AeroTwin: Physics-Informed Neural Networks
- Author: Shubham Malik
- Internship: Data Science & ML, Infotact Solutions
- Date: December 2026

## Slide 2: Agenda
- Problem Statement
- What are PINNs?
- Methodology
- Implementation
- Results
- Conclusion

## Slide 3: Problem Statement
- CFD simulations are computationally expensive
- Need for fast, accurate flow prediction
- Limited data availability in aerospace

## Slide 4: What are PINNs?
- Neural networks + Physics laws
- Loss = Data Loss + Physics Loss
- Mesh-free approach

## Slide 5: Navier-Stokes Equations
- Continuity: ∂u/∂x + ∂v/∂y = 0
- Momentum: ρ(∂u/∂t + u∂u/∂x + v∂u/∂y) = -∂p/∂x + μ∇²u

## Slide 6: PINN Architecture
- Input: (x, y, t)
- Hidden: 4 layers × 64 neurons
- Output: (u, v, p)

## Slide 7: Loss Function
- L_total = L_data + λ × L_physics
- λ = 0.1

## Slide 8: Implementation
- Python + PyTorch
- Modular code structure
- GitHub version control

## Slide 9: Results
- (To be updated with actual metrics)

## Slide 10: Conclusion & Future Work
- PINNs enable physics-aware learning
- Future: Real CFD data, 3D flows, turbulence modeling

## Slide 11: Thank You
- Contact: shubham021malik@gmail.com