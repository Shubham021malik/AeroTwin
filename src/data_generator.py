"""
AeroTwin: Synthetic Aerospace Dataset Generator
Author: Shubham Malik (Team Leader)
Date: 11 December 2026

This script generates synthetic CFD-like data for initial PINN development.
"""

import numpy as np
import pandas as pd
from pathlib import Path

def generate_aerospace_dataset(n_samples=1000, seed=42):
    """Generate synthetic aerospace flow dataset."""
    np.random.seed(seed)
    
    data = {
        'x_coord': np.random.uniform(0, 10, n_samples),
        'y_coord': np.random.uniform(0, 5, n_samples),
        'velocity_u': np.random.normal(50, 10, n_samples),
        'velocity_v': np.random.normal(5, 2, n_samples),
        'pressure': np.random.normal(101325, 5000, n_samples),
        'temperature': np.random.normal(300, 15, n_samples),
        'density': np.random.normal(1.225, 0.05, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Add derived physics quantities
    df['dynamic_pressure'] = 0.5 * df['density'] * (df['velocity_u']**2 + df['velocity_v']**2)
    df['mach_number'] = np.sqrt(df['velocity_u']**2 + df['velocity_v']**2) / np.sqrt(1.4 * 287 * df['temperature'])
    
    return df

def save_dataset(df, output_path):
    """Save dataset to CSV."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to: {output_path}")
    print(f"Shape: {df.shape}")

if __name__ == "__main__":
    df = generate_aerospace_dataset()
    save_dataset(df, "data/aerotwin_synthetic.csv")
    print("\n✅ Data generation complete!")