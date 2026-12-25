"""
AeroTwin: Real Dataset Loader
Author: Shubham Malik
Date: 25 December 2026

This module handles loading and preprocessing of real CFD datasets.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path


class CFDDataLoader:
    """Load and preprocess CFD datasets."""

    def __init__(self, data_path):
        self.data_path = data_path
        self.scaler = StandardScaler()

    def load_csv(self):
        """Load CSV dataset."""
        df = pd.read_csv(self.data_path)
        print(f"Loaded dataset: {df.shape}")
        return df

    def normalize(self, df, columns):
        """Normalize specified columns."""
        df_normalized = df.copy()
        df_normalized[columns] = self.scaler.fit_transform(df[columns])
        return df_normalized

    def split_data(self, df, test_size=0.2, random_state=42):
        """Split into train and test sets."""
        np.random.seed(random_state)
        mask = np.random.rand(len(df)) < (1 - test_size)
        train = df[mask]
        test = df[~mask]
        print(f"Train: {len(train)}, Test: {len(test)}")
        return train, test

    def prepare_pinn_data(self, df):
        """Prepare data for PINN training."""
        data = pd.DataFrame({
            'x': df['x_coord'].values,
            'y': df['y_coord'].values,
            't': np.zeros(len(df)),
            'u': df['velocity_u'].values,
            'v': df['velocity_v'].values,
            'p': df['pressure'].values
        })
        return data


if __name__ == "__main__":
    print("CFD Data Loader initialized")
    print("Ready to load real CFD datasets")