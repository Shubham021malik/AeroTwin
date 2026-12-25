"""
AeroTwin: Data Preprocessing Pipeline
Author: Shubham Malik
Date: 26 December 2026

This module handles complete data preprocessing for PINN training:
- Loading data
- Handling missing values
- Normalization
- Train/validation/test split
- Saving processed data
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path


class PreprocessingPipeline:
    """Complete preprocessing pipeline for AeroTwin data."""

    def __init__(self, input_path, output_dir="data/processed"):
        self.input_path = input_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()

    def load_data(self):
        """Load raw dataset."""
        df = pd.read_csv(self.input_path)
        print(f"[1/6] Loaded data: {df.shape}")
        return df

    def handle_missing_values(self, df):
        """Handle missing values using interpolation."""
        missing_before = df.isnull().sum().sum()
        df = df.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
        missing_after = df.isnull().sum().sum()
        print(f"[2/6] Missing values: {missing_before} -> {missing_after}")
        return df

    def remove_outliers(self, df, columns, threshold=3.0):
        """Remove outliers using z-score method."""
        initial_len = len(df)
        z_scores = np.abs((df[columns] - df[columns].mean()) / df[columns].std())
        df = df[(z_scores < threshold).all(axis=1)]
        print(f"[3/6] Outliers removed: {initial_len - len(df)} rows")
        return df

    def normalize_data(self, df):
        """Normalize coordinates and physics variables."""
        coord_cols = ['x_coord', 'y_coord']
        physics_cols = ['velocity_u', 'velocity_v', 'pressure', 'temperature', 'density']

        df_norm = df.copy()
        df_norm[coord_cols] = self.scaler_x.fit_transform(df[coord_cols])
        df_norm[physics_cols] = self.scaler_y.fit_transform(df[physics_cols])
        print(f"[4/6] Data normalized")
        return df_norm

    def split_data(self, df, test_size=0.15, val_size=0.15, random_state=42):
        """Split into train, validation, and test sets."""
        train_val, test = train_test_split(df, test_size=test_size, random_state=random_state)
        train, val = train_test_split(train_val, test_size=val_size / (1 - test_size),
                                      random_state=random_state)
        print(f"[5/6] Split -> Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        return train, val, test

    def save_processed_data(self, train, val, test):
        """Save processed datasets."""
        train.to_csv(self.output_dir / "train.csv", index=False)
        val.to_csv(self.output_dir / "val.csv", index=False)
        test.to_csv(self.output_dir / "test.csv", index=False)
        print(f"[6/6] Saved processed data to {self.output_dir}")

    def run(self):
        """Run complete preprocessing pipeline."""
        print("=" * 50)
        print("AeroTwin: Preprocessing Pipeline")
        print("=" * 50)

        df = self.load_data()
        df = self.handle_missing_values(df)
        df = self.remove_outliers(df, ['velocity_u', 'velocity_v', 'pressure'])
        df = self.normalize_data(df)
        train, val, test = self.split_data(df)
        self.save_processed_data(train, val, test)

        print("\n✅ Preprocessing complete!")
        return train, val, test


if __name__ == "__main__":
    pipeline = PreprocessingPipeline("data/aerotwin_synthetic.csv")
    pipeline.run()