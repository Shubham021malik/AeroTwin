"""
AeroTwin: PyTorch Dataset Class
Author: Shubham Malik
Date: 26 December 2026

This module provides PyTorch Dataset classes for PINN training.
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np


class PINNDataset(Dataset):
    """PyTorch Dataset for PINN training."""

    def __init__(self, data_path):
        df = pd.read_csv(data_path)
        self.x = torch.tensor(df['x_coord'].values, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(df['y_coord'].values, dtype=torch.float32).unsqueeze(1)
        self.t = torch.zeros_like(self.x)
        self.u = torch.tensor(df['velocity_u'].values, dtype=torch.float32).unsqueeze(1)
        self.v = torch.tensor(df['velocity_v'].values, dtype=torch.float32).unsqueeze(1)
        self.p = torch.tensor(df['pressure'].values, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return {
            'x': self.x[idx],
            'y': self.y[idx],
            't': self.t[idx],
            'u': self.u[idx],
            'v': self.v[idx],
            'p': self.p[idx]
        }


if __name__ == "__main__":
    print("PINNDataset class initialized")