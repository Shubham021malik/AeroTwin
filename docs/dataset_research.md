# Dataset Research - Real CFD Data

**Date:** 25 December 2026  
**Author:** Shubham Malik

## 1. Objective
Find a real aerospace/CFD dataset to replace synthetic data.

## 2. Candidate Datasets

### Dataset 1: NASA CFD Dataset
- Source: NASA Open Data Portal
- Variables: Velocity, pressure, temperature
- Size: Large (multiple GB)
- Format: CSV/HDF5
- Status: Researching

### Dataset 2: Airfoil Flow Dataset
- Source: Kaggle
- Variables: x, y, u, v, pressure
- Size: Medium
- Format: CSV
- Status: Researching

### Dataset 3: Turbulence Modeling Dataset
- Source: Johns Hopkins Turbulence Database
- Variables: 3D velocity fields
- Size: Very large
- Format: HDF5
- Status: Researching

## 3. Selected Dataset
(To be updated after download)

## 4. Data Preprocessing Requirements
- Normalize coordinates to [-1, 1]
- Normalize velocity to zero mean, unit variance
- Handle missing values
- Train/test split (80/20)