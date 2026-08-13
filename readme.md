# House Price Prediction with Ensemble Methods

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Models](https://img.shields.io/badge/Models-RF%20%7C%20XGBoost%20%7C%20LightGBM-orange.svg)]()

End-to-end regression pipeline for predicting house prices using ensemble learning methods. This project benchmarks **Random Forest**, **XGBoost**, and **LightGBM** on the California Housing dataset with an optimized evaluation engine that completes full model comparison in under 10 minutes.

## Key Features

- **3 Ensemble Models**: Random Forest (Bagging), XGBoost & LightGBM (Gradient Boosting)
- **Optimized Evaluation**: Cross-validation + holdout test with early stopping & timer monitoring
- **Spatial Feature Engineering**: BedBathRatio, PopPerHousehold, IncomePerRoom
- **Log-Transform Target**: Handles right-skewed price distribution
- **Comprehensive Metrics**: RMSE, MAE, R² with inverse-transform for real-dollar interpretation
- **Residual Diagnostics**: Actual vs Predicted, residual distribution, heteroscedasticity check
- **< 10 Min Runtime**: Full benchmark guaranteed under 10 minutes on standard hardware

## Dataset

Uses the **California Housing Dataset** (`sklearn.datasets.fetch_california_housing`):
- **Samples**: 20,640
- **Features**: 8 numeric features (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude)
- **Target**: Median house value (in $100,000)

> ⚠️ **Note**: The Boston Housing dataset is deprecated due to ethical concerns. This project uses California Housing as the modern, ethical alternative.

## Tech Stack

| Category | Tools |
|----------|-------|
| Core ML | scikit-learn, XGBoost, LightGBM |
| Data | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Environment | Python 3.9+, Jupyter Notebook |

## Quick Start

### Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm