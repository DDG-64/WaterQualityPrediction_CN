"""
Evaluation metrics for water quality prediction.

Provides NSE (Nash-Sutcliffe Efficiency), RMSE, and MAE calculations.
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def calculate_nse(y_true, y_pred):
    """Nash-Sutcliffe Efficiency coefficient.

    NSE = 1 - sum((pred - true)^2) / sum((true - mean(true))^2)
    Perfect prediction: NSE = 1; mean prediction: NSE = 0.
    """
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    if denominator == 0:
        return np.nan
    return 1 - np.sum((y_pred - y_true) ** 2) / denominator


def calculate_rmse(y_true, y_pred):
    """Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calculate_mae(y_true, y_pred):
    """Mean Absolute Error."""
    return mean_absolute_error(y_true, y_pred)
