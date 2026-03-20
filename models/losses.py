"""
Loss functions for quantile regression water quality prediction.

Supports configurable quantile levels (e.g. [0.1, 0.5, 0.9] or [0.05, 0.25, 0.5, 0.75, 0.95]).
"""

import torch


def quantile_loss(pred, target, mask, quantiles=None):
    """Masked quantile regression loss.

    Args:
        pred: (B, prediction_length, n_quantiles) predicted quantile values.
        target: (B, prediction_length, 1) ground truth.
        mask: (B, prediction_length, 1) validity mask (1 = valid, 0 = missing).
        quantiles: list of quantile levels, e.g. [0.1, 0.5, 0.9].
            Must match pred's last dimension. Defaults to [0.1, 0.5, 0.9].

    Returns:
        Scalar loss averaged over valid positions.
    """
    if quantiles is None:
        quantiles = [0.1, 0.5, 0.9]

    target = torch.nan_to_num(target, nan=0.0)
    mask = torch.nan_to_num(mask, nan=0.0)

    target_exp = target.expand_as(pred)
    mask_exp = mask.expand_as(pred)

    loss = 0.0
    for i, q in enumerate(quantiles):
        errors = target_exp[:, :, i] - pred[:, :, i]
        loss_q = torch.max(q * errors, (q - 1) * errors)
        loss += (loss_q * mask_exp[:, :, i]).sum()

    loss = loss / (mask_exp.sum() + 1e-8)
    return loss


def masked_mse_loss(pred, target, mask):
    """Masked MSE loss (only computes at valid positions).

    Args:
        pred: (B, prediction_length, 1) predictions.
        target: (B, prediction_length, 1) ground truth (may contain NaN).
        mask: (B, prediction_length, 1) validity mask.

    Returns:
        Scalar MSE loss over valid positions.
    """
    target_clean = torch.nan_to_num(target, nan=0.0)
    error = (pred - target_clean) ** 2
    error = error * mask
    return error.sum() / (mask.sum() + 1e-8)
