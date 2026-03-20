"""
Training script for multi-step water quality prediction.

Supports configurable prediction horizons (3-day at 4h resolution or
14-day at daily resolution) and arbitrary quantile levels.

Usage examples:
    # 3-day prediction (4h resolution, 19 steps, seq_len=12):
    python -m training.train --data-dir /path/to/split_4h_output \
        --prediction-length 19 --seq-len 12 \
        --quantiles 0.1 0.5 0.9

    # 14-day prediction (daily resolution, 15 steps, seq_len=1):
    python -m training.train --data-dir /path/to/split_1day_output \
        --prediction-length 15 --seq-len 1 \
        --quantiles 0.05 0.5 0.95

    # Custom 5-quantile prediction:
    python -m training.train --data-dir /path/to/data \
        --prediction-length 19 --seq-len 12 \
        --quantiles 0.05 0.25 0.5 0.75 0.95
"""

import os
import time
import argparse
import logging

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from models.model import Hierarchical4ModalMultiStepModelQuantile
from models.losses import quantile_loss
from models.metrics import calculate_nse, calculate_rmse, calculate_mae
from training.dataset import TARGET_COLUMNS, load_split_data, build_dataloaders

logger = logging.getLogger(__name__)


def train_model(model, train_loader, val_loader, optimizer, scheduler,
                device, epochs, patience, save_path, quantiles):
    """Train with AMP, early stopping, and learning rate scheduling.

    Args:
        model: The prediction model.
        train_loader, val_loader: DataLoaders.
        optimizer: Optimizer instance.
        scheduler: LR scheduler instance.
        device: torch.device.
        epochs: Maximum training epochs.
        patience: Early stopping patience.
        save_path: Path to save best model weights.
        quantiles: List of quantile levels for loss computation.
    """
    best_val_loss = float('inf')
    early_stop_counter = 0
    use_cuda = device.type == 'cuda'
    scaler = torch.amp.GradScaler(device='cuda') if use_cuda else None

    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            batch_mod1, batch_mod2, batch_mod3, batch_mod4, batch_target, batch_mask = [
                b.to(device) for b in batch]

            optimizer.zero_grad()

            if use_cuda:
                with torch.amp.autocast(device_type='cuda'):
                    pred = model(batch_mod1, batch_mod2, batch_mod3, batch_mod4)
                    loss = quantile_loss(pred, batch_target, batch_mask, quantiles)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(batch_mod1, batch_mod2, batch_mod3, batch_mod4)
                loss = quantile_loss(pred, batch_target, batch_mask, quantiles)
                loss.backward()
                optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch_data = [b.to(device) for b in batch]
                batch_mod1, batch_mod2, batch_mod3, batch_mod4, batch_target, batch_mask = batch_data
                if use_cuda:
                    with torch.amp.autocast(device_type='cuda'):
                        pred = model(batch_mod1, batch_mod2, batch_mod3, batch_mod4)
                        loss = quantile_loss(pred, batch_target, batch_mask, quantiles)
                else:
                    pred = model(batch_mod1, batch_mod2, batch_mod3, batch_mod4)
                    loss = quantile_loss(pred, batch_target, batch_mask, quantiles)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        elapsed = time.time() - epoch_start
        logger.info("Epoch %d: Train Loss = %.6f, Val Loss = %.6f, Time = %.2f sec",
                     epoch + 1, train_loss, val_loss, elapsed)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), save_path)
            logger.info("Saved best model at epoch %d", epoch + 1)
        else:
            early_stop_counter += 1

        if early_stop_counter >= patience:
            logger.info("Early stopping triggered at epoch %d.", epoch + 1)
            break

        scheduler.step()


def evaluate_simple(model, loader, device, scaler_target, target_name,
                    prediction_length, quantile_index=1):
    """Quick per-step evaluation with inverse normalization.

    Args:
        model: Trained model.
        loader: Test DataLoader.
        device: torch.device.
        scaler_target: Fitted MinMaxScaler for target variables.
        target_name: Chinese target column name.
        prediction_length: Number of prediction steps.
        quantile_index: Which quantile to use as point prediction (default 1 = median).

    Returns:
        List of dicts with per-step NSE, RMSE, MAE.
    """
    model.eval()
    all_preds, all_gt, all_masks = [], [], []

    with torch.no_grad():
        for batch in loader:
            batch_data = [b.to(device) for b in batch]
            batch_mod1, batch_mod2, batch_mod3, batch_mod4, batch_target, batch_mask = batch_data
            pred = model(batch_mod1, batch_mod2, batch_mod3, batch_mod4)
            outputs = pred[:, :, quantile_index].unsqueeze(-1)
            all_preds.append(outputs.cpu().numpy())
            all_gt.append(batch_target.cpu().numpy())
            all_masks.append(batch_mask.cpu().numpy())

    predictions = np.vstack(all_preds)
    ground_truth = np.vstack(all_gt)
    masks = np.vstack(all_masks)

    if hasattr(scaler_target, "feature_names_in_"):
        target_index = list(scaler_target.feature_names_in_).index(target_name)
    else:
        target_index = 0

    results = []
    for step in range(prediction_length):
        pred_step = predictions[:, step, 0]
        gt_step = ground_truth[:, step, 0]
        mask_step = masks[:, step, 0]
        valid = mask_step == 1

        if np.sum(valid) == 0:
            logger.info("Step %d: no valid data", step)
            results.append({"step": step, "nse": np.nan, "rmse": np.nan, "mae": np.nan})
            continue

        n_valid = np.sum(valid)
        dummy_pred = np.zeros((n_valid, len(scaler_target.min_)))
        dummy_gt = np.zeros((n_valid, len(scaler_target.min_)))
        dummy_pred[:, target_index] = pred_step[valid]
        dummy_gt[:, target_index] = gt_step[valid]

        pred_inv = scaler_target.inverse_transform(dummy_pred)[:, target_index]
        gt_inv = scaler_target.inverse_transform(dummy_gt)[:, target_index]

        nse = calculate_nse(gt_inv, pred_inv)
        rmse = calculate_rmse(gt_inv, pred_inv)
        mae = calculate_mae(gt_inv, pred_inv)

        logger.info("Step %d (t+%d): NSE=%.4f, RMSE=%.4f, MAE=%.4f",
                     step, step, nse, rmse, mae)
        results.append({"step": step, "nse": nse, "rmse": rmse, "mae": mae})

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train multi-step water quality prediction models.")
    parser.add_argument(
        "--data-dir", required=True,
        help="Directory containing scalers.pkl and split_data/ subfolder.")
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory for models and results (default: same as data-dir).")
    parser.add_argument(
        "--prediction-length", type=int, required=True,
        help="Number of prediction steps (19 for 3-day/4h, 15 for 14-day/daily).")
    parser.add_argument(
        "--seq-len", type=int, required=True,
        help="Input sequence length (12 for 4h, 1 for daily).")
    parser.add_argument(
        "--quantiles", type=float, nargs="+", default=[0.1, 0.5, 0.9],
        help="Quantile levels for regression (default: 0.1 0.5 0.9).")
    parser.add_argument(
        "--target-indices", type=int, nargs="+",
        default=list(range(9)),
        help="Indices of target variables to train (0-8, default: all 9).")
    parser.add_argument(
        "--mod1-dim", type=int, default=7,
        help="Feature dimension of modality 1 (default: 7).")
    parser.add_argument(
        "--mod2-dim", type=int, default=8,
        help="Feature dimension of modality 2 (default: 8).")
    parser.add_argument(
        "--mod3-dim", type=int, default=18,
        help="Feature dimension of modality 3 (default: 18).")
    parser.add_argument(
        "--mod4-dim", type=int, default=8,
        help="Feature dimension of modality 4 (default: 8).")
    parser.add_argument(
        "--batch-size", type=int, default=2048,
        help="Training batch size (default: 2048).")
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Maximum training epochs (default: 100).")
    parser.add_argument(
        "--patience", type=int, default=20,
        help="Early stopping patience (default: 20).")
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Initial learning rate (default: 1e-4).")
    parser.add_argument(
        "--lr-step-size", type=int, default=50,
        help="StepLR step size (default: 50).")
    parser.add_argument(
        "--lr-gamma", type=float, default=0.1,
        help="StepLR gamma (default: 0.1).")
    parser.add_argument(
        "--lstm1-hidden", type=int, default=256,
        help="LSTM hidden size for modality 1 (default: 256).")
    parser.add_argument(
        "--lstm2-hidden", type=int, default=256,
        help="LSTM hidden size for modality 2 (default: 256).")
    parser.add_argument(
        "--transformer-dim", type=int, default=256,
        help="Transformer dimension (default: 256).")
    parser.add_argument(
        "--num-heads", type=int, default=16,
        help="Number of attention heads (default: 16).")
    parser.add_argument(
        "--num-layers", type=int, default=4,
        help="Number of transformer decoder layers (default: 4).")
    parser.add_argument(
        "--dropout", type=float, default=0.1,
        help="Dropout rate (default: 0.1).")
    parser.add_argument(
        "--num-workers", type=int, default=10,
        help="DataLoader workers (default: 10).")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir or args.data_dir
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    logger.info("Quantiles: %s", args.quantiles)
    logger.info("Prediction length: %d, Sequence length: %d",
                args.prediction_length, args.seq_len)

    # Load data
    train_samples, val_samples, test_samples, scalers = load_split_data(args.data_dir)
    scaler_target = scalers["scaler_target"]

    all_results = []

    for target_idx in args.target_indices:
        target_name = TARGET_COLUMNS[target_idx]
        logger.info("=" * 50)
        logger.info("Training for target: %s (index %d)", target_name, target_idx)
        logger.info("=" * 50)

        # Build data loaders
        train_loader, val_loader, test_loader = build_dataloaders(
            train_samples, val_samples, test_samples,
            target_index=target_idx,
            seq_len=args.seq_len,
            mod1_dim=args.mod1_dim,
            mod2_dim=args.mod2_dim,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

        # Initialize model
        model = Hierarchical4ModalMultiStepModelQuantile(
            mod1_raw_dim=args.mod1_dim,
            mod2_raw_dim=args.mod2_dim,
            mod3_raw_dim=args.mod3_dim,
            mod4_raw_dim=args.mod4_dim,
            prediction_length=args.prediction_length,
            target_dim=1,
            n_quantiles=len(args.quantiles),
            lstm1_hidden=args.lstm1_hidden,
            lstm2_hidden=args.lstm2_hidden,
            transformer_dim=args.transformer_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)

        model_path = os.path.join(
            output_dir, f"best_model_{target_name.replace('/', '_')}.pth")

        # Train
        train_model(model, train_loader, val_loader, optimizer, scheduler,
                     device, args.epochs, args.patience, model_path, args.quantiles)

        # Evaluate
        model.load_state_dict(torch.load(model_path, weights_only=True))
        logger.info("Loaded best model for: %s", target_name)

        # Median quantile index (middle of the quantile list)
        median_idx = len(args.quantiles) // 2
        step_results = evaluate_simple(
            model, test_loader, device, scaler_target,
            target_name, args.prediction_length, quantile_index=median_idx)

        for r in step_results:
            r["target"] = target_name
        all_results.extend(step_results)

    # Save summary
    results_path = os.path.join(output_dir, "results_multistep.xlsx")
    pd.DataFrame(all_results).to_excel(results_path, index=False)
    logger.info("All results saved to %s", results_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
