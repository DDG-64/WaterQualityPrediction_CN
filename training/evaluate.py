"""
Comprehensive evaluation and visualization for trained models.

Loads pretrained models and produces:
  - Per-step metrics (NSE, RMSE, MAE) with inverse normalization
  - Station-level NSE analysis (top/bottom 10%)
  - Prediction interval plots with coverage rate/width
  - Per-point metrics grouped by coordinates
  - Optional province-level aggregation

Supports configurable prediction horizons and quantile levels.

Usage examples:
    # 3-day prediction evaluation:
    python -m training.evaluate --data-dir /path/to/split_4h_output \
        --prediction-length 19 --seq-len 12 \
        --quantiles 0.1 0.5 0.9 --step-label "4 hour"

    # 14-day prediction evaluation:
    python -m training.evaluate --data-dir /path/to/split_1day_output \
        --prediction-length 15 --seq-len 1 \
        --quantiles 0.1 0.5 0.9 --step-label "1 day"
"""

import os
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['font.size'] = 17

from models.model import Hierarchical4ModalMultiStepModelQuantile
from models.metrics import calculate_nse, calculate_rmse, calculate_mae
from training.dataset import TARGET_COLUMNS, load_split_data

logger = logging.getLogger(__name__)

# Preset colors for station plots
PLOT_COLORS = ["#D5E8F1", "#ABDDF1", "#CAEBE7", "#A9D9BB",
               "#90B4CF", "#337BAC", "#4FB1B2"]


def darken_color(hex_color, factor=0.7):
    """Darken a hex color by a given factor."""
    hex_color = hex_color.lstrip('#')
    r = int(int(hex_color[0:2], 16) * factor)
    g = int(int(hex_color[2:4], 16) * factor)
    b = int(int(hex_color[4:6], 16) * factor)
    return f'#{r:02X}{g:02X}{b:02X}'


def evaluate_and_collect_metrics(model, loader, device, scaler_target,
                                 target_name, prediction_length,
                                 target_folder=None, quantiles=None,
                                 coords=None, step_label="4 hour",
                                 n_select=20, province_mapping_path=None):
    """Full evaluation with station-level analysis and visualization.

    Args:
        model: Trained model.
        loader: Test DataLoader.
        device: torch.device.
        scaler_target: Fitted MinMaxScaler for target variables.
        target_name: Chinese target column name.
        prediction_length: Number of prediction steps.
        target_folder: Output folder for metrics and plots (None = skip saving).
        quantiles: Quantile levels used during training.
        coords: (n_samples, 2) array of [lon, lat] per sample.
        step_label: X-axis label for plots (e.g. "4 hour" or "1 day").
        n_select: Number of stations to plot for top/bottom NSE groups.
        province_mapping_path: Optional Excel file mapping coordinates to provinces.

    Returns:
        dict with 'overall' (list of per-step metrics) and
        'point_metrics' (list of per-coordinate per-step metrics).
    """
    if quantiles is None:
        quantiles = [0.1, 0.5, 0.9]

    model.eval()
    all_predictions, all_ground_truth, all_masks = [], [], []

    # --- Inference ---
    with torch.no_grad():
        for batch in loader:
            batch_data = [b.to(device) for b in batch]
            batch_mod1, batch_mod2, batch_mod3, batch_mod4, batch_target, batch_mask = batch_data
            outputs = model(batch_mod1, batch_mod2, batch_mod3, batch_mod4)
            all_predictions.append(outputs.cpu().numpy())
            all_ground_truth.append(batch_target.cpu().numpy())
            all_masks.append(batch_mask.cpu().numpy())

    predictions = np.vstack(all_predictions)   # (N, T, n_quantiles)
    ground_truth = np.vstack(all_ground_truth)  # (N, T, 1)
    masks = np.vstack(all_masks)                # (N, T, 1)

    # --- Inverse normalization setup ---
    if hasattr(scaler_target, "feature_names_in_"):
        target_index = list(scaler_target.feature_names_in_).index(target_name)
    else:
        target_index = 0

    n_out = predictions.shape[2]
    median_idx = len(quantiles) // 2 if n_out > 1 else 0
    median_preds = predictions[:, :, median_idx]

    # --- Per-step overall metrics ---
    metrics_list = []
    for step in range(prediction_length):
        pred_step = median_preds[:, step]
        gt_step = ground_truth[:, step, 0]
        mask_step = masks[:, step, 0]
        valid = (mask_step == 1)

        if np.sum(valid) == 0:
            metrics_list.append({
                'target': target_name, 'step': step,
                'nse': np.nan, 'rmse': np.nan, 'mae': np.nan})
            logger.info("Step %d: no valid data", step)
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
        metrics_list.append({
            'target': target_name, 'step': step,
            'nse': nse, 'rmse': rmse, 'mae': mae})
        logger.info("Step %d: NSE=%.4f, RMSE=%.4f, MAE=%.4f", step, nse, rmse, mae)

    # --- Save overall metrics ---
    if target_folder:
        os.makedirs(target_folder, exist_ok=True)
        metrics_path = os.path.join(
            target_folder, f"metrics_{target_name.replace('/', '_')}.xlsx")
        pd.DataFrame(metrics_list).to_excel(metrics_path, index=False)
        logger.info("Overall metrics saved to %s", metrics_path)

    # --- Station-level analysis and plotting ---
    point_metrics = []
    if target_folder and coords is not None and n_out > 1:
        station_nse_list = _compute_station_nse(
            coords, median_preds, ground_truth, masks)

        if station_nse_list:
            selected_high, selected_low = _select_station_groups(
                station_nse_list, ground_truth, scaler_target,
                target_index, prediction_length, n_select)

            _plot_station_group(
                selected_high, predictions, ground_truth, scaler_target,
                target_index, prediction_length, target_folder,
                target_name, n_out, step_label, prefix="nse_high")

            _plot_station_group(
                selected_low, predictions, ground_truth, scaler_target,
                target_index, prediction_length, target_folder,
                target_name, n_out, step_label, prefix="nse_low")

        # Per-point metrics with threading
        point_metrics = _compute_point_metrics(
            coords, median_preds, predictions, ground_truth, masks,
            scaler_target, target_index, prediction_length, n_out)

        if point_metrics:
            pm_df = pd.DataFrame(point_metrics)
            pm_df['coordinate'] = pm_df['coordinate'].astype(str)
            pm_path = os.path.join(
                target_folder,
                f"metrics_points_{target_name.replace('/', '_')}.xlsx")
            pm_df.to_excel(pm_path, index=False)
            logger.info("Point metrics saved to %s", pm_path)

            # Province aggregation
            if province_mapping_path and os.path.exists(province_mapping_path):
                _aggregate_by_province(
                    pm_df, province_mapping_path, target_folder, target_name)

    return {'overall': metrics_list, 'point_metrics': point_metrics}


# ── Internal helpers ──────────────────────────────────────────────────

def _compute_station_nse(coords, median_preds, ground_truth, masks):
    """Group samples by station coordinates and compute per-station NSE."""
    unique_coords, inverse_indices = np.unique(coords, axis=0, return_inverse=True)
    station_list = []

    for idx, coord in enumerate(unique_coords):
        station_indices = np.where(inverse_indices == idx)[0]
        station_preds = median_preds[station_indices, :]
        station_gt = ground_truth[station_indices, :, 0]
        station_masks = masks[station_indices, :, 0]
        valid_mask = (station_masks == 1)
        valid_count = np.sum(valid_mask)

        if valid_count < 10:
            continue

        station_nse = calculate_nse(station_gt[valid_mask], station_preds[valid_mask])
        station_list.append({
            'index': station_indices[0],
            'coordinate': coord,
            'nse': station_nse,
            'valid_count': valid_count,
        })

    return station_list


def _select_station_groups(station_nse_list, ground_truth, scaler_target,
                           target_index, prediction_length, n_select):
    """Select top/bottom NSE stations with enough valid actual data."""
    nse_values = np.array([d['nse'] for d in station_nse_list])
    high_threshold = np.percentile(nse_values, 90)
    low_threshold = np.percentile(nse_values, 10)

    high_group = [d for d in station_nse_list if d['nse'] >= high_threshold]
    low_group = [d for d in station_nse_list if d['nse'] <= low_threshold]

    def has_enough_valid(station):
        rep_idx = station['index']
        dummy_gt = np.zeros((prediction_length, len(scaler_target.min_)))
        dummy_gt[:, target_index] = ground_truth[rep_idx, :, 0]
        gt_inv = scaler_target.inverse_transform(dummy_gt)[:, target_index]
        return np.sum(~np.isnan(gt_inv)) >= 10

    # Expand group if not enough valid stations
    valid_high = [s for s in high_group if has_enough_valid(s)]
    if len(valid_high) < n_select:
        mid = [d for d in station_nse_list if d['nse'] < high_threshold]
        valid_high.extend(
            sorted([s for s in mid if has_enough_valid(s)],
                   key=lambda x: x['nse'], reverse=True))
    selected_high = sorted(valid_high, key=lambda x: x['nse'], reverse=True)[:n_select]

    valid_low = [s for s in low_group if has_enough_valid(s)]
    if len(valid_low) < n_select:
        mid = [d for d in station_nse_list if d['nse'] > low_threshold]
        valid_low.extend(
            sorted([s for s in mid if has_enough_valid(s)],
                   key=lambda x: x['nse']))
    selected_low = sorted(valid_low, key=lambda x: x['nse'])[:n_select]

    logger.info("High NSE group: %d stations, Low NSE group: %d stations",
                len(selected_high), len(selected_low))
    return selected_high, selected_low


def _plot_station_group(stations, predictions, ground_truth, scaler_target,
                        target_index, prediction_length, target_folder,
                        target_name, n_out, step_label, prefix):
    """Plot prediction vs actual for a group of stations."""
    for j, station in enumerate(stations):
        rep_idx = station['index']

        if n_out > 1:
            lower_curve = predictions[rep_idx, :, 0]
            median_curve = predictions[rep_idx, :, 1]
            upper_curve = predictions[rep_idx, :, 2]
        else:
            median_curve = predictions[rep_idx, :, 0]
            lower_curve = upper_curve = median_curve

        # Inverse normalize
        dummy_pred = np.zeros((prediction_length, len(scaler_target.min_)))
        dummy_gt = np.zeros((prediction_length, len(scaler_target.min_)))
        dummy_pred[:, target_index] = median_curve
        dummy_gt[:, target_index] = ground_truth[rep_idx, :, 0]
        pred_inv = scaler_target.inverse_transform(dummy_pred)[:, target_index]
        gt_inv = scaler_target.inverse_transform(dummy_gt)[:, target_index]

        if n_out > 1:
            dummy_lower = np.zeros((prediction_length, len(scaler_target.min_)))
            dummy_upper = np.zeros((prediction_length, len(scaler_target.min_)))
            dummy_lower[:, target_index] = lower_curve
            dummy_upper[:, target_index] = upper_curve
            lower_inv = scaler_target.inverse_transform(dummy_lower)[:, target_index]
            upper_inv = scaler_target.inverse_transform(dummy_upper)[:, target_index]

        valid_idx = np.where(~np.isnan(gt_inv))[0]
        if len(valid_idx) == 0:
            continue

        pred_plot = pred_inv[valid_idx]
        gt_plot = gt_inv[valid_idx]

        # Compute station-level NSE
        denom = np.sum((gt_plot - np.mean(gt_plot)) ** 2)
        nse_plot = 1.0 - np.sum((gt_plot - pred_plot) ** 2) / (denom if denom != 0 else np.nan)

        # Coverage metrics
        coverage_rate = 0.0
        coverage_interval = 0.0
        if n_out > 1:
            lower_plot = lower_inv[valid_idx]
            upper_plot = upper_inv[valid_idx]
            coverage_rate = np.mean((gt_plot >= lower_plot) & (gt_plot <= upper_plot))
            coverage_interval = np.mean(upper_plot - lower_plot)

        # Plot
        color = PLOT_COLORS[j % len(PLOT_COLORS)]
        dark_color = darken_color(color, factor=0.7)

        plt.figure(figsize=(5, 4), dpi=300)
        plt.plot(valid_idx, pred_plot, linewidth=3, color=dark_color, label="Prediction")
        if n_out > 1:
            plt.fill_between(valid_idx, lower_plot, upper_plot, color=color, alpha=0.3)
            plt.plot(valid_idx, lower_plot, linestyle='--', linewidth=2, color=dark_color)
            plt.plot(valid_idx, upper_plot, linestyle='--', linewidth=2, color=dark_color)
        plt.scatter(valid_idx, gt_plot, s=60, color=color, edgecolor='black',
                    zorder=5, label="Actual")
        plt.xlabel(f"Step ({step_label})", fontsize=18)
        plt.title(f"{station['coordinate']} | Prediction vs Actual", fontsize=18)
        plt.legend()

        # Dynamic y-axis
        max_val = max(np.nanmax(pred_plot), np.nanmax(gt_plot))
        if n_out > 1:
            max_val = max(max_val, np.nanmax(upper_plot))

        if target_name == "\u6c34\u6e29(\u2103)":
            plt.ylim(5, 25)
        elif target_name == "\u603b\u6c2e(mg/L)":
            plt.ylim(0, 8)
        else:
            plt.ylim(0, 1.5 * max_val)

        ax = plt.gca()
        ax.tick_params(width=3, labelsize=18)
        for spine in ax.spines.values():
            spine.set_linewidth(3)

        filename = (f"{prefix}_coord_{station['coordinate']}"
                    f"_nse_{nse_plot:.2f}"
                    f"_covrate_{coverage_rate:.2f}"
                    f"_covint_{coverage_interval:.2f}.png")
        plot_path = os.path.join(target_folder, filename)
        plt.savefig(plot_path, bbox_inches='tight', transparent=True, dpi=600)
        plt.close()

        logger.info("Station %s | NSE: %.2f | Coverage: %.2f | Interval: %.2f -> %s",
                     station['coordinate'], nse_plot, coverage_rate,
                     coverage_interval, plot_path)


def _compute_point_metrics(coords, median_preds, predictions, ground_truth,
                           masks, scaler_target, target_index,
                           prediction_length, n_out):
    """Compute per-coordinate per-step metrics using thread pool."""
    unique_coords, inverse_indices = np.unique(coords, axis=0, return_inverse=True)
    coord_to_indices = {
        tuple(coord): np.where(inverse_indices == i)[0]
        for i, coord in enumerate(unique_coords)
    }

    def compute_single(coord, indices):
        results = []
        for step in range(prediction_length):
            pred_step = median_preds[indices, step]
            gt_step = ground_truth[indices, step, 0]
            mask_step = masks[indices, step, 0]
            valid = (mask_step == 1)

            if np.sum(valid) == 0:
                results.append({
                    'coordinate': coord, 'step': step,
                    'nse': np.nan, 'rmse': np.nan, 'mae': np.nan,
                    'coverage': np.nan, 'coverage_width': np.nan})
                continue

            n_valid = np.sum(valid)
            dummy_pred = np.zeros((n_valid, len(scaler_target.min_)))
            dummy_gt = np.zeros((n_valid, len(scaler_target.min_)))
            dummy_pred[:, target_index] = pred_step[valid]
            dummy_gt[:, target_index] = gt_step[valid]
            pred_inv = scaler_target.inverse_transform(dummy_pred)[:, target_index]
            gt_inv = scaler_target.inverse_transform(dummy_gt)[:, target_index]

            nse_val = calculate_nse(gt_inv, pred_inv)
            rmse_val = calculate_rmse(gt_inv, pred_inv)
            mae_val = calculate_mae(gt_inv, pred_inv)

            coverage = np.nan
            coverage_width = np.nan
            if n_out > 1:
                valid_lower = predictions[indices, step, 0][valid]
                valid_upper = predictions[indices, step, 2][valid]
                dummy_lower = np.zeros((n_valid, len(scaler_target.min_)))
                dummy_upper = np.zeros((n_valid, len(scaler_target.min_)))
                dummy_lower[:, target_index] = valid_lower
                dummy_upper[:, target_index] = valid_upper
                lower_inv = scaler_target.inverse_transform(dummy_lower)[:, target_index]
                upper_inv = scaler_target.inverse_transform(dummy_upper)[:, target_index]
                coverage = np.mean((gt_inv >= lower_inv) & (gt_inv <= upper_inv))
                coverage_width = np.mean(upper_inv - lower_inv)

            results.append({
                'coordinate': coord, 'step': step,
                'nse': nse_val, 'rmse': rmse_val, 'mae': mae_val,
                'coverage': coverage, 'coverage_width': coverage_width})
        return results

    all_metrics = []
    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(compute_single, coord, indices)
                   for coord, indices in coord_to_indices.items()]
        for future in futures:
            all_metrics.extend(future.result())

    return all_metrics


def _aggregate_by_province(pm_df, province_mapping_path, target_folder, target_name):
    """Aggregate point metrics by province."""
    mapping_df = pd.read_excel(
        province_mapping_path,
        dtype={'coordinate': str, 'province': str})

    if not {'coordinate', 'province'}.issubset(mapping_df.columns):
        logger.warning("Province mapping must have 'coordinate' and 'province' columns.")
        return

    pm_with_province = pd.merge(
        pm_df, mapping_df[['coordinate', 'province']],
        on='coordinate', how='left')

    province_summary = (
        pm_with_province
        .groupby('province', dropna=True)
        .agg({'nse': 'mean', 'coverage': 'mean', 'coverage_width': 'mean'})
        .reset_index()
        .rename(columns={
            'nse': 'Avg_NSE',
            'coverage': 'Avg_coverage',
            'coverage_width': 'Avg_interval_width'})
    )

    out_path = os.path.join(
        target_folder, f"metrics_province_{target_name.replace('/', '_')}.xlsx")
    province_summary.to_excel(out_path, index=False)
    logger.info("Province metrics saved to %s", out_path)


# ── CLI entry point ───────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained water quality prediction models.")
    parser.add_argument(
        "--data-dir", required=True,
        help="Directory containing scalers.pkl and split_data/ subfolder.")
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory for results (default: same as data-dir).")
    parser.add_argument(
        "--prediction-length", type=int, required=True,
        help="Number of prediction steps (19 for 3-day/4h, 15 for 14-day/daily).")
    parser.add_argument(
        "--seq-len", type=int, required=True,
        help="Input sequence length (12 for 4h, 1 for daily).")
    parser.add_argument(
        "--quantiles", type=float, nargs="+", default=[0.1, 0.5, 0.9],
        help="Quantile levels used during training (default: 0.1 0.5 0.9).")
    parser.add_argument(
        "--step-label", default="4 hour",
        help="X-axis label for plots (default: '4 hour').")
    parser.add_argument(
        "--target-indices", type=int, nargs="+",
        default=list(range(9)),
        help="Indices of target variables to evaluate (0-8, default: all 9).")
    parser.add_argument(
        "--mod1-dim", type=int, default=7)
    parser.add_argument(
        "--mod2-dim", type=int, default=8)
    parser.add_argument(
        "--mod3-dim", type=int, default=18)
    parser.add_argument(
        "--mod4-dim", type=int, default=8)
    parser.add_argument(
        "--batch-size", type=int, default=2048)
    parser.add_argument(
        "--lstm1-hidden", type=int, default=256)
    parser.add_argument(
        "--lstm2-hidden", type=int, default=256)
    parser.add_argument(
        "--transformer-dim", type=int, default=256)
    parser.add_argument(
        "--num-heads", type=int, default=16)
    parser.add_argument(
        "--num-layers", type=int, default=4)
    parser.add_argument(
        "--dropout", type=float, default=0.1)
    parser.add_argument(
        "--num-workers", type=int, default=10)
    parser.add_argument(
        "--n-select", type=int, default=20,
        help="Number of stations to plot per NSE group (default: 20).")
    parser.add_argument(
        "--province-mapping", default=None,
        help="Excel file mapping coordinates to provinces (optional).")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir or args.data_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Device: %s", device)
    logger.info("Quantiles: %s", args.quantiles)
    logger.info("Prediction length: %d, Step label: '%s'",
                args.prediction_length, args.step_label)

    # Load test data only
    _, _, test_samples, scalers = load_split_data(args.data_dir)
    scaler_target = scalers["scaler_target"]

    all_results = []

    for target_idx in args.target_indices:
        target_name = TARGET_COLUMNS[target_idx]
        logger.info("=" * 50)
        logger.info("Evaluating target: %s (index %d)", target_name, target_idx)
        logger.info("=" * 50)

        target_folder = os.path.join(output_dir, target_name.replace('/', '_'))
        os.makedirs(target_folder, exist_ok=True)

        # Build test dataloader
        n = test_samples["mod1"].shape[0]
        x1 = torch.tensor(test_samples["mod1"], dtype=torch.float32).view(
            n, args.seq_len, args.mod1_dim)
        x2 = torch.tensor(test_samples["mod2"], dtype=torch.float32).view(
            n, args.seq_len, args.mod2_dim)
        x3 = torch.tensor(test_samples["mod3"], dtype=torch.float32)
        x4 = torch.tensor(test_samples["mod4"], dtype=torch.float32)
        y = torch.tensor(
            test_samples["target"][:, :, target_idx].reshape(-1, args.prediction_length, 1),
            dtype=torch.float32)
        y_mask = torch.tensor(
            test_samples["target_mask"][:, :, target_idx].reshape(-1, args.prediction_length, 1),
            dtype=torch.float32)

        test_dataset = TensorDataset(x1, x2, x3, x4, y, y_mask)
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)

        # Load pretrained model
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

        model_path = os.path.join(
            output_dir, f"best_model_{target_name.replace('/', '_')}.pth")
        model.load_state_dict(torch.load(model_path, weights_only=True))
        logger.info("Loaded model: %s", model_path)

        metrics_dict = evaluate_and_collect_metrics(
            model, test_loader, device, scaler_target, target_name,
            args.prediction_length,
            target_folder=target_folder,
            quantiles=args.quantiles,
            coords=test_samples.get("coords", None),
            step_label=args.step_label,
            n_select=args.n_select,
            province_mapping_path=args.province_mapping,
        )
        all_results.extend(metrics_dict['overall'])

    # Save combined results
    results_path = os.path.join(output_dir, "results_evaluation.xlsx")
    pd.DataFrame(all_results).to_excel(results_path, index=False)
    logger.info("All evaluation results saved to %s", results_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
