"""
Dataset loading utilities for training and evaluation.

Loads split pickle files produced by data_splitting scripts and
constructs PyTorch DataLoaders with configurable parameters.
"""

import os
import pickle
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

# 9 water quality target variables
TARGET_COLUMNS = [
    "\u9ad8\u9530\u9178\u76d0\u6307\u6570(mg/L)",
    "\u6c34\u6e29(\u2103)",
    "pH(\u65e0\u91cf\u7eb2)",
    "\u6eb6\u89e3\u6c27(mg/L)",
    "\u7535\u5bfc\u7387(\u03bcS/cm)",
    "\u6d4a\u5ea6(NTU)",
    "\u6c28\u6c2e(mg/L)",
    "\u603b\u78f7(mg/L)",
    "\u603b\u6c2e(mg/L)",
]


def load_split_data(base_path):
    """Load train/val/test splits and scalers from pickle files.

    Args:
        base_path: Directory containing scalers.pkl and split_data/ subfolder.

    Returns:
        (train_samples, val_samples, test_samples, scalers) tuple.
        Each sample dict has keys: mod1, mod2, mod3, mod4, coords, target, target_mask.
    """
    split_folder = os.path.join(base_path, "split_data")

    with open(os.path.join(split_folder, "train_samples.pkl"), "rb") as f:
        train_samples = pickle.load(f)
    with open(os.path.join(split_folder, "val_samples.pkl"), "rb") as f:
        val_samples = pickle.load(f)
    with open(os.path.join(split_folder, "test_samples.pkl"), "rb") as f:
        test_samples = pickle.load(f)
    with open(os.path.join(base_path, "scalers.pkl"), "rb") as f:
        scalers = pickle.load(f)

    logger.info("Loaded splits: train=%d, val=%d, test=%d",
                train_samples["mod1"].shape[0],
                val_samples["mod1"].shape[0],
                test_samples["mod1"].shape[0])
    return train_samples, val_samples, test_samples, scalers


def build_dataloaders(train_samples, val_samples, test_samples,
                      target_index, seq_len, mod1_dim, mod2_dim,
                      batch_size=2048, num_workers=10):
    """Build train/val/test DataLoaders for a single target variable.

    Args:
        train_samples, val_samples, test_samples: dicts from load_split_data.
        target_index: Index into the 9-target array for the current variable.
        seq_len: Input sequence length (12 for 4h, 1 for 1day).
        mod1_dim: Feature dimension of modality 1 (7).
        mod2_dim: Feature dimension of modality 2 (8).
        batch_size: Batch size for DataLoader.
        num_workers: Number of data loading workers.

    Returns:
        (train_loader, val_loader, test_loader) tuple.
    """
    loaders = {}
    for name, samples in [("train", train_samples),
                           ("val", val_samples),
                           ("test", test_samples)]:
        n = samples["mod1"].shape[0]
        x1 = torch.tensor(samples["mod1"], dtype=torch.float32).view(n, seq_len, mod1_dim)
        x2 = torch.tensor(samples["mod2"], dtype=torch.float32).view(n, seq_len, mod2_dim)
        x3 = torch.tensor(samples["mod3"], dtype=torch.float32)
        x4 = torch.tensor(samples["mod4"], dtype=torch.float32)
        y = torch.tensor(
            np.expand_dims(samples["target"][:, :, target_index], axis=-1),
            dtype=torch.float32)
        y_mask = torch.tensor(
            np.expand_dims(samples["target_mask"][:, :, target_index], axis=-1),
            dtype=torch.float32)

        dataset = TensorDataset(x1, x2, x3, x4, y, y_mask)
        shuffle = (name == "train")
        loaders[name] = DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, pin_memory=True)

    return loaders["train"], loaders["val"], loaders["test"]
