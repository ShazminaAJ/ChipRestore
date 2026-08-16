"""
Shared Dataset for loading paired grayscale HR / degraded-LR images.
Used by train.py.
"""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PairedGrayscaleDataset(Dataset):
    """Loads pre-generated HR/LR pairs from two directories with matching filenames."""

    def __init__(self, hr_dir: str, lr_dir: str):
        hr_files = sorted(f for f in os.listdir(hr_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        if not hr_files:
            raise RuntimeError(f"No images found in {hr_dir}")

        self.pairs = []
        for f in hr_files:
            lr_path = os.path.join(lr_dir, f)
            hr_path = os.path.join(hr_dir, f)
            if os.path.isfile(lr_path):
                self.pairs.append((lr_path, hr_path))

        if not self.pairs:
            raise RuntimeError(f"No matching LR/HR filename pairs between {hr_dir} and {lr_dir}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        lr_path, hr_path = self.pairs[idx]
        lr_img = Image.open(lr_path).convert("L")
        hr_img = Image.open(hr_path).convert("L")

        lr_arr = np.asarray(lr_img, dtype=np.float32) / 255.0
        hr_arr = np.asarray(hr_img, dtype=np.float32) / 255.0

        lr_t = torch.from_numpy(lr_arr).unsqueeze(0)  # 1,H,W
        hr_t = torch.from_numpy(hr_arr).unsqueeze(0)
        return lr_t, hr_t
