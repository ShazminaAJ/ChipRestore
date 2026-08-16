"""
Generates a small synthetic grayscale dataset so the training and evaluation
pipeline can be run and verified end-to-end without the official dataset.

*** IMPORTANT ***
This exists only to make the repository self-contained and reproducible out
of the box during development. For the actual submission, download the
official I4C SEMICON India Hackathon 2026 dataset, drop the ground-truth
grayscale images into data/train_hr and data/test_hr (replacing these
synthetic ones), and re-run train.py — nothing else changes.

Ground-truth images here are procedural grayscale patterns meant to loosely
resemble semiconductor structures (line/via grids, contrast steps, fine
edges). Degraded counterparts apply, together, the three degradations named
in the problem statement:
  1. Speckle noise   (multiplicative, grainy)
  2. Gaussian noise  (additive, hazy)
  3. Spatial resolution reduction (2x downsampling)

Usage:
    python generate_synthetic_data.py
"""

import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HR_SIZE = 128
SCALE = 2
LR_SIZE = HR_SIZE // SCALE

N_TRAIN = 300
N_TEST = 20

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")


def make_chip_like_image(seed: int) -> Image.Image:
    """Procedural grayscale image with grid/line/via-like structures, meant
    to give the network hard edges and periodic fine structure similar to
    semiconductor inspection imagery."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    base = np.full((HR_SIZE, HR_SIZE), rng.randint(60, 140), dtype=np.float32)
    img = Image.fromarray(base.astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(img)

    # Periodic "trace lines" (grid pattern), like metal interconnect lines
    spacing = rng.randint(8, 16)
    line_color = rng.randint(180, 255)
    for x in range(0, HR_SIZE, spacing):
        width = rng.choice([1, 1, 2])
        draw.line([(x, 0), (x, HR_SIZE)], fill=line_color, width=width)
    for y in range(0, HR_SIZE, spacing * rng.choice([1, 2])):
        width = rng.choice([1, 1, 2])
        draw.line([(0, y), (HR_SIZE, y)], fill=line_color - rng.randint(0, 40), width=width)

    # "Via" dots at intersections
    for _ in range(rng.randint(10, 25)):
        cx, cy = rng.randint(0, HR_SIZE), rng.randint(0, HR_SIZE)
        r = rng.randint(2, 5)
        color = rng.randint(0, 255)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)

    arr = np.array(img).astype(np.float32)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    return img


def apply_degradation(hr_img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Applies speckle noise + Gaussian noise + 2x downsampling, in that order,
    to a clean HR grayscale image to produce the degraded LR training input."""
    arr = np.asarray(hr_img, dtype=np.float32) / 255.0

    # 1) Speckle noise: multiplicative
    speckle_strength = rng.uniform(0.05, 0.20)
    speckle = arr * (1 + rng.normal(0, speckle_strength, arr.shape))

    # 2) Gaussian noise: additive
    gauss_strength = rng.uniform(0.02, 0.08)
    gaussian = speckle + rng.normal(0, gauss_strength, arr.shape)

    degraded = np.clip(gaussian, 0, 1)
    degraded_img = Image.fromarray((degraded * 255).astype(np.uint8), mode="L")

    # 3) Spatial resolution reduction (2x downsample via bicubic)
    lr_img = degraded_img.resize((HR_SIZE // SCALE, HR_SIZE // SCALE), Image.BICUBIC)
    return lr_img


def build_split(split: str, n: int, start_seed: int):
    hr_dir = os.path.join(DATA_DIR, f"{split}_hr")
    lr_dir = os.path.join(DATA_DIR, f"{split}_lr")
    os.makedirs(hr_dir, exist_ok=True)
    os.makedirs(lr_dir, exist_ok=True)

    for i in range(n):
        seed = start_seed + i
        rng = np.random.default_rng(seed)
        hr_img = make_chip_like_image(seed)
        lr_img = apply_degradation(hr_img, rng)

        hr_img.save(os.path.join(hr_dir, f"{split}_{i:04d}.png"))
        lr_img.save(os.path.join(lr_dir, f"{split}_{i:04d}.png"))

    print(f"[{split}] wrote {n} HR/degraded-LR pairs -> {hr_dir} , {lr_dir}")


if __name__ == "__main__":
    build_split("train", N_TRAIN, start_seed=0)
    build_split("test", N_TEST, start_seed=100000)
    print("Synthetic dataset generation complete.")
