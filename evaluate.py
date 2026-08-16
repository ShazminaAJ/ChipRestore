#!/usr/bin/env python3
"""
Standalone evaluation / inference script.

Loads the trained ChipRestoreNet model and runs it on every image in an
input directory, writing the restored (denoised + 2x super-resolved) output
for each image to an output directory, preserving filenames.

Self-contained: only needs models/chiprestore.py and the trained weights.
Takes no interactive input and requires no manual edits to run — this is the
script used as-is for benchmarking on the H100 GPU.

Usage:
    python evaluate.py \
        --input_dir /path/to/test_images \
        --output_dir /path/to/restored_outputs \
        --weights weights/model.pth
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.chiprestore import build_model

VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_model(weights_path: str, device: torch.device):
    checkpoint = torch.load(weights_path, map_location=device)
    scale_factor = checkpoint.get("scale_factor", 2)
    num_residual_blocks = checkpoint.get("num_residual_blocks", 6)
    base_channels = checkpoint.get("base_channels", 64)
    model = build_model(
        scale_factor=scale_factor,
        num_residual_blocks=num_residual_blocks,
        base_channels=base_channels,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, scale_factor


def load_image_as_tensor(path: str) -> torch.Tensor:
    img = Image.open(path).convert("L")  # grayscale
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0)  # 1,H,W
    return tensor


def save_tensor_as_image(tensor: torch.Tensor, path: str):
    arr = tensor.clamp(0, 1).squeeze(0).cpu().numpy()
    arr = (arr * 255.0).round().astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def main():
    parser = argparse.ArgumentParser(description="Run ChipRestore inference on a directory of images.")
    parser.add_argument("--input_dir", required=True, help="Directory of degraded grayscale input images.")
    parser.add_argument("--output_dir", required=True, help="Directory to write restored images.")
    parser.add_argument(
        "--weights",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "model.pth"),
        help="Path to trained model weights (.pth).",
    )
    parser.add_argument("--device", default=None, choices=[None, "cpu", "cuda"], help="Force device; default auto-detects.")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not os.path.isdir(args.input_dir):
        print(f"ERROR: input_dir does not exist: {args.input_dir}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.weights):
        print(f"ERROR: weights file not found: {args.weights}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading model from {args.weights} onto {device} ...")
    model, scale_factor = load_model(args.weights, device)
    print(f"Model loaded (scale factor: {scale_factor}x, grayscale).")

    image_files = sorted(f for f in os.listdir(args.input_dir) if f.lower().endswith(VALID_EXTS))
    if not image_files:
        print(f"WARNING: no images found in {args.input_dir} with extensions {VALID_EXTS}")
        sys.exit(0)

    print(f"Found {len(image_files)} images. Running inference...")
    total_time = 0.0

    with torch.no_grad():
        for fname in image_files:
            in_path = os.path.join(args.input_dir, fname)
            out_path = os.path.join(args.output_dir, fname)

            lr_tensor = load_image_as_tensor(in_path).unsqueeze(0).to(device)

            t0 = time.time()
            sr_tensor = model(lr_tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.time() - t0
            total_time += elapsed

            save_tensor_as_image(sr_tensor.squeeze(0), out_path)
            print(
                f"  {fname}: {lr_tensor.shape[-2]}x{lr_tensor.shape[-1]} -> "
                f"{sr_tensor.shape[-2]}x{sr_tensor.shape[-1]}  ({elapsed*1000:.1f} ms)"
            )

    avg_ms = (total_time / len(image_files)) * 1000
    print(f"\nDone. Wrote {len(image_files)} restored images to {args.output_dir}")
    print(f"Average inference time: {avg_ms:.2f} ms/image on {device}")


if __name__ == "__main__":
    main()
