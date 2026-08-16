#!/usr/bin/env python3
"""
Single-image inference convenience wrapper (demo-video / quick-check use).

For batch benchmarking, use evaluate.py instead — this script is a thin
convenience layer around the same model loading / inference logic for
restoring one image at a time (e.g. for the demo video: input -> inference -> output).

Usage:
    python inference.py --input path/to/image.png --output path/to/restored.png \
        --weights weights/model.pth
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_model, load_image_as_tensor, save_tensor_as_image


def main():
    parser = argparse.ArgumentParser(description="Restore a single degraded image with ChipRestoreNet.")
    parser.add_argument("--input", required=True, help="Path to a single degraded input image.")
    parser.add_argument("--output", required=True, help="Path to write the restored image.")
    parser.add_argument(
        "--weights",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "model.pth"),
    )
    parser.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])
    args = parser.parse_args()

    device = torch.device(args.device) if args.device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, scale_factor = load_model(args.weights, device)
    lr_tensor = load_image_as_tensor(args.input).unsqueeze(0).to(device)

    with torch.no_grad():
        sr_tensor = model(lr_tensor)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_tensor_as_image(sr_tensor.squeeze(0), args.output)
    print(f"Restored image ({scale_factor}x) written to {args.output}")


if __name__ == "__main__":
    main()
