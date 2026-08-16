"""
Trains ChipRestoreNet from scratch on paired degraded/ground-truth grayscale
images using the joint objective:

    L_total = L_L1 + lambda1 * L_SSIM + lambda2 * L_edge

Usage:
    python train.py \
        --train_hr_dir data/train_hr --train_lr_dir data/train_lr \
        --val_hr_dir   data/test_hr  --val_lr_dir   data/test_lr \
        --epochs 30 --batch_size 16 --lr 1e-3 \
        --out weights/model.pth
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import PairedGrayscaleDataset
from models.chiprestore import build_model
from losses.ssim_loss import SSIMLoss
from losses.edge_loss import EdgeLoss

ROOT = os.path.dirname(os.path.abspath(__file__))


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(1.0 / mse))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_psnr, n = 0.0, 0
    for lr, hr in loader:
        lr, hr = lr.to(device), hr.to(device)
        pred = model(lr)
        total_psnr += psnr(pred, hr) * lr.size(0)
        n += lr.size(0)
    return total_psnr / max(n, 1)


def main():
    parser = argparse.ArgumentParser(description="Train ChipRestoreNet (joint denoise + 2x SR)")
    parser.add_argument("--train_hr_dir", default=os.path.join(ROOT, "data", "train_hr"))
    parser.add_argument("--train_lr_dir", default=os.path.join(ROOT, "data", "train_lr"))
    parser.add_argument("--val_hr_dir", default=os.path.join(ROOT, "data", "test_hr"))
    parser.add_argument("--val_lr_dir", default=os.path.join(ROOT, "data", "test_lr"))
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--num_residual_blocks", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_ssim", type=float, default=0.2)
    parser.add_argument("--lambda_edge", type=float, default=0.1)
    parser.add_argument("--out", default=os.path.join(ROOT, "weights", "model.pth"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = PairedGrayscaleDataset(args.train_hr_dir, args.train_lr_dir)
    val_ds = PairedGrayscaleDataset(args.val_hr_dir, args.val_lr_dir)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(
        scale_factor=args.scale,
        num_residual_blocks=args.num_residual_blocks,
        base_channels=args.base_channels,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    l1_loss = nn.L1Loss()
    ssim_loss = SSIMLoss().to(device)
    edge_loss = EdgeLoss().to(device)

    best_psnr = -1.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = {"total": 0.0, "l1": 0.0, "ssim": 0.0, "edge": 0.0}

        for lr_img, hr_img in train_loader:
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)

            optimizer.zero_grad()
            pred = model(lr_img)

            l_l1 = l1_loss(pred, hr_img)
            l_ssim = ssim_loss(pred, hr_img)
            l_edge = edge_loss(pred, hr_img)
            loss = l_l1 + args.lambda_ssim * l_ssim + args.lambda_edge * l_edge

            loss.backward()
            optimizer.step()

            bs = lr_img.size(0)
            running["total"] += loss.item() * bs
            running["l1"] += l_l1.item() * bs
            running["ssim"] += l_ssim.item() * bs
            running["edge"] += l_edge.item() * bs

        n = len(train_ds)
        val_psnr = evaluate(model, val_loader, device)
        dt = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"total={running['total']/n:.4f} l1={running['l1']/n:.4f} "
            f"ssim={running['ssim']/n:.4f} edge={running['edge']/n:.4f} | "
            f"val_psnr={val_psnr:.2f}dB | {dt:.1f}s"
        )

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "scale_factor": args.scale,
                    "num_residual_blocks": args.num_residual_blocks,
                    "base_channels": args.base_channels,
                    "arch": "ChipRestoreNet",
                    "val_psnr": best_psnr,
                    "epoch": epoch,
                },
                args.out,
            )
            print(f"  -> new best (val_psnr={best_psnr:.2f}dB), saved to {args.out}")

    print(f"Training complete. Best val PSNR: {best_psnr:.2f}dB. Weights saved to {args.out}")


if __name__ == "__main__":
    main()
