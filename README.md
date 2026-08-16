# ChipRestore

**Degradation-Aware Residual Restoration Network for Semiconductor Inspection Images**

Team: **ChipRestore AI** — PSG College of Technology
Problem Statement: *AI-Based Restoration of Degraded Images for Semiconductor Inspection* (I4C — SEMICON India Hackathon 2026)

ChipRestore jointly denoises and 2x super-resolves grayscale semiconductor
inspection images in a single forward pass, instead of treating denoising
and upscaling as separate steps. It targets the three degradations named in
the problem statement together: speckle noise, Gaussian noise, and spatial
resolution reduction.

```
Degraded Image
      |
Feature Extraction (CNN)
      |
Residual Blocks (noise removal + feature recovery)
      |
PixelShuffle x2 (super-resolution)
      |
Edge Refinement
      |
Restored Image
```

> **Note on data:** to keep this repository runnable out-of-the-box with no
> external dataset download, `data/train_hr` and `data/test_hr` are populated
> by `generate_synthetic_data.py` with procedural grayscale patterns (line
> grids + via-like dots) degraded with speckle + Gaussian noise and 2x
> downsampling — approximating, but not replacing, real inspection imagery.
> The shipped `weights/model.pth` was trained on this synthetic set as a
> **working proof-of-pipeline checkpoint**, not a final submission model.
> **Before submitting, replace the synthetic data with the official I4C
> dataset** (paired degraded/ground-truth images) and retrain — the rest of
> the pipeline is unchanged. See "Training on your own data" below.

## Repository structure

```
ChipRestore/
├── README.md
├── train.py                     # training script (reproduces weights/model.pth from scratch)
├── evaluate.py                  # standalone batch evaluation script (used as-is for benchmarking)
├── inference.py                 # single-image convenience wrapper
├── generate_synthetic_data.py   # builds the demo dataset (swap for the official dataset)
├── dataset.py                   # PairedGrayscaleDataset (loads HR/LR pairs)
├── requirements.txt             # full pip freeze
│
├── models/
│   └── chiprestore.py           # ChipRestoreNet architecture
│
├── losses/
│   ├── ssim_loss.py             # SSIM structural-similarity loss
│   └── edge_loss.py             # Sobel edge-aware loss
│
├── weights/
│   └── model.pth                # trained checkpoint (tracked via Git LFS)
│
├── outputs/
│   └── restored/                # evaluate.py output on data/test_lr
│
├── examples/
│   └── comparison_*.png         # degraded / restored / ground-truth strips
│
└── data/
    ├── train_hr, train_lr
    └── test_hr, test_lr
```

## 1. Setup

```bash
git clone <this-repo-url>
cd ChipRestore
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+. Runs on CPU; auto-detects and uses CUDA (e.g. H100) if available — no code changes needed.

## 2. Run the evaluation script (used as-is for benchmarking)

```bash
python evaluate.py \
    --input_dir  data/test_lr \
    --output_dir my_restored_outputs \
    --weights    weights/model.pth
```

- `--input_dir` — directory of degraded grayscale input images (`.png .jpg .jpeg .bmp .tif .tiff`)
- `--output_dir` — directory to write restored images; created if missing
- `--weights` — path to the trained checkpoint (defaults to `weights/model.pth`)
- `--device` — optional, force `cpu` or `cuda` (auto-detects by default)

Prints per-image resolution and inference time plus an average-time summary. Output filenames match input filenames.

### Single-image inference

```bash
python inference.py --input path/to/image.png --output path/to/restored.png
```

## 3. Reproduce training from scratch

```bash
# (Re)generate the synthetic demo dataset (skip if using the official dataset)
python generate_synthetic_data.py

# Train
python train.py \
    --train_hr_dir data/train_hr --train_lr_dir data/train_lr \
    --val_hr_dir   data/test_hr  --val_lr_dir   data/test_lr \
    --epochs 30 --batch_size 16 --lr 1e-3 \
    --lambda_ssim 0.2 --lambda_edge 0.1 \
    --out weights/model.pth
```

Loss: `L_total = L_L1 + lambda1 * L_SSIM + lambda2 * L_edge` (see `losses/`).
Best-val-PSNR checkpoint is saved to `--out` after every epoch that improves.

### Training on your own data

`train.py` expects **pre-paired** HR/degraded-LR images with matching
filenames in separate directories (`--train_hr_dir` / `--train_lr_dir`).
Replace the contents of `data/train_hr` + `data/train_lr` (and the `test_*`
equivalents) with the official dataset's paired images, keeping filenames
aligned between the HR and LR folders, then re-run the training command above.

## 4. Model details

- **Architecture:** CNN feature extraction → 3 residual blocks → PixelShuffle 2x upsampling → residual edge-refinement head (see `models/chiprestore.py`; block/channel counts are configurable via `--num_residual_blocks` / `--base_channels`)
- **Input/output:** single-channel grayscale
- **Scale factor:** 2x (64x64 → 128x128 in the shipped demo)
- **Loss:** joint L1 + SSIM + Sobel edge loss
- **Checkpoint format:** `.pth` (dict with `model_state_dict`, `scale_factor`, `num_residual_blocks`, `base_channels`, `val_psnr`, `epoch`)

## 5. Results (synthetic demo set — placeholder until run on the official dataset)

| Model | PSNR ↑ | SSIM ↑ |
|---|---|---|
| Bicubic upsampling | 21.21 dB | 0.7003 |
| **ChipRestore** | **24.30 dB** | **0.9067** |

- Model size: ~448 KB (demo config: 32 channels, 3 residual blocks)
- Average inference time: ~28–60 ms/image on CPU (single core); expect low single-digit ms on an H100 GPU
- LPIPS is not yet computed here — add `lpips` to `requirements.txt` and score `outputs/restored/` vs `data/test_hr` once the official dataset is used

⚠️ These numbers are from the synthetic demo set only, to prove the pipeline
works end-to-end. **Do not present these as final competition results** —
retrain on the official dataset and regenerate this table before the final
submission/PPT.

## 6. Reproducibility checklist

- [x] Fresh clone + `pip install -r requirements.txt` + `evaluate.py` runs with no edits
- [x] `train.py` reproduces `weights/model.pth` from scratch (fixed seed = 42)
- [x] `evaluate.py` is standalone (not a notebook), takes `--input_dir`/`--output_dir`
- [x] `outputs/restored/` contains actual model outputs on `data/test_lr`
- [x] `requirements.txt` is a full `pip freeze`, not a hand-written list
- [ ] Official I4C dataset substituted for synthetic data and model retrained
- [ ] PSNR / SSIM / LPIPS table regenerated on official dataset
- [ ] Demo video recorded (input → inference → output)

## References

- Zhang et al., *DnCNN: Deep Learning for Image Denoising*
- Ledig et al., *Photo-Realistic Single Image Super-Resolution Using a GAN*
- Shi et al., *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel CNN*
- Wang et al., *Image Quality Assessment: From Error Visibility to Structural Similarity*
