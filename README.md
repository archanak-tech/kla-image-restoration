# kla-image-restoration<div align="center">

# 🔬 AI-Based Restoration of Degraded Images for Semiconductor Inspection

**Team [YOUR TEAM NAME]** · SEMICON India Hackathon 2026 · KLA Problem Statement

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Phase%201%20Submission-brightgreen)

*A reproducible restoration pipeline that recovers clean, full-resolution images from inputs degraded by speckle noise, additive Gaussian noise and downsampling — in unknown order and unknown levels.*

</div>

---

## 📌 TL;DR

| | |
|---|---|
| **Task** | NoisyLR → clean GT image restoration |
| **Architecture** | Residual CNN, bicubic-preconditioned input, global residual learning ([details](#-architecture)) |
| **Losses** | Charbonnier + SSIM + Sobel edge-preservation |
| **Metrics (val set)** | PSNR: `__` dB · SSIM: `__` · LPIPS: `__` *(fill in after training)* |
| **Throughput** | `__` images/sec end-to-end on `[your GPU]` *(fill in — see [Runtime](#-runtime--throughput))* |
| **Params** | `~X.XM` |

> Fill in the blanks above **first** once you have real numbers — judges read this table before anything else.

---

## 📂 Repository Structure

repository/
├── README.md <- you are here
├── requirements.txt
├── train.py <- reproducible training entrypoint
├── inference.py <- REQUIRED standalone inference script
├── test_own_image.py <- self-test harness (no hidden GT needed)
├── configs/
│ └── default.yaml <- all hyperparameters, no hardcoded paths
├── src/
│ ├── datasets.py <- paired GT/NoisyLR loader + synthetic augmentation
│ ├── degrade.py <- speckle + gaussian + downsampling pipeline
│ ├── losses.py <- Charbonnier + SSIM + edge loss
│ ├── metrics.py <- PSNR / SSIM / LPIPS / no-reference (NIQE)
│ └── models/
│ └── restoration_net.py <- network architecture
├── weights/ <- final checkpoint(s) go here
└── results/ <- logs, sample outputs, comparison images


---

## ⚡ Quickstart

```bash
# 1. Environment
pip install -r requirements.txt

# 2. Train (reproduces the submitted checkpoint)
python train.py --config configs/default.yaml

# 3. Run inference on any folder of degraded images
python inference.py --input_dir /path/to/degraded --output_dir /path/to/restored \
                     --checkpoint weights/best.pth --config configs/default.yaml

# 4. Self-test on YOUR OWN image (no hidden GT needed)
python test_own_image.py --clean_image sample.jpg --checkpoint weights/best.pth
```

No manual source-code edits or path changes required — everything is passed via CLI arguments and `configs/default.yaml`.

---

## 🧠 Architecture

*(replace this section with your final diagram + 3–4 sentence rationale once finalized)*

The NoisyLR input is bicubic-upsampled to the target resolution before entering the network, so the model only has to learn denoising + detail recovery, not upsampling from scratch — keeping the network small and fast. A global residual connection lets the model predict a *correction* to the bicubic estimate rather than reconstructing the image from nothing, which stabilizes training and speeds convergence.

NoisyLR → bicubic upsample → [Conv → N×ResidualBlock → Conv] → + input → Restored


---

## 🎯 Design Decisions & Rationale

| Decision | Why |
|---|---|
| Single-stage network (not staged denoise→SR) | *(justify with your ablation once you have one)* |
| Charbonnier + SSIM + edge loss | Pure L1/MSE over-smooths; edge loss directly targets "avoid destroying real structure" |
| Random-order synthetic degradation during training | Order is undisclosed by KLA — training on randomized order improves robustness |
| Extra synthetic pairs (30% of each epoch) | Widens training distribution → better generalization to hidden OOD test content |

---

## 📊 Results

### Quantitative (validation split)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Bicubic only (no learning) | `__` | `__` | `__` |
| Baseline (tiny CNN) | `__` | `__` | `__` |
| **Ours (final)** | **`__`** | **`__`** | **`__`** |

### Qualitative

*(insert side-by-side GT / degraded / restored crops here — include at least one failure case, as required)*

---

## ⏱️ Runtime & Throughput

End-to-end timing (disk read → preprocess → CPU→GPU → model → GPU→CPU → postprocess → save), as defined by the problem statement:

| Stage | Time (ms/image) |
|---|---|
| Read | `__` |
| Preprocess | `__` |
| Transfer | `__` |
| Model forward | `__` |
| Postprocess + save | `__` |
| **Total** | **`__`** |

Hardware: `[fill in]` · Batch size: `[fill in]` · Precision: `[FP16/FP32]`

---

## 🔁 Reproducibility

- Seed fixed at `42` (`configs/default.yaml`)
- All hyperparameters versioned in `configs/`
- Per-epoch metrics logged to `results/train_log.csv`
- Checkpoint used for submission: `weights/best.pth` (epoch `__`)

---

## 📚 External Resources Used

| Name | Link | License | Used for |
|---|---|---|---|
| *(none yet — list any pretrained weights / public datasets here)* | | | |

---

## 🚧 Limitations & Next Steps

- *(be honest here — judges reward self-awareness over overclaiming)*
- Next steps: e.g. noise-level conditioning sub-network, model distillation for throughput, test-time self-ensembling.

---

## 👥 Team

| Name      | Role   |
|Archana    |Frontend|
|Kanishka   |UI UX   |
|Afrin Begam|API     |
|Harini     |Backend |
| | |
