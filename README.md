<h1 align="center">Magnitude-preserving Discriminators Enable Efficient GANs (R3GAN2)</h1>

<h3 align="center">Official PyTorch Implementation · NeurIPS 2026</h3>

<h4 align="center">
  Nick Yiwen Huang, Jackson Woodleigh<sup>*</sup>, Aaron Gokaslan<sup>*†</sup>, Xinjie Yi<sup>‡</sup>, James Tompkin
</h4>

<p align="center">
  <i>Brown University &emsp; <sup>†</sup>Modal &emsp; <sup>‡</sup>Independent &emsp; <sup>*</sup>Equal contribution</i>
</p>

<p align="center">
  <a href="https://github.com/brownvc/R3GAN2/releases/download/paper/r3gan2.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b"></a>
  <a href="https://arxiv.org/abs/2612.25388"><img src="https://img.shields.io/badge/arXiv-2612.25388-b31b1b"></a>
  <a href="https://openreview.net/forum?id=fnr7DvbHE3"><img src="https://img.shields.io/badge/OpenReview-NeurIPS_2026-8c1b13"></a>
  <a href="https://visual.cs.brown.edu/r3gan2"><img src="https://img.shields.io/badge/Project-Page-1f6feb"></a>
  <a href="https://huggingface.co/collections/brownvc/r3gan2"><img src="https://img.shields.io/badge/🤗-Weights-ffcc00"></a>
</p>

https://github.com/user-attachments/assets/7c0a59ca-019f-40bf-a450-90ed22af8283

**Try it in your browser:** the [ImageNet GANdscape](https://visual.cs.brown.edu/projects/r3gan2-webpage/map.html) lets you explore the ImageNet model's classes on a map, on your own GPU with WebGPU, with no installation.

## Implementations: Optimized (Root) vs [`R3GAN2-didactic/`](R3GAN2-didactic/)

This repository provides two interchangeable implementations of the same model and training recipe: a high-throughput **optimized** backend at the repository root for full-scale training, and a **didactic** pure-PyTorch reference in [`R3GAN2-didactic/`](R3GAN2-didactic/) written for readability and directly following the paper.

| | Root (`.`) — Optimized (High-Throughput) | [`R3GAN2-didactic/`](R3GAN2-didactic/) — Didactic Reference |
| --- | --- | --- |
| **Best for** | Full-scale training & fast sampling | Understanding the method, modifying layers, ablations, any-GPU inference |
| **Backend** | Explicit BF16/FP32 mixed precision, explicit discriminator VJP, custom CUDA/CUTLASS kernels | Clean PyTorch + autograd gradient penalties |
| **GPU support** | NVIDIA `sm80` (A100), `sm86` (A6000), `sm89` (L40S), `sm90` (H100), `sm100` (B200), `sm120` (RTX PRO 6000 Blackwell) | Any PyTorch CUDA GPU |
| **Training speed** | **14×–60× faster step** (up to **209× faster gradient penalties** on B200) | 1× baseline |

- **Checkpoint & CLI compatible:** Both implementations share the same `train.py` CLI, parameter layout, optimizer state, and EMA snapshot format; checkpoints can be resumed interchangeably between the root implementation and [`R3GAN2-didactic/`](R3GAN2-didactic/) (note that FP32 vs. BF16 trunk arithmetic changes the exact numerical trajectory).

## Pretrained Models & Results

All models are trained from scratch without pretrained discriminator features or guidance, and evaluated at **1 NFE** over 50k samples (mean of 5 seeds, `100–104`).

| Model | Dataset | Domain | Params | TFLOPs | FID ↓ | Checkpoint |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **R3GAN2-S** | ImageNet 256×256 | FLUX.2 AE | 17 M | 0.64\* | **2.12** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-ImageNet-256x256-S) |
| **R3GAN2-M** | ImageNet 256×256 | FLUX.2 AE | 61 M | 0.67\* | **1.60** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-ImageNet-256x256-M) |
| **R3GAN2-L** | ImageNet 256×256 | FLUX.2 AE | 131 M | 0.73\* | **1.52** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-ImageNet-256x256-L) |
| **R3GAN2** | CIFAR-10 | Pixel | 17 M | 0.015 | **1.65** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-CIFAR10) |
| **R3GAN2** | FFHQ 256×256 | Pixel | 27 M | 0.18 | **2.19** | [Hugging Face](https://huggingface.co/brownvc/R3GAN2-FFHQ-256x256) |

\*Includes 0.62 TFLOPs for the frozen FLUX.2 AE decode (generator alone is 0.02–0.11 TFLOPs). ImageNet FID uses ADM reference statistics.

With the distilled [TAEF2](https://huggingface.co/madebyollin/taef2) decoder (0.036 TFLOPs) in place of the FLUX.2 AE decoder, R3GAN2-S needs 0.05 TFLOPs per image, at an FID of 2.76 instead of 2.12. Our [web demo](https://visual.cs.brown.edu/projects/r3gan2-webpage/map.html) uses it for an intermediate fast decode before refinement with the full FLUX.2 AE decoder, to generate ImageNet images in real time in the browser.

## Setup

### Base environment

Tested on Linux with Python 3.12, PyTorch 2.11 (`cu128`), and CUDA 12.8/12.9; `requirements.txt` pins that
environment. Every script needs an NVIDIA GPU, also with `--reference`.

```bash
git clone https://github.com/brownvc/R3GAN2.git
cd R3GAN2
pip install -r requirements.txt
# CLIP: needed by evaluate_checkpoint.py's default metrics, its --download, and reproduce.py
pip install --no-build-isolation git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
```

### CUDA/CUTLASS kernel setup (root implementation)

The custom CUDA kernels require a header-only checkout of [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) 4.6.0, the version they were written and tested against (no CUTLASS build step is needed):

```bash
git clone --depth 1 --branch v4.6.0 https://github.com/NVIDIA/cutlass.git ~/cutlass-4.6.0
export CUTLASS_DIR=~/cutlass-4.6.0                 # defaults to ~/cutlass-main if unset
export R3GAN2_KERNEL_CACHE=~/.cache/r3gan2/kernels   # optional cache override

# Recommended: prebuild kernels before multi-GPU training (avoids NCCL timeouts during JIT)
python R3GAN2/kernels/prebuild.py --arch sm100      # sm80 | sm86 | sm89 | sm90 | sm100 | sm120
```

Without a prebuild, the first run on a GPU builds its kernels, which needs `nvcc` and the CUTLASS checkout. On a GPU not listed above, or without them, add `--reference` to `generate.py`, `evaluate_checkpoint.py` and `evaluate_run.py`.

To train with the pure-PyTorch reference implementation without custom kernels, run `train.py` from [`R3GAN2-didactic/`](R3GAN2-didactic/) instead (`cd R3GAN2-didactic`). The sampling and evaluation scripts below live only at the root and run either implementation (`--reference`).

## Sampling

Download a generator from its Hugging Face repository (the table above links each one; the generator is the only
checkpoint at the top level of each repository):

```bash
hf download brownvc/R3GAN2-ImageNet-256x256-S r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --local-dir .
```

```bash
# Generate 16 images (random class per seed for conditional checkpoints)
python generate.py --checkpoint r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --seeds 0-15 --outdir out

# Generate a specific class (e.g., ImageNet class 207)
python generate.py --checkpoint r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --seeds 0-7 --class 207 --outdir out

# Save raw normalized latents (.npy) without loading the FLUX.2 autoencoder
python generate.py --checkpoint r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --seeds 0-99 --latents --outdir latents
```

`generate.py`, `evaluate_checkpoint.py` and `evaluate_run.py` run the model as the custom CUDA kernels by default, which is fast; the images then depend slightly on the GPU model. Add `--reference` to run the plain PyTorch implementation in [`R3GAN2-didactic/`](R3GAN2-didactic/) instead, with the generator's noise drawn on the CPU, so a seed gives the same image on every GPU up to rounding (at most 1/255 in a few pixels). The paper's numbers were measured this way, and `reproduce.py` always uses it. With the kernels, a seed gives a different image from `--reference`, because the kernels draw the noise on the GPU; the samples are of the same quality.

Use `--ema-std` to select a specific EMA when a checkpoint packs several. For ImageNet-256 checkpoints, generated 32×32×32 latents are decoded with the frozen [FLUX.2 [dev] autoencoder](https://huggingface.co/black-forest-labs/FLUX.2-dev) (downloaded on first use via `diffusers`; the repository is gated: accept its licence on that page, then `hf auth login` or set `HF_TOKEN`).

## Dataset Preparation

To rebuild the paper's own datasets and check them against ours, use [`prepare_data.py`](prepare_data.py); [`DATA.md`](DATA.md) records where each came from. To prepare your own, use [`dataset_tool.py`](dataset_tool.py) (adapted from [EDM2](https://github.com/NVlabs/edm2) with FLUX.2 encoding and latent-statistics support) to prepare pixel and latent datasets:

- **Pixel space (CIFAR-10, FFHQ-256, FFHQ-1024):** Convert into a standard StyleGAN/EDM2 image folder or `.zip` archive (with `dataset.json` for class labels) and train with `--mirror=1`. For 1024px training, start with high-resolution RGB images:
  ```bash
  python dataset_tool.py convert --source=/path/to/raw_images --dest=/path/to/ffhq1024.zip \
      --resolution=1024x1024 --transform=center-crop-dhariwal
  ```
- **Latent space (ImageNet-256):**
  1. Convert RGB images to 256×256 (`--transform=center-crop-dhariwal`), then encode them **and** their horizontal mirrors (`--mirror`) with the FLUX.2 autoencoder into 64-channel posterior `(mean, std)` tensors (`32×32×32` latent space). Use `--mirror=0` during latent training:
     ```bash
     python dataset_tool.py encode --encoder=flux2 --mirror \
         --source=/path/to/imagenet256.zip --dest=/path/to/imagenet256_flux2.zip
     ```
     (`train.py` accepts `.zip`/folder datasets as well as the contiguous `r3gan2_latent_mmap_v1` mmap directory format, which it reads faster; `python prepare_data.py imagenet256 --latents --mmap` builds it.)
  2. Pass `--latent-stats=imagenet_stats.npz` (precomputed and included in this repo; for custom datasets, recompute via `python dataset_tool.py stats --source=/path/to/latents.zip --dest=latent_stats.npz`). Latents are standardized to mean `0`, std `0.5`.

## Training

The paper configurations are built into `--preset` (see Table E.1 in the paper):

```bash
# ImageNet 256×256 (FLUX.2 latents) — presets: ImageNet-S | ImageNet-M | ImageNet-L
python train.py --outdir=runs --data=/path/to/imagenet_latents \
    --latent-stats=imagenet_stats.npz --preset=ImageNet-S \
    --gpus=4 --batch=4096 --cond=1 --mirror=0 --kimg=3000000

# CIFAR-10 (pixel space)
python train.py --outdir=runs --data=/path/to/cifar10.zip \
    --preset=CIFAR10 --gpus=8 --batch=512 --cond=1 --mirror=1 --kimg=200000

# FFHQ 256×256 (pixel space, Config C)
python train.py --outdir=runs --data=/path/to/ffhq256.zip \
    --preset=FFHQ --gpus=8 --batch=256 --cond=0 --mirror=1 --kimg=80000
```

For native **1024×1024 RGB output**, use `--preset=FFHQ` with a 1024×1024 dataset. The preset reads the dataset size and selects an eight-stage network instead of the original six-stage FFHQ-256 network. The 1024px variant starts from the FFHQ training hyperparameters; these have not been tuned for 1024px.

```bash
python train.py --outdir=runs --data=/path/to/ffhq1024.zip \
    --preset=FFHQ --gpus=8 --batch=256 --mirror=1 --kimg=80000
```

The CUDA trainer defaults to microbatches of two for the 1024px preset. Use a total batch size divisible by twice the GPU count.

To sample 1024×1024 PNGs, use a generator EMA checkpoint from that 1024px run:

```bash
python generate.py --checkpoint=/path/to/ffhq1024-ema.pkl --seeds=0-15 --outdir=out
```

Output size comes from the checkpoint; the released 256px checkpoints still generate 256px images.

- **Latent mirroring (`--mirror=0`):** ImageNet training uses `--mirror=0` because horizontal flips are applied directly to RGB images before VAE encoding (`dataset_tool.py encode --mirror`), rather than flipping latent tensors.
- **Microbatching:** Use `--g-batch-gpu` and `--d-batch-gpu` to fit GPU memory via gradient accumulation.
- **Resuming:** Pass `--resume=1` to resume the latest run in `--outdir` in place, or `--resume=/path/to/network.pkl`.
- **Reference compute:** ImageNet-S takes ~5 days on 4× B200; M ~4 days and L ~7 days on 8× B200; CIFAR-10 ~1 day and FFHQ ~2 days on 8× RTX PRO 6000 Blackwell.

## Post-hoc EMA & Evaluation

Training saves [EDM2](https://github.com/NVlabs/edm2) Power EMA snapshots (`training/phema.py`, which provides `solve_posthoc_coefficients` for post-hoc reconstruction at any averaging horizon $\sigma_{\text{rel}}$ without retraining).

**Full 22-metric checkpoint evaluation** (`evaluate_checkpoint.py` — Inception FID/KID, sFID, DINOv2 FID/KID/PRDC, CLIP FID/KID/PRDC, ADM Precision/Recall, VGG16 Precision/Recall):

```bash
# Download published reference sets (ADM & dgm-eval) and cache feature extractors (needs CLIP and the FLUX.2 login)
python evaluate_checkpoint.py --download refs

# Evaluate an ImageNet-256 checkpoint as the paper did, over 5 fresh seeds (100–104)
python evaluate_checkpoint.py --checkpoint r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --reference \
    --data datasets/img256.zip --protocol imagenet256 --refs refs \
    --seed 100 --num-runs 5 --gpus 4
```

`--protocol` fills in the paper's reference set for each metric from `--refs`; [`DATA.md`](DATA.md) lists them. `datasets/` is where `prepare_data.py` writes the training images.

**Reproducing the paper's numbers** ([`reproduce.py`](reproduce.py)): evaluates every released model with the paper's protocol (five seeds, 100–104) and checks each number against the paper ([`paper_results.json`](paper_results.json)):

```bash
python reproduce.py run --data imagenet256=datasets/img256.zip --data ffhq256=datasets/ffhq-256x256.zip \
    --data cifar10=datasets/cifar10.zip --refs refs -- --gpus 4
python reproduce.py report    # every number next to the published one
```

Flags after `--` go to `evaluate_checkpoint.py`; without `--gpus` each evaluation runs on one GPU. That is 25 evaluations of 50,000 samples each (5 models, 5 seeds), all with the plain PyTorch model.

**Questions about the discriminator and memorization** ([`analysis/`](analysis/README.md)): the code behind the appendix "Questions from NeurIPS 2026 Poster Presentation": whether the discriminator is a good classifier, whether the models memorize their training set, and how the discriminator responds to adversarial perturbations.

**Training-run evaluation** (`evaluate_run.py` — runs beside training and tracks `fid50k_full`, per-stage magnitudes, and sample grids across `runs/.../snapshots/`):

```bash
python evaluate_run.py --run-dir runs/00000-... --data datasets/img256.zip \
    --gpus 4 --ema-stds 0.05 0.1 0.15 0.2
```

`--ema-stds` takes the EMA widths the run's snapshots store: 0.05, 0.1, 0.15 and 0.2 for the ImageNet presets; 0.01, 0.05 and 0.1 for CIFAR-10 and FFHQ. Magnitudes read the training dataset from the path stored in the checkpoint; if it lives elsewhere, pass `--train-data /path/to/dataset` (or `--no-magnitude` to skip magnitudes).

## Architecture & Optimization Overview

### Codebase Layout

| Path | Description |
| --- | --- |
| `R3GAN2/MagnitudePreservingLayers.py` | Row-wise $\ell_2$ forced weight norm, weight centering, MP-LReLU, bounded residual gains |
| `R3GAN2/Networks.py` | Symmetric ConvNet generator/discriminator, feed-forward heads, explicit D VJP |
| `R3GAN2/Resamplers.py` | Phase-based pixel shuffle/unshuffle resampling with binomial Nyquist-null filter |
| `R3GAN2/Trainer.py` | RpGAN loss and gradient penalties |
| `R3GAN2/kernels/` | CUTLASS/CUDA kernels, explicit VJP ops, `install_kernels`, `prebuild.py` |
| `training/` | Training loop & augmentations (StyleGAN2-ADA/3); Power EMA (`phema.py`) & VAE encoder wrappers (`encoders.py`, adapted from EDM2) |
| `R3GAN2-didactic/` | Standalone pure-PyTorch didactic reference implementation (no custom CUDA/CUTLASS kernels) |

### Training Throughput (Optimized Backend)

Compute-only step time for **ImageNet-S** at effective batch size 1024 on 1× NVIDIA B200 (Table E.2; TF32 disabled):

| Implementation | Step (ms) | Speedup | $R_1$ Speedup | $R_1$ Share | Peak Mem (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive FP32 PyTorch | 19,087.9 | 1.0× | 1.0× | 66.4% | 101.2 |
| + Explicit BF16/FP32 mixed precision | 2,850.4 | 6.7× | 9.3× | 48.1% | 112.0 |
| + Explicit discriminator VJP | 1,025.0 | 18.6× | 69.8× | 17.7% | 106.5 |
| + Custom CUDA/CUTLASS kernels | **318.4** | **60.0×** | **209.2×** | **19.0%** | **86.0** |

Speedups over naive PyTorch on the same GPU range from **14×** (RTX A6000, L40S) and **17×** (RTX PRO 6000 Blackwell) to **24×** (A100 80GB), **31×** (H100 80GB), and **60×** (B200). `training_loop.py` installs kernels automatically; for standalone usage:

```python
from R3GAN2.kernels import install_kernels
install_kernels(G.cuda(), D.cuda())  # optional: vjp_recompute=True to lower peak memory
```

## Licenses & External Assets

- **Code:** each file's header names its licence; [`LICENSE`](LICENSE) explains the split.
  - **MIT:** the authors' code: `R3GAN2/` (including the CUDA kernels), `training/loss.py`, `training/networks.py`, `generate.py`, `reproduce.py`, `analysis/`, `tests/`, and `prepare_data.py`, `evaluate_checkpoint.py` and `evaluate_run.py` except the portions their headers mark. Code from [R3GAN](https://github.com/brownvc/R3GAN) keeps R3GAN's MIT notice.
  - **NVIDIA Source Code License (non-commercial):** the training and utility code adapted from [StyleGAN3](https://github.com/NVlabs/stylegan3) (`dnnlib/`, `torch_utils/`, `legacy.py`, `train.py`, `training/__init__.py`, `training/augment.py`, `training/dataset.py`, `training/training_loop.py`), and the StyleGAN3 metric functions in `evaluate_checkpoint.py` and `evaluate_run.py`; see [`LICENSE-NVIDIA-StyleGAN3.txt`](LICENSE-NVIDIA-StyleGAN3.txt).
  - **CC BY-NC-SA 4.0:** `dataset_tool.py`, `training/encoders.py`, `training/phema.py` and the ImageNet crop in `prepare_data.py`, adapted from [EDM2](https://github.com/NVlabs/edm2).
  - **Third-party code in the evaluation and data scripts:** [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Pretrained weights:** ImageNet and CIFAR-10 models under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); FFHQ model under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Datasets & autoencoder (not redistributed):** ImageNet (non-commercial research), FFHQ (CC BY-NC-SA 4.0), CIFAR-10, and the FLUX.2 autoencoder: Apache 2.0 according to Black Forest Labs, but downloaded from the gated [FLUX.2 [dev]](https://huggingface.co/black-forest-labs/FLUX.2-dev) repository, whose licence you accept there.

## Citation

```bibtex
@inproceedings{huang2026magnitude,
  title     = {Magnitude-preserving Discriminators Enable Efficient {GAN}s},
  author    = {Huang, Nick Yiwen and Woodleigh, Jackson and Gokaslan, Aaron and Yi, Xinjie and Tompkin, James},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=fnr7DvbHE3},
  eprint    = {2612.25388},
  archivePrefix = {arXiv}
}
```
