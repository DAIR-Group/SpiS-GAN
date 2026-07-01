# SpiS-GAN

**SpiS-GAN: Spiral-Modulated Handwriting Synthesis with Star Operation**

SpiS-GAN is a GAN-based handwriting synthesis framework designed to generate realistic, legible, and writer-consistent handwriting for improving downstream handwritten text recognition (HTR) systems. It addresses key limitations of prior synthetic handwriting methods, including fixed-grid spatial sampling, loss of structural details in CNN-based discriminators, limited feature interactions, and over-smoothed stroke boundaries from frequency-only supervision.

<!-- TODO: Add paper/arXiv link when available. -->


## Overview

SpiS-GAN introduces **Star-Spiral Blocks (SSB)** in the generator, combining the proposed **Modulated Elliptical SpiralFC (MSC)** with the **star operation** to better follow complex cursive stroke trajectories while keeping computation practical for high-resolution synthesis.

The framework also introduces a **Spiral-Modulated discriminator** for multi-domain artifact detection at linear cost, together with a **Sobel-Regularized Edge Reconstruction Loss (SELoss)** that provides explicit structural edge guidance. These components help preserve character clarity, stroke continuity, and writer style across English and Vietnamese handwriting generation.

<p align="center">
  <img src="./assets/overview.png" alt="SpiS-GAN architecture overview" width="100%" />
</p>

## Qualitative Results

The following examples compare SpiS-GAN with representative handwriting synthesis baselines. SpiS-GAN is designed to produce authentic handwriting while preserving the source writer's style and maintaining readable text structure across languages.

### Vietnamese Handwriting Generation

<p align="center">
  <img src="./assets/vngeneration.png" alt="Vietnamese handwriting generation results" width="92%" />
</p>

### English Handwriting Generation

<p align="center">
  <img src="./assets/engeneration.png" alt="English handwriting generation results" width="92%" />
</p>

## Highlights

- GAN-based handwriting synthesis for HTR data augmentation.
- Star-Spiral Blocks with Modulated Elliptical SpiralFC and star operation for cursive stroke modeling.
- Spiral-Modulated discriminator for efficient multi-domain artifact detection.
- Sobel-Regularized Edge Reconstruction Loss for clearer character boundaries and stroke continuity.
- Recognition-aware supervision to preserve text readability.
- Qualitative and downstream HTR evaluation support for English and Vietnamese handwriting.
- Configurations for 32px and 64px generation settings.

## Repository Structure

```text
.
|-- configs/              # Training and generation configs for IAM and Vietnamese data
|-- assets/               # README figures and qualitative result images
|-- data/                 # Lexicons and expected dataset/checkpoint location
|-- fid_kid/              # FID/KID evaluation utilities
|-- font/                 # Font assets used by the pipeline
|-- lib/                  # Dataset, alphabet, path, and utility code
|-- networks/             # Generator, discriminator, recognizer, and model modules
|-- generate.py           # Generate handwriting samples from a trained checkpoint
|-- train.py              # Train SpiS-GAN from a config file
`-- README.md
```

## Installation

Create a Python environment and install PyTorch for your CUDA version first. Then install the remaining dependencies:

```bash
# Install torch/torchvision following the official PyTorch command for your system.
# Example: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

For CPU-only usage, install the CPU build of PyTorch from the official PyTorch instructions instead.

## Download Resources

Datasets and checkpoints are available here:

[Google Drive: SpiS-GAN datasets and checkpoints](https://drive.google.com/drive/folders/1nHfbWIZUfjs0iYxerhbI9DBaY0LAJHWE?usp=sharing)

Current release status:

| Resource | Status |
| --- | --- |
| 32px datasets/checkpoints | Available |
| 64px datasets/checkpoints | To be updated |

## Data Preparation

The dataset loader expects HDF5 files under `./data/`. Current path settings are defined in `lib/path_config.py`.

Expected files:

```text
data/
|-- train_32.hdf5         # IAM train/validation split
|-- test_32.hdf5          # IAM test split
|-- train_vn.h5           # Vietnamese train/validation split
|-- test_vn.h5            # Vietnamese test split
|-- english_words.txt     # English lexicon
`-- vietnamese_words.txt  # Vietnamese lexicon
```

<!-- TODO: Add dataset conversion/preprocessing instructions if the raw-to-HDF5 pipeline is released. -->

## Training

Train on English handwriting data:

```bash
python train.py --config configs/SpiS_gan_iam_32.yml
```

Train on Vietnamese handwriting data:

```bash
python train.py --config configs/SpiS_gan_vn_32.yml
```

64px configurations are also available:

```bash
python train.py --config configs/SpiS_gan_iam_64.yml
python train.py --config configs/SpiS_gan_vn_64.yml
```

The 64px configuration files are included for reproducibility and future use. The public 64px datasets/checkpoints will be updated later.

Training outputs are written to `runs/<config-name>-<timestamp>/`, including generated samples and checkpoints according to each YAML configuration.

## Generation

Generate handwriting samples from a config file:

```bash
python generate.py --config configs/SpiS_gan_iam_32.yml
```

Use random lexicon sampling:

```bash
python generate.py --config configs/SpiS_gan_vn_32.yml --random_lexicon
```

Set the `ckpt` field in the YAML config to the trained checkpoint path before running generation.

## Configuration

Main configuration files:

| Config | Dataset | Resolution |
| --- | --- | --- |
| `configs/SpiS_gan_iam_32.yml` | IAM English handwriting | 32px |
| `configs/SpiS_gan_iam_64.yml` | IAM English handwriting | 64px |
| `configs/SpiS_gan_vn_32.yml` | Vietnamese handwriting | 32px |
| `configs/SpiS_gan_vn_64.yml` | Vietnamese handwriting | 64px |

Important fields:

- `dataset`: dataset key used by the loader.
- `img_height` and `char_width`: generated handwriting geometry.
- `ckpt`: checkpoint path for loading pretrained weights.
- `training.lexicon`: lexicon file used for text sampling.
- `training.n_class`: alphabet size for recognition and conditioning.
- `WidModel.n_writer`: number of writer identities in the dataset.

## Citation

If you use this repository, please cite:

```bibtex
@misc{spisgan,
  title  = {SpiS-GAN: Spiral-Modulated Handwriting Synthesis with Star Operation},
  author = {TODO},
  year   = {TODO}
}
```
