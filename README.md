# SpiS-GAN: Spiral-Modulated Handwriting Synthesis with Star Operation
SpiS-GAN is a GAN-based handwriting synthesis framework designed to generate realistic, legible, and writer-consistent handwriting for improving downstream handwritten text recognition (HTR) systems.

## Introduction
This repository contains the reference code and dataset for the paper:

**[SpiS-GAN: Spiral-Modulated Handwriting Synthesis with Star Operation](https://arxiv.org/abs/2607.06949)**

Nguyen Duy Hieu, Dang Hoai Nam, Pham Hoang Giap, Quang Huu Hieu, Vo Nguyen Le Duy

<br>

<p align="center">
  <a href="https://huggingface.co/DAIR-Group/SpiS-GAN">
    <img src="https://img.shields.io/badge/🤗_Hugging_Face-Models-FFD21E.svg" alt="Hugging Face Models">
  </a>
  <a href="https://huggingface.co/datasets/DuyHieu63/SpiS_GAN">
    <img src="https://img.shields.io/badge/🤗_Hugging_Face-Datasets-FFD21E.svg" alt="Hugging Face Datasets">
  </a>
  <a href="https://github.com/DAIR-Group/SpiS-GAN">
    <img src="https://img.shields.io/badge/GitHub-Repo-181717.svg?logo=github" alt="GitHub Repo">
  </a>
  <a href="https://opensource.org/licenses/MIT">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License MIT">
  </a>
  <a href="https://arxiv.org/abs/2607.06949">
    <img src="https://img.shields.io/badge/arXiv-2607.06949-b31b1b.svg" alt="arXiv">
  </a>
</p>

## Overview
<p align="center">
  <img src="./docs/architecture.png" alt="Overview of SpiS-GAN" width="80%" />
</p>

## Installation

Create a Python environment and install PyTorch for your CUDA version first. Then install the remaining dependencies:

```console
# Install torch/torchvision following the official PyTorch command for your system.
# Example: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```
## Download Resources

Datasets and checkpoints are available here:

[Hugging Face: SpiS-GAN datasets and checkpoints](https://huggingface.co/datasets/DuyHieu63/SpiS_GAN)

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
|-- bestIAM.pth           # Pretrained IAM 32px checkpoint
|-- bestVN.pth            # Pretrained Vietnamese 32px checkpoint
|-- train_32.hdf5         # IAM train/validation split
|-- test_32.hdf5          # IAM test split
|-- train_vn.h5           # Vietnamese train/validation split
|-- test_vn.h5            # Vietnamese test split
|-- english_words.txt     # English lexicon
`-- vietnamese_words.txt  # Vietnamese lexicon
```

## Training

> **Note:** `configs/SpiS_gan_iam_32.yml` and `configs/SpiS_gan_vn_32.yml` have `ckpt` pre-set to `./data/bestIAM.pth` and `./data/bestVN.pth`. If you have already downloaded the checkpoints into `./data/` and want to **train from scratch**, set `ckpt: ''` in the YAML config before running `train.py`; otherwise `train.py` will load the checkpoint and resume from its saved epoch (`Epoch 98` for `bestIAM.pth`, `Epoch 73` for `bestVN.pth`). On an 8 GB GPU, you can also lower `training.batch_size` from `8` to `4` if needed.

Train on English handwriting data:

```console
python train.py --config configs/SpiS_gan_iam_32.yml
```

Train on Vietnamese handwriting data:

```console
python train.py --config configs/SpiS_gan_vn_32.yml
```

64px configurations are also available:

```console
python train.py --config configs/SpiS_gan_iam_64.yml
python train.py --config configs/SpiS_gan_vn_64.yml
```

The 64px configuration files are included for reproducibility and future use. The public 64px datasets/checkpoints will be updated later.

Training outputs are written to `runs/<config-name>-<timestamp>/`, including generated samples and checkpoints according to each YAML configuration.

## Generation

Generate handwriting samples from a config file:

```console
python generate.py --config configs/SpiS_gan_iam_32.yml
```

Use random lexicon sampling:

```console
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

 ## Handwriting synthesis and reconstruction results on IAM dataset
<p align="center">
  <img src="./docs/Visualization_gen.png" alt="English handwriting generation results" width="80%" />
</p>

<p align="center">
  <img src="./docs/Visualization_reconstruction.png" alt="English handwriting reconstruction results" width="80%" />
</p>

## Handwriting synthesis results on HANDS-VNOnDB dataset
<p align="center">
  <img src="./docs/Visualization_Vietnamese.png" alt="Vietnamese handwriting generation results" width="80%" />
</p>

## Repository Structure

```text
.
|-- configs/              # Training and generation configs for IAM and Vietnamese data
|-- docs/               # README figures and result images
|-- data/                 # Lexicons and expected dataset/checkpoint location
|-- fid_kid/              # FID/KID evaluation utilities
|-- font/                 # Font assets used by the pipeline
|-- lib/                  # Dataset, alphabet, path, and utility code
|-- networks/             # Generator, discriminator, recognizer, and model modules
|-- generate.py           # Generate handwriting samples from a trained checkpoint
|-- train.py              # Train SpiS-GAN from a config file
`-- README.md
```

## Citation
If you use this repository, please cite:

```bibtex
@misc{hieu2026spisganspiralmodulatedhandwritingsynthesis,
  title         = {SpiS-GAN: Spiral-Modulated Handwriting Synthesis with Star Operation},
  author        = {Nguyen Duy Hieu and Dang Hoai Nam and Pham Hoang Giap and Quang Huu Hieu and Vo Nguyen Le Duy},
  year          = {2026},
  eprint        = {2607.06949},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2607.06949}
}
```
