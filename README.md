# DLM-SVDD: Deep Large-Margin ℓₚ-SVDD for Visual Anomaly Detection

Official implementation of **DLM-SVDD**, a deep large-margin novelty-detection framework that jointly learns convolutional features and an explicit kernel-based decision boundary. DLM-SVDD alternates between a Frank–Wolfe update of the convex dual large-margin ℓₚ-SVDD boundary and a CNN update using a smooth margin-violation loss induced by the recovered boundary, and supports scalable kernel approximation backends (Nyström, RFF, QMC-RFF, ORF, SORF, Fastfood, RPCholesky) for large training sets.

This repository accompanies:

> A. Dastmalchi Saei and S. Rahimzadeh Arashloo, **"Deep Convolutional Large-Margin ℓₚ-SVDD for Visual Anomaly Detection,"** *IEEE Transactions on Image Processing*, under review.

A preliminary version of this work appeared at ICASSP 2026:

> A. Dastmalchi Saei and S. Rahimzadeh Arashloo, **"Deep Large-Margin ℓₚ-SVDD with CNN Feature Learning for Novelty Detection,"** *ICASSP 2026*, pp. 2376–2380.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Reproducing Paper Results](#reproducing-paper-results)
  - [Table II — Standard Benchmarks](#table-ii--standard-benchmarks-fashion-mnist-cifar-10-cifar-100)
  - [Table III — Long-Tailed Recognition](#table-iii--long-tailed-recognition-cifar-10-lt-cifar-100-lt-imagenet-lt)
  - [Table IV / Fig. 3 — Kernel Approximation Trade-offs](#table-iv--fig-3--kernel-approximation-trade-offs)
  - [Table V — Ablation: Joint vs. Fixed-Feature Training](#table-v--ablation-joint-vs-fixed-feature-training)
  - [Fig. 2 — Convergence Curves](#fig-2--convergence-curves)
- [Method Summary](#method-summary)
- [Data](#data)
- [Reported Results](#reported-results)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## Overview

Classical kernel-based novelty detectors (e.g., SVDD, ℓₚ-SVDD) provide principled decision geometry but operate on fixed, non-adaptive features. Deep detectors learn task-specific representations but typically rely on simplified surrogate objectives that weaken the connection to margin-based learning. **DLM-SVDD** closes this gap by coupling a trainable CNN backbone directly with the large-margin ℓₚ-SVDD dual objective through a stable two-block alternating scheme:

1. **α-step (boundary update):** with the CNN features fixed, solve the convex large-margin ℓₚ-SVDD dual via Frank–Wolfe to recover the optimal dual variables and induced boundary quantities (center, radius, margin).
2. **ω-step (network update):** with the boundary fixed, update the CNN backbone by gradient descent on a smooth softplus margin-violation loss induced by the recovered boundary.

The framework is evaluated on standard one-vs-rest anomaly-detection benchmarks (Fashion-MNIST, CIFAR-10, CIFAR-100) and under severe class imbalance (CIFAR-10-LT, CIFAR-100-LT, ImageNet-LT), and is equipped with multiple exact/approximate kernel backends for scalability to large training sets.

---

## Repository Structure

```
DLM-SVDD/
├── src/
│   ├── svdd_fw.py                    # Core Frank–Wolfe large-margin ℓp-SVDD solver
│   └── svdd_fw_approx.py             # Solver extended with kernel-approximation backends
│
├── scripts/
│   ├── standard_benchmarks/          # Table II: Fashion-MNIST / CIFAR-10 / CIFAR-100
│   │   ├── train_fmnist.py
│   │   ├── train_cifar10.py
│   │   └── train_cifar100.py
│   │
│   ├── long_tailed/                  # Table III: CIFAR-10-LT / CIFAR-100-LT / ImageNet-LT
│   │   ├── train_cifar10_lt.ipynb
│   │   ├── train_cifar100_lt.py
│   │   ├── train_imagenet_lt_dino.py
│   │   ├── prepare_imagenet_lt.py
│   │   └── download_imagenet_lt.py
│   │
│   ├── kernel_approximation/         # Table IV, Fig. 3: accuracy–efficiency trade-offs
│   │   ├── run_scalability.py
│   │   └── plotter.py
│   │
│   └── ablations/                    # Table V: joint vs. fixed-feature CNN training
│       ├── fixed_cnn_ablation.ipynb
│       └── fixed_cnn_ablation_lt.ipynb
│
├── requirements.txt
└── README.md
```

Each `scripts/` subfolder is **self-contained**: place the corresponding runner script(s) alongside the solver module they import (`src/svdd_fw.py` or `src/svdd_fw_approx.py`, copied or symlinked into the subfolder and renamed to match the module name in the runner's `import` statement — see each script's import line), and the script is ready to run.

---

## Installation

```bash
git clone https://github.com/AlirezaSaei1/DLM-SVDD.git
cd DLM-SVDD
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Reproducing Paper Results

All training scripts write per-run outputs (`results.csv`, `results.jsonl`, `experiment_config.json`, `experiment_meta.json`) to a `runs/<exp_name>/` directory, and support resuming after interruption via checkpointing.

### Table II — Standard Benchmarks (Fashion-MNIST, CIFAR-10, CIFAR-100)

One-vs-rest anomaly detection with a ResNet-50 backbone, evaluated across negative-to-positive training ratios of 10%, 50%, and 75%. Each run trains and evaluates over 10 fixed random seeds internally (see `TrainConfig.seeds` in each script), so no seed flag is needed.

```bash
cd scripts/standard_benchmarks
python train_fmnist.py     --neg_to_pos_ratio 0.10 --epochs 500
python train_cifar10.py    --neg_to_pos_ratio 0.10 --epochs 500
python train_cifar100.py   --neg_to_pos_ratio 0.10 --epochs 500
```

Repeat with `--neg_to_pos_ratio 0.50` and `--neg_to_pos_ratio 0.75` to reproduce all rows of Table II.

### Table III — Long-Tailed Recognition (CIFAR-10-LT, CIFAR-100-LT, ImageNet-LT)

Class-imbalanced one-vs-rest detection with imbalance ratios ρ ∈ {10, 50, 100}.

```bash
cd scripts/long_tailed

# CIFAR-100-LT (--direction and --root are required; --root is a shared experiment
# root used to coordinate the forward/backward worker processes)
python train_cifar100_lt.py --direction forward --root ./runs/cifar100_lt \
    --imb_ratios 10 50 100 --n_epochs 500

# ImageNet-LT (DINO-pretrained ResNet-50 initialization)
python download_imagenet_lt.py
python prepare_imagenet_lt.py --data-root YOUR_DATA_PATH
python train_imagenet_lt_dino.py --direction forward --root ./runs/imagenet_lt \
    --data_root YOUR_DATA_PATH --n_epochs 500
```

CIFAR-10-LT results can also be reproduced via `train_cifar10_lt.ipynb`.

> Both `train_cifar100_lt.py` and `train_imagenet_lt_dino.py` are designed to run as two cooperating processes — one with `--direction forward` and one with `--direction backward` — pointed at the same `--root`, splitting the class sweep between them and coordinating via file locks. Running a single `--direction` still works but only covers half the classes; launch both directions against the same `--root` for a full sweep.

### Table IV / Fig. 3 — Kernel Approximation Trade-offs

Compares exact and approximate RBF kernel backends (Nyström, RFF, QMC-RFF, ORF, SORF, Fastfood, RPCholesky) across approximation budgets `m`, reporting AUROC, per-epoch fit time, and peak memory on CIFAR-10 / CIFAR-100.

```bash
cd scripts/kernel_approximation
python run_scalability.py --out-dir ./runs/scalability --dataset cifar10
python plotter.py             # regenerates the accuracy–efficiency Pareto plots (Fig. 3)
```

`--out-dir` and `--dataset` (`cifar10` or `cifar100`) are the only required arguments; run `python run_scalability.py --help` for the full list of backend/budget/optimization options (`--data-path`, `--study`, `--val-split`, `--neg-to-pos-ratio`, `--classes`, `--svdd-p`, `--svdd-nu`, `--svdd-max-fw-iter`, `--d-factor`, `--cnn-lr`, `--cnn-weight-decay`, `--grad-clip-norm`, `--batch-size-fwd`, etc.).

### Table V — Ablation: Joint vs. Fixed-Feature Training

Compares the full alternating (joint) training scheme against a fixed-feature variant where the ImageNet-pretrained backbone is frozen and only the SVDD boundary is trained.

```bash
cd scripts/ablations
jupyter notebook fixed_cnn_ablation.ipynb        # standard benchmarks
jupyter notebook fixed_cnn_ablation_lt.ipynb     # long-tailed benchmarks
```

### Fig. 2 — Convergence Curves

Representative optimization trajectories (boundary objective and CNN margin-violation loss) are logged automatically during training in any of the scripts above (`history.jsonl` per run) and can be plotted directly from the CIFAR-10 / CIFAR-100 runs at a 10% negative-to-positive ratio, matching the paper's Fig. 2.

---

## Method Summary

Given a convolutional backbone $\phi_\omega$ producing $\ell_2$-normalized features $z_i = \phi_\omega(x_i)$, DLM-SVDD alternates:

1. **Boundary update (α-step).** With features fixed, solve the large-margin ℓₚ-SVDD dual
   $$\min_{\boldsymbol\alpha \in \mathcal D} \; \bar c_1\|\boldsymbol\alpha\odot(\mathbf 1+\mathbf t)\|_q^q + \bar c_2\|\boldsymbol\alpha\odot(\mathbf 1-\mathbf t)\|_q^q + (\boldsymbol\alpha\odot\mathbf t)^\top \mathbf K_\omega (\boldsymbol\alpha\odot\mathbf t)$$
   via Frank–Wolfe, recovering the center, radius, and margin.

2. **Network update (ω-step).** With the boundary fixed, minimize the smooth softplus margin-violation loss
   $$\mathcal L_\omega = \frac{1}{|I_N|}\sum_{i\in I_N}\psi(f_\omega(x_i)-b_N) + \frac{1}{|I_A|}\sum_{l\in I_A}\psi(b_A-f_\omega(x_l))$$
   by gradient descent, where $\psi(u)=\log(1+e^u)$ and $b_N, b_A$ are the boundary's inner/outer margins.

Convergence guarantees for both blocks (Frank–Wolfe $O(1/\tau)$ rate; gradient-descent descent lemma; blockwise stationarity of the alternating scheme) are given in Section III-G of the paper.

---

## Data

| Dataset | Description | Used for |
|---|---|---|
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 70,000 28×28 grayscale images, 10 classes | Table II |
| [CIFAR-10 / CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | 60,000 32×32 color images, 10 / 100 classes | Tables II, III, IV |
| [ImageNet-LT](https://github.com/zhmiao/OpenLongTailRecognition-OLTR) | 115,800 training images, 1,000 categories, long-tailed | Table III |

Standard datasets (Fashion-MNIST, CIFAR-10/100) are downloaded automatically via `torchvision.datasets` on first run.

For ImageNet-LT, the full ImageNet-1K (ILSVRC2012) train/val archives are required before the long-tailed split can be built. Register for an account at [image-net.org](https://image-net.org) to obtain authenticated download links (plain `wget` without an account/token will not work), fill them into `scripts/long_tailed/download_imagenet_lt.py`, then run:

```bash
python download_imagenet_lt.py
python prepare_imagenet_lt.py --data-root YOUR_DATA_PATH
```

to download the archives and construct the long-tailed splits.

---

## Reported Results

| Method | F-MNIST | CIFAR-10 | CIFAR-100 |
|---|---|---|---|
| Single-kernel ℓₚ-SVDD [fixed features] (ratio=75%) | – | 0.972 | 0.958 |
| **DLM-SVDD (ratio=75%)** | **0.988** | **0.984** | **0.972** |

| Method | CIFAR-10-LT (ρ=100) | CIFAR-100-LT (ρ=100) | ImageNet-LT (All) |
|---|---|---|---|
| Single-kernel ℓₚ-SVDD [fixed features] | 89.20 | 73.30 | 83.40 |
| **DLM-SVDD (joint)** | 86.79 | **75.25** | **86.03** |

Full results, including all negative-to-positive ratios, imbalance levels, kernel-approximation backends, and statistical significance (Skillings–Mack test), are reported in Tables II–V of the paper.

---

## Citation

If you use this code, please cite:

```bibtex
@article{dastmalchisaei2026dlmsvdd,
  author  = {Dastmalchi Saei, Alireza and Rahimzadeh Arashloo, Shervin},
  title   = {Deep Convolutional Large-Margin $\ell_p$-SVDD for Visual Anomaly Detection},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026},
  note    = {under review}
}

@inproceedings{dastmalchisaei2026icassp,
  author    = {Dastmalchi Saei, Alireza and Rahimzadeh Arashloo, Shervin},
  title     = {Deep Large-Margin $\ell_p$-SVDD with CNN Feature Learning for Novelty Detection},
  booktitle = {ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {2376--2380},
  year      = {2026},
  doi       = {10.1109/ICASSP55912.2026.11463656}
}
```

This work builds on the fixed-feature large-margin ℓₚ-SVDD framework:

```bibtex
@article{arashloo2024large,
  author  = {Rahimzadeh Arashloo, Shervin},
  title   = {Large-margin multiple kernel $\ell_p$-SVDD using Frank--Wolfe algorithm for novelty detection},
  journal = {Pattern Recognition},
  volume  = {148},
  pages   = {110189},
  year    = {2024}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

---

## Contact

For questions or issues, please open a GitHub issue, or contact:

**Alireza Dastmalchi Saei** — dastmalchi@bilkent.edu.tr
Department of Computer Engineering, Bilkent University, Ankara, Türkiye