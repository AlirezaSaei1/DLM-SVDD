"""
Kernel approximation experiment for Large-Margin lp-SVDD.

Studies
-------
1. Budget sweep  : full end-to-end alternating training across backends and
                   approximation budgets m, measuring AUC / time / memory.
2. Scale study   : solver-only (frozen pretrained features) across training
                   set sizes, to isolate kernel scalability.

Key design decisions
--------------------
- Multi-seed support: SEEDS list controls repetitions. Set to [42] for a single
  run with 500 epochs, or e.g. [42,43,44,...] for multi-seed with fewer epochs.
- EPOCHS controls training length. Both are set at the top of the file.
- Memory measurement uses LargeMarginLpSVDD_FW:
    * Exact backend  : force_full_kernel_for_memory=True -> builds full K[N,N],
                       records peak RAM, immediately discards K, FW proceeds
                       matrix-free. This gives the theoretically honest O(N^2)
                       memory number for comparison with approximate backends.
    * Approx backends: memory is the peak of building Z[N,m] automatically.
- Paper figure   : a 2x2 grid (AUC vs m, build time vs m, memory vs m,
                   AUC vs build-time Pareto) is generated as both PNG and PDF,
                   ready to drop into the paper.

Backends supported (all 8 from the solver)
-------------------------------------------
  exact, nystrom, rff, qmc_rff, orf, sorf, fastfood, rpcholesky

Usage examples
--------------
# Single run, 500 epochs, all CIFAR-10 classes, budget study only:
python run_approx_experiment.py --out-dir ./results --dataset cifar10 --study budget

# Multi-seed, 100 epochs, classes 0-2 only:
python run_approx_experiment.py --out-dir ./results --dataset cifar10 \\
    --study budget --classes 0,1,2 --seeds 42,43,44 --epochs 100

# Full paper run (single seed, 500 epochs, ratio=50%):
python run_approx_experiment.py --out-dir ./results --dataset cifar10 \\
    --neg-to-pos-ratio 0.50 --epochs 500 --seeds 42

Author: Alireza Dastmalchi Saei
"""

from __future__ import annotations

import os
import gc
import json
import time
import random
import argparse
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from torchvision import datasets, transforms
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.model_selection import train_test_split

from svdd_fw_approx import LargeMarginLpSVDD_FW


# ============================================================
# Top-level experiment configuration
# ============================================================

DEFAULT_SEEDS  = [42]
DEFAULT_EPOCHS = 500

# Budget sweep: budgets per backend.
# - nystrom / rpcholesky : low-rank methods, smaller budgets suffice
# - rff / qmc_rff / orf / sorf / fastfood : explicit feature maps, need larger m
BUDGET_SWEEP = OrderedDict([
    ("exact",      [None]),
    ("nystrom",    [64, 128, 256, 512, 1024]),
    ("rpcholesky", [64, 128, 256, 512, 1024]),
    ("rff",        [256, 512, 1024, 2048, 4096]),
    ("qmc_rff",    [256, 512, 1024, 2048, 4096]),
    ("orf",        [256, 512, 1024, 2048, 4096]),
    ("sorf",       [256, 512, 1024, 2048, 4096]),
    ("fastfood",   [256, 512, 1024, 2048, 4096]),
])

# Scaling study: one fixed budget per backend
SCALE_METHODS = [
    ("exact",      None),
    ("nystrom",    1024),
    ("rpcholesky", 1024),
    ("rff",        2048),
    ("qmc_rff",    2048),
    ("orf",        2048),
    ("sorf",       2048),
    ("fastfood",   2048),
]

TRAIN_FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]

# Display names for plotting
METHOD_LABELS = {
    "exact":      "Exact",
    "nystrom":    "Nystr�m",
    "rpcholesky": "RPCholesky",
    "rff":        "RFF",
    "qmc_rff":    "QMC-RFF",
    "orf":        "ORF",
    "sorf":       "SORF",
    "fastfood":   "Fastfood",
}

# Consistent colors per method
METHOD_COLORS = {
    "exact":      "#222222",
    "nystrom":    "#1f77b4",
    "rpcholesky": "#17becf",
    "rff":        "#ff7f0e",
    "qmc_rff":    "#bcbd22",
    "orf":        "#2ca02c",
    "sorf":       "#d62728",
    "fastfood":   "#9467bd",
}


# ============================================================
# Utilities
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def savefig_both(fig: plt.Figure, out_base: Path) -> None:
    """Save figure as both PNG (300 dpi) and PDF (vector)."""
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_base) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(out_base) + ".pdf", bbox_inches="tight")
    plt.close(fig)


def to_mb(num_bytes: int) -> float:
    return float(num_bytes) / (1024.0 ** 2)


def trial_tag(method: str, m) -> str:
    return "exact" if method == "exact" else f"{method}_m{m}"


def tensor_to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    return x


def build_solver_state(solver: LargeMarginLpSVDD_FW) -> dict:
    """Minimal warm-start state dict (rebuilt caches excluded)."""
    return {
        "beta_":              tensor_to_cpu(solver.beta_),
        "t_":                 tensor_to_cpu(solver.t_),
        "gamma_used_":        solver.gamma_used_,
        "is_gamma_resolved_": solver.is_gamma_resolved_,
        "c1":                 solver.c1,
        "c2":                 solver.c2,
        "c1_bar_":            solver.c1_bar_,
        "c2_bar_":            solver.c2_bar_,
        "n1":                 solver.n1,
        "n2":                 solver.n2,
    }


def restore_solver_state(solver: LargeMarginLpSVDD_FW, state: dict) -> None:
    if state is None:
        return

    for k, v in state.items():
        if isinstance(v, torch.Tensor):
            dtype = solver.dtype if v.is_floating_point() else None
            setattr(solver, k, v.to(device=solver.device, dtype=dtype))
        else:
            setattr(solver, k, v)

    # Backward-compatible fix for old checkpoints that did not store c1_bar_/c2_bar_.
    # If beta_ is warm-started, update_beta_fw() may skip _initialize_dual(),
    # so these dual regularizer constants must be restored or recomputed here.
    if getattr(solver, "beta_", None) is not None and getattr(solver, "t_", None) is not None:
        if solver.c1 is None:
            solver.c1 = solver.dc1 / (solver.n1 + 1e-12)
        if solver.c2 is None:
            solver.c2 = solver.dc2 / (solver.n2 + 1e-12)

        factor = 0.5 * (1.0 - 1.0 / solver.p)
        solver.c1_bar_ = factor * (solver.c1 * solver.p) ** (-1.0 / (solver.p - 1.0))
        solver.c2_bar_ = factor * (solver.c2 * solver.p) ** (-1.0 / (solver.p - 1.0))


# ============================================================
# Dataset helpers
# ============================================================

def get_dataset_spec(name: str) -> dict:
    name = name.lower()
    if name == "cifar10":
        return {
            "dataset_cls": datasets.CIFAR10,
            "num_classes": 10,
            "mean": (0.4914, 0.4822, 0.4465),
            "std":  (0.2470, 0.2435, 0.2616),
        }
    if name == "cifar100":
        return {
            "dataset_cls": datasets.CIFAR100,
            "num_classes": 100,
            "mean": (0.5071, 0.4867, 0.4408),
            "std":  (0.2675, 0.2565, 0.2761),
        }
    raise ValueError(f"Unknown dataset: {name}")


def get_one_vs_rest_data(
    dataset_name: str,
    normal_class_idx: int,
    data_path: str,
    val_split: float,
    neg_to_pos_ratio: float,
    seed: int,
    train_fraction: float = 1.0,
) -> dict:
    """
    One-vs-rest data builder with stratified val split and negative subsampling.

    Returns raw uint8 image tensors for training (so augmentation can be applied
    fresh each epoch without repeated PIL conversions at data-load time) and
    pre-normalized tensors for validation and test.
    """
    spec = get_dataset_spec(dataset_name)
    dataset_cls = spec["dataset_cls"]

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(spec["mean"], spec["std"]),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(spec["mean"], spec["std"]),
    ])

    raw_train = dataset_cls(root=data_path, train=True,  download=True, transform=None)
    raw_test  = dataset_cls(root=data_path, train=False, download=True, transform=transform_test)

    # Store raw uint8 [N,H,W,C] numpy arrays; PIL conversion done per-epoch
    X_all_raw = np.array([np.array(img) for img, _ in raw_train], dtype=np.uint8)
    y_all_orig = torch.tensor([t for _, t in raw_train])

    X_test = torch.stack([img for img, _ in raw_test])
    y_test_orig = torch.tensor([t for _, t in raw_test])

    y_all  = torch.where(y_all_orig  == normal_class_idx, 1, -1).long()
    y_test = torch.where(y_test_orig == normal_class_idx, 1, -1).long()

    train_idx, val_idx = train_test_split(
        np.arange(len(y_all)),
        test_size=val_split,
        stratify=y_all.numpy(),
        random_state=seed,
    )

    X_pool_raw, y_pool = X_all_raw[train_idx], y_all[train_idx]
    X_val_raw,  y_val  = X_all_raw[val_idx],   y_all[val_idx]

    # Pre-normalize val once (no augmentation at val time)
    from PIL import Image
    X_val = torch.stack([
        transform_test(Image.fromarray(img)) for img in X_val_raw
    ])

    pos_idx = (y_pool == 1).nonzero(as_tuple=True)[0].numpy()
    neg_idx = (y_pool == -1).nonzero(as_tuple=True)[0].numpy()

    n_pos = len(pos_idx)
    n_neg = min(int(n_pos * neg_to_pos_ratio), len(neg_idx))

    rng = np.random.default_rng(seed)
    sel_neg = rng.choice(neg_idx, n_neg, replace=False)
    keep    = np.concatenate([pos_idx, sel_neg])
    rng.shuffle(keep)

    X_train_raw = X_pool_raw[keep]          # uint8 numpy [N,H,W,C]
    y_train     = y_pool[keep]

    if train_fraction < 1.0:
        p = (y_train == 1).nonzero(as_tuple=True)[0].numpy()
        n = (y_train == -1).nonzero(as_tuple=True)[0].numpy()
        p_sub = rng.choice(p, max(1, int(round(len(p) * train_fraction))), replace=False)
        n_sub = rng.choice(n, max(1, int(round(len(n) * train_fraction))), replace=False)
        sub   = np.concatenate([p_sub, n_sub])
        rng.shuffle(sub)
        X_train_raw = X_train_raw[sub]
        y_train     = y_train[sub]

    return {
        "X_train_raw":     X_train_raw,    # uint8 numpy [N,H,W,C], augment per epoch
        "y_train":         y_train,
        "X_val":           X_val,          # float tensor, pre-normalized, no aug
        "y_val":           y_val,
        "X_test":          X_test,         # float tensor, pre-normalized
        "y_test":          y_test,
        "transform_train": transform_train,
        "transform_test":  transform_test,
        "class_name":      raw_train.classes[normal_class_idx],
    }


def apply_train_augmentation(
    X_raw: np.ndarray,
    transform_train,
    device: torch.device,
) -> torch.Tensor:
    """
    Apply training augmentation to a uint8 numpy array [N,H,W,C] and return
    a float tensor on device. Done once per epoch.
    """
    from PIL import Image
    imgs = [transform_train(Image.fromarray(x)) for x in X_raw]
    return torch.stack(imgs).to(device)


# ============================================================
# CNN / feature helpers
# ============================================================

class ResNet50Features(nn.Module):
    def __init__(self, l2_normalize: bool = True):
        super().__init__()
        self.base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.base.fc = nn.Identity()
        self.l2_normalize = l2_normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.base(x)
        if self.l2_normalize:
            f = F.normalize(f, p=2, dim=1)
        return f


@torch.no_grad()
def extract_features(
    model: nn.Module,
    X: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    model.eval()
    parts = []
    for i in range(0, len(X), batch_size):
        parts.append(model(X[i:i + batch_size].to(device)))
    return torch.cat(parts, dim=0)


def make_solver(
    method: str,
    m,
    device: torch.device,
    seed: int,
    p: float,
    nu: float,
    max_fw_iter: int,
) -> LargeMarginLpSVDD_FW:
    return LargeMarginLpSVDD_FW(
        gamma="auto_once",
        p=p,
        nu=nu,
        max_fw_iter=max_fw_iter,
        device=str(device),
        dtype=torch.float64,
        verbose=False,
        approximation=method,
        m=m,
        approx_reg=1e-6,
        random_state=seed,
    )


# ============================================================
# Paper figure: 2*2 grid
# ============================================================

def make_paper_grid(budget_df: pd.DataFrame, out_base: Path, dataset_name: str) -> None:
    """
    Generate the paper-ready 2*2 grid figure:

        (a) AUC vs approximation budget m          (b) Build time vs m
        (c) Peak memory vs m                        (d) AUC vs build-time (Pareto)

    Exact kernel is shown as a horizontal reference line in (a*c)
    and as a single point in (d).
    """
    if budget_df.empty:
        print("[WARN] budget_df empty * skipping paper grid.")
        return

    df = budget_df.copy()
    approx_df = df[df["method"] != "exact"].copy()
    exact_df  = df[df["method"] == "exact"].copy()

    def agg_by_m(sub: pd.DataFrame, col: str):
        g = sub.groupby("m", as_index=False)[col].agg(["mean", "std"])
        g["std"] = g["std"].fillna(0.0)
        return g["m"].values.astype(float), g["mean"].values, g["std"].values

    def exact_stats(col: str):
        if exact_df.empty or col not in exact_df.columns:
            return None, None
        vals = exact_df[col].dropna()
        return (vals.mean(), vals.std()) if len(vals) > 0 else (None, None)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        f"{dataset_name.upper()}  *  Kernel approximation accuracy*efficiency analysis",
        fontsize=13, fontweight="bold", y=0.995,
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
    ax_auc, ax_time, ax_mem, ax_pareto = axes

    time_col = "solver_fit_time_sec"

    # (a) AUC vs m
    for method in sorted(approx_df["method"].unique()):
        sub = approx_df[approx_df["method"] == method]
        x, y, e = agg_by_m(sub, "test_auc")
        c   = METHOD_COLORS.get(method)
        lbl = METHOD_LABELS.get(method, method)
        ax_auc.plot(x, y, marker="o", color=c, label=lbl, linewidth=1.8)
        ax_auc.fill_between(x, y - e, y + e, alpha=0.13, color=c)

    mu, sd = exact_stats("test_auc")
    if mu is not None:
        ax_auc.axhline(mu, linestyle="--", linewidth=1.5,
                       color=METHOD_COLORS["exact"],
                       label=f"Exact ({mu:.4f})")
        if sd and sd > 0:
            ax_auc.axhspan(mu - sd, mu + sd, alpha=0.07, color=METHOD_COLORS["exact"])

    ax_auc.set_xscale("log", base=2)
    ax_auc.set_xlabel("Approximation budget $m$", fontsize=11)
    ax_auc.set_ylabel("Mean AUROC", fontsize=11)
    ax_auc.set_title("(a)  AUROC vs budget", fontsize=11)
    ax_auc.grid(True, alpha=0.3)
    ax_auc.legend(fontsize=8, loc="lower right")

    # (b) Build time vs m
    for method in sorted(approx_df["method"].unique()):
        sub = approx_df[approx_df["method"] == method]
        if time_col not in sub.columns:
            continue
        x, y, e = agg_by_m(sub, time_col)
        c   = METHOD_COLORS.get(method)
        lbl = METHOD_LABELS.get(method, method)
        ax_time.plot(x, y, marker="o", color=c, label=lbl, linewidth=1.8)
        ax_time.fill_between(x, y - e, y + e, alpha=0.13, color=c)

    mu_t, sd_t = exact_stats(time_col)
    if mu_t is not None:
        ax_time.axhline(mu_t, linestyle="--", linewidth=1.5,
                        color=METHOD_COLORS["exact"],
                        label=f"Exact ({mu_t:.1f} s)")
        if sd_t and sd_t > 0:
            ax_time.axhspan(mu_t - sd_t, mu_t + sd_t, alpha=0.07,
                            color=METHOD_COLORS["exact"])

    ax_time.set_xscale("log", base=2)
    ax_time.set_xlabel("Approximation budget $m$", fontsize=11)
    ax_time.set_ylabel("Build / solver time (s)", fontsize=11)
    ax_time.set_title("(b)  Build time vs budget", fontsize=11)
    ax_time.grid(True, alpha=0.3)
    ax_time.legend(fontsize=8)

    # (c) Peak memory vs m
    mem_col   = "peak_solver_mem_mb"
    mem_approx = (
        approx_df.dropna(subset=[mem_col])
        if mem_col in approx_df.columns
        else pd.DataFrame()
    )

    for method in sorted(mem_approx["method"].unique()):
        sub = mem_approx[mem_approx["method"] == method]
        x, y, e = agg_by_m(sub, mem_col)
        c   = METHOD_COLORS.get(method)
        lbl = METHOD_LABELS.get(method, method)
        ax_mem.plot(x, y, marker="o", color=c, label=lbl, linewidth=1.8)
        ax_mem.fill_between(x, y - e, y + e, alpha=0.13, color=c)

    mu_m, sd_m = exact_stats(mem_col)
    if mu_m is not None:
        ax_mem.axhline(mu_m, linestyle="--", linewidth=1.5,
                       color=METHOD_COLORS["exact"],
                       label=f"Exact K[N,N] ({mu_m:.0f} MB)")
        if sd_m and sd_m > 0:
            ax_mem.axhspan(mu_m - sd_m, mu_m + sd_m, alpha=0.07,
                           color=METHOD_COLORS["exact"])

    ax_mem.set_xscale("log", base=2)
    ax_mem.set_xlabel("Approximation budget $m$", fontsize=11)
    ax_mem.set_ylabel("Peak memory (MB)", fontsize=11)
    ax_mem.set_title("(c)  Peak memory vs budget", fontsize=11)
    ax_mem.grid(True, alpha=0.3)
    ax_mem.legend(fontsize=8)

    # (d) AUC vs build-time Pareto
    for method in sorted(df["method"].unique()):
        sub = df[df["method"] == method]
        g = sub.groupby(["method", "m"], dropna=False, as_index=False).agg(
            auc_mean=(time_col, "mean"),    # placeholder; overwritten below
            time_mean=(time_col, "mean"),
        )
        # Re-aggregate properly
        g = sub.groupby(["method", "m"], dropna=False, as_index=False).agg(
            auc_mean=("test_auc", "mean"),
            time_mean=(time_col, "mean"),
        )
        c   = METHOD_COLORS.get(method)
        lbl = METHOD_LABELS.get(method, method)

        if method == "exact":
            ax_pareto.scatter(
                g["time_mean"], g["auc_mean"],
                s=140, marker="*", color=c, label=lbl, zorder=5,
            )
        else:
            ax_pareto.scatter(
                g["time_mean"], g["auc_mean"],
                s=55, color=c, label=lbl, zorder=4,
            )
            g_sorted = g.sort_values("time_mean")
            ax_pareto.plot(
                g_sorted["time_mean"], g_sorted["auc_mean"],
                color=c, linewidth=1.0, alpha=0.5,
            )
            for _, row in g_sorted.iterrows():
                if not pd.isna(row["m"]):
                    ax_pareto.annotate(
                        f"m={int(row['m'])}",
                        xy=(row["time_mean"], row["auc_mean"]),
                        xytext=(3, 3), textcoords="offset points",
                        fontsize=6, color=c,
                    )

    ax_pareto.set_xlabel("Build / solver time (s)", fontsize=11)
    ax_pareto.set_ylabel("Mean AUROC", fontsize=11)
    ax_pareto.set_title("(d)  Accuracy�efficiency Pareto", fontsize=11)
    ax_pareto.grid(True, alpha=0.3)
    ax_pareto.legend(fontsize=8)

    fig.text(
        0.5, -0.015,
        "Memory (panel c): Exact = full $\\mathbf{K}_{N\\times N}$ matrix; "
        "Approximate = explicit feature map $\\mathbf{Z}_{N\\times m}$.",
        ha="center", fontsize=8.5, style="italic", color="#444444",
    )

    savefig_both(fig, out_base)
    print(f"[PLOT] Paper grid saved ? {out_base}.{{png,pdf}}")


# ============================================================
# Supplementary / diagnostic plots
# ============================================================

def plot_budget_figures(df: pd.DataFrame, fig_dir: Path, dataset_name: str) -> None:
    """Individual budget plots saved separately."""
    if df.empty:
        return

    approx_df = df[df["method"] != "exact"].copy()
    exact_df  = df[df["method"] == "exact"].copy()
    time_col  = "build_time_sec"

    def _exact_hline(ax, col, fmt_str):
        if exact_df.empty or col not in exact_df.columns:
            return
        vals = exact_df[col].dropna()
        if vals.empty:
            return
        mu = vals.mean()
        sd = vals.std() if len(vals) > 1 else 0.0
        ax.axhline(mu, linestyle="--", linewidth=1.5,
                   color=METHOD_COLORS["exact"],
                   label=f"Exact ({fmt_str.format(mu)})")
        if sd > 0:
            ax.axhspan(mu - sd, mu + sd, alpha=0.07, color=METHOD_COLORS["exact"])

    # AUC vs m
    fig, ax = plt.subplots(figsize=(8, 5))
    for mth in sorted(approx_df["method"].unique()):
        sub = approx_df[approx_df["method"] == mth]
        g = sub.groupby("m")["test_auc"].agg(["mean", "std"]).reset_index()
        x = g["m"].values.astype(float)
        y = g["mean"].values
        e = g["std"].fillna(0).values
        ax.plot(x, y, marker="o", color=METHOD_COLORS.get(mth),
                label=METHOD_LABELS.get(mth, mth), linewidth=1.8)
        ax.fill_between(x, y - e, y + e, alpha=0.13, color=METHOD_COLORS.get(mth))
    _exact_hline(ax, "test_auc", "{:.4f}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Budget $m$")
    ax.set_ylabel("Mean AUROC")
    ax.set_title(f"{dataset_name.upper()}: AUROC vs budget")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    savefig_both(fig, fig_dir / f"{dataset_name}_budget_auc_vs_m")

    # Build time vs m
    fig, ax = plt.subplots(figsize=(8, 5))
    for mth in sorted(approx_df["method"].unique()):
        sub = approx_df[approx_df["method"] == mth]
        if time_col not in sub.columns:
            continue
        g = sub.groupby("m")[time_col].agg(["mean", "std"]).reset_index()
        x = g["m"].values.astype(float)
        y = g["mean"].values
        e = g["std"].fillna(0).values
        ax.plot(x, y, marker="o", color=METHOD_COLORS.get(mth),
                label=METHOD_LABELS.get(mth, mth), linewidth=1.8)
        ax.fill_between(x, y - e, y + e, alpha=0.13, color=METHOD_COLORS.get(mth))
    _exact_hline(ax, time_col, "{:.1f} s")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Budget $m$")
    ax.set_ylabel("Build time (s)")
    ax.set_title(f"{dataset_name.upper()}: build time vs budget")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    savefig_both(fig, fig_dir / f"{dataset_name}_budget_time_vs_m")

    # Memory vs m
    mem_col   = "peak_solver_mem_mb"
    mem_approx = (
        approx_df.dropna(subset=[mem_col])
        if mem_col in approx_df.columns
        else pd.DataFrame()
    )
    if not mem_approx.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for mth in sorted(mem_approx["method"].unique()):
            sub = mem_approx[mem_approx["method"] == mth]
            g = sub.groupby("m")[mem_col].agg(["mean", "std"]).reset_index()
            x = g["m"].values.astype(float)
            y = g["mean"].values
            e = g["std"].fillna(0).values
            ax.plot(x, y, marker="o", color=METHOD_COLORS.get(mth),
                    label=METHOD_LABELS.get(mth, mth), linewidth=1.8)
            ax.fill_between(x, y - e, y + e, alpha=0.13, color=METHOD_COLORS.get(mth))
        _exact_hline(ax, mem_col, "{:.0f} MB")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Budget $m$")
        ax.set_ylabel("Peak memory (MB)")
        ax.set_title(f"{dataset_name.upper()}: peak memory vs budget")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        savefig_both(fig, fig_dir / f"{dataset_name}_budget_mem_vs_m")

    # AUC vs time Pareto
    fig, ax = plt.subplots(figsize=(8, 5))
    for mth in sorted(df["method"].unique()):
        sub = df[df["method"] == mth]
        g = sub.groupby(["method", "m"], dropna=False, as_index=False).agg(
            auc_mean=("test_auc", "mean"),
            time_mean=(time_col, "mean"),
        )
        c   = METHOD_COLORS.get(mth)
        lbl = METHOD_LABELS.get(mth, mth)
        mk  = "*" if mth == "exact" else "o"
        ax.scatter(g["time_mean"], g["auc_mean"], s=80, marker=mk, color=c, label=lbl)
        if mth != "exact":
            g2 = g.sort_values("time_mean")
            ax.plot(g2["time_mean"], g2["auc_mean"], color=c, linewidth=1.0, alpha=0.4)
    ax.set_xlabel("Build time (s)")
    ax.set_ylabel("Mean AUROC")
    ax.set_title(f"{dataset_name.upper()}: accuracy�efficiency Pareto")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    savefig_both(fig, fig_dir / f"{dataset_name}_budget_pareto")


def plot_scaling_figures(df: pd.DataFrame, fig_dir: Path, dataset_name: str) -> None:
    """Scaling study plots."""
    if df.empty:
        return

    def _plot_col(col, ylabel, title_suffix, fname_suffix):
        if col not in df.columns:
            return
        fig, ax = plt.subplots(figsize=(8, 5))
        for mth in sorted(df["method"].unique()):
            sub = df[df["method"] == mth]
            g = sub.groupby("train_fraction")[col].agg(["mean", "std"]).reset_index()
            x = g["train_fraction"].values.astype(float)
            y = g["mean"].values
            e = g["std"].fillna(0).values
            c   = METHOD_COLORS.get(mth)
            lbl = METHOD_LABELS.get(mth, mth)
            ax.plot(x, y, marker="o", color=c, label=lbl, linewidth=1.8)
            ax.fill_between(x, y - e, y + e, alpha=0.13, color=c)
        ax.set_xlabel("Training fraction")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{dataset_name.upper()}: {title_suffix}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        savefig_both(fig, fig_dir / f"{dataset_name}_scale_{fname_suffix}")

    _plot_col("test_auc",            "Mean AUROC",         "AUROC vs training size",   "auc_vs_fraction")
    _plot_col("solver_fit_time_sec", "Solver fit time (s)", "time vs training size",   "time_vs_fraction")
    _plot_col("peak_solver_mem_mb",  "Peak memory (MB)",   "memory vs training size",  "mem_vs_fraction")


# ============================================================
# Trial runners
# ============================================================

def run_budget_trial(
    out_dir: Path,
    dataset_name: str,
    data_path: str,
    class_idx: int,
    seed: int,
    epochs: int,
    device: torch.device,
    method: str,
    m,
    val_split: float,
    neg_to_pos_ratio: float,
    d_factor: float,
    cnn_lr: float,
    cnn_weight_decay: float,
    grad_clip_norm: float,
    batch_size_fwd: int,
    svdd_p: float,
    svdd_nu: float,
    svdd_max_fw_iter: int,
) -> dict:
    """
    End-to-end alternating training trial.
    Resume-safe: skips if final_metrics.json already exists.

    Fixes vs original
    -----------------
    - X_train_raw stored as uint8 numpy; PIL conversion done once per epoch
      in apply_train_augmentation (avoids repeated .ToPILImage() overhead).
    - dtype mismatch fixed: scores cast to float32 before softplus; boundary
      scalars cast to float32 to match.
    - Resume guard: history lists carried over from checkpoint directly;
      start_epoch prevents duplicate appends.
    - val_split / neg_to_pos_ratio now passed from CLI (paper defaults: 0.20 / 0.50).
    """
    tag = f"class{class_idx:03d}_{trial_tag(method, m)}_seed{seed}"
    trial_dir = out_dir / "budget_trials" / tag
    trial_dir.mkdir(parents=True, exist_ok=True)

    final_path   = trial_dir / "final_metrics.json"
    latest_path  = trial_dir / "latest.pt"
    best_path    = trial_dir / "best.pt"
    history_path = trial_dir / "history.csv"

    if final_path.exists():
        return load_json(final_path)

    data = get_one_vs_rest_data(
        dataset_name, class_idx, data_path,
        val_split, neg_to_pos_ratio, seed, train_fraction=1.0,
    )
    X_train_raw = data["X_train_raw"]         # uint8 numpy [N,H,W,C]
    y_train     = data["y_train"].to(device)
    X_val       = data["X_val"].to(device)
    y_val       = data["y_val"].to(device)
    X_test      = data["X_test"].to(device)
    y_test      = data["y_test"].to(device)
    tf_train    = data["transform_train"]
    tf_test     = data["transform_test"]
    class_name  = data["class_name"]

    y_val_np  = y_val.cpu().numpy()
    y_test_np = y_test.cpu().numpy()

    model     = ResNet50Features(l2_normalize=True).to(device)
    solver    = make_solver(method, m, device, seed, svdd_p, svdd_nu, svdd_max_fw_iter)
    optim_cnn = optim.Adam(model.parameters(), lr=cnn_lr, weight_decay=cnn_weight_decay)

    history = {k: [] for k in [
        "epoch", "loss", "val_auc",
        "solver_fit_time_sec",
        "build_time_sec",
        "fw_iter_time_sec",
        "peak_solver_mem_mb",
        "epoch_wall_sec",
    ]}
    best_val_auc = -1.0
    best_epoch   = -1
    start_epoch  = 1

    # Resume
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optim_cnn.load_state_dict(ckpt["optimizer"])
        restore_solver_state(solver, ckpt.get("solver_state"))
        history      = ckpt["history"]
        best_val_auc = ckpt["best_val_auc"]
        best_epoch   = ckpt["best_epoch"]
        start_epoch  = ckpt["last_epoch"] + 1
        print(f"  [RESUME] {tag} from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs + 1):
        t_epoch = time.time()
        model.train()

        # Apply training augmentation for this epoch (uint8 -> float tensor)
        X_aug = apply_train_augmentation(X_train_raw, tf_train, device)

        # a-step: update SVDD boundary under fixed features
        with torch.no_grad():
            F_train = extract_features(model, X_aug, device, batch_size_fwd)

        # F_train is float32 from CNN; solver expects float64
        t_solver = time.time()
        solver.update_beta_fw(
            F_train.double(), y_train,
            d_factor=d_factor,
            reset_beta=False,
            force_full_kernel_for_memory=(method == "exact"),
        )
        solver_fit_t = time.time() - t_solver

        build_t = solver.build_time_sec_
        fw_t    = solver.fw_iter_time_sec_
        peak_mb = to_mb(solver.peak_memory_bytes_)

        if solver.beta_ is None or solver.r2_ is None or solver.rho2_ is None:
            raise RuntimeError(f"Solver invalid at epoch {epoch} [{tag}].")

                # omega-step: update CNN under fixed boundary
        # For RPCholesky only, use mini-batches to avoid large autograd graphs.
        # Other methods keep the original full-batch update for consistency.
        optim_cnn.zero_grad(set_to_none=True)

        r2   = solver.r2_.detach().float()
        rho2 = solver.rho2_.detach().float()

        b_N = r2 - rho2
        b_A = r2 + rho2

        if method == "rpcholesky":
            n_pos_total = max(1, int((y_train == 1).sum().item()))
            n_neg_total = max(1, int((y_train == -1).sum().item()))

            perm = torch.randperm(len(X_aug), device=device)
            running_loss = 0.0

            for start in range(0, len(X_aug), batch_size_fwd):
                idx = perm[start:start + batch_size_fwd]
                xb = X_aug[idx]
                yb = y_train[idx]

                F_grad_b = model(xb)
                scores_b = solver.decision_function_torch(F_grad_b.double()).float()

                pos_mask_b = (yb == 1)
                neg_mask_b = (yb == -1)

                loss_b = torch.tensor(0.0, device=device)

                if pos_mask_b.any():
                    loss_b = loss_b + F.softplus(scores_b[pos_mask_b] - b_N).sum() / n_pos_total

                if neg_mask_b.any():
                    loss_b = loss_b + F.softplus(b_A - scores_b[neg_mask_b]).sum() / n_neg_total

                loss_b.backward()
                running_loss += float(loss_b.item())

            loss_log = running_loss

        else:
            F_grad = model(X_aug)   # float32, grad-enabled

            # decision_function_torch returns float64; cast to float32 for loss
            scores = solver.decision_function_torch(F_grad.double()).float()

            pos_mask = (y_train == 1)
            neg_mask = (y_train == -1)

            loss_n = F.softplus(scores[pos_mask] - b_N).mean()
            loss_a = F.softplus(b_A - scores[neg_mask]).mean()
            loss   = loss_n + loss_a
            loss.backward()

            loss_log = float(loss.item())

        if grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optim_cnn.step()

        # Validation
        model.eval()
        with torch.no_grad():
            F_val = extract_features(model, X_val, device, batch_size_fwd)
        val_auc = solver.roc_auc_np(F_val.double().cpu().numpy(), y_val_np)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch   = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch}, best_path)

        dt = time.time() - t_epoch
        history["epoch"].append(epoch)
        history["loss"].append(float(loss_log))
        history["solver_fit_time_sec"].append(float(solver_fit_t))
        history["val_auc"].append(float(val_auc))
        history["build_time_sec"].append(float(build_t))
        history["fw_iter_time_sec"].append(float(fw_t))
        history["peak_solver_mem_mb"].append(float(peak_mb))
        history["epoch_wall_sec"].append(float(dt))

        torch.save({
            "model":        model.state_dict(),
            "optimizer":    optim_cnn.state_dict(),
            "solver_state": build_solver_state(solver),
            "history":      history,
            "best_val_auc": best_val_auc,
            "best_epoch":   best_epoch,
            "last_epoch":   epoch,
        }, latest_path)

        print(
            f"  [BUDGET][{tag}] {epoch:03d}/{epochs} | "
            f"loss={loss_log:.4f} val={val_auc:.4f} best={best_val_auc:.4f}@{best_epoch} | "
            f"solver={solver_fit_t:.2f}s build={build_t:.2f}s fw={fw_t * 1000:.1f}ms mem={peak_mb:.1f}MB"
        )

    # Final refit on best backbone
    from PIL import Image
    best_model = ResNet50Features(l2_normalize=True).to(device)
    best_model.load_state_dict(
        torch.load(best_path, map_location=device, weights_only=False)["model"]
    )
    best_model.eval()

    with torch.no_grad():
        X_final_t = torch.stack([
            tf_test(Image.fromarray(x)) for x in X_train_raw
        ]).to(device)
        F_final = extract_features(best_model, X_final_t, device, batch_size_fwd)

        final_solver = make_solver(method, m, device, seed, svdd_p, svdd_nu, svdd_max_fw_iter)
        t0 = time.time()
        final_solver.update_beta_fw(
            F_final.double(), y_train,
            d_factor=d_factor,
            reset_beta=False,
            force_full_kernel_for_memory=(method == "exact"),
        )
        refit_dt = time.time() - t0

        F_test_np = extract_features(
            best_model, X_test, device, batch_size_fwd
        ).double().cpu().numpy()
        test_auc = final_solver.roc_auc_np(F_test_np, y_test_np)

    pd.DataFrame(history).to_csv(history_path, index=False)

    peak_mem_hist   = [x for x in history["peak_solver_mem_mb"] if not np.isnan(x)]
    peak_mem_max    = float(np.max(peak_mem_hist)) if peak_mem_hist else float("nan")
    mean_solver_fit_time = float(np.mean(history["solver_fit_time_sec"])) if history["solver_fit_time_sec"] else float("nan")
    mean_build_time      = float(np.mean(history["build_time_sec"])) if history["build_time_sec"] else float("nan")
    mean_fw_time         = float(np.mean(history["fw_iter_time_sec"])) if history["fw_iter_time_sec"] else float("nan")

    metrics = {
        "study":                 "budget",
        "dataset":               dataset_name,
        "class_idx":             int(class_idx),
        "class_name":            class_name,
        "seed":                  int(seed),
        "method":                method,
        "m":                     None if m is None else int(m),
        "epochs":                int(epochs),
        "best_val_auc":          float(best_val_auc),
        "best_epoch":            int(best_epoch),
        "test_auc":              float(test_auc),
        "solver_fit_time_sec":   mean_solver_fit_time,
        "build_time_sec":        mean_build_time,
        "fw_iter_time_sec":      mean_fw_time,
        "peak_solver_mem_mb":    peak_mem_max,
        "total_solver_time_sec": float(np.sum(history["solver_fit_time_sec"])),
        "total_train_time_sec":  float(np.sum(history["epoch_wall_sec"])),
        "refit_solver_time_sec": float(refit_dt),
        "n_train":               int(len(X_train_raw)),
        "n_val":                 int(len(X_val)),
        "n_test":                int(len(X_test)),
    }
    save_json(final_path, metrics)

    del model, best_model, final_solver, optim_cnn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def run_scaling_trial(
    out_dir: Path,
    dataset_name: str,
    data_path: str,
    class_idx: int,
    seed: int,
    device: torch.device,
    method: str,
    m,
    train_fraction: float,
    val_split: float,
    neg_to_pos_ratio: float,
    d_factor: float,
    batch_size_fwd: int,
    svdd_p: float,
    svdd_nu: float,
    svdd_max_fw_iter: int,
) -> dict:
    """
    Solver-only scaling trial on frozen ImageNet-pretrained features.
    Isolates kernel/SVDD scalability from CNN training.
    """
    tag = f"class{class_idx:03d}_{trial_tag(method, m)}_frac{train_fraction:.2f}_seed{seed}"
    trial_dir = out_dir / "scale_trials" / tag
    trial_dir.mkdir(parents=True, exist_ok=True)

    final_path = trial_dir / "final_metrics.json"
    if final_path.exists():
        return load_json(final_path)

    data = get_one_vs_rest_data(
        dataset_name, class_idx, data_path,
        val_split, neg_to_pos_ratio, seed, train_fraction,
    )
    X_train_raw = data["X_train_raw"]
    y_train     = data["y_train"].to(device)
    X_test      = data["X_test"].to(device)
    y_test      = data["y_test"].to(device)
    tf_test     = data["transform_test"]
    class_name  = data["class_name"]

    y_test_np = y_test.cpu().numpy()

    from PIL import Image
    frozen = ResNet50Features(l2_normalize=True).to(device)
    frozen.eval()

    with torch.no_grad():
        X_t = torch.stack([tf_test(Image.fromarray(x)) for x in X_train_raw]).to(device)
        F_train = extract_features(frozen, X_t, device, batch_size_fwd)
        F_test  = extract_features(frozen, X_test, device, batch_size_fwd)

    solver = make_solver(method, m, device, seed, svdd_p, svdd_nu, svdd_max_fw_iter)

    t0 = time.time()
    solver.update_beta_fw(
        F_train.double(), y_train,
        d_factor=d_factor,
        reset_beta=False,
        force_full_kernel_for_memory=(method == "exact"),
    )
    fit_dt  = time.time() - t0
    peak_mb = to_mb(solver.peak_memory_bytes_)
    build_t = solver.build_time_sec_
    fw_t    = solver.fw_iter_time_sec_

    t1 = time.time()
    test_auc = solver.roc_auc_np(F_test.double().cpu().numpy(), y_test_np)
    score_dt = time.time() - t1

    metrics = {
        "study":               "scale",
        "dataset":             dataset_name,
        "class_idx":           int(class_idx),
        "class_name":          class_name,
        "seed":                int(seed),
        "method":              method,
        "m":                   None if m is None else int(m),
        "train_fraction":      float(train_fraction),
        "test_auc":            float(test_auc),
        "solver_fit_time_sec": float(fit_dt),
        "build_time_sec":      float(build_t),
        "fw_iter_time_sec":    float(fw_t),
        "solver_score_sec":    float(score_dt),
        "peak_solver_mem_mb":  float(peak_mb),
        "n_train":             int(len(X_train_raw)),
        "n_test":              int(len(X_test)),
    }
    save_json(final_path, metrics)

    del frozen, solver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"  [SCALE][{tag}] "
        f"AUC={test_auc:.4f} fit={fit_dt:.2f}s build={build_t:.2f}s "
        f"fw={fw_t * 1000:.1f}ms mem={peak_mb:.1f}MB"
    )
    return metrics


# ============================================================
# Result collection
# ============================================================

def collect_metrics(root: Path, study: str) -> pd.DataFrame:
    records = []
    target = root / f"{study}_trials"
    if not target.exists():
        return pd.DataFrame()
    for p in target.rglob("final_metrics.json"):
        try:
            records.append(load_json(p))
        except Exception as e:
            print(f"[WARN] Cannot read {p}: {e}")
    return pd.DataFrame(records) if records else pd.DataFrame()


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Kernel approximation experiment for Large-Margin lp-SVDD.",
    )
    parser.add_argument("--out-dir",          type=str,   required=True)
    parser.add_argument("--dataset",          type=str,   choices=["cifar10", "cifar100"],
                        default="cifar10")
    parser.add_argument("--data-path",        type=str,   default="./data")
    parser.add_argument("--study",            type=str,
                        choices=["budget", "scale", "all"], default="all")

    parser.add_argument(
        "--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated seeds. Paper setting: '42' with --epochs 500.",
    )
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS,
        help="Training epochs per trial. Paper setting: 500.",
    )

    # Data
    parser.add_argument("--val-split",        type=float, default=0.20,
                        help="Validation fraction. Paper uses 20%%.")
    parser.add_argument("--neg-to-pos-ratio", type=float, default=0.50,
                        help="Anomaly-to-normal ratio in training set. "
                             "Paper ratio=50%% corresponds to 0.50.")
    parser.add_argument("--classes",          type=str,   default="all",
                        help="Comma-separated class indices or 'all'.")

    # SVDD
    parser.add_argument("--svdd-p",           type=float, default=2.0)
    parser.add_argument("--svdd-nu",          type=float, default=1.2)
    parser.add_argument("--svdd-max-fw-iter", type=int,   default=5000)
    parser.add_argument("--d-factor",         type=float, default=1.0)

    # CNN
    parser.add_argument("--cnn-lr",           type=float, default=1e-4)
    parser.add_argument("--cnn-weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm",   type=float, default=1.0)
    parser.add_argument("--batch-size-fwd",   type=int,   default=128)

    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer.")

    print(f"Seeds        : {seeds}")
    print(f"Epochs       : {args.epochs}")
    print(f"Val split    : {args.val_split}")
    print(f"Neg/pos ratio: {args.neg_to_pos_ratio}")
    if len(seeds) > 1 and args.epochs == 500:
        print("[WARN] 500 epochs � multiple seeds will be very slow. "
              "Consider --epochs 100 for multi-seed runs.")

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(os.path.expandvars(args.out_dir))
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    for d in [out_dir, fig_dir, tbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    spec        = get_dataset_spec(args.dataset)
    num_classes = spec["num_classes"]
    class_ids   = (
        list(range(num_classes))
        if args.classes == "all"
        else [int(x) for x in args.classes.split(",") if x.strip()]
    )

    save_json(out_dir / "config.json", {
        "dataset":        args.dataset,
        "seeds":          seeds,
        "epochs":         args.epochs,
        "val_split":      args.val_split,
        "neg_to_pos_ratio": args.neg_to_pos_ratio,
        "classes":        class_ids,
        "budget_sweep":   {k: v for k, v in BUDGET_SWEEP.items()},
        "scale_methods":  [[k, v] for k, v in SCALE_METHODS],
        "train_fracs":    TRAIN_FRACTIONS,
    })

    # ============================================================
    # Study 1: Budget sweep
    # ============================================================
    if args.study in ["budget", "all"]:
        print("\n=== Budget study ===")
        for seed in seeds:
            set_seed(seed)
            for class_idx in class_ids:
                for method, budgets in BUDGET_SWEEP.items():
                    for m in budgets:
                        try:
                            run_budget_trial(
                                out_dir=out_dir,
                                dataset_name=args.dataset,
                                data_path=args.data_path,
                                class_idx=class_idx,
                                seed=seed,
                                epochs=args.epochs,
                                device=device,
                                method=method,
                                m=m,
                                val_split=args.val_split,
                                neg_to_pos_ratio=args.neg_to_pos_ratio,
                                d_factor=args.d_factor,
                                cnn_lr=args.cnn_lr,
                                cnn_weight_decay=args.cnn_weight_decay,
                                grad_clip_norm=args.grad_clip_norm,
                                batch_size_fwd=args.batch_size_fwd,
                                svdd_p=args.svdd_p,
                                svdd_nu=args.svdd_nu,
                                svdd_max_fw_iter=args.svdd_max_fw_iter,
                            )
                        except Exception as e:
                            print(f"[ERROR][BUDGET] seed={seed} cls={class_idx} "
                                  f"method={method} m={m}: {e}")
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

        budget_df = collect_metrics(out_dir, "budget")
        if not budget_df.empty:
            budget_df.to_csv(tbl_dir / f"{args.dataset}_budget_results.csv", index=False)

            summary = budget_df.groupby(
                ["method", "m"], dropna=False, as_index=False
            ).agg(
                mean_test_auc=          ("test_auc",             "mean"),
                std_test_auc=           ("test_auc",             "std"),
                mean_solver_fit_time_sec=("solver_fit_time_sec", "mean"),
                std_solver_fit_time_sec= ("solver_fit_time_sec", "std"),
                mean_build_time_sec=    ("build_time_sec",       "mean"),
                std_build_time_sec=     ("build_time_sec",       "std"),
                mean_fw_iter_time_sec=  ("fw_iter_time_sec",     "mean"),
                mean_peak_mem_mb=       ("peak_solver_mem_mb",   "mean"),
                std_peak_mem_mb=        ("peak_solver_mem_mb",   "std"),
                n_trials=               ("test_auc",             "count"),
            )
            summary.to_csv(tbl_dir / f"{args.dataset}_budget_summary.csv", index=False)
            print(f"\n[TABLE] Budget summary:\n{summary.to_string(index=False)}\n")

            make_paper_grid(
                budget_df,
                out_base=fig_dir / f"{args.dataset}_approx_paper_grid",
                dataset_name=args.dataset,
            )
            plot_budget_figures(budget_df, fig_dir, args.dataset)

    # ============================================================
    # Study 2: Scaling
    # ============================================================
    if args.study in ["scale", "all"]:
        print("\n=== Scaling study ===")
        for seed in seeds:
            set_seed(seed)
            for class_idx in class_ids:
                for method, m in SCALE_METHODS:
                    for frac in TRAIN_FRACTIONS:
                        try:
                            run_scaling_trial(
                                out_dir=out_dir,
                                dataset_name=args.dataset,
                                data_path=args.data_path,
                                class_idx=class_idx,
                                seed=seed,
                                device=device,
                                method=method,
                                m=m,
                                train_fraction=frac,
                                val_split=args.val_split,
                                neg_to_pos_ratio=args.neg_to_pos_ratio,
                                d_factor=args.d_factor,
                                batch_size_fwd=args.batch_size_fwd,
                                svdd_p=args.svdd_p,
                                svdd_nu=args.svdd_nu,
                                svdd_max_fw_iter=args.svdd_max_fw_iter,
                            )
                        except Exception as e:
                            print(f"[ERROR][SCALE] seed={seed} cls={class_idx} "
                                  f"method={method} m={m} frac={frac}: {e}")
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

        scale_df = collect_metrics(out_dir, "scale")
        if not scale_df.empty:
            scale_df.to_csv(tbl_dir / f"{args.dataset}_scale_results.csv", index=False)

            summary = scale_df.groupby(
                ["method", "m", "train_fraction"], dropna=False, as_index=False
            ).agg(
                mean_test_auc=      ("test_auc",            "mean"),
                std_test_auc=       ("test_auc",            "std"),
                mean_fit_time_sec=  ("solver_fit_time_sec", "mean"),
                mean_build_time_sec=("build_time_sec",      "mean"),
                mean_peak_mem_mb=   ("peak_solver_mem_mb",  "mean"),
                mean_n_train=       ("n_train",             "mean"),
            )
            summary.to_csv(tbl_dir / f"{args.dataset}_scale_summary.csv", index=False)
            plot_scaling_figures(scale_df, fig_dir, args.dataset)

    # Re-generate paper grid from any accumulated results
    budget_df = collect_metrics(out_dir, "budget")
    if not budget_df.empty:
        make_paper_grid(
            budget_df,
            out_base=fig_dir / f"{args.dataset}_approx_paper_grid",
            dataset_name=args.dataset,
        )

    print(f"\nDone. All outputs ? {out_dir}")


if __name__ == "__main__":
    main()