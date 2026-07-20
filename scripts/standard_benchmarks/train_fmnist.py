"""
Fashion-MNIST (all classes) Large-Margin SVDD with CNN feature learning (primal update)

What this script does
---------------------
- One-vs-rest novelty detection on Fashion-MNIST for all 10 normal classes.
- For each (class, seed): trains a ResNet-50 feature extractor with an alternating scheme:
    1) SVDD β-step (Frank–Wolfe) on current deep features
    2) CNN ω-step (primal loss) to push normals inside (r^2 - rho^2) and anomalies outside (r^2 + rho^2)
- Uses validation AUROC to select the best checkpoint.
- Refit SVDD on non-augmented train features of the best checkpoint and evaluates test metrics.
- Saves per-run artifacts and a global CSV/JSONL. Supports resuming after interruption.

Checkpoint behavior
-------------------
- During training, only two model files are kept:
    * checkpoint_last.pt   -> rolling last-epoch checkpoint for resume
    * checkpoint_best.pt   -> best checkpoint by validation AUROC
- After final evaluation metrics are computed and written to disk, both checkpoint files are deleted.
- If the run is interrupted or fails before final reporting finishes, checkpoints are kept so the run can resume.

Protocol notes (kept the same as your CIFAR-10 script)
------------------------------------------------------
- Same seeds/classes, same val_split, same neg_to_pos_ratio, same alternating steps, same refit evaluation.
- Same ResNet-50 pretrained backbone and L2-normalized features.
- Same augmentation structure (RandomCrop + RandomHorizontalFlip + Normalize), but Fashion-MNIST is
  converted to 3x32x32 tensors so the exact transforms remain unchanged.

Outputs (per run)
-----------------
runs/<exp_name>/c<cls>/seed<seed>/
  - config.json
  - meta.json
  - split_indices.npz
  - history.jsonl
  - checkpoint_last.pt          (temporary; deleted after successful final reporting)
  - checkpoint_best.pt          (temporary; deleted after successful final reporting)
  - best_eval_scores.npz
  - summary.json

Global outputs
--------------
runs/<exp_name>/
  - results.csv
  - results.jsonl
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet50, ResNet50_Weights

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    balanced_accuracy_score,
)

from svdd_fw import LargeMarginLpSVDD_FW


# ----------------------------- Repro helpers -----------------------------

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ----------------------------- Data utilities -----------------------------

class TensorSubsetDataset(Dataset):
    """
    Dataset backed by a tensor of images and tensor of labels, with optional transform.
    Images are expected as float tensors in [0, 1], shape [N, 3, 32, 32].
    Labels are expected as long tensors in {+1, -1}, shape [N].
    """
    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        indices: np.ndarray,
        transform: Optional[transforms.Compose] = None,
    ):
        self.images = images
        self.labels = labels
        self.indices = indices.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return self.indices.shape[0]

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        x = self.images[idx]
        y = self.labels[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, y


def build_ovr_indices(
    train_targets: np.ndarray,
    normal_class: int,
    val_split: float,
    neg_to_pos_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Build one-vs-rest split indices for train/val:
      - Split all training indices into train_pool / val (stratified on binary y)
      - Keep all positives in train_pool; sample negatives by ratio
    """
    y_bin = np.where(train_targets == normal_class, 1, -1).astype(np.int64)
    all_idx = np.arange(len(train_targets))

    tr_pool, val_idx = train_test_split(
        all_idx,
        test_size=val_split,
        stratify=y_bin,
        random_state=seed,
    )

    y_pool = y_bin[tr_pool]
    pos_pool = tr_pool[y_pool == 1]
    neg_pool = tr_pool[y_pool == -1]

    n_pos = len(pos_pool)
    n_neg = min(int(n_pos * neg_to_pos_ratio), len(neg_pool))

    rng = np.random.default_rng(seed)
    neg_sel = rng.choice(neg_pool, size=n_neg, replace=False)

    train_idx = np.concatenate([pos_pool, neg_sel])
    rng.shuffle(train_idx)

    counts = {
        "train_pos": int(n_pos),
        "train_neg": int(n_neg),
        "train_total": int(train_idx.shape[0]),
        "val_total": int(val_idx.shape[0]),
    }
    return train_idx, val_idx, counts


# ----------------------------- Model -----------------------------

class ResNet50Features(nn.Module):
    """Pretrained ResNet-50 used as a feature extractor (fc replaced by Identity)."""
    def __init__(self, l2_normalize: bool = True):
        super().__init__()
        self.base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.base.fc = nn.Identity()
        self.l2_normalize = l2_normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.base(x)
        if self.l2_normalize:
            feats = F.normalize(feats, p=2, dim=1)
        return feats


# ----------------------------- Metrics -----------------------------

def compute_fpr_at_tpr(y01: np.ndarray, scores_pos: np.ndarray, tpr_target: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y01, scores_pos)
    idx = np.searchsorted(tpr, tpr_target, side="left")
    if idx >= len(fpr):
        return float(fpr[-1])
    return float(fpr[idx])


def compute_metrics_from_scores(
    y_pm1: np.ndarray,
    raw_scores: np.ndarray,
    r2_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """
    raw_scores: SVDD distance-like score (lower => more normal)
    For metrics that assume "higher => more positive(normal)", we use scores_pos = -raw_scores.
    """
    y01 = (y_pm1 == 1).astype(np.int64)
    scores_pos = -raw_scores

    out: Dict[str, float] = {}
    if len(np.unique(y01)) < 2:
        out["auroc"] = 0.5
        out["aupr"] = 0.5
        out["fpr95"] = 1.0
    else:
        out["auroc"] = float(roc_auc_score(y01, scores_pos))
        out["aupr"] = float(average_precision_score(y01, scores_pos))
        out["fpr95"] = float(compute_fpr_at_tpr(y01, scores_pos, 0.95))

    if r2_threshold is not None:
        y_hat = np.where(raw_scores <= r2_threshold, 1, -1)
        out["bal_acc_r2"] = float(balanced_accuracy_score(y_pm1, y_hat))
    else:
        out["bal_acc_r2"] = float("nan")

    return out


# ----------------------------- SVDD helpers -----------------------------

@torch.no_grad()
def extract_train_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    feats: List[torch.Tensor] = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        feats.append(model(xb))
    return torch.cat(feats, dim=0)


@torch.no_grad()
def compute_scores(
    model: nn.Module,
    svdd: LargeMarginLpSVDD_FW,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    scores: List[np.ndarray] = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        feats = model(xb)
        s = svdd.decision_function_torch(feats).detach().cpu().numpy()
        scores.append(s)
    return np.concatenate(scores, axis=0)


def median_heuristic_gamma(
    feats: torch.Tensor,
    d_factor: float = 1.0,
    max_samples: int = 1024,
    gamma_max: Optional[float] = None,
) -> float:
    with torch.no_grad():
        X = feats.detach()
        n = X.shape[0]
        if n > max_samples:
            idx = torch.randperm(n, device=X.device)[:max_samples]
            X = X[idx]

        d2 = torch.cdist(X.float(), X.float(), p=2.0).pow(2)
        m = d2.shape[0]
        triu = d2[torch.triu_indices(m, m, offset=1).unbind()]
        med = float(triu.median().item())
        gamma = float(d_factor / (med + 1e-12))
        if gamma_max is not None:
            gamma = min(gamma, float(gamma_max))
        return gamma


# ----------------------------- Config -----------------------------

@dataclass
class TrainConfig:
    exp_name: str = "fmnist_resnet50_primal_journal_500ep"
    data_root: str = "./data"
    out_root: str = "./runs"

    # protocol
    n_epochs: int = 500
    eval_every: int = 5
    val_split: float = 0.1
    neg_to_pos_ratio: float = 0.10

    # optimizer
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0

    # loaders
    batch_train: int = 128
    batch_eval: int = 256
    num_workers: int = 2

    # SVDD hyperparams
    p: float = 2.0
    nu: float = 1.2
    dc1: float = 1.0
    dc2: float = 1.0
    max_fw_iter: int = 1000
    tol: Optional[float] = None

    # gamma
    d_factor: float = 1.0
    gamma_max: Optional[float] = 10.0
    median_gamma_samples: int = 1024

    # dataset normalization (filled in main after loading data)
    data_mean: Optional[Tuple[float, float, float]] = None
    data_std: Optional[Tuple[float, float, float]] = None

    # seeds and tasks
    seeds: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 42, 123, 2020, 2024)
    classes: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)


# ----------------------------- IO helpers -----------------------------

def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    tmp.replace(path)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def append_csv_row(path: Path, fieldnames: List[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        safe_row = {k: row.get(k, "") for k in fieldnames}
        w.writerow(safe_row)


def get_env_meta(device: torch.device) -> Dict[str, Any]:
    meta = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
    if torch.cuda.is_available():
        meta["cuda_device_name"] = torch.cuda.get_device_name(0)
        meta["cuda_capability"] = str(torch.cuda.get_device_capability(0))
    return meta


def safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception as e:
        print(f"[WARN] Could not delete {path}: {e}")


# ----------------------------- Training (one run) -----------------------------

def train_one_run(
    cfg: TrainConfig,
    device: torch.device,
    train_imgs: torch.Tensor,
    train_targets: np.ndarray,
    test_imgs: torch.Tensor,
    test_targets: np.ndarray,
    normal_class: int,
    seed: int,
    run_dir: Path,
) -> Dict[str, Any]:
    """
    Train for a single (class, seed). Supports resuming from checkpoint_last.pt.
    Checkpoints are deleted only after final reporting succeeds.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        atomic_write_json(cfg_path, asdict(cfg))

    split_path = run_dir / "split_indices.npz"
    if split_path.exists():
        data = np.load(split_path, allow_pickle=True)
        train_idx = data["train_idx"]
        val_idx = data["val_idx"]
    else:
        train_idx, val_idx, _counts = build_ovr_indices(
            train_targets=train_targets,
            normal_class=normal_class,
            val_split=cfg.val_split,
            neg_to_pos_ratio=cfg.neg_to_pos_ratio,
            seed=seed,
        )
        np.savez_compressed(split_path, train_idx=train_idx, val_idx=val_idx)

    y_train_all = np.where(train_targets == normal_class, 1, -1).astype(np.int64)
    y_test_all = np.where(test_targets == normal_class, 1, -1).astype(np.int64)

    y_train = torch.tensor(y_train_all, dtype=torch.long)
    y_train_sub = y_train[torch.from_numpy(train_idx)]
    y_val_sub = y_train[torch.from_numpy(val_idx)]
    y_test = torch.tensor(y_test_all, dtype=torch.long)

    n_pos = int((y_train_sub == 1).sum().item())
    n_neg = int((y_train_sub == -1).sum().item())

    if cfg.data_mean is None or cfg.data_std is None:
        raise ValueError("cfg.data_mean/std must be set (computed in main).")

    mean = cfg.data_mean
    std = cfg.data_std

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Normalize(mean, std),
    ])
    transform_eval = transforms.Normalize(mean, std)

    ds_train = TensorSubsetDataset(train_imgs, y_train, train_idx, transform=transform_train)
    ds_val = TensorSubsetDataset(train_imgs, y_train, val_idx, transform=transform_eval)
    ds_test = TensorSubsetDataset(test_imgs, y_test, np.arange(len(test_targets)), transform=transform_eval)

    loader_train = DataLoader(
        ds_train,
        batch_size=cfg.batch_train,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )
    loader_val = DataLoader(
        ds_val,
        batch_size=cfg.batch_eval,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )
    loader_test = DataLoader(
        ds_test,
        batch_size=cfg.batch_eval,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    model = ResNet50Features(l2_normalize=True).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    start_epoch = 1
    best_val_auroc = -1.0
    best_epoch = -1
    gamma_used: Optional[float] = None

    ckpt_last = run_dir / "checkpoint_last.pt"
    ckpt_best = run_dir / "checkpoint_best.pt"
    history_path = run_dir / "history.jsonl"

    if ckpt_last.exists():
        ckpt = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_auroc = float(ckpt.get("best_val_auroc", -1.0))
        best_epoch = int(ckpt.get("best_epoch", -1))
        gamma_used = float(ckpt.get("gamma_used")) if ckpt.get("gamma_used") is not None else None

    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        meta = get_env_meta(device)
        meta.update({
            "normal_class": int(normal_class),
            "seed": int(seed),
            "train_pos": int(n_pos),
            "train_neg": int(n_neg),
            "train_total": int(len(ds_train)),
            "val_total": int(len(ds_val)),
            "test_total": int(len(ds_test)),
        })
        atomic_write_json(meta_path, meta)

    svdd: Optional[LargeMarginLpSVDD_FW] = None

    if gamma_used is None:
        set_all_seeds(seed)
        with torch.no_grad():
            O0 = extract_train_features(model, loader_train, device)
        gamma_used = median_heuristic_gamma(
            O0,
            d_factor=cfg.d_factor,
            max_samples=cfg.median_gamma_samples,
            gamma_max=cfg.gamma_max,
        )
        del O0
        torch.cuda.empty_cache()

    svdd = LargeMarginLpSVDD_FW(
        gamma=float(gamma_used),
        p=cfg.p,
        nu=cfg.nu,
        dc1=cfg.dc1,
        dc2=cfg.dc2,
        max_fw_iter=cfg.max_fw_iter,
        tol=cfg.tol,
        device=str(device),
        dtype=torch.float64,
        verbose=False,
    )

    t_run_start = time.time()

    for epoch in range(start_epoch, cfg.n_epochs + 1):
        t0 = time.time()
        model.train()

        with torch.no_grad():
            O_train = extract_train_features(model, loader_train, device)

        try:
            svdd.update_beta_fw(O_train, y_train_sub.to(device), d_factor=cfg.d_factor, reset_beta=False)
        except TypeError:
            svdd.update_beta_fw(O_train, y_train_sub.to(device), d_factor=cfg.d_factor)

        if getattr(svdd, "beta_", None) is None or getattr(svdd, "r2_", None) is None or getattr(svdd, "rho2_", None) is None:
            ckpt_obj = {
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "best_val_auroc": best_val_auroc,
                "best_epoch": best_epoch,
                "gamma_used": gamma_used,
            }
            torch.save(ckpt_obj, ckpt_last)
            append_jsonl(history_path, {
                "epoch": epoch,
                "train_loss": None,
                "val_auroc": None,
                "seconds": time.time() - t0,
                "note": "svdd_invalid",
            })
            continue

        r2 = float(svdd.r2_.detach().item()) if isinstance(svdd.r2_, torch.Tensor) else float(svdd.r2_)
        rho2 = float(svdd.rho2_.detach().item()) if isinstance(svdd.rho2_, torch.Tensor) else float(svdd.rho2_)
        thr_pos = torch.tensor(r2 - rho2, device=device, dtype=torch.float32)
        thr_neg = torch.tensor(r2 + rho2, device=device, dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        total_loss_val = 0.0

        for xb, yb in loader_train:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            feats = model(xb)
            scores = svdd.decision_function_torch(feats).to(torch.float32)

            pos_mask = (yb == 1)
            neg_mask = (yb == -1)

            loss_pos = torch.tensor(0.0, device=device)
            loss_neg = torch.tensor(0.0, device=device)

            if pos_mask.any():
                loss_pos = F.softplus(scores[pos_mask] - thr_pos).sum() / max(1, n_pos)
            if neg_mask.any():
                loss_neg = F.softplus(thr_neg - scores[neg_mask]).sum() / max(1, n_neg)

            loss = loss_pos + loss_neg
            loss.backward()
            total_loss_val += float(loss.detach().item())

        if cfg.grad_clip and cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        val_auroc = None
        if (epoch % cfg.eval_every == 0) or (epoch == cfg.n_epochs):
            with torch.no_grad():
                O_train_sync = extract_train_features(model, loader_train, device)
                try:
                    svdd.update_beta_fw(O_train_sync, y_train_sub.to(device), d_factor=cfg.d_factor, reset_beta=False)
                except TypeError:
                    svdd.update_beta_fw(O_train_sync, y_train_sub.to(device), d_factor=cfg.d_factor)

                val_scores = compute_scores(model, svdd, loader_val, device)
                y_val_np = y_val_sub.cpu().numpy()
                val_metrics = compute_metrics_from_scores(y_val_np, val_scores, r2_threshold=r2)
                val_auroc = float(val_metrics["auroc"])

            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                best_epoch = epoch
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "best_val_auroc": best_val_auroc,
                    "best_epoch": best_epoch,
                    "gamma_used": gamma_used,
                }, ckpt_best)

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "best_val_auroc": best_val_auroc,
            "best_epoch": best_epoch,
            "gamma_used": gamma_used,
        }, ckpt_last)

        append_jsonl(history_path, {
            "epoch": epoch,
            "train_loss": total_loss_val,
            "val_auroc": val_auroc,
            "r2": r2,
            "rho2": rho2,
            "gamma": gamma_used,
            "seconds": time.time() - t0,
        })

        if val_auroc is not None:
            print(f"[c{normal_class} seed{seed}] ep{epoch:03d}/{cfg.n_epochs} "
                  f"loss={total_loss_val:.4f} val_auroc={val_auroc:.6f} best={best_val_auroc:.6f}@{best_epoch} "
                  f"r2={r2:.4f} rho2={rho2:.4f} gamma={gamma_used:.3e} t={time.time()-t0:.1f}s")
        else:
            print(f"[c{normal_class} seed{seed}] ep{epoch:03d}/{cfg.n_epochs} "
                  f"loss={total_loss_val:.4f} best={best_val_auroc:.6f}@{best_epoch} "
                  f"r2={r2:.4f} rho2={rho2:.4f} gamma={gamma_used:.3e} t={time.time()-t0:.1f}s")

    # ---------------- Final evaluation using best checkpoint ----------------
    if ckpt_best.exists():
        best = torch.load(ckpt_best, map_location=device)
        model.load_state_dict(best["model"])
        best_epoch = int(best["epoch"])
        best_val_auroc = float(best["best_val_auroc"])
    else:
        best = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(best["model"])
        best_epoch = int(best["epoch"])
        best_val_auroc = float(best.get("best_val_auroc", -1.0))

    model.eval()

    ds_train_eval = TensorSubsetDataset(train_imgs, y_train, train_idx, transform=transform_eval)
    loader_train_eval = DataLoader(
        ds_train_eval,
        batch_size=cfg.batch_eval,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    with torch.no_grad():
        O_train_final = extract_train_features(model, loader_train_eval, device)
    try:
        svdd.update_beta_fw(O_train_final, y_train_sub.to(device), d_factor=cfg.d_factor, reset_beta=True)
    except TypeError:
        try:
            svdd.update_beta_fw(O_train_final, y_train_sub.to(device), d_factor=cfg.d_factor)
        except Exception:
            svdd.update_beta_fw(O_train_final, y_train_sub.to(device))

    y_val_np = y_val_sub.cpu().numpy()
    y_test_np = y_test.cpu().numpy()

    with torch.no_grad():
        val_scores_best = compute_scores(model, svdd, loader_val, device)
        test_scores_best = compute_scores(model, svdd, loader_test, device)

    r2_final = float(svdd.r2_.detach().item()) if isinstance(svdd.r2_, torch.Tensor) else float(svdd.r2_)
    metrics_val = compute_metrics_from_scores(y_val_np, val_scores_best, r2_threshold=r2_final)
    metrics_test = compute_metrics_from_scores(y_test_np, test_scores_best, r2_threshold=r2_final)

    np.savez_compressed(
        run_dir / "best_eval_scores.npz",
        y_val=y_val_np,
        val_scores=val_scores_best.astype(np.float32),
        y_test=y_test_np,
        test_scores=test_scores_best.astype(np.float32),
        r2=float(r2_final),
        gamma=float(gamma_used),
    )

    elapsed = time.time() - t_run_start

    summary = {
        "dataset": "FashionMNIST",
        "normal_class": int(normal_class),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_auroc_during_train": float(best_val_auroc),
        "gamma_used": float(gamma_used),
        "train_pos": int(n_pos),
        "train_neg": int(n_neg),
        "val_metrics_refit": metrics_val,
        "test_metrics_refit": metrics_test,
        "seconds_total": float(elapsed),
    }
    atomic_write_json(run_dir / "summary.json", summary)

    # Successful final reporting is done. Remove temporary checkpoints.
    safe_unlink(ckpt_last)
    safe_unlink(ckpt_best)

    del model, opt, svdd
    torch.cuda.empty_cache()
    gc.collect()

    return summary


# ----------------------------- Main orchestration -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", type=str, default=None, help="Output root folder (default from config).")
    parser.add_argument("--exp_name", type=str, default=None, help="Experiment name (default from config).")
    parser.add_argument("--epochs", type=int, default=None, help="Override n_epochs.")
    parser.add_argument("--num_workers", type=int, default=None, help="Override dataloader workers.")
    parser.add_argument("--neg_to_pos_ratio", type=float, default=None, help="Override neg_to_pos_ratio.")
    args = parser.parse_args()

    cfg = TrainConfig()
    if args.out_root is not None:
        cfg.out_root = args.out_root
    if args.exp_name is not None:
        cfg.exp_name = args.exp_name
    if args.epochs is not None:
        cfg.n_epochs = int(args.epochs)
    if args.num_workers is not None:
        cfg.num_workers = int(args.num_workers)
    if args.neg_to_pos_ratio is not None:
        cfg.neg_to_pos_ratio = float(args.neg_to_pos_ratio)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    out_dir = Path(cfg.out_root) / cfg.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = datasets.FashionMNIST(root=cfg.data_root, train=True, download=True, transform=None)
    test_raw = datasets.FashionMNIST(root=cfg.data_root, train=False, download=True, transform=None)

    train_targets = train_raw.targets.detach().cpu().numpy().astype(np.int64)
    test_targets = test_raw.targets.detach().cpu().numpy().astype(np.int64)

    train_imgs = train_raw.data.unsqueeze(1).contiguous().float() / 255.0
    test_imgs = test_raw.data.unsqueeze(1).contiguous().float() / 255.0

    train_imgs = F.pad(train_imgs, (2, 2, 2, 2))
    test_imgs = F.pad(test_imgs, (2, 2, 2, 2))

    train_imgs = train_imgs.repeat(1, 3, 1, 1).contiguous()
    test_imgs = test_imgs.repeat(1, 3, 1, 1).contiguous()

    with torch.no_grad():
        m = train_imgs.mean(dim=(0, 2, 3)).cpu().numpy().tolist()
        s = train_imgs.std(dim=(0, 2, 3), unbiased=False).cpu().numpy().tolist()
    cfg.data_mean = (float(m[0]), float(m[1]), float(m[2]))
    cfg.data_std = (float(s[0]), float(s[1]), float(s[2]))

    atomic_write_json(out_dir / "experiment_config.json", asdict(cfg))
    atomic_write_json(out_dir / "experiment_meta.json", get_env_meta(device))

    results_csv = out_dir / "results.csv"
    results_jsonl = out_dir / "results.jsonl"

    csv_fields = [
        "dataset", "normal_class", "seed",
        "best_epoch", "best_val_auroc_during_train",
        "gamma_used", "train_pos", "train_neg",
        "val_auroc_refit", "val_aupr_refit", "val_fpr95_refit", "val_bal_acc_r2_refit",
        "test_auroc_refit", "test_aupr_refit", "test_fpr95_refit", "test_bal_acc_r2_refit",
        "seconds_total",
    ]

    completed = set()
    if results_jsonl.exists():
        with results_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    completed.add((int(obj["normal_class"]), int(obj["seed"])))
                except Exception:
                    continue

    tasks: List[Tuple[int, int]] = []
    for c in cfg.classes:
        for s in cfg.seeds:
            tasks.append((int(c), int(s)))

    tasks.sort(key=lambda t: (t[0], t[1]))

    for (normal_class, seed) in tasks:
        if (normal_class, seed) in completed:
            print(f"[SKIP] class={normal_class} seed={seed} already completed.")
            continue

        run_dir = out_dir / f"c{normal_class:02d}" / f"seed{seed}"
        print("\n" + "=" * 80)
        print(f"RUN: FashionMNIST class={normal_class} seed={seed} -> {run_dir}")
        print("=" * 80)

        try:
            set_all_seeds(seed)
            summary = train_one_run(
                cfg=cfg,
                device=device,
                train_imgs=train_imgs,
                train_targets=train_targets,
                test_imgs=test_imgs,
                test_targets=test_targets,
                normal_class=normal_class,
                seed=seed,
                run_dir=run_dir,
            )

            row = {
                "dataset": summary["dataset"],
                "normal_class": summary["normal_class"],
                "seed": summary["seed"],
                "best_epoch": summary["best_epoch"],
                "best_val_auroc_during_train": summary["best_val_auroc_during_train"],
                "gamma_used": summary["gamma_used"],
                "train_pos": summary["train_pos"],
                "train_neg": summary["train_neg"],
                "val_auroc_refit": summary["val_metrics_refit"]["auroc"],
                "val_aupr_refit": summary["val_metrics_refit"]["aupr"],
                "val_fpr95_refit": summary["val_metrics_refit"]["fpr95"],
                "val_bal_acc_r2_refit": summary["val_metrics_refit"]["bal_acc_r2"],
                "test_auroc_refit": summary["test_metrics_refit"]["auroc"],
                "test_aupr_refit": summary["test_metrics_refit"]["aupr"],
                "test_fpr95_refit": summary["test_metrics_refit"]["fpr95"],
                "test_bal_acc_r2_refit": summary["test_metrics_refit"]["bal_acc_r2"],
                "seconds_total": summary["seconds_total"],
            }

            append_csv_row(results_csv, csv_fields, row)
            append_jsonl(results_jsonl, summary)
            completed.add((normal_class, seed))

            print(f"[DONE] class={normal_class} seed={seed} "
                  f"test_auroc={row['test_auroc_refit']:.6f} aupr={row['test_aupr_refit']:.6f} fpr95={row['test_fpr95_refit']:.6f}")

        except KeyboardInterrupt:
            print("\n[INTERRUPT] Received KeyboardInterrupt. Exiting safely.")
            break
        except Exception as e:
            err = {
                "dataset": "FashionMNIST",
                "normal_class": int(normal_class),
                "seed": int(seed),
                "error": repr(e),
                "timestamp": datetime.utcnow().isoformat() + "Z",
            }
            append_jsonl(out_dir / "errors.jsonl", err)
            print(f"[ERROR] class={normal_class} seed={seed}: {e!r}")

    print("\nAll possible tasks finished or skipped. Results at:")
    print(f"  {results_csv}")
    print(f"  {results_jsonl}")


if __name__ == "__main__":
    main()
