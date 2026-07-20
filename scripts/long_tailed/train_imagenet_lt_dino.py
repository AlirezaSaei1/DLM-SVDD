import os
import time
import json
import csv
import random
import socket
import signal
import shutil
import inspect
import traceback
import argparse
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
# from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
)

from svdd_fw import LargeMarginLpSVDD_FW


# ============================================================
# Args
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="ImageNet-LT paper-protocol dual-worker runner")
    p.add_argument("--direction", type=str, required=True,
                   choices=["forward", "backward", "mid_fwd", "mid_bwd"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--gamma_subsample", type=int, default=20000)
    p.add_argument("--root", type=str, required=True)
    p.add_argument("--exp_name", type=str, default="Imagenet_LT_DINO_SVDD")
    p.add_argument("--data_root", type=str, default="YOUR_DATA_PATH")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lt_split_dir", type=str, default=None)

    p.add_argument("--n_epochs", type=int, default=500)
    p.add_argument("--val_every", type=int, default=5, help="Run validation every N epochs")
    p.add_argument("--val_split", type=float, default=0.20)
    p.add_argument("--batch_size_feat", type=int, default=256)
    p.add_argument("--batch_size_cnn", type=int, default=128)
    p.add_argument("--cnn_lr", type=float, default=1e-4)
    p.add_argument("--cnn_weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)

    p.add_argument("--svdd_p", type=float, default=2.0)
    p.add_argument("--svdd_nu", type=float, default=1.2)
    p.add_argument("--svdd_max_fw_iter", type=int, default=500)
    p.add_argument("--svdd_max_fw_iter_final", type=int, default=2500)
    p.add_argument("--svdd_gamma", type=str, default="auto_once")
    p.add_argument("--d_factor", type=float, default=1.0)

    p.add_argument("--stale_lock_hours", type=float, default=12.0)
    p.add_argument("--worker_name", type=str, default=None)
    p.add_argument("--skip_completed", action="store_true", default=True)
    p.add_argument("--no_skip_completed", action="store_false", dest="skip_completed")

    p.add_argument("--many_thresh", type=int, default=100)
    p.add_argument("--few_thresh", type=int, default=20)

    p.add_argument("--balanced_omega_batches", action="store_true", default=True)
    p.add_argument("--no_balanced_omega_batches", action="store_false", dest="balanced_omega_batches")

    p.add_argument(
        "--mid_start", type=int, default=None,
        help=(
            "Starting class index for mid_fwd / mid_bwd workers. "
            "If not set, auto-detected from existing done files as the midpoint "
            "between the current forward and backward frontiers."
        ),
    )

    p.add_argument(
        "--init_eval_counts_as_best",
        action="store_true",
        default=True,
        help=(
            "When set, the pre-omega pretrained-CNN evaluation is eligible to "
            "become the best model and seeds best_val_bacc. "
            "Default (True): the evaluation is printed for diagnostics only "
            "and the best model can only come from the alternating optimisation."
        ),
    )

    return p.parse_args()


ARGS = parse_args()

DEVICE = torch.device(f"cuda:{ARGS.gpu}" if torch.cuda.is_available() else "cpu")
ROOT = Path(ARGS.root).expanduser().resolve() / ARGS.exp_name
DATA_ROOT = Path(ARGS.data_root).expanduser().resolve()
LT_SPLIT_DIR = (
    Path(ARGS.lt_split_dir).expanduser().resolve()
    if ARGS.lt_split_dir
    else DATA_ROOT / "splits"
)

CKPT_DIR = ROOT / "checkpoints"
BEST_DIR = ROOT / "best_models"
RES_DIR = ROOT / "results"
LOCK_DIR = ROOT / "locks"
REPORT_DIR = ROOT / "reports"
FAIL_DIR = ROOT / "failures"

REPORT_LOCK_DIR = ROOT / "_report_lock"

for _p in [ROOT, LT_SPLIT_DIR, CKPT_DIR, BEST_DIR, RES_DIR, LOCK_DIR, REPORT_DIR, FAIL_DIR]:
    _p.mkdir(parents=True, exist_ok=True)

WORKER_NAME = ARGS.worker_name or f"{ARGS.direction}_gpu{ARGS.gpu}"
HOST = socket.gethostname()
PID = os.getpid()
STALE_LOCK_SECONDS = int(ARGS.stale_lock_hours * 3600)

N_CLASSES = 1000


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(ARGS.seed)
if torch.cuda.is_available():
    torch.cuda.set_device(ARGS.gpu)

print(f"Worker={WORKER_NAME} | direction={ARGS.direction} | device={DEVICE}")
print(f"ROOT={ROOT}")
print(f"DATA_ROOT={DATA_ROOT}")
print(f"LT_SPLIT_DIR={LT_SPLIT_DIR}")


# ============================================================
# Atomic helpers
# ============================================================
def atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{HOST}.{PID}")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{HOST}.{PID}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


# ============================================================
# Lock helpers
# ============================================================
def _write_lock_meta(lock_path: Path):
    meta = {
        "worker_name": WORKER_NAME,
        "direction": ARGS.direction,
        "gpu": ARGS.gpu,
        "host": HOST,
        "pid": PID,
        "claimed_at": time.time(),
    }
    atomic_write_json(lock_path / "meta.json", meta)
    with open(lock_path / "heartbeat.txt", "w") as f:
        f.write(str(time.time()))


class RunLock:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.path = LOCK_DIR / run_id
        self.acquired = False

    def claim(self):
        if self.acquired:
            return "owned"

        try:
            self.path.mkdir(parents=False, exist_ok=False)
            _write_lock_meta(self.path)
            self.acquired = True
            return "acquired"
        except FileExistsError:
            pass

        meta_path = self.path / "meta.json"
        hb_path = self.path / "heartbeat.txt"
        meta = load_json(meta_path) if meta_path.exists() else {}
        owner = meta.get("worker_name")

        if owner == WORKER_NAME:
            _write_lock_meta(self.path)
            self.acquired = True
            return "reclaimed_own"

        last_ts = 0.0
        if hb_path.exists():
            try:
                last_ts = float(hb_path.read_text().strip())
            except Exception:
                last_ts = hb_path.stat().st_mtime
        elif self.path.exists():
            last_ts = self.path.stat().st_mtime

        is_stale = (time.time() - last_ts) > STALE_LOCK_SECONDS
        if is_stale:
            stale_backup = self.path.with_name(self.path.name + f".stale.{int(time.time())}")
            try:
                os.replace(self.path, stale_backup)
                self.path.mkdir(parents=False, exist_ok=False)
                _write_lock_meta(self.path)
                self.acquired = True
                return "stolen_stale"
            except Exception:
                if stale_backup.exists() and not self.path.exists():
                    try:
                        os.replace(stale_backup, self.path)
                    except Exception:
                        pass
                return "busy"

        return "busy"

    def touch(self):
        if not self.acquired:
            return
        with open(self.path / "heartbeat.txt", "w") as f:
            f.write(str(time.time()))

    def release(self):
        if not self.acquired:
            return
        try:
            if self.path.exists():
                shutil.rmtree(self.path)
        except Exception as e:
            print(f"[WARN] failed to release lock {self.path}: {e}")
        self.acquired = False


CURRENT_RUN_LOCK = None


def _cleanup_on_signal(signum, frame):
    global CURRENT_RUN_LOCK
    print(f"\n[Signal] caught {signum}; releasing lock and exiting.")
    if CURRENT_RUN_LOCK is not None:
        CURRENT_RUN_LOCK.release()
    raise SystemExit(1)


signal.signal(signal.SIGINT, _cleanup_on_signal)
signal.signal(signal.SIGTERM, _cleanup_on_signal)


@contextmanager
def simple_dir_lock(lock_path: Path, timeout_seconds: int = 3600):
    start = time.time()
    while True:
        try:
            lock_path.mkdir(parents=False, exist_ok=False)
            break
        except FileExistsError:
            age = time.time() - lock_path.stat().st_mtime
            if age > timeout_seconds:
                try:
                    shutil.rmtree(lock_path)
                    continue
                except Exception:
                    pass
            if time.time() - start > timeout_seconds:
                raise TimeoutError(f"Timeout waiting for lock: {lock_path}")
            time.sleep(2)
    try:
        yield
    finally:
        try:
            if lock_path.exists():
                shutil.rmtree(lock_path)
        except Exception:
            pass


# ============================================================
# ImageNet-LT split file helpers
# ============================================================
SPLIT_FILES = {
    "train": "ImageNet_LT_train.txt",
    "test":  "ImageNet_LT_test.txt",
}


def _parse_split_file(split: str):
    fpath = LT_SPLIT_DIR / SPLIT_FILES[split]
    entries = []
    with open(fpath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            rel_path, cls_str = parts
            entries.append((rel_path, int(cls_str)))
    return entries


def ensure_lt_splits():
    required = [LT_SPLIT_DIR / "ImageNet_LT_train.txt", LT_SPLIT_DIR / "ImageNet_LT_test.txt"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required ImageNet-LT split files: {missing}")


# ============================================================
# Class split info (Many / Medium / Few)
# ============================================================
_CLASS_SPLIT_CACHE = None


def get_class_split_info():
    global _CLASS_SPLIT_CACHE
    if _CLASS_SPLIT_CACHE is not None:
        return _CLASS_SPLIT_CACHE

    cache_path = RES_DIR / "imagenet_lt_class_split_info.json"
    if cache_path.exists():
        d = load_json(cache_path)
        _CLASS_SPLIT_CACHE = {
            "img_num_per_cls": d["img_num_per_cls"],
            "many_cls": set(d["many_cls"]),
            "medium_cls": set(d["medium_cls"]),
            "few_cls": set(d["few_cls"]),
        }
        return _CLASS_SPLIT_CACHE

    train_entries = _parse_split_file("train")
    img_num_per_cls = [0] * N_CLASSES
    for _, cls_id in train_entries:
        img_num_per_cls[cls_id] += 1

    many_cls   = {c for c, n in enumerate(img_num_per_cls) if n > ARGS.many_thresh}
    few_cls    = {c for c, n in enumerate(img_num_per_cls) if n < ARGS.few_thresh}
    medium_cls = {c for c in range(N_CLASSES) if c not in many_cls and c not in few_cls}

    result = {
        "img_num_per_cls": img_num_per_cls,
        "many_cls": sorted(many_cls),
        "medium_cls": sorted(medium_cls),
        "few_cls": sorted(few_cls),
    }
    atomic_write_json(cache_path, result)
    _CLASS_SPLIT_CACHE = {
        "img_num_per_cls": img_num_per_cls,
        "many_cls": many_cls,
        "medium_cls": medium_cls,
        "few_cls": few_cls,
    }
    print(
        f"[DATA] Class splits - Many: {len(many_cls)}, "
        f"Medium: {len(medium_cls)}, Few: {len(few_cls)}"
    )
    return _CLASS_SPLIT_CACHE


# ============================================================
# Dataset
# ============================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

transform_eval = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class ImageNetLTDataset(Dataset):
    def __init__(self, data_root: Path, entries: list, transform=None, indices=None):
        self.data_root = data_root
        self.transform = transform
        if indices is not None:
            self.entries = [entries[i] for i in indices]
        else:
            self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        rel_path, cls_id = self.entries[idx]
        img_path = self.data_root / rel_path
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, cls_id


# ============================================================
# Model
# ============================================================
class ResNet50Features(nn.Module):
    """
    ResNet50 feature extractor with DINO self-supervised pretrained weights.
    Output dimensionality: 2048. Fresh backbone loaded per instantiation.
    """
    def __init__(self, l2_normalize: bool = True):
        super().__init__()
        self.base = torch.hub.load(
            "facebookresearch/dino:main",
            "dino_resnet50",
            pretrained=True,
            verbose=False,
        )
        if hasattr(self.base, "head"):
            self.base.head = nn.Identity()
        self.l2_normalize = l2_normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.base(x)
        if self.l2_normalize:
            feats = F.normalize(feats, p=2, dim=1)
        return feats


def make_loader(data_root, entries, transform, batch_size, indices=None, shuffle=False):
    """Helper to create a DataLoader with consistent settings (8 workers)."""
    ds = ImageNetLTDataset(data_root, entries, transform=transform, indices=indices)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=8,
        pin_memory=True,
        persistent_workers=False,
    )


@torch.no_grad()
def extract_features_from_loader(model: nn.Module, loader: DataLoader) -> torch.Tensor:
    """Mirrors the notebook exactly: sets eval inside, never restores - caller controls mode."""
    model.eval()
    feats = []
    for xb, _ in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        fb = model(xb)
        feats.append(fb.detach().cpu())
    return torch.cat(feats, dim=0)


def extract_features_from_entries(
    model: nn.Module,
    data_root: Path,
    entries: list,
    transform,
    batch_size: int = 256,
    indices=None,
) -> torch.Tensor:
    loader = make_loader(data_root, entries, transform, batch_size, indices=indices)
    return extract_features_from_loader(model, loader)


# ============================================================
# One-vs-rest task construction
# ============================================================
def build_one_vs_rest_task(train_entries: list, normal_class: int, val_split: float, seed: int):
    y_all = np.array(
        [1 if cls_id == normal_class else -1 for _, cls_id in train_entries],
        dtype=np.int64,
    )

    idx = np.arange(len(y_all))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_split,
        stratify=y_all,
        random_state=seed,
    )

    y_train = torch.from_numpy(y_all[train_idx]).long()
    y_val   = torch.from_numpy(y_all[val_idx]).long()
    return train_idx, val_idx, y_train, y_val


def get_test_labels(test_entries: list, normal_class: int) -> np.ndarray:
    return np.array(
        [1 if cls_id == normal_class else -1 for _, cls_id in test_entries],
        dtype=np.int64,
    )


def get_val_every_for_train_pos(train_pos_count: int) -> int:
    return 1


def get_early_stop_cfg(train_pos_count: int):
    if train_pos_count < 20:
        min_epochs = 20
    elif train_pos_count < 50:
        min_epochs = 25
    elif train_pos_count < 100:
        min_epochs = 30
    else:
        min_epochs = 45
    return {"min_epochs": min_epochs, "patience_epochs": 15}


def get_alpha_neg_subsample_size(train_pos_count: int, total_neg_count: int) -> int:
    if total_neg_count <= 0:
        return 0
    target = max(5000, 100 * train_pos_count)
    target = min(target, 20000)
    return min(total_neg_count, target)


def build_alpha_training_subset(train_idx_np, y_train_cpu, epoch_seed: int):
    y_np = y_train_cpu.numpy()
    pos_rel = np.where(y_np == 1)[0]
    neg_rel = np.where(y_np == -1)[0]

    pos_abs = train_idx_np[pos_rel]
    neg_abs = train_idx_np[neg_rel]

    rng = np.random.default_rng(epoch_seed)
    neg_take = get_alpha_neg_subsample_size(len(pos_abs), len(neg_abs))

    if neg_take >= len(neg_abs):
        neg_sel = neg_abs.copy()
    else:
        neg_sel = rng.choice(neg_abs, size=neg_take, replace=False)

    alpha_idx = np.concatenate([pos_abs, neg_sel]).astype(np.int64)
    alpha_y = np.concatenate([
        np.ones(len(pos_abs), dtype=np.int64),
        -np.ones(len(neg_sel), dtype=np.int64),
    ])

    order = rng.permutation(len(alpha_idx))
    alpha_idx = alpha_idx[order]
    alpha_y = alpha_y[order]

    return alpha_idx.tolist(), torch.from_numpy(alpha_y).long()


def build_balanced_omega_index_list(train_idx_np, y_train_cpu, batch_size: int, epoch_seed: int):
    y_np = y_train_cpu.numpy()
    pos_rel = np.where(y_np == 1)[0]
    neg_rel = np.where(y_np == -1)[0]

    if len(pos_rel) == 0 or len(neg_rel) == 0:
        rng = np.random.default_rng(epoch_seed)
        rel = np.arange(len(train_idx_np))
        rng.shuffle(rel)
        return train_idx_np[rel].tolist()

    rng = np.random.default_rng(epoch_seed)
    n_batches = int(np.ceil(len(train_idx_np) / batch_size))

    pos_per_batch = max(1, min(batch_size // 8, batch_size - 1))
    neg_per_batch = batch_size - pos_per_batch

    pos_abs = train_idx_np[pos_rel]
    neg_abs = train_idx_np[neg_rel]

    sampled = []
    for _ in range(n_batches):
        pos_sel = rng.choice(pos_abs, size=pos_per_batch, replace=True)
        neg_replace = len(neg_abs) < neg_per_batch
        neg_sel = rng.choice(neg_abs, size=neg_per_batch, replace=neg_replace)

        batch_idx = np.concatenate([pos_sel, neg_sel])
        rng.shuffle(batch_idx)
        sampled.extend(batch_idx.tolist())

    return sampled


# ============================================================
# Metrics
# ============================================================
def _safe_div(a, b, eps=1e-12):
    return float(a) / float(b + eps)


def best_threshold_by_bacc(y_true_pm1: np.ndarray, scores: np.ndarray, smaller_is_pos: bool = True):
    y_true = y_true_pm1.astype(int)
    pos = (y_true == 1)
    neg = ~pos
    P = int(pos.sum())
    N = int(neg.sum())

    if P == 0 or N == 0:
        thr = float(np.median(scores))
        return thr, 0.5, {"TP": 0, "FP": 0, "TN": 0, "FN": 0, "TPR": 0.0, "TNR": 0.0}

    s = scores.copy()
    if not smaller_is_pos:
        s = -s

    order = np.argsort(s)
    s_sorted = s[order]
    y_sorted = y_true[order]

    is_pos_sorted = (y_sorted == 1).astype(np.int32)
    cum_pos = np.cumsum(is_pos_sorted)
    k = np.arange(len(s_sorted), dtype=np.int64)
    pred_pos_count = k + 1

    TP = cum_pos
    FP = pred_pos_count - TP
    FN = P - TP
    TN = N - FP

    TPR = TP / (P + 1e-12)
    TNR = TN / (N + 1e-12)
    bacc = 0.5 * (TPR + TNR)

    best_idx = int(np.argmax(bacc))
    bacc_best = float(bacc[best_idx])
    thr_best_in_s = float(s_sorted[best_idx])
    thr_best = thr_best_in_s if smaller_is_pos else -thr_best_in_s

    detail = {
        "TP": int(TP[best_idx]),
        "FP": int(FP[best_idx]),
        "TN": int(TN[best_idx]),
        "FN": int(FN[best_idx]),
        "TPR": float(TPR[best_idx]),
        "TNR": float(TNR[best_idx]),
    }
    return thr_best, bacc_best, detail


def compute_metrics(y_true_pm1: np.ndarray, scores: np.ndarray, thr: float, smaller_is_pos: bool = True):
    y_true = y_true_pm1.astype(int)
    y_bin  = (y_true == 1).astype(int)

    if smaller_is_pos:
        pred_pos      = (scores <= thr)
        score_for_auc = -scores
    else:
        pred_pos      = (scores >= thr)
        score_for_auc = scores

    y_pred = np.where(pred_pos, 1, -1)

    TP = int(((y_pred == 1) & (y_true == 1)).sum())
    TN = int(((y_pred == -1) & (y_true == -1)).sum())
    FP = int(((y_pred == 1) & (y_true == -1)).sum())
    FN = int(((y_pred == -1) & (y_true == 1)).sum())

    P   = TP + FN
    N   = TN + FP
    TPR = _safe_div(TP, P)
    TNR = _safe_div(TN, N)
    bacc = 0.5 * (TPR + TNR)

    bin_acc = float(accuracy_score(y_true, y_pred))

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average="binary", zero_division=0,
    )

    auc = ap = None
    if len(np.unique(y_bin)) == 2:
        auc = float(roc_auc_score(y_bin, score_for_auc))
        ap  = float(average_precision_score(y_bin, score_for_auc))

    mcc = float(matthews_corrcoef(y_true, y_pred))

    return {
        "thr":       float(thr),
        "bacc":      float(bacc),
        "bin_acc":   float(bin_acc),
        "auc":       auc,
        "ap":        ap,
        "precision": float(prec),
        "recall":    float(rec),
        "f1":        float(f1),
        "tpr":       float(TPR),
        "tnr":       float(TNR),
        "mcc":       float(mcc),
        "TP": TP, "FP": FP, "TN": TN, "FN": FN,
    }


# ============================================================
# Task list
# ============================================================

def detect_midpoint() -> int:
    """
    Scan completed done files to estimate where the forward and backward
    workers currently are, then return their midpoint.

    Forward frontier  = highest class index such that all classes [0..frontier]
                        are done (i.e. the contiguous leading block from 0).
    Backward frontier = lowest  class index such that all classes [frontier..999]
                        are done (i.e. the contiguous trailing block from 999).

    If no done files exist yet, fall back to N_CLASSES // 2.
    """
    completed = set()
    for f in RES_DIR.glob("imagenet_lt_cls*.done.json"):
        try:
            d = load_json(f)
            if d.get("status") == "done":
                completed.add(int(d["normal_class"]))
        except Exception:
            continue

    if not completed:
        mid = N_CLASSES // 2
        print(f"[MID] no done files found, defaulting midpoint to {mid}")
        return mid

    # Walk forward from 0 until we hit a gap
    fwd_frontier = -1
    for c in range(N_CLASSES):
        if c in completed:
            fwd_frontier = c
        else:
            break

    # Walk backward from 999 until we hit a gap
    bwd_frontier = N_CLASSES
    for c in range(N_CLASSES - 1, -1, -1):
        if c in completed:
            bwd_frontier = c
        else:
            break

    # Clamp to valid range in edge cases (e.g. all done, or nothing contiguous)
    fwd_frontier = max(fwd_frontier, 0)
    bwd_frontier = min(bwd_frontier, N_CLASSES - 1)

    mid = (fwd_frontier + bwd_frontier) // 2
    print(
        f"[MID] fwd_frontier={fwd_frontier}, bwd_frontier={bwd_frontier}, "
        f"auto midpoint={mid}"
    )
    return mid


def build_task_list() -> list:
    if ARGS.direction == "forward":
        return list(range(N_CLASSES))

    if ARGS.direction == "backward":
        return list(reversed(range(N_CLASSES)))

    # ---- mid_fwd / mid_bwd ----
    if ARGS.mid_start is not None:
        mid = ARGS.mid_start
        print(f"[MID] using explicit --mid_start={mid}")
    else:
        mid = detect_midpoint()

    mid = max(0, min(N_CLASSES - 1, mid))   # safety clamp

    if ARGS.direction == "mid_fwd":
        tasks = list(range(mid, N_CLASSES))   # mid ? 999
        print(f"[MID] mid_fwd task range: {tasks[0]} ? {tasks[-1]} ({len(tasks)} classes)")
        return tasks

    # mid_bwd
    tasks = list(range(mid, -1, -1))          # mid ? 0
    print(f"[MID] mid_bwd task range: {tasks[0]} ? {tasks[-1]} ({len(tasks)} classes)")
    return tasks


def run_id_of(normal_class: int):
    return f"imagenet_lt_cls{normal_class:04d}"


def paths_for_run(run_id: str):
    return {
        "best":    BEST_DIR  / f"{run_id}_best_full.pt",
        "done":    RES_DIR   / f"{run_id}.done.json",
        "history": RES_DIR   / f"{run_id}.history.json",
        "fail":    FAIL_DIR  / f"{run_id}.failed.json",
        "ckpt":    CKPT_DIR  / f"{run_id}.pt",
    }


# ============================================================
# Reporting
# ============================================================
def write_summary_reports():
    done_files = sorted(RES_DIR.glob("imagenet_lt_cls*.done.json"))
    rows = []

    split_info = get_class_split_info()
    many_cls   = split_info["many_cls"]
    medium_cls = split_info["medium_cls"]

    for fp in done_files:
        try:
            d = load_json(fp)
        except Exception:
            continue
        if d.get("status") != "done":
            continue

        nc   = int(d.get("normal_class"))
        tm   = d.get("test_metrics", {}) or {}
        vref = d.get("val_metrics_refit", {}) or {}

        if nc in many_cls:
            split_tag = "Many"
        elif nc in medium_cls:
            split_tag = "Medium"
        else:
            split_tag = "Few"

        rows.append({
            "run_id":         d.get("run_id"),
            "normal_class":   nc,
            "split":          split_tag,
            "best_epoch":     int(d.get("best_epoch", -1)),
            "train_pos":      d.get("train_pos"),
            "train_neg":      d.get("train_neg"),
            "val_bacc_refit": vref.get("bacc"),
            "val_auc_refit":  vref.get("auc"),
            "val_ap_refit":   vref.get("ap"),
            "test_bacc":      tm.get("bacc"),
            "test_auc":       tm.get("auc"),
            "test_ap":        tm.get("ap"),
            "test_bin_acc":   tm.get("bin_acc"),
            "test_precision": tm.get("precision"),
            "test_recall":    tm.get("recall"),
            "test_f1":        tm.get("f1"),
            "test_tpr":       tm.get("tpr"),
            "test_tnr":       tm.get("tnr"),
            "test_mcc":       tm.get("mcc"),
            "TP": tm.get("TP"), "FP": tm.get("FP"),
            "TN": tm.get("TN"), "FN": tm.get("FN"),
        })

    if not rows:
        print("[REPORT] no completed runs yet.")
        return

    per_run_path = REPORT_DIR / "eval_paperproto_per_run.csv"
    with open(per_run_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    split_tags = ["Many", "Medium", "Few", "All"]

    def rows_for_split(tag):
        if tag == "All":
            return rows
        return [r for r in rows if r["split"] == tag]

    def mean_std(metric, tag):
        vals = [r[metric] for r in rows_for_split(tag) if r[metric] is not None]
        if not vals:
            return None, None
        vals = np.array(vals, dtype=np.float64) * 100.0
        return float(vals.mean()), float(vals.std(ddof=0))

    summary_lines = []
    header = ["Metric"] + split_tags
    summary_lines.append(header)

    metric_rows = [
        ("Mean Test Balanced Acc (%)", "test_bacc",    "mean"),
        ("Std  Test Balanced Acc (%)", "test_bacc",    "std"),
        ("Mean Test AUROC (%)",        "test_auc",     "mean"),
        ("Std  Test AUROC (%)",        "test_auc",     "std"),
        ("Mean Test AP (%)",           "test_ap",      "mean"),
        ("Std  Test AP (%)",           "test_ap",      "std"),
        ("Mean Test Binary Acc (%)",   "test_bin_acc", "mean"),
        ("Std  Test Binary Acc (%)",   "test_bin_acc", "std"),
    ]

    for label, metric, which in metric_rows:
        row = [label]
        for tag in split_tags:
            m, s = mean_std(metric, tag)
            val = m if which == "mean" else s
            row.append("" if val is None else f"{val:.4f}")
        summary_lines.append(row)

    count_row = ["Num Classes"]
    for tag in split_tags:
        count_row.append(str(len(rows_for_split(tag))))
    summary_lines.append(count_row)

    table_path = REPORT_DIR / "eval_paperproto_table_like_summary.csv"
    with open(table_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(summary_lines)

    print(f"[REPORT] wrote {per_run_path}")
    print(f"[REPORT] wrote {table_path}")

    print("\n=== Summary (% *100) ===")
    print(f"{'Split':<10} {'N':>5}  {'Bacc':>8}  {'AUC':>8}  {'AP':>8}")
    for tag in split_tags:
        n = len(rows_for_split(tag))
        m_b, _ = mean_std("test_bacc", tag)
        m_a, _ = mean_std("test_auc",  tag)
        m_p, _ = mean_std("test_ap",   tag)
        b_str = f"{m_b:.2f}" if m_b is not None else "  --"
        a_str = f"{m_a:.2f}" if m_a is not None else "  --"
        p_str = f"{m_p:.2f}" if m_p is not None else "  --"
        print(f"{tag:<10} {n:>5}  {b_str:>8}  {a_str:>8}  {p_str:>8}")


# ============================================================
# Train a single run
# ============================================================
def train_one_run(normal_class: int, run_lock: RunLock, train_entries: list, test_entries: list):
    global CURRENT_RUN_LOCK
    CURRENT_RUN_LOCK = run_lock

    run_id = run_id_of(normal_class)
    PTH    = paths_for_run(run_id)

    split_seed = ARGS.seed + normal_class
    train_idx, val_idx, y_train_cpu, y_val_cpu = build_one_vs_rest_task(
        train_entries, normal_class, val_split=ARGS.val_split, seed=split_seed,
    )
    y_train   = y_train_cpu.to(DEVICE)
    y_val_np  = y_val_cpu.numpy()
    y_test_np = get_test_labels(test_entries, normal_class)

    train_idx_np = np.asarray(train_idx, dtype=np.int64)
    train_pos_count = int((y_train_cpu == 1).sum().item())
    val_every_this_run = get_val_every_for_train_pos(train_pos_count)
    early_stop_cfg = get_early_stop_cfg(train_pos_count)

    print(
        f"\n--- RUN {run_id} | TrainN={len(train_idx)} "
        f"(pos={(y_train_cpu == 1).sum().item()}, neg={(y_train_cpu == -1).sum().item()}) | "
        f"ValN={len(val_idx)} | TestN={len(test_entries)} ---"
    )
    print(
        f"[CFG] val_every={val_every_this_run} | "
        f"early_stop_min_epochs={early_stop_cfg['min_epochs']} | "
        f"early_stop_patience_epochs={early_stop_cfg['patience_epochs']} | "
        f"balanced_omega_batches={ARGS.balanced_omega_batches} | "
        f"init_eval_counts_as_best={ARGS.init_eval_counts_as_best}"
    )

    cnn_model = ResNet50Features(l2_normalize=True).to(DEVICE)
    cnn_optimizer = optim.Adam(
        cnn_model.parameters(),
        lr=ARGS.cnn_lr,
        weight_decay=ARGS.cnn_weight_decay,
    )

    svdd_solver = LargeMarginLpSVDD_FW(
        gamma=ARGS.svdd_gamma,
        p=ARGS.svdd_p,
        nu=ARGS.svdd_nu,
        max_fw_iter=ARGS.svdd_max_fw_iter,
        device=str(DEVICE),
        dtype=torch.float64,
        verbose=False,
        gamma_subsample=ARGS.gamma_subsample,
    )

    history       = {"epoch": [], "loss": [], "val_metrics": [], "init_val_metrics": None}
    best_val_bacc = -1.0
    best_epoch    = -1
    best_thr_train          = None
    best_val_metrics_train  = None
    best_stage_train        = None
    start_epoch   = 1
    epochs_since_improvement = 0

    if PTH["ckpt"].exists():
        try:
            ckpt = torch.load(PTH["ckpt"], map_location=DEVICE, weights_only=False)
            cnn_model.load_state_dict(ckpt["model"])
            cnn_optimizer.load_state_dict(ckpt["optim"])
            start_epoch            = int(ckpt["epoch"]) + 1
            best_val_bacc          = float(ckpt.get("best_val_bacc", -1.0))
            best_epoch             = int(ckpt.get("best_epoch", -1))
            best_thr_train         = ckpt.get("best_thr_train", None)
            best_val_metrics_train = ckpt.get("best_val_metrics_train", None)
            best_stage_train       = ckpt.get("best_stage_train", None)
            history                = ckpt.get("history", history)
            if "init_val_metrics" not in history:
                history["init_val_metrics"] = None

            if "svdd_beta" in ckpt and ckpt["svdd_beta"] is not None:
                svdd_solver.beta_ = ckpt["svdd_beta"].to(device=DEVICE, dtype=svdd_solver.dtype)
            if "svdd_t" in ckpt and ckpt["svdd_t"] is not None:
                svdd_solver.t_    = ckpt["svdd_t"].to(device=DEVICE, dtype=svdd_solver.dtype)
            if "svdd_gamma_used" in ckpt:
                svdd_solver.gamma_used_        = ckpt["svdd_gamma_used"]
            if "svdd_is_gamma_resolved" in ckpt:
                svdd_solver.is_gamma_resolved_ = ckpt["svdd_is_gamma_resolved"]
            if "svdd_r2" in ckpt and ckpt["svdd_r2"] is not None:
                svdd_solver.r2_   = ckpt["svdd_r2"].to(device=DEVICE, dtype=svdd_solver.dtype)
            if "svdd_rho2" in ckpt and ckpt["svdd_rho2"] is not None:
                svdd_solver.rho2_ = ckpt["svdd_rho2"].to(device=DEVICE, dtype=svdd_solver.dtype)

            beta_saved = svdd_solver.beta_.detach().clone() if getattr(svdd_solver, "beta_", None) is not None else None
            t_saved    = svdd_solver.t_.detach().clone()    if getattr(svdd_solver, "t_",    None) is not None else None
            try:
                svdd_solver._initialize_dual(y_train)
                if beta_saved is not None:
                    svdd_solver.beta_ = beta_saved
                if t_saved is not None:
                    svdd_solver.t_ = t_saved
                svdd_solver._ensure_beta_initialized(y_train, reset_beta=False)
            except Exception:
                pass

            print(
                f"[RESUME] {run_id} from epoch {start_epoch} | "
                f"best_val_bacc={best_val_bacc:.4f}@{best_epoch} | "
                f"best_stage={best_stage_train}"
            )
        except Exception as e:
            print(f"[WARN] Corrupted checkpoint {PTH['ckpt']}, deleting and restarting: {e!r}")
            PTH["ckpt"].unlink()

    if start_epoch > ARGS.n_epochs:
        if not PTH["done"].exists():
            atomic_write_json(PTH["done"], {
                "run_id": run_id, "normal_class": normal_class,
                "status": "completed_from_ckpt_only",
            })
        return

    if start_epoch == 1 and best_epoch < 0:
        print(f"[INIT] evaluating pretrained CNN features before alternating optimization")

        init_solver = LargeMarginLpSVDD_FW(
            gamma=ARGS.svdd_gamma,
            p=ARGS.svdd_p,
            nu=ARGS.svdd_nu,
            max_fw_iter=ARGS.svdd_max_fw_iter,
            device=str(DEVICE),
            dtype=torch.float64,
            verbose=False,
            gamma_subsample=ARGS.gamma_subsample,
        )

        init_alpha_idx, init_y_alpha_cpu = build_alpha_training_subset(
            train_idx_np, y_train_cpu, epoch_seed=ARGS.seed + 4000 * normal_class,
        )
        init_y_alpha = init_y_alpha_cpu.to(DEVICE)

        init_train_loader = make_loader(
            DATA_ROOT, train_entries, transform_train,
            ARGS.batch_size_feat, indices=init_alpha_idx,
        )
        with torch.no_grad():
            O_train_init_cpu = extract_features_from_loader(cnn_model, init_train_loader)
        O_train_init = O_train_init_cpu.to(device=DEVICE, dtype=torch.float64)

        sig = inspect.signature(init_solver.update_beta_fw)
        kwargs = {}
        if "d_factor" in sig.parameters:
            kwargs["d_factor"] = ARGS.d_factor
        if "reset_beta" in sig.parameters:
            kwargs["reset_beta"] = True
        init_solver.update_beta_fw(O_train_init, init_y_alpha, **kwargs)

        with torch.no_grad():
            O_val_init_cpu = extract_features_from_entries(
                cnn_model, DATA_ROOT, train_entries,
                transform=transform_eval,
                batch_size=ARGS.batch_size_feat,
                indices=val_idx,
            )
        O_val_init = O_val_init_cpu.to(device=DEVICE, dtype=torch.float64)
        init_val_scores = init_solver.decision_function_torch(O_val_init).cpu().numpy()

        init_thr, _, _ = best_threshold_by_bacc(y_val_np, init_val_scores, smaller_is_pos=True)
        init_val_metrics = compute_metrics(y_val_np, init_val_scores, init_thr, smaller_is_pos=True)

        history["init_val_metrics"] = init_val_metrics
        atomic_write_json(PTH["history"], history)

        print(
            f"[INIT] val_bacc={init_val_metrics['bacc']:.4f} "
            f"| val_auc={(init_val_metrics['auc'] if init_val_metrics['auc'] is not None else float('nan')):.4f} "
            f"| thr={init_val_metrics['thr']:.6f} "
            f"| counts_as_best={ARGS.init_eval_counts_as_best}"
        )

        if ARGS.init_eval_counts_as_best:
            best_val_bacc = float(init_val_metrics["bacc"])
            best_epoch = 0
            best_thr_train = float(init_thr)
            best_val_metrics_train = init_val_metrics.copy()
            best_stage_train = "initial_pretrain"

            atomic_torch_save(PTH["best"], {
                "model": {
                    k: v.detach().cpu().clone()
                    for k, v in cnn_model.state_dict().items()
                },
                "epoch": 0,
                "best_thr_train": best_thr_train,
                "val_metrics_train": best_val_metrics_train,
                "best_stage_train": best_stage_train,
            })

        del init_solver
        torch.cuda.empty_cache()

    try:
        for epoch in range(start_epoch, ARGS.n_epochs + 1):
            t0 = time.time()
            torch.manual_seed(ARGS.seed + 1000 * normal_class + epoch)
            run_lock.touch()

            cnn_model.train()

            alpha_idx, y_alpha_cpu = build_alpha_training_subset(
                train_idx_np, y_train_cpu, epoch_seed=ARGS.seed + 5000 * normal_class + epoch,
            )
            y_alpha = y_alpha_cpu.to(DEVICE)

            train_loader_aug = make_loader(
                DATA_ROOT, train_entries, transform_train,
                ARGS.batch_size_feat, indices=alpha_idx,
            )
            with torch.no_grad():
                O_train_cpu = extract_features_from_loader(cnn_model, train_loader_aug)
            O_train = O_train_cpu.to(device=DEVICE, dtype=torch.float64)

            sig    = inspect.signature(svdd_solver.update_beta_fw)
            kwargs = {}
            if "d_factor"   in sig.parameters:
                kwargs["d_factor"]   = ARGS.d_factor
            if "reset_beta" in sig.parameters:
                kwargs["reset_beta"] = (epoch == 1 and start_epoch == 1)
            svdd_solver.update_beta_fw(O_train, y_alpha, **kwargs)

            if svdd_solver.beta_ is None or svdd_solver.r2_ is None or svdd_solver.rho2_ is None:
                print(f"[Epoch {epoch}] invalid SVDD state, skipping epoch")
                continue

            r2   = svdd_solver.r2_.detach().to(torch.float32)
            rho2 = svdd_solver.rho2_.detach().to(torch.float32)
            target_boundary_pos = r2 - rho2
            target_boundary_neg = r2 + rho2

            do_val = (epoch % val_every_this_run == 0) or (epoch == ARGS.n_epochs)

            total_loss = 0.0
            n_batches  = 0

            if ARGS.balanced_omega_batches:
                omega_indices = build_balanced_omega_index_list(
                    train_idx_np, y_train_cpu,
                    batch_size=ARGS.batch_size_cnn,
                    epoch_seed=ARGS.seed + 7000 * normal_class + epoch,
                )
                omega_labels_cpu = torch.tensor(
                    [1 if train_entries[idx][1] == normal_class else -1 for idx in omega_indices],
                    dtype=torch.long,
                )
            else:
                perm = torch.randperm(len(train_idx)).tolist()
                omega_indices = [train_idx[i] for i in perm]
                omega_labels_cpu = y_train_cpu[torch.tensor(perm, dtype=torch.long)]

            omega_loader = make_loader(
                DATA_ROOT, train_entries, transform_train,
                ARGS.batch_size_cnn,
                indices=omega_indices,
            )
            y_train_perm = omega_labels_cpu.to(DEVICE)

            for batch_i, (xb, _) in enumerate(omega_loader):
                start_b = batch_i * ARGS.batch_size_cnn
                end_b   = start_b + xb.shape[0]
                yb      = y_train_perm[start_b:end_b].to(DEVICE, non_blocking=True)
                xb      = xb.to(DEVICE, non_blocking=True)

                cnn_optimizer.zero_grad(set_to_none=True)
                feats         = cnn_model(xb)
                decision_vals = svdd_solver.decision_function_torch(feats).to(torch.float32)

                pos_mask = (yb == 1)
                neg_mask = (yb == -1)

                loss = 0.0
                if pos_mask.any():
                    loss = loss + F.softplus(decision_vals[pos_mask] - target_boundary_pos).mean()
                if neg_mask.any():
                    loss = loss + F.softplus(target_boundary_neg - decision_vals[neg_mask]).mean()

                loss.backward()
                if ARGS.grad_clip_norm and ARGS.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(cnn_model.parameters(), ARGS.grad_clip_norm)
                cnn_optimizer.step()

                total_loss += float(loss.item())
                n_batches  += 1

            avg_loss = total_loss / max(1, n_batches)

            val_metrics = None

            if do_val:
                with torch.no_grad():
                    O_val_cpu = extract_features_from_entries(
                        cnn_model, DATA_ROOT, train_entries,
                        transform=transform_eval,
                        batch_size=ARGS.batch_size_feat,
                        indices=val_idx,
                    )
                O_val      = O_val_cpu.to(device=DEVICE, dtype=torch.float64)
                val_scores = svdd_solver.decision_function_torch(O_val).cpu().numpy()

                thr, _, _   = best_threshold_by_bacc(y_val_np, val_scores, smaller_is_pos=True)
                val_metrics = compute_metrics(y_val_np, val_scores, thr, smaller_is_pos=True)

                improved = (float(val_metrics["bacc"]) > best_val_bacc)
                if improved:
                    best_val_bacc          = float(val_metrics["bacc"])
                    best_epoch             = int(epoch)
                    best_thr_train         = float(thr)
                    best_val_metrics_train = val_metrics.copy()
                    best_stage_train       = "post_omega"
                    epochs_since_improvement = 0

                    atomic_torch_save(PTH["best"], {
                        "model": {
                            k: v.detach().cpu().clone()
                            for k, v in cnn_model.state_dict().items()
                        },
                        "epoch":             best_epoch,
                        "best_thr_train":    best_thr_train,
                        "val_metrics_train": best_val_metrics_train,
                        "best_stage_train":  best_stage_train,
                    })
                else:
                    epochs_since_improvement = epoch - max(best_epoch, 0)

                history["epoch"].append(epoch)
                history["loss"].append(avg_loss)
                history["val_metrics"].append(val_metrics)
                atomic_write_json(PTH["history"], history)

            ckpt_obj = {
                "epoch":                  epoch,
                "model":                  cnn_model.state_dict(),
                "optim":                  cnn_optimizer.state_dict(),
                "best_val_bacc":          best_val_bacc,
                "best_epoch":             best_epoch,
                "best_thr_train":         best_thr_train,
                "best_val_metrics_train": best_val_metrics_train,
                "best_stage_train":       best_stage_train,
                "history":                history,
                "svdd_beta":  svdd_solver.beta_.detach().cpu()  if svdd_solver.beta_  is not None else None,
                "svdd_t":     svdd_solver.t_.detach().cpu()     if svdd_solver.t_     is not None else None,
                "svdd_r2":    svdd_solver.r2_.detach().cpu()    if svdd_solver.r2_    is not None else None,
                "svdd_rho2":  svdd_solver.rho2_.detach().cpu()  if svdd_solver.rho2_  is not None else None,
                "svdd_gamma_used":         getattr(svdd_solver, "gamma_used_",        None),
                "svdd_is_gamma_resolved":  getattr(svdd_solver, "is_gamma_resolved_", None),
            }
            atomic_torch_save(PTH["ckpt"], ckpt_obj)
            run_lock.touch()

            dt    = time.time() - t0
            g_used = getattr(svdd_solver, "gamma_used_", None)
            g_str  = f"{float(g_used):.6f}" if g_used is not None else "NA"

            if do_val and val_metrics is not None:
                print(
                    f"[{run_id}] Epoch {epoch:03d}/{ARGS.n_epochs} | loss={avg_loss:.4f} "
                    f"| val_bacc={val_metrics['bacc']:.4f} "
                    f"| val_auc={(val_metrics['auc'] if val_metrics['auc'] is not None else float('nan')):.4f} "
                    f"| best_bacc={best_val_bacc:.4f}@{best_epoch}({best_stage_train}) "
                    f"| thr={val_metrics['thr']:.6f} | R2={float(r2):.4f} | rho2={float(rho2):.4f} "
                    f"| gamma={g_str} | {dt:.1f}s"
                )
            else:
                print(
                    f"[{run_id}] Epoch {epoch:03d}/{ARGS.n_epochs} | loss={avg_loss:.4f} "
                    f"| R2={float(r2):.4f} | rho2={float(rho2):.4f} "
                    f"| gamma={g_str} | {dt:.1f}s"
                )

            if do_val and epoch >= early_stop_cfg["min_epochs"] and epochs_since_improvement >= early_stop_cfg["patience_epochs"]:
                print(
                    f"[EARLY STOP] {run_id} at epoch {epoch:03d}/{ARGS.n_epochs} | "
                    f"best_bacc={best_val_bacc:.4f}@{best_epoch} | "
                    f"no improvement for {epochs_since_improvement} epochs"
                )
                break

        # ---- Final eval ----
        if not PTH["best"].exists():
            atomic_write_json(PTH["done"], {
                "run_id": run_id, "normal_class": normal_class, "status": "no_best_model",
            })
            return

        best_full  = torch.load(PTH["best"], map_location=DEVICE, weights_only=False)
        best_model = ResNet50Features(l2_normalize=True).to(DEVICE)
        best_model.load_state_dict(best_full["model"])
        best_model.eval()

        with torch.no_grad():
            O_train_final_cpu = extract_features_from_entries(
                best_model, DATA_ROOT, train_entries,
                transform=transform_eval, batch_size=ARGS.batch_size_feat, indices=train_idx,
            )
            O_val_final_cpu = extract_features_from_entries(
                best_model, DATA_ROOT, train_entries,
                transform=transform_eval, batch_size=ARGS.batch_size_feat, indices=val_idx,
            )
            O_test_cpu = extract_features_from_entries(
                best_model, DATA_ROOT, test_entries,
                transform=transform_eval, batch_size=ARGS.batch_size_feat,
            )

        O_train_final = O_train_final_cpu.to(device=DEVICE, dtype=torch.float64)
        O_val_final   = O_val_final_cpu.to(device=DEVICE, dtype=torch.float64)
        O_test        = O_test_cpu.to(device=DEVICE, dtype=torch.float64)

        final_solver = LargeMarginLpSVDD_FW(
            gamma=ARGS.svdd_gamma,
            p=ARGS.svdd_p,
            nu=ARGS.svdd_nu,
            max_fw_iter=ARGS.svdd_max_fw_iter_final,
            device=str(DEVICE),
            dtype=torch.float64,
            verbose=False,
            gamma_subsample=ARGS.gamma_subsample,
        )
        sig    = inspect.signature(final_solver.update_beta_fw)
        kwargs = {}
        if "d_factor"   in sig.parameters:
            kwargs["d_factor"]   = ARGS.d_factor
        if "reset_beta" in sig.parameters:
            kwargs["reset_beta"] = True
        final_solver.update_beta_fw(O_train_final, y_train, **kwargs)

        val_scores_final  = final_solver.decision_function_torch(O_val_final).cpu().numpy()
        thr_best, _, _    = best_threshold_by_bacc(y_val_np, val_scores_final, smaller_is_pos=True)
        val_metrics_final = compute_metrics(y_val_np, val_scores_final, thr_best, smaller_is_pos=True)

        test_scores  = final_solver.decision_function_torch(O_test).cpu().numpy()
        test_metrics = compute_metrics(y_test_np, test_scores, thr_best, smaller_is_pos=True)

        split_info = get_class_split_info()
        if normal_class in split_info["many_cls"]:
            split_tag = "Many"
        elif normal_class in split_info["medium_cls"]:
            split_tag = "Medium"
        else:
            split_tag = "Few"

        result = {
            "run_id":                      run_id,
            "normal_class":                normal_class,
            "split":                       split_tag,
            "train_n":                     int(len(train_idx)),
            "train_pos":                   int((y_train_cpu == 1).sum().item()),
            "train_neg":                   int((y_train_cpu == -1).sum().item()),
            "val_n":                       int(len(val_idx)),
            "best_epoch":                  int(best_full["epoch"]),
            "best_stage_train_time":       best_full.get("best_stage_train", None),
            "best_thr_train_time":         float(best_full.get("best_thr_train", float("nan"))),
            "best_val_metrics_train_time": best_full.get("val_metrics_train", None),
            "val_metrics_refit":           val_metrics_final,
            "thr_refit_by_val_bacc":       float(thr_best),
            "test_metrics":                test_metrics,
            "status":                      "done",
            "worker_name":                 WORKER_NAME,
        }
        atomic_write_json(PTH["done"], result)

        try:
            if PTH["ckpt"].exists():
                PTH["ckpt"].unlink()
                print(f"[CLEANUP] removed epoch checkpoint for {run_id}")
        except Exception as e:
            print(f"[WARN] could not delete epoch checkpoint: {e}")

        print(
            f"[DONE] {run_id} ({split_tag}) | best_epoch={result['best_epoch']} "
            f"| best_stage={result['best_stage_train_time']} | "
            f"val_bacc(refit)={val_metrics_final['bacc']:.4f} | "
            f"test_bacc={test_metrics['bacc']:.4f} | "
            f"test_auc={(test_metrics['auc'] if test_metrics['auc'] is not None else float('nan')):.4f}"
        )

    except Exception as e:
        atomic_write_json(PTH["fail"], {
            "run_id":       run_id,
            "normal_class": normal_class,
            "worker_name":  WORKER_NAME,
            "error":        repr(e),
            "traceback":    traceback.format_exc(),
            "time":         time.time(),
        })
        print(f"[FAIL] {run_id}: {e}")
        raise
    finally:
        for name, obj in [("cnn_model", cnn_model), ("cnn_optimizer", cnn_optimizer), ("svdd_solver", svdd_solver)]:
            try:
                del obj
            except Exception:
                pass
        torch.cuda.empty_cache()
        CURRENT_RUN_LOCK = None


# ============================================================
# Main frontier loop
# ============================================================
def main():
    for needed_dir in [DATA_ROOT / "train", DATA_ROOT / "val", LT_SPLIT_DIR]:
        if not needed_dir.exists():
            raise FileNotFoundError(f"Required directory missing: {needed_dir}")

    ensure_lt_splits()

    print("[DATA] loading ImageNet-LT split entries ...")
    train_entries = _parse_split_file("train")
    test_entries  = _parse_split_file("test")
    print(f"[DATA] train entries: {len(train_entries)}, test entries: {len(test_entries)}")

    split_info = get_class_split_info()
    img_num = split_info["img_num_per_cls"]
    print(
        f"[DATA] ImageNet-LT head class size={max(img_num)}, "
        f"tail class size={min(img_num)}"
    )
    print(
        f"[DATA] Many: {len(split_info['many_cls'])} classes (>{ARGS.many_thresh}), "
        f"Medium: {len(split_info['medium_cls'])} classes, "
        f"Few: {len(split_info['few_cls'])} classes (<{ARGS.few_thresh})"
    )

    for rel_path, _ in train_entries[:3]:
        full = DATA_ROOT / rel_path
        if not full.exists():
            raise FileNotFoundError(
                f"Image not found: {full}\n"
                f"Make sure --data_root points to the prepared dataset root."
            )
    print("[DATA] Image path sanity check passed.")

    tasks = build_task_list()
    print(f"Total tasks (classes): {len(tasks)}")

    processed_here = 0
    is_gap_fill = ARGS.direction in ("mid_fwd", "mid_bwd")

    for normal_class in tasks:
        run_id = run_id_of(normal_class)
        PTH    = paths_for_run(run_id)

        if ARGS.skip_completed and PTH["done"].exists():
            continue

        run_lock = RunLock(run_id)
        status   = run_lock.claim()

        if status in {"acquired", "reclaimed_own", "stolen_stale", "owned"}:
            print(f"[CLAIM] {run_id} | status={status}")
            try:
                train_one_run(normal_class, run_lock, train_entries, test_entries)
                processed_here += 1
            finally:
                run_lock.release()
            continue

        if status == "busy":
            if is_gap_fill:
                # mid workers skip busy tasks and keep scanning toward the frontier
                print(f"[SKIP] {run_id} busy, scanning further...")
                continue
            else:
                # forward / backward stop at their frontier (original behaviour)
                print(f"[FRONTIER] stopping at {run_id}; another worker owns the frontier task.")
                break

    with simple_dir_lock(REPORT_LOCK_DIR, timeout_seconds=1800):
        write_summary_reports()

    print(f"\nWorker {WORKER_NAME} finished. Runs completed in this session: {processed_here}")
    print(f"Reports are under: {REPORT_DIR}")


if __name__ == "__main__":
    main()