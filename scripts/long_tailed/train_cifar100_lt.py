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
from torchvision import datasets, transforms
from torchvision.models import resnet50, ResNet50_Weights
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
    p = argparse.ArgumentParser(description="CIFAR100-LT paper-protocol dual-worker runner")
    p.add_argument("--direction", type=str, required=True, choices=["forward", "backward"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--root", type=str, required=True, help="Shared experiment root used by both workers")
    p.add_argument("--exp_name", type=str, default="lp_svdd_lt_cifar100_paperproto_500ep")
    p.add_argument("--data_root", type=str, default=None, help="Dataset root. Defaults to <root>/<exp_name>/data")
    p.add_argument("--download", action="store_true", help="Download CIFAR-100 if missing")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--imb_ratios", type=int, nargs="+", default=[10, 50, 100])

    p.add_argument("--n_epochs", type=int, default=500)
    p.add_argument("--val_split", type=float, default=0.20)
    p.add_argument("--batch_size_feat", type=int, default=256)
    p.add_argument("--batch_size_cnn", type=int, default=128)
    p.add_argument("--cnn_lr", type=float, default=1e-4)
    p.add_argument("--cnn_weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)

    p.add_argument("--svdd_p", type=float, default=2.0)
    p.add_argument("--svdd_nu", type=float, default=1.2)
    p.add_argument("--svdd_max_fw_iter", type=int, default=5000)
    p.add_argument("--svdd_gamma", type=str, default="auto_once")
    p.add_argument("--d_factor", type=float, default=1.0)

    p.add_argument("--stale_lock_hours", type=float, default=12.0)

    p.add_argument("--worker_name", type=str, default=None)
    p.add_argument("--skip_completed", action="store_true", default=True)
    p.add_argument("--no_skip_completed", action="store_false", dest="skip_completed")
    return p.parse_args()


ARGS = parse_args()

DEVICE = torch.device(f"cuda:{ARGS.gpu}" if torch.cuda.is_available() else "cpu")
ROOT = Path(ARGS.root).expanduser().resolve() / ARGS.exp_name
DATA_ROOT = Path(ARGS.data_root).expanduser().resolve() if ARGS.data_root else ROOT / "data"

CKPT_DIR = ROOT / "checkpoints"
BEST_DIR = ROOT / "best_models"
RES_DIR = ROOT / "results"
LOCK_DIR = ROOT / "locks"
REPORT_DIR = ROOT / "reports"
FAIL_DIR = ROOT / "failures"

DATASET_LOCK_DIR = ROOT / "_dataset_lock_cifar100"
REPORT_LOCK_DIR = ROOT / "_report_lock"

for p in [ROOT, DATA_ROOT, CKPT_DIR, BEST_DIR, RES_DIR, LOCK_DIR, REPORT_DIR, FAIL_DIR]:
    p.mkdir(parents=True, exist_ok=True)

WORKER_NAME = ARGS.worker_name or f"{ARGS.direction}_gpu{ARGS.gpu}"
HOST = socket.gethostname()
PID = os.getpid()
STALE_LOCK_SECONDS = int(ARGS.stale_lock_hours * 3600)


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

        # Safe same-worker resume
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
# Dataset / transforms
# ============================================================
CIFAR100_MEAN = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
CIFAR100_STD = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)


def normalize_cifar100(x_float_01: torch.Tensor) -> torch.Tensor:
    return (x_float_01 - CIFAR100_MEAN) / CIFAR100_STD


transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
])


# ============================================================
# Model
# ============================================================
class ResNet50Features(nn.Module):
    def __init__(self, l2_normalize=True):
        super().__init__()
        self.base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.base.fc = nn.Identity()
        self.l2_normalize = l2_normalize

    def forward(self, x):
        feats = self.base(x)
        if self.l2_normalize:
            feats = F.normalize(feats, p=2, dim=1)
        return feats


@torch.no_grad()
def extract_features(model: nn.Module, X: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    model.eval()
    feats = []
    n = X.shape[0]
    for i in range(0, n, batch_size):
        xb = X[i:i + batch_size].to(DEVICE, non_blocking=True)
        fb = model(xb)
        feats.append(fb.detach().cpu())
    return torch.cat(feats, dim=0)


# ============================================================
# CIFAR100-LT construction
# ============================================================
def ensure_cifar100_ready(data_root: Path, download: bool):
    data_root.mkdir(parents=True, exist_ok=True)
    with simple_dir_lock(DATASET_LOCK_DIR, timeout_seconds=7200):
        datasets.CIFAR100(root=str(data_root), train=True, download=download)
        datasets.CIFAR100(root=str(data_root), train=False, download=download)


ensure_cifar100_ready(DATA_ROOT, download=ARGS.download)


def make_cifar_lt_indices(targets: np.ndarray, n_classes: int, img_max: int, imb_ratio: int, seed: int):
    """
    Exponential long-tail:
      n_i = n_max * (1/imb_ratio)^(i/(C-1))
    CIFAR-100 train has 500 images per class, so img_max=500.
    """
    imb_factor = 1.0 / float(imb_ratio)
    img_num_per_cls = []
    for cls_idx in range(n_classes):
        num = img_max * (imb_factor ** (cls_idx / (n_classes - 1.0)))
        img_num_per_cls.append(int(round(num)))

    rng = np.random.default_rng(seed + imb_ratio * 1000)
    targets = np.asarray(targets)

    all_idx = []
    for c in range(n_classes):
        idx_c = np.where(targets == c)[0]
        rng.shuffle(idx_c)
        take = min(len(idx_c), img_num_per_cls[c])
        all_idx.append(idx_c[:take])

    lt_idx = np.concatenate(all_idx)
    rng.shuffle(lt_idx)
    return lt_idx, img_num_per_cls


def get_cifar100_lt_pool(imb_ratio: int):
    idx_cache_path = RES_DIR / f"cifar100_lt_indices_rho{imb_ratio}_seed{ARGS.seed}.npz"

    trainset = datasets.CIFAR100(root=str(DATA_ROOT), train=True, download=False)
    data_u8 = trainset.data
    targets = np.array(trainset.targets)

    if idx_cache_path.exists():
        z = np.load(idx_cache_path, allow_pickle=True)
        lt_idx = z["lt_idx"]
        img_num_per_cls = z["img_num_per_cls"].tolist()
    else:
        lt_idx, img_num_per_cls = make_cifar_lt_indices(
            targets=targets,
            n_classes=100,
            img_max=500,
            imb_ratio=imb_ratio,
            seed=ARGS.seed,
        )
        np.savez(
            idx_cache_path,
            lt_idx=lt_idx,
            img_num_per_cls=np.array(img_num_per_cls, dtype=np.int64),
        )

    X = torch.from_numpy(data_u8[lt_idx]).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    y = torch.from_numpy(targets[lt_idx]).long()
    return X, y, lt_idx, img_num_per_cls


def build_one_vs_rest_task(X_pool_raw: torch.Tensor, y_orig: torch.Tensor, normal_class: int, val_split: float, seed: int):
    y_svdd = torch.where(y_orig == normal_class, 1, -1).long()

    idx = np.arange(len(y_svdd))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_split,
        stratify=y_svdd.numpy(),
        random_state=seed,
    )

    X_train_raw = X_pool_raw[train_idx]
    y_train = y_svdd[train_idx]
    X_val_raw = X_pool_raw[val_idx]
    y_val = y_svdd[val_idx]

    X_val_norm = normalize_cifar100(X_val_raw)
    return X_train_raw, y_train, X_val_norm, y_val


def get_cifar100_test(normal_class: int):
    testset = datasets.CIFAR100(root=str(DATA_ROOT), train=False, download=False)
    data_u8 = testset.data
    targets = np.array(testset.targets)

    X = torch.from_numpy(data_u8).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    X = normalize_cifar100(X)

    y = torch.from_numpy(targets).long()
    y_svdd = torch.where(y == normal_class, 1, -1).long()
    return X, y_svdd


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
    """
    Positive class = +1
    bin_acc = binary accuracy, not top-1 accuracy
    """
    y_true = y_true_pm1.astype(int)
    y_bin = (y_true == 1).astype(int)

    if smaller_is_pos:
        pred_pos = (scores <= thr)
        score_for_auc = -scores
    else:
        pred_pos = (scores >= thr)
        score_for_auc = scores

    y_pred = np.where(pred_pos, 1, -1)

    TP = int(((y_pred == 1) & (y_true == 1)).sum())
    TN = int(((y_pred == -1) & (y_true == -1)).sum())
    FP = int(((y_pred == 1) & (y_true == -1)).sum())
    FN = int(((y_pred == -1) & (y_true == 1)).sum())

    P = TP + FN
    N = TN + FP
    TPR = _safe_div(TP, P)
    TNR = _safe_div(TN, N)
    bacc = 0.5 * (TPR + TNR)

    bin_acc = float(accuracy_score(y_true, y_pred))

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[1],
        average="binary",
        zero_division=0,
    )

    auc = None
    ap = None
    if len(np.unique(y_bin)) == 2:
        auc = float(roc_auc_score(y_bin, score_for_auc))
        ap = float(average_precision_score(y_bin, score_for_auc))

    mcc = float(matthews_corrcoef(y_true, y_pred))

    return {
        "thr": float(thr),
        "bacc": float(bacc),
        "bin_acc": float(bin_acc),
        "auc": auc,
        "ap": ap,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "tpr": float(TPR),
        "tnr": float(TNR),
        "mcc": float(mcc),
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN,
    }


# ============================================================
# Task helpers
# ============================================================
def build_task_list():
    tasks = []
    for rho in ARGS.imb_ratios:
        for normal_class in range(100):
            tasks.append((rho, normal_class))
    return tasks if ARGS.direction == "forward" else list(reversed(tasks))


def run_id_of(rho: int, normal_class: int):
    return f"cifar100lt_rho{rho}_cls{normal_class}"


def paths_for_run(run_id: str):
    return {
        "ckpt": CKPT_DIR / f"{run_id}.pt",
        "best": BEST_DIR / f"{run_id}_best_full.pt",
        "done": RES_DIR / f"{run_id}.done.json",
        "history": RES_DIR / f"{run_id}.history.json",
        "fail": FAIL_DIR / f"{run_id}.failed.json",
    }


# ============================================================
# Reporting
# ============================================================
def write_summary_reports():
    done_files = sorted(RES_DIR.glob("cifar100lt_rho*_cls*.done.json"))
    rows = []

    for fp in done_files:
        try:
            d = load_json(fp)
        except Exception:
            continue
        if d.get("status") != "done":
            continue

        tm = d.get("test_metrics", {}) or {}
        vref = d.get("val_metrics_refit", {}) or {}

        rows.append({
            "run_id": d.get("run_id"),
            "rho": int(d.get("rho")),
            "normal_class": int(d.get("normal_class")),
            "best_epoch": int(d.get("best_epoch")),
            "thr_refit": d.get("thr_refit_by_val_bacc"),
            "val_bacc_refit": vref.get("bacc"),
            "val_auc_refit": vref.get("auc"),
            "val_ap_refit": vref.get("ap"),
            "val_bin_acc_refit": vref.get("bin_acc"),
            "test_bacc": tm.get("bacc"),
            "test_auc": tm.get("auc"),
            "test_ap": tm.get("ap"),
            "test_bin_acc": tm.get("bin_acc"),
            "test_precision": tm.get("precision"),
            "test_recall": tm.get("recall"),
            "test_f1": tm.get("f1"),
            "test_tpr": tm.get("tpr"),
            "test_tnr": tm.get("tnr"),
            "test_mcc": tm.get("mcc"),
            "TP": tm.get("TP"),
            "FP": tm.get("FP"),
            "TN": tm.get("TN"),
            "FN": tm.get("FN"),
        })

    if not rows:
        print("[REPORT] no completed runs yet.")
        return

    per_run_path = REPORT_DIR / "eval_paperproto_per_run.csv"
    with open(per_run_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ratios_order = sorted(set(r["rho"] for r in rows), reverse=True)
    rows_by_rho = {rho: [r for r in rows if r["rho"] == rho] for rho in ratios_order}

    def mean_std(metric, rho):
        vals = [r[metric] for r in rows_by_rho[rho] if r[metric] is not None]
        if not vals:
            return None, None
        vals = np.array(vals, dtype=np.float64) * 100.0
        return float(vals.mean()), float(vals.std(ddof=0))

    summary_lines = []
    header = ["Metric"] + [f"rho={rho}" for rho in ratios_order]
    summary_lines.append(header)

    metric_rows = [
        ("Mean Test Balanced Acc (%)", "test_bacc", "mean"),
        ("Std  Test Balanced Acc (%)", "test_bacc", "std"),
        ("Mean Test AUROC (%)", "test_auc", "mean"),
        ("Std  Test AUROC (%)", "test_auc", "std"),
        ("Mean Test AP (%)", "test_ap", "mean"),
        ("Std  Test AP (%)", "test_ap", "std"),
        ("Mean Test Binary Acc (%)", "test_bin_acc", "mean"),
        ("Std  Test Binary Acc (%)", "test_bin_acc", "std"),
    ]

    for label, metric, which in metric_rows:
        row = [label]
        for rho in ratios_order:
            m, s = mean_std(metric, rho)
            val = m if which == "mean" else s
            row.append("" if val is None else f"{val:.4f}")
        summary_lines.append(row)

    row = ["Num Classes"]
    for rho in ratios_order:
        row.append(str(len({r["normal_class"] for r in rows_by_rho[rho]})))
    summary_lines.append(row)

    table_path = REPORT_DIR / "eval_paperproto_table_like_summary.csv"
    with open(table_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(summary_lines)

    print(f"[REPORT] wrote {per_run_path}")
    print(f"[REPORT] wrote {table_path}")


# ============================================================
# Train a single run
# ============================================================
def train_one_run(rho: int, normal_class: int, run_lock: RunLock):
    global CURRENT_RUN_LOCK
    CURRENT_RUN_LOCK = run_lock

    run_id = run_id_of(rho, normal_class)
    PTH = paths_for_run(run_id)

    X_pool_raw_cpu, y_orig_cpu, _, img_num_per_cls = get_cifar100_lt_pool(rho)

    split_seed = ARGS.seed + rho * 1000 + normal_class
    X_train_raw_cpu, y_train_cpu, X_val_norm_cpu, y_val_cpu = build_one_vs_rest_task(
        X_pool_raw_cpu, y_orig_cpu, normal_class, val_split=ARGS.val_split, seed=split_seed
    )
    X_test_norm_cpu, y_test_cpu = get_cifar100_test(normal_class)

    y_train = y_train_cpu.to(DEVICE)
    y_val_np = y_val_cpu.numpy()
    y_test_np = y_test_cpu.numpy()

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
    )

    history = {"epoch": [], "loss": [], "val_metrics": []}
    best_val_bacc = -1.0
    best_epoch = -1
    best_thr_train = None
    best_val_metrics_train = None
    start_epoch = 1

    if PTH["ckpt"].exists():
        ckpt = torch.load(PTH["ckpt"], map_location=DEVICE, weights_only=False)
        cnn_model.load_state_dict(ckpt["model"])
        cnn_optimizer.load_state_dict(ckpt["optim"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_bacc = float(ckpt.get("best_val_bacc", -1.0))
        best_epoch = int(ckpt.get("best_epoch", -1))
        best_thr_train = ckpt.get("best_thr_train", None)
        best_val_metrics_train = ckpt.get("best_val_metrics_train", None)
        history = ckpt.get("history", history)

        if "svdd_beta" in ckpt and ckpt["svdd_beta"] is not None:
            svdd_solver.beta_ = ckpt["svdd_beta"].to(device=DEVICE, dtype=svdd_solver.dtype)
        if "svdd_t" in ckpt and ckpt["svdd_t"] is not None:
            svdd_solver.t_ = ckpt["svdd_t"].to(device=DEVICE, dtype=svdd_solver.dtype)
        if "svdd_gamma_used" in ckpt:
            svdd_solver.gamma_used_ = ckpt["svdd_gamma_used"]
        if "svdd_is_gamma_resolved" in ckpt:
            svdd_solver.is_gamma_resolved_ = ckpt["svdd_is_gamma_resolved"]
        if "svdd_r2" in ckpt and ckpt["svdd_r2"] is not None:
            svdd_solver.r2_ = ckpt["svdd_r2"].to(device=DEVICE, dtype=svdd_solver.dtype)
        if "svdd_rho2" in ckpt and ckpt["svdd_rho2"] is not None:
            svdd_solver.rho2_ = ckpt["svdd_rho2"].to(device=DEVICE, dtype=svdd_solver.dtype)

        beta_saved = svdd_solver.beta_.detach().clone() if getattr(svdd_solver, "beta_", None) is not None else None
        t_saved = svdd_solver.t_.detach().clone() if getattr(svdd_solver, "t_", None) is not None else None
        try:
            svdd_solver._initialize_dual(y_train)
            if beta_saved is not None:
                svdd_solver.beta_ = beta_saved
            if t_saved is not None:
                svdd_solver.t_ = t_saved
            svdd_solver._ensure_beta_initialized(y_train, reset_beta=False)
        except Exception:
            pass

        print(f"[RESUME] {run_id} from epoch {start_epoch} | best_val_bacc={best_val_bacc:.4f}@{best_epoch}")

    if start_epoch > ARGS.n_epochs:
        if not PTH["done"].exists():
            atomic_write_json(PTH["done"], {
                "run_id": run_id,
                "rho": rho,
                "normal_class": normal_class,
                "status": "completed_from_ckpt_only",
            })
        return

    print(
        f"\n--- RUN {run_id} | TrainN={len(X_train_raw_cpu)} "
        f"(pos={(y_train_cpu == 1).sum().item()}, neg={(y_train_cpu == -1).sum().item()}) | "
        f"ValN={len(X_val_norm_cpu)} ---"
    )

    try:
        for epoch in range(start_epoch, ARGS.n_epochs + 1):
            t0 = time.time()
            torch.manual_seed(ARGS.seed + 100000 * rho + 1000 * normal_class + epoch)
            run_lock.touch()

            # Build augmented+normalized training tensor on CPU
            cnn_model.train()
            X_aug_list = []
            for img in X_train_raw_cpu:
                X_aug_list.append(transform_train(img))
            X_train_aug_cpu = torch.stack(X_aug_list, dim=0)
            X_train_aug_cpu = normalize_cifar100(X_train_aug_cpu)

            # Step 1: SVDD beta-step
            with torch.no_grad():
                O_train_cpu = extract_features(cnn_model, X_train_aug_cpu, batch_size=ARGS.batch_size_feat)
            O_train = O_train_cpu.to(device=DEVICE, dtype=torch.float64)

            sig = inspect.signature(svdd_solver.update_beta_fw)
            kwargs = {}
            if "d_factor" in sig.parameters:
                kwargs["d_factor"] = ARGS.d_factor
            if "reset_beta" in sig.parameters:
                kwargs["reset_beta"] = (epoch == 1 and start_epoch == 1)
            svdd_solver.update_beta_fw(O_train, y_train, **kwargs)

            if svdd_solver.beta_ is None or svdd_solver.r2_ is None or svdd_solver.rho2_ is None:
                print(f"[Epoch {epoch}] invalid SVDD state, skipping epoch")
                continue

            r2 = svdd_solver.r2_.detach().to(torch.float32)
            rho2 = svdd_solver.rho2_.detach().to(torch.float32)
            target_boundary_pos = (r2 - rho2)
            target_boundary_neg = (r2 + rho2)

            # Step 2: CNN omega-step
            cnn_model.train()
            total_loss = 0.0
            n_batches = 0

            idx_perm = torch.randperm(len(X_train_aug_cpu))
            bs = ARGS.batch_size_cnn

            for i in range(0, len(idx_perm), bs):
                sel = idx_perm[i:i + bs]
                xb = X_train_aug_cpu[sel].to(DEVICE, non_blocking=True)
                yb = y_train[sel].to(DEVICE, non_blocking=True)

                cnn_optimizer.zero_grad(set_to_none=True)
                feats = cnn_model(xb)
                decision_vals = svdd_solver.decision_function_torch(feats).to(torch.float32)

                pos_mask = (yb == 1)
                neg_mask = (yb == -1)

                loss = 0.0
                if pos_mask.any():
                    loss_pos = F.softplus(decision_vals[pos_mask] - target_boundary_pos)
                    loss = loss + loss_pos.mean()
                if neg_mask.any():
                    loss_neg = F.softplus(target_boundary_neg - decision_vals[neg_mask])
                    loss = loss + loss_neg.mean()

                loss.backward()
                if ARGS.grad_clip_norm and ARGS.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(cnn_model.parameters(), ARGS.grad_clip_norm)
                cnn_optimizer.step()

                total_loss += float(loss.item())
                n_batches += 1

            avg_loss = total_loss / max(1, n_batches)

            # Step 3: validation, threshold by max BA
            cnn_model.eval()
            with torch.no_grad():
                O_val_cpu = extract_features(cnn_model, X_val_norm_cpu, batch_size=ARGS.batch_size_feat)
                O_val = O_val_cpu.to(device=DEVICE, dtype=torch.float64)
                val_scores = svdd_solver.decision_function_torch(O_val).detach().cpu().numpy()

            thr, _, _ = best_threshold_by_bacc(y_val_np, val_scores, smaller_is_pos=True)
            val_metrics = compute_metrics(y_val_np, val_scores, thr, smaller_is_pos=True)

            improved = (val_metrics["bacc"] > best_val_bacc)
            if improved:
                best_val_bacc = float(val_metrics["bacc"])
                best_epoch = int(epoch)
                best_thr_train = float(thr)
                best_val_metrics_train = val_metrics.copy()

                atomic_torch_save(PTH["best"], {
                    "model": cnn_model.state_dict(),
                    "epoch": best_epoch,
                    "best_thr_train": best_thr_train,
                    "val_metrics_train": best_val_metrics_train,
                })

            history["epoch"].append(epoch)
            history["loss"].append(avg_loss)
            history["val_metrics"].append(val_metrics)
            atomic_write_json(PTH["history"], history)

            ckpt_obj = {
                "epoch": epoch,
                "model": cnn_model.state_dict(),
                "optim": cnn_optimizer.state_dict(),
                "best_val_bacc": best_val_bacc,
                "best_epoch": best_epoch,
                "best_thr_train": best_thr_train,
                "best_val_metrics_train": best_val_metrics_train,
                "history": history,
                "svdd_beta": svdd_solver.beta_.detach().cpu() if svdd_solver.beta_ is not None else None,
                "svdd_t": svdd_solver.t_.detach().cpu() if svdd_solver.t_ is not None else None,
                "svdd_r2": svdd_solver.r2_.detach().cpu() if svdd_solver.r2_ is not None else None,
                "svdd_rho2": svdd_solver.rho2_.detach().cpu() if svdd_solver.rho2_ is not None else None,
                "svdd_gamma_used": getattr(svdd_solver, "gamma_used_", None),
                "svdd_is_gamma_resolved": getattr(svdd_solver, "is_gamma_resolved_", None),
            }
            atomic_torch_save(PTH["ckpt"], ckpt_obj)
            run_lock.touch()

            dt = time.time() - t0
            g_used = getattr(svdd_solver, "gamma_used_", None)
            g_str = f"{float(g_used):.6f}" if g_used is not None else "NA"

            print(
                f"[{run_id}] Epoch {epoch:03d}/{ARGS.n_epochs} | loss={avg_loss:.4f} "
                f"| val_bacc={val_metrics['bacc']:.4f} "
                f"| val_auc={(val_metrics['auc'] if val_metrics['auc'] is not None else float('nan')):.4f} "
                f"| best_bacc={best_val_bacc:.4f}@{best_epoch} "
                f"| thr={val_metrics['thr']:.6f} | R2={float(r2):.4f} | rho2={float(rho2):.4f} "
                f"| gamma={g_str} | {dt:.1f}s"
            )

        # Final eval: refit SVDD using best model, no solver restore
        if not PTH["best"].exists():
            atomic_write_json(PTH["done"], {
                "run_id": run_id,
                "rho": rho,
                "normal_class": normal_class,
                "status": "no_best_model",
            })
            return

        best_full = torch.load(PTH["best"], map_location=DEVICE, weights_only=False)
        best_model = ResNet50Features(l2_normalize=True).to(DEVICE)
        best_model.load_state_dict(best_full["model"])
        best_model.eval()

        X_train_norm_cpu = normalize_cifar100(X_train_raw_cpu)
        with torch.no_grad():
            O_train_final_cpu = extract_features(best_model, X_train_norm_cpu, batch_size=ARGS.batch_size_feat)
            O_val_final_cpu = extract_features(best_model, X_val_norm_cpu, batch_size=ARGS.batch_size_feat)
            O_test_cpu = extract_features(best_model, X_test_norm_cpu, batch_size=ARGS.batch_size_feat)

        O_train_final = O_train_final_cpu.to(device=DEVICE, dtype=torch.float64)
        O_val_final = O_val_final_cpu.to(device=DEVICE, dtype=torch.float64)
        O_test = O_test_cpu.to(device=DEVICE, dtype=torch.float64)

        final_solver = LargeMarginLpSVDD_FW(
            gamma=ARGS.svdd_gamma,
            p=ARGS.svdd_p,
            nu=ARGS.svdd_nu,
            max_fw_iter=ARGS.svdd_max_fw_iter,
            device=str(DEVICE),
            dtype=torch.float64,
            verbose=False,
        )

        sig = inspect.signature(final_solver.update_beta_fw)
        kwargs = {}
        if "d_factor" in sig.parameters:
            kwargs["d_factor"] = ARGS.d_factor
        if "reset_beta" in sig.parameters:
            kwargs["reset_beta"] = True
        final_solver.update_beta_fw(O_train_final, y_train, **kwargs)

        val_scores_final = final_solver.decision_function_torch(O_val_final).detach().cpu().numpy()
        thr_best, _, _ = best_threshold_by_bacc(y_val_np, val_scores_final, smaller_is_pos=True)
        val_metrics_final = compute_metrics(y_val_np, val_scores_final, thr_best, smaller_is_pos=True)

        test_scores = final_solver.decision_function_torch(O_test).detach().cpu().numpy()
        test_metrics = compute_metrics(y_test_np, test_scores, thr_best, smaller_is_pos=True)

        result = {
            "run_id": run_id,
            "rho": rho,
            "normal_class": normal_class,
            "trainN": int(len(X_train_raw_cpu)),
            "train_pos": int((y_train_cpu == 1).sum().item()),
            "train_neg": int((y_train_cpu == -1).sum().item()),
            "valN": int(len(X_val_norm_cpu)),
            "img_num_per_cls": img_num_per_cls,
            "best_epoch": int(best_full["epoch"]),
            "best_thr_train_time": float(best_full.get("best_thr_train", float("nan"))),
            "best_val_metrics_train_time": best_full.get("val_metrics_train", None),
            "val_metrics_refit": val_metrics_final,
            "thr_refit_by_val_bacc": float(thr_best),
            "test_metrics": test_metrics,
            "status": "done",
            "worker_name": WORKER_NAME,
        }
        atomic_write_json(PTH["done"], result)

        print(
            f"[DONE] {run_id} | best_epoch={result['best_epoch']} | "
            f"val_bacc(refit)={val_metrics_final['bacc']:.4f} | "
            f"test_bacc={test_metrics['bacc']:.4f} | "
            f"test_auc={(test_metrics['auc'] if test_metrics['auc'] is not None else float('nan')):.4f}"
        )

    except Exception as e:
        atomic_write_json(PTH["fail"], {
            "run_id": run_id,
            "rho": rho,
            "normal_class": normal_class,
            "worker_name": WORKER_NAME,
            "error": repr(e),
            "traceback": traceback.format_exc(),
            "time": time.time(),
        })
        print(f"[FAIL] {run_id}: {e}")
        raise
    finally:
        del cnn_model, cnn_optimizer, svdd_solver
        torch.cuda.empty_cache()
        CURRENT_RUN_LOCK = None


# ============================================================
# Main frontier loop
# ============================================================
def main():
    tasks = build_task_list()
    print(f"Total tasks in this experiment: {len(tasks)}")

    for rho in sorted(ARGS.imb_ratios):
        X_pool, _, _, img_num_per_cls = get_cifar100_lt_pool(rho)
        print(f"[rho={rho}] total LT train size={len(X_pool)} | head={img_num_per_cls[0]} tail={img_num_per_cls[-1]}")

    processed_here = 0

    for rho, normal_class in tasks:
        run_id = run_id_of(rho, normal_class)
        PTH = paths_for_run(run_id)

        if ARGS.skip_completed and PTH["done"].exists():
            continue

        run_lock = RunLock(run_id)
        status = run_lock.claim()

        if status in {"acquired", "reclaimed_own", "stolen_stale", "owned"}:
            print(f"[CLAIM] {run_id} | status={status}")
            try:
                train_one_run(rho, normal_class, run_lock)
                processed_here += 1
            finally:
                run_lock.release()
            continue

        if status == "busy":
            print(f"[FRONTIER] stopping at {run_id}; another worker owns the frontier task.")
            break

    with simple_dir_lock(REPORT_LOCK_DIR, timeout_seconds=1800):
        write_summary_reports()

    print(f"\nWorker {WORKER_NAME} finished. Runs completed in this session: {processed_here}")
    print(f"Reports are under: {REPORT_DIR}")


if __name__ == "__main__":
    main()