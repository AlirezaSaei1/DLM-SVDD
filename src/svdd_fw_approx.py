"""
Large-Margin lp-SVDD (Frank-Wolfe) for novelty / anomaly detection.

This implementation solves the dual of the large-margin lp-SVDD objective using
a Frank-Wolfe (conditional gradient) algorithm.

Supported kernel backends
-------------------------
- exact       : exact RBF kernel, matrix-free by default during FW, but can build
                the full K[N,N] for memory benchmarking (controlled by
                `force_full_kernel_for_memory` flag in update_beta_fw).
- nystrom     : low-rank Nystrom approximation
- rff         : Random Fourier Features
- qmc_rff     : Quasi-Monte Carlo Random Fourier Features (Sobol low-discrepancy)
- orf         : Orthogonal Random Features
- sorf        : Structured Orthogonal Random Features
- fastfood    : Fastfood structured random features
- rpcholesky  : Randomly Pivoted Cholesky (data-dependent low-rank factorization)

Approximation control
---------------------
Use:
    approximation = "exact" | "nystrom" | "rff" | "qmc_rff" | "orf" | "sorf"
                  | "fastfood" | "rpcholesky"
    m             = approximation budget

Interpretation of m:
- exact       : ignored (use m=None)
- nystrom     : landmark / rank budget
- rpcholesky  : rank / pivot budget
- rff / qmc_rff / orf / sorf / fastfood : explicit feature dimension

Memory benchmarking
-------------------
For exact kernel:
    call update_beta_fw(..., force_full_kernel_for_memory=True)
    This builds K[N,N] explicitly, records peak memory, then discards K and
    proceeds with the normal matrix-free FW.

For approximate backends:
    peak memory is always the Z[N,m] matrix, measured automatically.

Notation for time/space discussion
----------------------------------
Let:
    N = number of training samples
    d = input feature dimension
    m = approximation budget
    T = number of Frank-Wolfe iterations

Exact backend
-------------
- Full K[N,N] memory : O(N^2) floats  (built only when force_full_kernel_for_memory=True)
- Normal FW matvec   : O(N^2 d) time, O(BN) memory with row blocks  (matrix-free)
- Per FW iteration   : O(N d) time    (two exact columns)

Approximate backends (generic explicit-feature view K = Z Z^T)
---------------------------------------------------------------
- Backend build:
    Nystrom      : O(N m d + m^3) time,       O(N m + m^2) memory
    RFF          : O(N d m) time,              O(N m + d m) memory
    QMC-RFF      : O(N d m) time,              O(N m + d m) memory
    ORF          : O(N d m) time (+ QR cost),  O(N m + d m) memory
    SORF         : O(N m log d) time,          O(N m) memory
    Fastfood     : O(N m log d) time,          O(N m) memory
    RPCholesky   : O(N m d + N m^2) time,      O(N m) memory

- Per FW iteration after build:
    all approximate backends: O(N m) time

Label convention
----------------
Binary labels in {+1, -1}:
  +1 : normal (inlier)
  -1 : anomaly (outlier)

The decision function returns a squared-distance-like score where lower is more normal.

Author: Alireza Dastmalchi Saei
"""

from __future__ import annotations

from typing import Optional
from collections import OrderedDict
import math
import tracemalloc

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


# ---------------------------------------------------------------------
# Efficient RBF helpers (no torch.cdist)
# ---------------------------------------------------------------------

def _pairwise_sq_dists_mm(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise squared Euclidean distances between rows of X and Y using:
        ||x-y||^2 = ||x||^2 + ||y||^2 - 2 x^T y

    Returns
    -------
    [N, M] tensor
    """
    x2 = (X * X).sum(dim=1, keepdim=True)          # [N,1]
    y2 = (Y * Y).sum(dim=1, keepdim=True).t()      # [1,M]
    sq = x2 + y2 - 2.0 * (X @ Y.t())
    return sq.clamp_min_(0.0)

def _tensor_nbytes(t: Optional[torch.Tensor]) -> int:
    if t is None:
        return 0
    return int(t.numel() * t.element_size())

def compute_rbf_kernel(
    X: torch.Tensor,
    gamma: float,
    Y: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Compute RBF (Gaussian) kernel matrix K(X, Y) without torch.cdist.

    Parameters
    ----------
    X : [N,D]
    Y : [M,D] or None -> Y=X
    gamma : float

    Returns
    -------
    K : [N,M] (or [N,N] if Y is None)
    """
    if Y is None:
        Y = X
    sq_dists = _pairwise_sq_dists_mm(X, Y)
    return torch.exp(-gamma * sq_dists)


def _rbf_kernel_column(X: torch.Tensor, gamma: float, k: int) -> torch.Tensor:
    """
    Compute the k-th column of K(X,X), i.e. K[:, k], in O(ND), no allocation of K.
    """
    xk = X[k]  # [D]
    sq = ((X - xk) ** 2).sum(dim=1)  # [N]
    return torch.exp(-gamma * sq)


@torch.no_grad()
def _rbf_kernel_matvec(
    X: torch.Tensor,
    gamma: float,
    v: torch.Tensor,
    block_rows: int = 1024,
) -> torch.Tensor:
    """
    Compute (K(X,X) @ v) without forming K, using row-blocking.

    Complexity
    ----------
    Exact backend:
        Time   : O(N^2 d)
        Memory : O(block_rows * N)
    """
    N = X.shape[0]
    out = torch.empty(N, device=X.device, dtype=X.dtype)
    for i in range(0, N, block_rows):
        xb = X[i : i + block_rows]                # [B,D]
        sq = _pairwise_sq_dists_mm(xb, X)         # [B,N]
        Kb = torch.exp(-gamma * sq)               # [B,N]
        out[i : i + block_rows] = Kb @ v          # [B]
    return out


@torch.no_grad()
def _build_full_rbf_kernel(X: torch.Tensor, gamma: float) -> torch.Tensor:
    """
    Build the full N*N RBF kernel matrix K(X,X) explicitly.

    Used ONLY for memory benchmarking of the exact backend.
    Memory cost: O(N^2) floats = N^2 * 8 bytes for float64.

    Parameters
    ----------
    X     : [N, d] feature matrix
    gamma : RBF bandwidth

    Returns
    -------
    K : [N, N] full kernel matrix
    """
    return compute_rbf_kernel(X, gamma, Y=None)


def measure_peak_memory_bytes_cpu(fn, *args, **kwargs):
    """
    Run fn(*args, **kwargs) under tracemalloc and return:
        (result, peak_bytes)

    tracemalloc measures CPU/RAM allocations only (not CUDA VRAM).
    This is correct for our CPU-based kernel experiments.
    """
    tracemalloc.start()
    try:
        result = fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


# ---------------------------------------------------------------------
# Structured transform helpers (for SORF / Fastfood)
# ---------------------------------------------------------------------

def _next_power_of_two(n: int) -> int:
    """Smallest power of two >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _fwht_2d(X: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """
    Fast Walsh-Hadamard Transform on a 2D tensor [N, D] along the last dimension.

    Requirements
    ------------
    D must be a power of two.

    If normalize=True, applies the orthonormal normalization 1/sqrt(D).
    """
    if X.dim() != 2:
        raise ValueError("_fwht_2d expects a 2D tensor [N, D].")

    N, D = X.shape
    if D & (D - 1) != 0:
        raise ValueError("FWHT requires the last dimension to be a power of two.")

    Y = X
    h = 1
    while h < D:
        Y = Y.reshape(N, -1, 2 * h)
        a = Y[..., :h]
        b = Y[..., h:2 * h]
        Y = torch.cat([a + b, a - b], dim=-1)
        h *= 2
    Y = Y.reshape(N, D)

    if normalize:
        Y = Y / math.sqrt(D)
    return Y


def _rademacher_tensor(shape, rng: np.random.Generator, device, dtype):
    """Sample +/-1 entries."""
    arr = rng.integers(0, 2, size=shape, endpoint=False)
    arr = 2 * arr - 1
    return torch.as_tensor(arr, device=device, dtype=dtype)


# ---------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------

class LargeMarginLpSVDD_FW:
    """
    Large-Margin lp-SVDD optimized with Frank-Wolfe (conditional gradient).

    Notes on efficiency
    -------------------
    Exact backend:
    - Normal operation: does NOT store the full kernel matrix K[N,N].
      We compute K @ (beta⊙t) once via a blocked matvec, and update
      K @ (beta⊙t) incrementally using only two kernel columns per iteration.
    - Memory benchmark mode: builds K[N,N] explicitly to measure peak RAM,
      then immediately discards it and proceeds matrix-free.

    Approximate backends:
    - We build an explicit feature matrix Z such that K = Z Z^T.
    - Then:
          K @ v      = Z (Z^T v)
          K[:, k]    = Z z_k
      where z_k is the k-th row of Z.
    - This changes per-iteration cost from O(N d) / exact-column cost to O(N m).

    Memory measurement
    ------------------
    After calling update_beta_fw(), the following attributes are populated:
        self.build_time_sec_        : float, wall-clock seconds for backend build
        self.fw_iter_time_sec_      : float, average wall-clock seconds per FW iter
        self.peak_memory_bytes_     : int, peak RAM in bytes
            - exact (force_full_kernel_for_memory=True):  peak of building K[N,N]
            - exact (force_full_kernel_for_memory=False): peak of blocked matvec
            - approximate: peak of building Z[N,m]
    """

    def __init__(
        self,
        gamma: str | float = "auto",
        p: float = 2.0,
        nu: float = 1.5,
        c1: Optional[float] = None,
        c2: Optional[float] = None,
        dc1: float = 1.0,
        dc2: float = 1.0,
        max_fw_iter: int = 500,
        gamma_max: Optional[float] = None,
        tol: Optional[float] = None,
        device: str = "cpu",
        dtype: torch.dtype = torch.float64,
        verbose: bool = False,
        gamma_subsample: Optional[int] = None,

        # Approximation-related knobs
        approximation: str = "exact",   # "exact"|"nystrom"|"rff"|"qmc_rff"|"orf"|"sorf"|"fastfood"|"rpcholesky"
        m: Optional[int] = None,        # ignored for exact; rank/dim for approximate backends
        approx_reg: float = 1e-6,       # used by Nystrom only
        random_state: int = 42,
    ):
        if not (gamma in ["auto", "auto_once"] or isinstance(gamma, (int, float))):
            raise ValueError("gamma must be 'auto', 'auto_once', or a numeric value.")
        if float(nu) < 1.0:
            raise ValueError("nu must be >= 1 for feasibility.")
        if float(p) <= 1.0:
            raise ValueError("This implementation requires p > 1.")

        valid_approxs = ["exact", "nystrom", "rff", "qmc_rff", "orf", "sorf", "fastfood", "rpcholesky"]
        if approximation not in valid_approxs:
            raise ValueError(f"approximation must be one of {valid_approxs}.")

        if approximation != "exact":
            if m is None or int(m) <= 0:
                raise ValueError("For approximate backends, m must be a positive integer.")

        self.device = torch.device(device)
        self.dtype = dtype

        # Hyperparameters
        self.gamma = gamma
        self.gamma_max = 10.0 if gamma_max is None else float(gamma_max)
        self.gamma_subsample = gamma_subsample

        self.p = float(p)
        self.q_ = self.p / (self.p - 1.0)
        self.nu = float(nu)

        self.c1 = c1
        self.c2 = c2
        self.dc1 = float(dc1)
        self.dc2 = float(dc2)

        self.max_fw_iter = int(max_fw_iter)
        self.tol = tol
        self.verbose = verbose

        # Approximation control
        self.approximation = approximation
        self.m = None if m is None else int(m)
        self.approx_reg = float(approx_reg)
        self.random_state = int(random_state)

        # Learned / cached state
        self.beta_: Optional[torch.Tensor] = None
        self.t_: Optional[torch.Tensor] = None
        self.const_: Optional[torch.Tensor] = None
        self.X_train_: Optional[torch.Tensor] = None

        self.gamma_used_: Optional[float] = None
        self.is_gamma_resolved_: bool = False

        self.n1: int = 0
        self.n2: int = 0
        self.c1_bar_: Optional[float] = None
        self.c2_bar_: Optional[float] = None

        self.epsilons_: Optional[torch.Tensor] = None
        self.r2_: Optional[torch.Tensor] = None
        self.rho2_: Optional[torch.Tensor] = None

        # Cache for K @ (beta⊙t)
        self.cached_K_beta_t_: Optional[torch.Tensor] = None

        # Exact backend knobs
        self._matvec_block_rows: int = 1024
        self._max_cached_cols: int = 256
        self._col_cache: "OrderedDict[int, torch.Tensor]" = OrderedDict()

        # Approximate backend shared cache
        self.Z_train_: Optional[torch.Tensor] = None
        self.train_diag_: Optional[torch.Tensor] = None

        # Nystrom cache
        self.landmark_indices_: Optional[torch.Tensor] = None
        self.landmarks_: Optional[torch.Tensor] = None
        self.W_inv_sqrt_: Optional[torch.Tensor] = None

        # RFF / ORF / QMC-RFF cache
        self.freq_W_: Optional[torch.Tensor] = None
        self.freq_b_: Optional[torch.Tensor] = None

        # SORF cache
        self.sorf_dim_pad_: Optional[int] = None
        self.sorf_num_blocks_: Optional[int] = None
        self.sorf_s1_: Optional[torch.Tensor] = None
        self.sorf_s2_: Optional[torch.Tensor] = None
        self.sorf_s3_: Optional[torch.Tensor] = None
        self.sorf_radii_: Optional[torch.Tensor] = None
        self.sorf_b_: Optional[torch.Tensor] = None

        # Fastfood cache
        self.fastfood_dim_pad_: Optional[int] = None
        self.fastfood_num_blocks_: Optional[int] = None
        self.fastfood_B_: Optional[torch.Tensor] = None
        self.fastfood_G_: Optional[torch.Tensor] = None
        self.fastfood_S_: Optional[torch.Tensor] = None
        self.fastfood_P_: Optional[torch.Tensor] = None
        self.fastfood_b_: Optional[torch.Tensor] = None

        # RPCholesky cache
        self.rpc_pivots_: Optional[torch.Tensor] = None  # [m] selected pivot indices

        # ---- Profiling output (populated by update_beta_fw) ----
        self.build_time_sec_: float = 0.0       # backend construction time
        self.fw_iter_time_sec_: float = 0.0     # average per-FW-iteration time
        self.peak_memory_bytes_: int = 0        # peak RAM during construction

    # -----------------------------------------------------------------
    # Dual initialization / feasibility
    # -----------------------------------------------------------------

    def _stored_backend_memory_bytes(self) -> int:
        total = 0

        total += _tensor_nbytes(self.Z_train_)
        total += _tensor_nbytes(self.train_diag_)

        total += _tensor_nbytes(self.landmarks_)
        total += _tensor_nbytes(self.W_inv_sqrt_)

        total += _tensor_nbytes(self.freq_W_)
        total += _tensor_nbytes(self.freq_b_)

        total += _tensor_nbytes(self.sorf_s1_)
        total += _tensor_nbytes(self.sorf_s2_)
        total += _tensor_nbytes(self.sorf_s3_)
        total += _tensor_nbytes(self.sorf_b_)

        total += _tensor_nbytes(self.fastfood_B_)
        total += _tensor_nbytes(self.fastfood_G_)
        total += _tensor_nbytes(self.fastfood_S_)
        total += _tensor_nbytes(self.fastfood_P_)
        total += _tensor_nbytes(self.fastfood_b_)

        total += _tensor_nbytes(self.rpc_pivots_)
        if hasattr(self, "_rpc_pivot_diag_vals_"):
            total += _tensor_nbytes(self._rpc_pivot_diag_vals_)

        return total

    def _initialize_dual(self, y: torch.Tensor) -> None:
        """Initialize beta and related constants from labels y in {+1, -1}."""
        pos_mask = (y == 1)
        neg_mask = (y == -1)
        self.n1, self.n2 = int(pos_mask.sum().item()), int(neg_mask.sum().item())

        if self.n1 == 0 or self.n2 == 0:
            raise ValueError("Training data must contain both positive (+1) and negative (-1) samples.")

        nu1 = (self.nu + 1.0) / 2.0
        nu2 = (self.nu - 1.0) / 2.0

        self.beta_ = torch.zeros_like(y, dtype=self.dtype, device=self.device)
        self.t_ = torch.where(
            pos_mask,
            torch.tensor(1.0, device=self.device, dtype=self.dtype),
            torch.tensor(-1.0, device=self.device, dtype=self.dtype),
        )

        self.beta_[pos_mask] = nu1 / self.n1
        self.beta_[neg_mask] = nu2 / self.n2

        # Default c1/c2, derived from counts, if not provided
        if self.c1 is None:
            self.c1 = self.dc1 / (self.n1 + 1e-12)
        if self.c2 is None:
            self.c2 = self.dc2 / (self.n2 + 1e-12)

        # Constants for lq regularizer in the dual (q = p/(p-1))
        factor = 0.5 * (1.0 - 1.0 / self.p)
        self.c1_bar_ = factor * (self.c1 * self.p) ** (-1.0 / (self.p - 1.0))
        self.c2_bar_ = factor * (self.c2 * self.p) ** (-1.0 / (self.p - 1.0))

        if self.verbose:
            print(f"Initialization: n_pos={self.n1}, n_neg={self.n2}")
            print(f"  p={self.p}, q={self.q_:.3f}, nu={self.nu}")
            print(f"  c1={self.c1:.3e}, c2={self.c2:.3e}")
            print(f"  c1_bar={self.c1_bar_:.3e}, c2_bar={self.c2_bar_:.3e}")

    def _ensure_beta_initialized(self, y: torch.Tensor, reset_beta: bool) -> None:
        """
        Ensure beta is available and feasible.

        If reset_beta is True, or if stored beta/t do not match current y,
        a fresh feasible initialization is created.

        With warm-start: clamps beta >= 0 and re-normalizes class-wise sums.
        """
        need_reset = reset_beta or (self.beta_ is None) or (self.t_ is None)

        if not need_reset:
            if self.beta_.numel() != y.numel():
                need_reset = True
            else:
                pos_mask = (y == 1)
                t_now = torch.where(
                    pos_mask,
                    torch.tensor(1.0, device=self.device, dtype=self.dtype),
                    torch.tensor(-1.0, device=self.device, dtype=self.dtype),
                )
                if not torch.equal(t_now, self.t_):
                    need_reset = True

        if need_reset:
            self._initialize_dual(y)
            return

        with torch.no_grad():
            self.beta_.clamp_(min=0.0)

            nu1 = (self.nu + 1.0) / 2.0
            nu2 = (self.nu - 1.0) / 2.0
            pos = (self.t_ == 1)
            neg = (self.t_ == -1)

            if pos.sum() == 0 or neg.sum() == 0:
                self._initialize_dual(y)
                return

            sum_pos = self.beta_[pos].sum()
            sum_neg = self.beta_[neg].sum()

            if sum_pos <= 0 or sum_neg <= 0:
                self._initialize_dual(y)
                return

            self.beta_[pos] *= (nu1 / sum_pos)
            self.beta_[neg] *= (nu2 / sum_neg)

    # -----------------------------------------------------------------
    # Objective pieces
    # -----------------------------------------------------------------

    def _grad_lp(self, beta: torch.Tensor) -> torch.Tensor:
        """Gradient of the lq regularization part in the dual objective."""
        grad = torch.zeros_like(beta, device=self.device)
        safe = beta.clamp(min=1e-12)

        pos_mask = (self.t_ == 1)
        neg_mask = (self.t_ == -1)

        grad[pos_mask] = self.c1_bar_ * self.q_ * 2.0 * (2.0 * safe[pos_mask]).pow(self.q_ - 1.0)
        grad[neg_mask] = self.c2_bar_ * self.q_ * 2.0 * (2.0 * safe[neg_mask]).pow(self.q_ - 1.0)
        return grad

    def _resolve_gamma_auto(self, X: torch.Tensor, d_factor: float = 1.0) -> float:
        """
        Robust heuristic for gamma using the median pairwise squared distance:
            gamma = d_factor / median_{i<j} ||x_i - x_j||^2

        Uses optional subsampling to reduce cost.
        """
        N, _ = X.shape
        with torch.no_grad():
            if self.gamma_subsample is not None and N > int(self.gamma_subsample):
                idx = torch.randperm(N, device=X.device)[: int(self.gamma_subsample)]
                Xs = X[idx]
            else:
                Xs = X

            Ns = Xs.shape[0]
            sq_dists = _pairwise_sq_dists_mm(Xs, Xs)
            triu = sq_dists[torch.triu_indices(Ns, Ns, offset=1).unbind()]
            med_sq_dist = triu.median().item()

        gamma_val = float(d_factor) / (med_sq_dist + 1e-12)
        gamma_val = min(gamma_val, self.gamma_max) if self.gamma_max is not None else gamma_val

        if self.verbose:
            print(f"Auto gamma resolved: {gamma_val:.3e} (median sq dist: {med_sq_dist:.3e})")

        return gamma_val

    # -----------------------------------------------------------------
    # Approximation backend builders / transforms
    # -----------------------------------------------------------------

    def _clear_approximation_caches(self) -> None:
        """Clear all approximation-related caches."""
        self.Z_train_ = None
        self.train_diag_ = None

        self.landmark_indices_ = None
        self.landmarks_ = None
        self.W_inv_sqrt_ = None

        self.freq_W_ = None
        self.freq_b_ = None

        self.sorf_dim_pad_ = None
        self.sorf_num_blocks_ = None
        self.sorf_s1_ = None
        self.sorf_s2_ = None
        self.sorf_s3_ = None
        self.sorf_radii_ = None
        self.sorf_b_ = None

        self.fastfood_dim_pad_ = None
        self.fastfood_num_blocks_ = None
        self.fastfood_B_ = None
        self.fastfood_G_ = None
        self.fastfood_S_ = None
        self.fastfood_P_ = None
        self.fastfood_b_ = None

        self.rpc_pivots_ = None

    # ---- Nystrom ----

    def _select_nystrom_landmarks(self, X: torch.Tensor) -> torch.Tensor:
        """
        Uniform landmark sampling for Nystrom.

        m = landmark count / rank budget.
        """
        N = X.shape[0]
        m = min(int(self.m), N)

        rng = np.random.default_rng(self.random_state)
        idx_np = rng.choice(N, size=m, replace=False)
        idx_np.sort()
        return torch.as_tensor(idx_np, device=X.device, dtype=torch.long)

    def _build_nystrom_backend(self) -> None:
        """
        Build Nystrom explicit feature map Z such that:
            K(X,X) = Z Z^T
        with:
            Z = C W^{-1/2}

        Complexity
        ----------
        Time   : O(N m d + m^3)
        Memory : O(N m + m^2)

        Peak during build is dominated by C[N,m], which is O(N m).
        """
        idx = self._select_nystrom_landmarks(self.X_train_)
        L = self.X_train_[idx]                                     # [m,d]

        C = compute_rbf_kernel(self.X_train_, float(self.gamma_used_), L)   # [N,m]
        W = compute_rbf_kernel(L, float(self.gamma_used_), L)               # [m,m]
        W = 0.5 * (W + W.t())

        eigvals, eigvecs = torch.linalg.eigh(W)
        eigvals = eigvals.clamp_min(self.approx_reg)
        W_inv_sqrt = eigvecs @ torch.diag(eigvals.rsqrt()) @ eigvecs.t()

        Z = C @ W_inv_sqrt

        self.landmark_indices_ = idx
        self.landmarks_ = L
        self.W_inv_sqrt_ = W_inv_sqrt
        self.Z_train_ = Z
        self.train_diag_ = (Z * Z).sum(dim=1)

    def _transform_nystrom(self, X: torch.Tensor) -> torch.Tensor:
        C = compute_rbf_kernel(X, float(self.gamma_used_), self.landmarks_)
        return C @ self.W_inv_sqrt_

    # ---- RFF ----

    def _build_rff_backend(self) -> None:
        """
        Standard Random Fourier Features (Rahimi & Recht, 2007) for RBF kernel.

        For k(x,y) = exp(-gamma ||x-y||^2), Bochner's theorem gives:
            w_j ~ N(0, 2*gamma * I_d),   b_j ~ Uniform[0, 2*pi]
            z(x) = sqrt(2/m) * cos(W^T x + b)

        Complexity
        ----------
        Time   : O(N d m)
        Memory : O(N m + d m)
        """
        _, d = self.X_train_.shape
        m = int(self.m)
        rng = np.random.default_rng(self.random_state)

        W_np = rng.standard_normal(size=(d, m))
        b_np = rng.uniform(0.0, 2.0 * np.pi, size=(m,))

        W = torch.as_tensor(W_np, dtype=self.dtype, device=self.device)
        b = torch.as_tensor(b_np, dtype=self.dtype, device=self.device)

        # Scale W so that w_j ~ N(0, 2*gamma * I_d)
        W *= float(np.sqrt(2.0 * float(self.gamma_used_)))

        Z = float(np.sqrt(2.0 / m)) * torch.cos(self.X_train_ @ W + b)

        self.freq_W_ = W
        self.freq_b_ = b
        self.Z_train_ = Z
        self.train_diag_ = (Z * Z).sum(dim=1)

    # ---- QMC-RFF ----

    def _build_qmc_rff_backend(self) -> None:
        """
        Quasi-Monte Carlo Random Fourier Features for RBF kernel.

        Uses the same cosine feature map as RFF, but replaces i.i.d. Monte Carlo
        frequency samples with low-discrepancy points drawn from a scrambled Sobol
        sequence. This typically reduces approximation variance compared to RFF for
        the same budget m.

        Construction
        ------------
        Let u_j in (0,1)^d be the j-th point of a scrambled Sobol sequence.
        Transform coordinate-wise through the inverse standard Gaussian CDF (Phi^{-1}):
            w_j = sqrt(2 * gamma) * Phi^{-1}(u_j)
        Then use the same cosine map as RFF:
            z(x) = sqrt(2/m) * cos(W^T x + b),   b_j ~ Uniform[0, 2*pi]

        The bias b is still drawn i.i.d. uniformly; only the frequencies use QMC.

        Complexity
        ----------
        Time   : O(N d m)
        Memory : O(N m + d m)

        Notes
        -----
        scipy.stats.qmc.Sobol requires d <= 21201 (scipy >= 1.7).
        For d > 21201, the implementation falls back to random scrambled Halton.
        We use scramble=True to avoid deterministic artifacts and to preserve
        valid variance estimation.
        """
        from scipy.stats import qmc
        from scipy.special import ndtri  # inverse Gaussian CDF (Phi^{-1})

        _, d = self.X_train_.shape
        m = int(self.m)
        rng = np.random.default_rng(self.random_state)

        # Draw m points from a d-dimensional low-discrepancy sequence in (0,1)^d.
        # Sobol supports up to 21201 dimensions; fall back to Halton for larger d.
        sobol_max_dim = 21201
        if d <= sobol_max_dim:
            sampler = qmc.Sobol(d=d, scramble=True, seed=self.random_state)
            # Sobol requires m to be a power of two for best uniformity.
            m_pow2 = _next_power_of_two(m)
            u = sampler.random(m_pow2)[:m]          # [m, d], values in (0,1)
        else:
            sampler = qmc.Halton(d=d, scramble=True, seed=self.random_state)
            u = sampler.random(m)                   # [m, d], values in (0,1)

        # Clamp away from boundaries to avoid inf from ndtri
        u = np.clip(u, 1e-10, 1.0 - 1e-10)

        # Inverse Gaussian CDF: Phi^{-1}(u_j)
        W_np = ndtri(u).T                           # [d, m]

        # Scale to achieve w_j ~ N(0, 2*gamma*I_d) in distribution
        W_np *= float(np.sqrt(2.0 * float(self.gamma_used_)))

        b_np = rng.uniform(0.0, 2.0 * np.pi, size=(m,))

        W = torch.as_tensor(W_np, dtype=self.dtype, device=self.device)
        b = torch.as_tensor(b_np, dtype=self.dtype, device=self.device)

        Z = float(np.sqrt(2.0 / m)) * torch.cos(self.X_train_ @ W + b)

        self.freq_W_ = W
        self.freq_b_ = b
        self.Z_train_ = Z
        self.train_diag_ = (Z * Z).sum(dim=1)

    # ---- ORF ----

    def _build_orf_backend(self) -> None:
        """
        Orthogonal Random Features (Yu et al., 2016) for RBF kernel.

        Replaces the i.i.d. Gaussian frequency matrix of RFF with properly scaled
        orthogonal blocks. For each d*d block:
            G ~ N(0, I_{d*d})  (random Gaussian matrix)
            Q, _ = QR(G)        (random orthogonal matrix)
            s_i ~ chi_d         (drawn as sqrt(chi-squared with d dof))
            W_block = Q @ diag(s)

        W_block rows are distributed as N(0, I) marginally but are orthogonal
        within each block, reducing variance vs. RFF for the same m.

        Complexity
        ----------
        Time   : O(N d m + ceil(m/d) * d^3)   [d^3 per QR block]
        Memory : O(N m + d m)
        """
        _, d = self.X_train_.shape
        m = int(self.m)
        rng = np.random.default_rng(self.random_state)

        cols = []
        remaining = m
        while remaining > 0:
            G = rng.standard_normal(size=(d, d))
            Q, R = np.linalg.qr(G)
            signs = np.sign(np.diag(R))
            signs[signs == 0] = 1.0
            Q = Q * signs

            radii = np.sqrt(rng.chisquare(df=d, size=(d,)))
            W_block = Q @ np.diag(radii)

            take = min(remaining, d)
            cols.append(W_block[:, :take])
            remaining -= take

        W_np = np.concatenate(cols, axis=1)         # [d, m]
        b_np = rng.uniform(0.0, 2.0 * np.pi, size=(m,))

        W = torch.as_tensor(W_np, dtype=self.dtype, device=self.device)
        b = torch.as_tensor(b_np, dtype=self.dtype, device=self.device)
        W *= float(np.sqrt(2.0 * float(self.gamma_used_)))

        Z = float(np.sqrt(2.0 / m)) * torch.cos(self.X_train_ @ W + b)

        self.freq_W_ = W
        self.freq_b_ = b
        self.Z_train_ = Z
        self.train_diag_ = (Z * Z).sum(dim=1)

    def _transform_rff_like(self, X: torch.Tensor) -> torch.Tensor:
        """
        Shared transform for RFF, QMC-RFF, and ORF backends.
        All three store their (already-scaled) frequency matrix in self.freq_W_.
        """
        m = int(self.m)
        return float(np.sqrt(2.0 / m)) * torch.cos(X @ self.freq_W_ + self.freq_b_)

    # ---- SORF ----

    def _pad_to_sorf_dim(self, X: torch.Tensor) -> torch.Tensor:
        """Zero-pad features to the next power-of-two dimension for FWHT."""
        N, d = X.shape
        if d == self.sorf_dim_pad_:
            return X
        out = torch.zeros((N, self.sorf_dim_pad_), device=X.device, dtype=X.dtype)
        out[:, :d] = X
        return out

    def _build_sorf_backend(self) -> None:
        """
        Structured Orthogonal Random Features (SORF) for the RBF kernel.

        Implements the projection block
            Omega_SORF = sqrt(2*gamma) * sqrt(D_pad) * H D3 H D2 H D1,
        where H is the normalized Walsh-Hadamard matrix and D1,D2,D3 are
        independent Rademacher diagonal matrices.

        The rows of Omega_SORF are used in the same cosine feature map as RFF.
        """
        _, d = self.X_train_.shape
        D_pad = _next_power_of_two(d)
        m = int(self.m)
        n_blocks = int(np.ceil(m / D_pad))
        rng = np.random.default_rng(self.random_state)

        self.sorf_dim_pad_ = D_pad
        self.sorf_num_blocks_ = n_blocks

        s1, s2, s3 = [], [], []
        for _ in range(n_blocks):
            s1.append(_rademacher_tensor((D_pad,), rng, self.device, self.dtype))
            s2.append(_rademacher_tensor((D_pad,), rng, self.device, self.dtype))
            s3.append(_rademacher_tensor((D_pad,), rng, self.device, self.dtype))

        self.sorf_s1_ = torch.stack(s1, dim=0)
        self.sorf_s2_ = torch.stack(s2, dim=0)
        self.sorf_s3_ = torch.stack(s3, dim=0)

        b_np = rng.uniform(0.0, 2.0 * np.pi, size=(n_blocks * D_pad,))
        self.sorf_b_ = torch.as_tensor(b_np[:m], device=self.device, dtype=self.dtype)

        Z = self._transform_sorf(self.X_train_)
        self.Z_train_ = Z
        self.train_diag_ = (Z * Z).sum(dim=1)

    def _transform_sorf(self, X: torch.Tensor) -> torch.Tensor:
        """
        Apply the SORF feature map to X using normalized FWHTs.
        """
        Xp = self._pad_to_sorf_dim(X)
        parts = []

        scale = float(np.sqrt(2.0 * float(self.gamma_used_))) * math.sqrt(self.sorf_dim_pad_)

        for b in range(self.sorf_num_blocks_):
            V = Xp * self.sorf_s1_[b]
            V = _fwht_2d(V, normalize=True)
            V = V * self.sorf_s2_[b]
            V = _fwht_2d(V, normalize=True)
            V = V * self.sorf_s3_[b]
            V = _fwht_2d(V, normalize=True)

            parts.append(scale * V)

        proj = torch.cat(parts, dim=1)[:, :int(self.m)]
        Z = float(np.sqrt(2.0 / int(self.m))) * torch.cos(proj + self.sorf_b_)
        return Z

    # ---- Fastfood ----

    def _pad_to_fastfood_dim(self, X: torch.Tensor) -> torch.Tensor:
        """Zero-pad features to the next power-of-two dimension for Fastfood."""
        N, d = X.shape
        if d == self.fastfood_dim_pad_:
            return X
        out = torch.zeros((N, self.fastfood_dim_pad_), device=X.device, dtype=X.dtype)
        out[:, :d] = X
        return out

    def _build_fastfood_backend(self) -> None:
        """
        Fastfood structured random features (Le et al., 2013) for RBF kernel.

        For each block of D_pad dimensions, the projection is:
            Omega_FF = (sqrt(2*gamma) / sqrt(D_pad)) * S H G Pi H B
        where:
            B  : random Rademacher diagonal (sign flips)
            H  : unnormalized Walsh-Hadamard matrix (H H^T = D_pad * I)
            Pi : random permutation matrix
            G  : diagonal Gaussian matrix, G_ii ~ N(0,1)
            S  : scaling diagonal; S_ii = s_i / ||G||,  s_i ~ chi_{D_pad}

        FWHT is called with normalize=False (unnormalized H), and the explicit
        factor 1/sqrt(D_pad) is incorporated into `scale` below, matching the
        formula exactly.

        Complexity
        ----------
        Time   : O(N m log D_pad)   [FWHT costs O(N D_pad log D_pad) per block]
        Memory : O(N m)
        """
        _, d = self.X_train_.shape
        D_pad = _next_power_of_two(d)
        m = int(self.m)
        n_blocks = int(np.ceil(m / D_pad))
        rng = np.random.default_rng(self.random_state)

        self.fastfood_dim_pad_ = D_pad
        self.fastfood_num_blocks_ = n_blocks

        B_list, G_list, S_list, P_list = [], [], [], []
        for _ in range(n_blocks):
            B = _rademacher_tensor((D_pad,), rng, self.device, self.dtype)
            G_np = rng.standard_normal(size=(D_pad,))
            G = torch.as_tensor(G_np, device=self.device, dtype=self.dtype)

            s_np = np.sqrt(rng.chisquare(df=D_pad, size=(D_pad,)))
            s = torch.as_tensor(s_np, device=self.device, dtype=self.dtype)
            S = s / (torch.linalg.norm(G) + 1e-12)

            P_np = rng.permutation(D_pad)
            P = torch.as_tensor(P_np, device=self.device, dtype=torch.long)

            B_list.append(B)
            G_list.append(G)
            S_list.append(S)
            P_list.append(P)

        self.fastfood_B_ = torch.stack(B_list, dim=0)
        self.fastfood_G_ = torch.stack(G_list, dim=0)
        self.fastfood_S_ = torch.stack(S_list, dim=0)
        self.fastfood_P_ = torch.stack(P_list, dim=0)

        b_np = rng.uniform(0.0, 2.0 * np.pi, size=(n_blocks * D_pad,))
        self.fastfood_b_ = torch.as_tensor(b_np[:m], device=self.device, dtype=self.dtype)

        Z = self._transform_fastfood(self.X_train_)
        self.Z_train_ = Z
        self.train_diag_ = (Z * Z).sum(dim=1)

    def _transform_fastfood(self, X: torch.Tensor) -> torch.Tensor:
        """
        Apply the Fastfood feature map to X.

        Uses unnormalized FWHT; the 1/sqrt(D_pad) factor is included in `scale`.
        Applies the transform S H G Pi H B reading right-to-left on x:
            x -> *B -> H -> Pi -> *G -> H -> *S -> *scale
        """
        Xp = self._pad_to_fastfood_dim(X)
        parts = []

        # scale = sqrt(2*gamma) / sqrt(D_pad), matching Omega_FF definition
        scale = float(np.sqrt(2.0 * float(self.gamma_used_))) / math.sqrt(self.fastfood_dim_pad_)

        for b in range(self.fastfood_num_blocks_):
            V = Xp * self.fastfood_B_[b]
            V = _fwht_2d(V, normalize=False)
            V = V[:, self.fastfood_P_[b]]
            V = V * self.fastfood_G_[b]
            V = _fwht_2d(V, normalize=False)
            V = V * self.fastfood_S_[b]
            V = scale * V
            parts.append(V)

        proj = torch.cat(parts, dim=1)[:, :int(self.m)]
        Z = float(np.sqrt(2.0 / int(self.m))) * torch.cos(proj + self.fastfood_b_)
        return Z

    # ---- RPCholesky ----

    def _build_rpcholesky_backend(self) -> None:
        """
        Randomly Pivoted Cholesky (RPCholesky) low-rank factorization.

        Constructs a rank-m factor L in R^{N x m} such that:
            K(X,X) = L L^T
        by iteratively selecting pivots with probability proportional to the
        current residual diagonal and computing the corresponding Cholesky factor
        coordinate recursively:

            l_j(x) = [ k(x, p_j) - sum_{s<j} l_s(x) l_s(p_j) ]
                      / sqrt( k(p_j, p_j) - sum_{s<j} l_s(p_j)^2 )

        where p_j is the j-th randomly selected pivot index.

        After m steps, Z_train_ = L is used in the same K = Z Z^T framework as
        all other backends.

        Pivot selection
        ---------------
        At step j the residual diagonal is:
            d_i = k(x_i, x_i) - sum_{s<j} l_s(x_i)^2  for all i
        Pivot p_j is drawn with probability proportional to max(d_i, 0).

        For the RBF kernel k(x,x) = 1, so d_i starts at 1 and decreases as
        each Cholesky coordinate is determined.

        Transform at test time
        ----------------------
        For a test point x, the approximation z(x) in R^m is:
            z_j(x) = [ k(x, p_j) - sum_{s<j} z_s(x) l_s(p_j) ]
                      / sqrt( k(p_j, p_j) - sum_{s<j} l_s(p_j)^2 )
        which reuses the pivot kernel values and the already-computed L columns.
        This is implemented in _transform_rpcholesky below.

        Complexity
        ----------
        Time   : O(N m d + N m^2)   [m rounds, each O(N d) kernel evals + O(N m) update]
        Memory : O(N m)

        Notes
        -----
        If the residual diagonal becomes numerically non-positive for all points
        before m pivots are selected (e.g., the rank of the kernel matrix is < m),
        the build stops early with fewer than m columns.
        """
        X = self.X_train_
        N = X.shape[0]
        m = min(int(self.m), N)
        gamma = float(self.gamma_used_)
        device = self.device
        dtype = self.dtype

        rng = np.random.default_rng(self.random_state)

        # Residual diagonal: starts at k(x_i, x_i) = 1 for RBF
        diag = torch.ones(N, device=device, dtype=dtype)

        L = torch.zeros(N, m, device=device, dtype=dtype)  # [N, m]

        # Pivot diagonal values k(p_j, p_j) - sum_{s<j} l_s(p_j)^2
        # (denominator for each column)
        pivot_diag_vals = torch.zeros(m, device=device, dtype=dtype)
        pivot_indices = torch.zeros(m, device=device, dtype=torch.long)

        actual_rank = 0
        for j in range(m):
            # Clamp to avoid negative probabilities from floating-point errors
            d_pos = diag.clamp_min(0.0)
            total = d_pos.sum().item()
            if total <= 1e-12:
                # Kernel matrix is numerically rank-deficient at this point
                break

            # Sample pivot proportional to residual diagonal
            probs = (d_pos / total).cpu().numpy()
            pj = int(rng.choice(N, p=probs))
            pivot_indices[j] = pj

            # Denominator: residual diagonal at the pivot
            denom = diag[pj].item()
            if denom <= 0.0:
                break
            denom_sqrt = math.sqrt(denom)
            pivot_diag_vals[j] = denom

            # Numerator: k(X, p_j) - L[:, :j] @ L[p_j, :j]
            k_col = _rbf_kernel_column(X, gamma, pj)   # [N], O(N d)
            if j > 0:
                k_col = k_col - L[:, :j] @ L[pj, :j]  # [N], O(N j)

            L[:, j] = k_col / denom_sqrt

            # Update residual diagonal: d_i -= l_j(x_i)^2
            diag = diag - L[:, j] ** 2
            actual_rank = j + 1

        # Trim to actual rank if early stopping occurred
        L = L[:, :actual_rank]
        pivot_indices = pivot_indices[:actual_rank]
        pivot_diag_vals = pivot_diag_vals[:actual_rank]

        self.Z_train_ = L
        self.train_diag_ = (L * L).sum(dim=1)
        self.rpc_pivots_ = pivot_indices
        self._rpc_pivot_diag_vals_ = pivot_diag_vals   # needed at test time
        self._rpc_actual_rank_ = actual_rank

        if self.verbose and actual_rank < m:
            print(f"RPCholesky: early stop at rank {actual_rank} (requested m={m})")

    def _transform_rpcholesky(self, X: torch.Tensor) -> torch.Tensor:
        """
        Apply the RPCholesky feature map to a batch of test points.

        Computes z(x) in R^{actual_rank} using the stored pivot indices and the
        incremental Cholesky formula:
            z_j(x) = [ k(x, p_j) - sum_{s<j} z_s(x) * L[p_j, s] ]
                      / sqrt( pivot_diag_vals[j] )

        This reuses L[p_j, :j] from the training factorization, so no additional
        storage beyond the existing L and pivot metadata is required.

        Parameters
        ----------
        X : [B, d] test features

        Returns
        -------
        Z_batch : [B, actual_rank]
        """
        actual_rank = self._rpc_actual_rank_
        pivot_diag_vals = self._rpc_pivot_diag_vals_   # [actual_rank]
        L = self.Z_train_                               # [N, actual_rank]
        gamma = float(self.gamma_used_)
        device = self.device
        dtype = self.dtype

        B = X.shape[0]
        Z_batch = torch.zeros(B, actual_rank, device=device, dtype=dtype)

        for j in range(actual_rank):
            pj = int(self.rpc_pivots_[j].item())
            denom_sqrt = math.sqrt(pivot_diag_vals[j].item())

            # k(X_batch, p_j): RBF kernel between each test point and pivot pj
            xpj = self.X_train_[pj]                            # [d]
            sq = ((X - xpj) ** 2).sum(dim=1)                  # [B]
            k_col = torch.exp(-gamma * sq)                     # [B]

            if j > 0:
                # Subtract already-computed z coordinates weighted by L[pj, :j]
                k_col = k_col - Z_batch[:, :j] @ L[pj, :j]   # [B]

            Z_batch[:, j] = k_col / denom_sqrt

        return Z_batch

    # ---- Generic approximation dispatcher ----

    def _build_approximation_backend(self) -> None:
        """
        Build the selected approximation backend and populate:
            self.Z_train_
            self.train_diag_
        """
        if self.approximation == "nystrom":
            self._build_nystrom_backend()
        elif self.approximation == "rff":
            self._build_rff_backend()
        elif self.approximation == "qmc_rff":
            self._build_qmc_rff_backend()
        elif self.approximation == "orf":
            self._build_orf_backend()
        elif self.approximation == "sorf":
            self._build_sorf_backend()
        elif self.approximation == "fastfood":
            self._build_fastfood_backend()
        elif self.approximation == "rpcholesky":
            self._build_rpcholesky_backend()
        else:
            raise RuntimeError(f"Unknown approximation backend: {self.approximation}")

    def _transform_approximation(self, X: torch.Tensor) -> torch.Tensor:
        """
        Transform a batch X into the currently selected explicit approximation space.
        """
        if self.approximation == "nystrom":
            return self._transform_nystrom(X)
        if self.approximation in ["rff", "qmc_rff", "orf"]:
            return self._transform_rff_like(X)
        if self.approximation == "sorf":
            return self._transform_sorf(X)
        if self.approximation == "fastfood":
            return self._transform_fastfood(X)
        if self.approximation == "rpcholesky":
            return self._transform_rpcholesky(X)
        raise RuntimeError(f"Unknown approximation backend: {self.approximation}")

    # -----------------------------------------------------------------
    # Backend-generic kernel ops
    # -----------------------------------------------------------------

    def _kernel_matvec(self, v: torch.Tensor) -> torch.Tensor:
        """
        Compute K @ v using the selected backend.

        Exact:
            O(N^2 d) for the initial matvec
        Approximate:
            O(N m) via Z (Z^T v)
        """
        if self.approximation == "exact":
            return _rbf_kernel_matvec(
                X=self.X_train_,
                gamma=float(self.gamma_used_),
                v=v,
                block_rows=self._matvec_block_rows,
            )

        return self.Z_train_ @ (self.Z_train_.t() @ v)

    def _get_cached_col(self, idx: int) -> torch.Tensor:
        """
        Cached access to K[:, idx] under the selected backend.

        Exact:
            recompute exact kernel column in O(N d)

        Approximate:
            use K[:, idx] = Z z_idx in O(N m)
        """
        if idx in self._col_cache:
            col = self._col_cache.pop(idx)
            self._col_cache[idx] = col
            return col

        if self.approximation == "exact":
            col = _rbf_kernel_column(self.X_train_, float(self.gamma_used_), int(idx))
        else:
            zk = self.Z_train_[idx]
            col = self.Z_train_ @ zk

        self._col_cache[idx] = col
        if len(self._col_cache) > self._max_cached_cols:
            self._col_cache.popitem(last=False)
        return col

    # -----------------------------------------------------------------
    # Finalization
    # -----------------------------------------------------------------

    def _compute_constant(self, K_beta_t: torch.Tensor) -> None:
        """const = (beta_t)^T K (beta_t)"""
        beta_t = self.beta_ * self.t_
        self.const_ = torch.dot(beta_t, K_beta_t)

    def _compute_epsilons(self) -> None:
        """Per-sample epsilon terms derived from the lp slack in the formulation."""
        eps = torch.zeros_like(self.beta_, device=self.device)
        beta_stable = torch.clamp(self.beta_, min=1e-12)

        idx_pos = (self.t_ == 1)
        idx_neg = (self.t_ == -1)

        eps[idx_pos] = torch.pow(beta_stable[idx_pos] / (self.c1 * self.p), 1.0 / (self.p - 1.0))
        eps[idx_neg] = torch.pow(beta_stable[idx_neg] / (self.c2 * self.p), 1.0 / (self.p - 1.0))

        self.epsilons_ = eps

    def _compute_radius_and_margin(self, K_beta_t: torch.Tensor) -> None:
        """
        Compute r^2 and rho^2 from support vectors and epsilon terms.

        Exact backend:
            K(x,x) = 1 for RBF

        Approximate backends:
            K_hat(x,x) = ||z(x)||^2
        """
        if self.approximation == "exact":
            K_diag = 1.0
        else:
            K_diag = self.train_diag_

        decision_vals = K_diag - 2.0 * K_beta_t + self.const_
        eps = self.epsilons_

        sv_pos_mask = (self.t_ == 1) & (self.beta_ > 1e-8)
        sv_neg_mask = (self.t_ == -1) & (self.beta_ > 1e-8)

        if not sv_pos_mask.any():
            self.r2_ = torch.tensor(1.0, device=self.device, dtype=self.dtype)
            self.rho2_ = torch.tensor(0.0, device=self.device, dtype=self.dtype)
            return

        vals_pos = decision_vals[sv_pos_mask] - eps[sv_pos_mask]

        if sv_neg_mask.any():
            vals_neg = decision_vals[sv_neg_mask] + eps[sv_neg_mask]
            r2_pos = vals_pos.mean()
            r2_neg = vals_neg.mean()
            self.r2_ = 0.5 * (r2_pos + r2_neg)
            self.rho2_ = 0.5 * (r2_neg - r2_pos)
        else:
            self.r2_ = vals_pos.mean()
            self.rho2_ = torch.tensor(0.0, device=self.device, dtype=self.dtype)

        if (not torch.isfinite(self.r2_)) or (self.r2_.item() < 0):
            all_pos = (self.t_ == 1)
            if all_pos.any():
                self.r2_ = torch.quantile(decision_vals[all_pos], 0.9)
            else:
                self.r2_ = torch.tensor(1.0, device=self.device, dtype=self.dtype)
            self.rho2_ = torch.tensor(0.0, device=self.device, dtype=self.dtype)

    def _finalize(self) -> None:
        """Finalize after optimization: compute constant, epsilons, and boundaries."""
        if self.beta_ is None or self.cached_K_beta_t_ is None:
            return
        self._compute_constant(self.cached_K_beta_t_)
        self._compute_epsilons()
        self._compute_radius_and_margin(self.cached_K_beta_t_)

    # -----------------------------------------------------------------
    # Main optimization
    # -----------------------------------------------------------------

    @torch.no_grad()
    def update_beta_fw(
        self,
        X_tensor: torch.Tensor,
        y_tensor: torch.Tensor,
        d_factor: float = 1.0,
        reset_beta: bool = False,
        force_full_kernel_for_memory: bool = False,
    ) -> None:
        """
        Update the dual variables beta using Frank-Wolfe.

        Parameters
        ----------
        X_tensor : [N, d] feature tensor
        y_tensor : [N] label tensor in {+1, -1}
        d_factor : float, scaling factor for auto gamma
        reset_beta : bool, whether to reset dual variables
        force_full_kernel_for_memory : bool
            Exact backend only. If True, build the full K[N,N] matrix once
            to measure its peak RAM, then discard it and proceed matrix-free.
            The measured peak is stored in self.peak_memory_bytes_.
            Has no effect for approximate backends (they always build Z[N,m]).

        Profiling output (set on self after this call)
        -----------------------------------------------
        self.build_time_sec_    : wall-clock time for backend construction
        self.fw_iter_time_sec_  : average wall-clock time per FW iteration
        self.peak_memory_bytes_ : peak RAM in bytes during backend construction
            - exact + force_full_kernel_for_memory=True  -> peak of K[N,N] build
            - exact + force_full_kernel_for_memory=False -> peak of blocked matvec
            - approximate -> peak of Z[N,m] build
        """
        import time

        self.cached_K_beta_t_ = None
        self._col_cache = OrderedDict()
        self._clear_approximation_caches()

        X = X_tensor.to(self.device).to(self.dtype)
        y = y_tensor.to(self.device)

        self._ensure_beta_initialized(y, reset_beta=reset_beta)
        self.X_train_ = X

        # Resolve gamma
        if isinstance(self.gamma, (int, float)):
            self.gamma_used_ = float(self.gamma)
            self.is_gamma_resolved_ = True
        elif self.gamma == "auto":
            self.gamma_used_ = self._resolve_gamma_auto(X, d_factor)
            self.is_gamma_resolved_ = True
        elif self.gamma == "auto_once":
            if (not self.is_gamma_resolved_) or (self.gamma_used_ is None):
                self.gamma_used_ = self._resolve_gamma_auto(X, d_factor)
                self.is_gamma_resolved_ = True

        if self.gamma_used_ is None:
            raise RuntimeError("gamma_used_ was not resolved; please check gamma settings.")

        # -------------------------------------------------------------------
        # Build backend and measure time + memory
        # -------------------------------------------------------------------
        if self.approximation == "exact":
            N = X.shape[0]
            elem = X.element_size()

            if force_full_kernel_for_memory:
                # Analytical full-kernel memory, not tracemalloc.
                # Timing still measures the explicit construction time.
                t0 = time.perf_counter()
                K_full = _build_full_rbf_kernel(X, float(self.gamma_used_))
                self.build_time_sec_ = time.perf_counter() - t0
                self.peak_memory_bytes_ = int(K_full.numel() * K_full.element_size())
                del K_full
            else:
                # Matrix-free exact mode: stored memory is just the feature matrix.
                # Temporary blocked matvec memory is accounted below analytically.
                self.build_time_sec_ = 0.0
                self.peak_memory_bytes_ = int(X.numel() * elem)
        else:
            # Approximate backend: build Z[N,m] and report stored tensor memory.
            # This is more reliable for PyTorch tensors than tracemalloc.
            t0 = time.perf_counter()
            self._build_approximation_backend()
            self.build_time_sec_ = time.perf_counter() - t0
            self.peak_memory_bytes_ = self._stored_backend_memory_bytes()

        # Indices for FW linear minimization oracle
        pos_indices = (y == 1).nonzero(as_tuple=True)[0]
        neg_indices = (y == -1).nonzero(as_tuple=True)[0]
        if pos_indices.numel() == 0 or neg_indices.numel() == 0:
            raise ValueError("Training data must contain both positive (+1) and negative (-1) samples.")

        # Initial K_beta_t = K @ (beta_t)
        beta_t = self.beta_ * self.t_

        if self.approximation == "exact" and not force_full_kernel_for_memory:
            # Matrix-free initial exact matvec. We count this as exact "build"/initialization time.
            t0 = time.perf_counter()
            K_beta_t = _rbf_kernel_matvec(
                X=self.X_train_,
                gamma=float(self.gamma_used_),
                v=beta_t,
                block_rows=self._matvec_block_rows,
            )
            self.build_time_sec_ = time.perf_counter() - t0

            # Analytical temporary memory for one blocked kernel block K_b plus stored X.
            B = min(self._matvec_block_rows, X.shape[0])
            temp_block_bytes = int(B * X.shape[0] * X.element_size())
            stored_x_bytes = int(X.numel() * X.element_size())
            self.peak_memory_bytes_ = stored_x_bytes + temp_block_bytes
        else:
            K_beta_t = self._kernel_matvec(beta_t)

        self.cached_K_beta_t_ = K_beta_t

        nu1 = (self.nu + 1.0) / 2.0
        nu2 = (self.nu - 1.0) / 2.0

        # -------------------------------------------------------------------
        # Frank-Wolfe loop
        # -------------------------------------------------------------------
        iter_times = []
        for itr in range(1, self.max_fw_iter + 1):
            t_iter = time.perf_counter()

            grad = 2.0 * (K_beta_t * self.t_) + self._grad_lp(self.beta_)

            k_pos = pos_indices[torch.argmin(grad[pos_indices])]
            k_neg = neg_indices[torch.argmin(grad[neg_indices])]

            y_vec = torch.zeros_like(self.beta_)
            y_vec[k_pos] = nu1
            y_vec[k_neg] = nu2

            if self.tol is not None and self.tol > 0:
                gap = torch.dot((self.beta_ - y_vec), grad)
                if gap <= self.tol:
                    iter_times.append(time.perf_counter() - t_iter)
                    break

            step = 2.0 / (itr + 2.0)

            self.beta_ = (1.0 - step) * self.beta_ + step * y_vec

            y_t_nonzero_pos = nu1
            y_t_nonzero_neg = -nu2
            beta_t = (1.0 - step) * beta_t
            beta_t[k_pos] += step * y_t_nonzero_pos
            beta_t[k_neg] += step * y_t_nonzero_neg

            col_pos = self._get_cached_col(int(k_pos))
            col_neg = self._get_cached_col(int(k_neg))
            K_y_t = y_t_nonzero_pos * col_pos + y_t_nonzero_neg * col_neg
            K_beta_t = (1.0 - step) * K_beta_t + step * K_y_t

            iter_times.append(time.perf_counter() - t_iter)

        self.fw_iter_time_sec_ = float(np.mean(iter_times)) if iter_times else 0.0
        self.cached_K_beta_t_ = K_beta_t
        self._finalize()

    # -----------------------------------------------------------------
    # Scoring / prediction
    # -----------------------------------------------------------------

    def decision_function_torch(self, X_features_tensor_batch: torch.Tensor) -> torch.Tensor:
        """
        Compute the SVDD score for a batch of features.
        Lower values indicate more normal samples.
        """
        if self.beta_ is None or self.const_ is None or self.gamma_used_ is None:
            return torch.zeros(X_features_tensor_batch.shape[0], device=self.device, dtype=self.dtype)

        X_batch = X_features_tensor_batch.to(self.device, self.dtype)
        beta_t = self.beta_ * self.t_

        if self.approximation == "exact":
            if self.X_train_ is None:
                return torch.zeros(X_batch.shape[0], device=self.device, dtype=self.dtype)

            K_cross = compute_rbf_kernel(X_batch, float(self.gamma_used_), self.X_train_)
            K_diag = torch.ones(X_batch.shape[0], device=self.device, dtype=self.dtype)
            return K_diag - 2.0 * (K_cross @ beta_t) + self.const_

        # Approximate backend: K_hat(x,x)=||z(x)||^2 and K_hat(x,X) = z(x)^T (Z^T Z)
        Z_batch = self._transform_approximation(X_batch)
        beta_proj = self.Z_train_.t() @ beta_t
        K_diag = (Z_batch * Z_batch).sum(dim=1)
        return K_diag - 2.0 * (Z_batch @ beta_proj) + self.const_

    def decision_function_np(self, X_features_np_batch: np.ndarray) -> np.ndarray:
        """NumPy wrapper for decision_function_torch."""
        if self.beta_ is None:
            return np.zeros(X_features_np_batch.shape[0])
        X_tensor = torch.as_tensor(X_features_np_batch, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            scores = self.decision_function_torch(X_tensor)
        return scores.detach().cpu().numpy()

    def predict_np(self, X_features_np: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """
        Predict labels in {+1, -1} by thresholding the score.
        If threshold is None, uses r^2.
        """
        if self.r2_ is None:
            return -np.ones(X_features_np.shape[0], dtype=np.int64)

        r2_val = self.r2_.item() if isinstance(self.r2_, torch.Tensor) else float(self.r2_)
        thr = r2_val if threshold is None else float(threshold)
        return np.where(self.decision_function_np(X_features_np) <= thr, 1, -1)

    def score_np(self, X_features_np: np.ndarray, y_np: np.ndarray, threshold: Optional[float] = None) -> float:
        """Balanced classification accuracy under a chosen threshold."""
        if self.r2_ is None:
            return 0.0
        return balanced_accuracy_score(y_np, self.predict_np(X_features_np, threshold))

    def roc_auc_np(self, X_features_np: np.ndarray, y_np: np.ndarray) -> float:
        """
        ROC-AUC computed from scores.

        Decision function: lower is more normal, so we negate for ROC-AUC so that
        larger values correspond to +1 (normal).
        """
        if len(np.unique(y_np)) < 2:
            return 0.5
        scores = self.decision_function_np(X_features_np)
        return roc_auc_score(y_np, -scores)

    # -----------------------------------------------------------------
    # Profiling summary
    # -----------------------------------------------------------------

    def profiling_summary(self) -> dict:
        """
        Return a dict summarising the last call's profiling data.

        Keys
        ----
        approximation       : str
        m                   : int or None
        build_time_sec      : float
        fw_iter_time_sec    : float  (average per iteration)
        peak_memory_bytes   : int
        peak_memory_mb      : float
        """
        return {
            "approximation":     self.approximation,
            "m":                 self.m,
            "build_time_sec":    self.build_time_sec_,
            "fw_iter_time_sec":  self.fw_iter_time_sec_,
            "peak_memory_bytes": self.peak_memory_bytes_,
            "peak_memory_mb":    self.peak_memory_bytes_ / (1024 ** 2),
        }