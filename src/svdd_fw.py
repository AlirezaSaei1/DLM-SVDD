"""
Large-Margin ℓp-SVDD (Frank–Wolfe) for novelty / anomaly detection.

This implementation solves the dual of the large-margin ℓp-SVDD objective using
a Frank–Wolfe (conditional gradient) algorithm.

Key characteristics
-------------------
- RBF kernel with configurable gamma.
- Practical gamma heuristics ("auto" / "auto_once") based on the *median*
  pairwise squared distance (robust to outliers).
- Optional subsampling for the gamma heuristic to reduce cost on large N.
- Optional warm-start of the dual variables (β) between successive calls.
- **No full kernel matrix storage**: avoids allocating K[N,N].
- **No torch.cdist**: uses a matmul/norm identity for distances (more efficient).
- **Batched decision_function_torch**: the cross-kernel K[N_query, N_train] is
  never materialised in full — query points are processed in fixed-size chunks
  to prevent OOM on large test sets (e.g. ImageNet-LT with 50k test images).

Label convention
----------------
Binary labels in {+1, -1}:
  +1 : normal (inlier)
  -1 : anomaly (outlier)

The decision function returns a squared-distance-like score where *lower is more normal*.

Author: Alireza Dastmalchi Saei
"""

from __future__ import annotations

from typing import Optional
from collections import OrderedDict

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


# ---------------------------------------------------------------------
# Efficient RBF helpers (no torch.cdist)
# ---------------------------------------------------------------------

def _pairwise_sq_dists_mm(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    Pairwise squared Euclidean distances via the identity:
        ||x - y||² = ||x||² + ||y||² - 2 xᵀy

    Returns: [N, M] tensor.
    """
    x2 = (X * X).sum(dim=1, keepdim=True)      # [N, 1]
    y2 = (Y * Y).sum(dim=1, keepdim=True).t()  # [1, M]
    sq = x2 + y2 - 2.0 * (X @ Y.t())
    return sq.clamp_min_(0.0)  # guard against tiny fp negatives


def compute_rbf_kernel(X: torch.Tensor, gamma: float, Y: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    RBF (Gaussian) kernel matrix K(X, Y) without torch.cdist.

    Parameters
    ----------
    X : [N, D]
    Y : [M, D] or None → Y = X
    gamma : float

    Returns
    -------
    K : [N, M]  (or [N, N] if Y is None)
    """
    if Y is None:
        Y = X
    return torch.exp(-gamma * _pairwise_sq_dists_mm(X, Y))


def _rbf_kernel_column(X: torch.Tensor, gamma: float, k: int) -> torch.Tensor:
    """k-th column of K(X, X) in O(ND) — no full K allocation."""
    sq = ((X - X[k]) ** 2).sum(dim=1)  # [N]
    return torch.exp(-gamma * sq)


@torch.no_grad()
def _rbf_kernel_matvec(
    X: torch.Tensor,
    gamma: float,
    v: torch.Tensor,
    block_rows: int = 1024,
) -> torch.Tensor:
    """
    Compute K(X, X) @ v without forming K, using row-blocking.

    Complexity: O(N² D) time, O(block_rows × N) peak memory.
    Called once per update_beta_fw; maintained incrementally thereafter.
    """
    N = X.shape[0]
    out = torch.empty(N, device=X.device, dtype=X.dtype)
    for i in range(0, N, block_rows):
        xb = X[i : i + block_rows]
        Kb = torch.exp(-gamma * _pairwise_sq_dists_mm(xb, X))  # [B, N]
        out[i : i + block_rows] = Kb @ v
    return out


# ---------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------

class LargeMarginLpSVDD_FW:
    """
    Large-Margin ℓp-SVDD optimized with Frank–Wolfe (conditional gradient).

    Efficiency notes
    ----------------
    - Full K[N, N] is never stored.
    - K @ (β⊙t) is computed once via a blocked matvec, then updated
      incrementally using only two kernel columns per FW iteration.
    - decision_function_torch chunks query points so K[chunk, N_train]
      is never materialised in full — prevents OOM on large test sets.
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
        # Chunk size for batched scoring — trades speed for memory safety.
        # Peak allocation per chunk: score_batch_size × N_train × bytes_per_element.
        # For ImageNet-LT (N_train ≈ 92k) in float64: 512 × 92k × 8 ≈ 376 MB.
        # Reduce if OOM occurs during scoring.
        score_batch_size: int = 512,
    ):
        if not (gamma in ["auto", "auto_once"] or isinstance(gamma, (int, float))):
            raise ValueError("gamma must be 'auto', 'auto_once', or a numeric value.")
        if float(nu) < 1.0:
            raise ValueError("nu must be >= 1 for feasibility.")
        if float(p) <= 1.0:
            raise ValueError("This implementation requires p > 1.")

        self.device = torch.device(device)
        self.dtype = dtype

        self.gamma = gamma
        self.gamma_max = 10.0 if gamma_max is None else float(gamma_max)
        self.gamma_subsample = gamma_subsample
        self.score_batch_size = int(score_batch_size)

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

        self.cached_K_beta_t_: Optional[torch.Tensor] = None

        # Internal efficiency knobs — not exposed to preserve call-compatibility
        self._matvec_block_rows: int = 1024
        self._max_cached_cols: int = 256
        self._col_cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    # ------------------------------------------------------------------
    # Dual initialisation
    # ------------------------------------------------------------------

    def _initialize_dual(self, y: torch.Tensor) -> None:
        """Initialize β and derived constants from labels y ∈ {+1, −1}."""
        pos_mask = (y == 1)
        neg_mask = (y == -1)
        self.n1 = int(pos_mask.sum().item())
        self.n2 = int(neg_mask.sum().item())

        if self.n1 == 0 or self.n2 == 0:
            raise ValueError(
                "Training data must contain both positive (+1) and negative (-1) samples."
            )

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

        # Set c1/c2 from counts if not provided by caller
        if self.c1 is None:
            self.c1 = self.dc1 / (self.n1 + 1e-12)
        if self.c2 is None:
            self.c2 = self.dc2 / (self.n2 + 1e-12)

        # Pre-compute ℓq regularizer constants (q = p / (p − 1))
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
        Ensure β is available and feasible.

        Full reset when: reset_beta=True, no existing β/t, size mismatch,
        or label vector changed.  Otherwise warm-starts by clamping β ≥ 0
        and renormalising class-wise sums to their required values.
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

        # Warm-start: enforce feasibility constraints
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

    # ------------------------------------------------------------------
    # Gradient and gamma
    # ------------------------------------------------------------------

    def _grad_lp(self, beta: torch.Tensor) -> torch.Tensor:
        """
        Gradient of the ℓq regularization term in the dual objective.

        Uses torch.where for a single-pass, single-allocation computation
        instead of allocating zeros then filling two boolean-masked regions.
        """
        safe     = beta.clamp(min=1e-12)
        pow_term = (2.0 * safe).pow(self.q_ - 1.0)
        scale    = self.q_ * 2.0 * pow_term
        grad_pos = self.c1_bar_ * scale
        grad_neg = self.c2_bar_ * scale
        return torch.where(self.t_ == 1, grad_pos, grad_neg)

    def _resolve_gamma_auto(self, X: torch.Tensor, d_factor: float = 1.0) -> float:
        """
        Gamma heuristic: d_factor / median_{i<j} ||x_i − x_j||²

        Uses optional subsampling (gamma_subsample) to bound cost on large N.
        """
        N = X.shape[0]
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
        if self.gamma_max is not None:
            gamma_val = min(gamma_val, self.gamma_max)

        if self.verbose:
            print(f"Auto gamma resolved: {gamma_val:.3e} (median sq dist: {med_sq_dist:.3e})")

        return gamma_val

    # ------------------------------------------------------------------
    # Post-optimisation quantities
    # ------------------------------------------------------------------

    def _compute_constant(self, beta_t: torch.Tensor, K_beta_t: torch.Tensor) -> None:
        """
        const = (β⊙t)ᵀ K (β⊙t).

        Accepts beta_t explicitly to avoid recomputing self.beta_ * self.t_
        when it is already available at the call site.
        """
        self.const_ = torch.dot(beta_t, K_beta_t)

    def _compute_epsilons(self) -> None:
        """
        Per-sample slack terms ε from the ℓp penalty in the primal.

        Uses torch.where for a single-pass, single-allocation computation.
        """
        beta_stable = self.beta_.clamp(min=1e-12)
        exp = 1.0 / (self.p - 1.0)
        eps_pos = torch.pow(beta_stable / (self.c1 * self.p), exp)
        eps_neg = torch.pow(beta_stable / (self.c2 * self.p), exp)
        self.epsilons_ = torch.where(self.t_ == 1, eps_pos, eps_neg)

    def _compute_radius_and_margin(self, K_beta_t: torch.Tensor) -> None:
        """
        Compute r² and ρ² from active support vectors and slack terms ε.

        For the RBF kernel K(x, x) = 1, so the decision value for a
        training point x_k is:
            d(x_k)² = 1 − 2·(K_beta_t)_k + const

        r² and ρ² are estimated as the mean over active support vectors
        (β_k > 1e-8) from the positive and negative classes respectively.
        """
        decision_vals = 1.0 - 2.0 * K_beta_t + self.const_
        eps = self.epsilons_

        sv_pos_mask = (self.t_ == 1)  & (self.beta_ > 1e-8)
        sv_neg_mask = (self.t_ == -1) & (self.beta_ > 1e-8)

        if not sv_pos_mask.any():
            self.r2_   = torch.tensor(1.0, device=self.device, dtype=self.dtype)
            self.rho2_ = torch.tensor(0.0, device=self.device, dtype=self.dtype)
            return

        vals_pos = decision_vals[sv_pos_mask] - eps[sv_pos_mask]

        if sv_neg_mask.any():
            vals_neg   = decision_vals[sv_neg_mask] + eps[sv_neg_mask]
            r2_pos     = vals_pos.mean()
            r2_neg     = vals_neg.mean()
            self.r2_   = 0.5 * (r2_pos + r2_neg)
            self.rho2_ = 0.5 * (r2_neg - r2_pos)
        else:
            self.r2_   = vals_pos.mean()
            self.rho2_ = torch.tensor(0.0, device=self.device, dtype=self.dtype)

        # Safety fallback for numerical issues
        if (not torch.isfinite(self.r2_)) or (self.r2_.item() < 0):
            all_pos = (self.t_ == 1)
            self.r2_   = (
                torch.quantile(decision_vals[all_pos], 0.9)
                if all_pos.any()
                else torch.tensor(1.0, device=self.device, dtype=self.dtype)
            )
            self.rho2_ = torch.tensor(0.0, device=self.device, dtype=self.dtype)

    def _finalize(self, beta_t: torch.Tensor, K_beta_t: torch.Tensor) -> None:
        """
        Compute post-optimisation quantities: const, ε, r², ρ².

        Takes beta_t and K_beta_t explicitly so they are not recomputed and
        so the caller can guarantee they are consistent with self.beta_.
        Raises explicitly if either is missing rather than silently no-oping.
        """
        if self.beta_ is None:
            raise RuntimeError("_finalize called before beta_ was set.")
        if K_beta_t is None:
            raise RuntimeError(
                "_finalize called with K_beta_t=None. "
                "The FW loop may have exited before producing a valid solution."
            )
        self._compute_constant(beta_t, K_beta_t)
        self._compute_epsilons()
        self._compute_radius_and_margin(K_beta_t)

    # ------------------------------------------------------------------
    # Kernel column cache
    # ------------------------------------------------------------------

    def _get_cached_col(self, idx: int) -> torch.Tensor:
        """LRU-cached kernel column K[:, idx] — O(ND) on a cache miss."""
        if idx in self._col_cache:
            col = self._col_cache.pop(idx)
            self._col_cache[idx] = col  # promote to most-recently-used end
            return col

        col = _rbf_kernel_column(self.X_train_, float(self.gamma_used_), idx)
        self._col_cache[idx] = col
        if len(self._col_cache) > self._max_cached_cols:
            self._col_cache.popitem(last=False)  # evict least-recently-used
        return col

    # ------------------------------------------------------------------
    # Frank–Wolfe update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_beta_fw(
        self,
        X_tensor: torch.Tensor,
        y_tensor: torch.Tensor,
        d_factor: float = 1.0,
        reset_beta: bool = False,
    ) -> None:
        """
        Update dual variables β via Frank–Wolfe.

        - K[N, N] is never stored.
        - Initial K @ (β⊙t) is computed once via a blocked matvec.
        - Each FW step updates K @ (β⊙t) using exactly two kernel columns.
        - beta_t is tracked locally and passed to _finalize to avoid a
          redundant self.beta_ * self.t_ recomputation.
        """
        # Invalidate caches from any previous call
        self.cached_K_beta_t_ = None
        self._col_cache = OrderedDict()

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
            raise RuntimeError("gamma_used_ was not resolved; check gamma settings.")

        pos_indices = (y == 1).nonzero(as_tuple=True)[0]
        neg_indices = (y == -1).nonzero(as_tuple=True)[0]
        if pos_indices.numel() == 0 or neg_indices.numel() == 0:
            raise ValueError(
                "Training data must contain both positive (+1) and negative (-1) samples."
            )

        # Compute initial K @ (β⊙t) once — no K stored
        beta_t   = self.beta_ * self.t_
        K_beta_t = _rbf_kernel_matvec(
            X=self.X_train_,
            gamma=float(self.gamma_used_),
            v=beta_t,
            block_rows=self._matvec_block_rows,
        )

        nu1 = (self.nu + 1.0) / 2.0
        nu2 = (self.nu - 1.0) / 2.0

        for itr in range(1, self.max_fw_iter + 1):
            grad  = 2.0 * (K_beta_t * self.t_) + self._grad_lp(self.beta_)

            k_pos = pos_indices[torch.argmin(grad[pos_indices])]
            k_neg = neg_indices[torch.argmin(grad[neg_indices])]

            # FW vertex: all weight on one positive and one negative atom
            y_vec = torch.zeros_like(self.beta_)
            y_vec[k_pos] = nu1
            y_vec[k_neg] = nu2

            if self.tol is not None and self.tol > 0:
                if torch.dot(self.beta_ - y_vec, grad) <= self.tol:
                    break

            step = 2.0 / (itr + 2.0)

            # β update
            self.beta_ = (1.0 - step) * self.beta_ + step * y_vec

            # β⊙t update — y_vec⊙t has only two nonzeros
            beta_t        = (1.0 - step) * beta_t
            beta_t[k_pos] += step * nu1    # t[k_pos] = +1
            beta_t[k_neg] += step * (-nu2) # t[k_neg] = -1

            # Incremental K @ (β⊙t) update — two columns only
            col_pos  = self._get_cached_col(int(k_pos))
            col_neg  = self._get_cached_col(int(k_neg))
            K_y_t    = nu1 * col_pos + (-nu2) * col_neg
            K_beta_t = (1.0 - step) * K_beta_t + step * K_y_t

        # Store final K_beta_t, then compute all post-optimisation quantities.
        # beta_t is passed explicitly to avoid recomputing self.beta_ * self.t_.
        self.cached_K_beta_t_ = K_beta_t
        self._finalize(beta_t, K_beta_t)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def decision_function_torch(self, X_features_tensor_batch: torch.Tensor) -> torch.Tensor:
        """
        SVDD anomaly score for a batch of feature vectors.
        Lower score → more normal.

        Query points are processed in chunks of `score_batch_size` rows so
        the cross-kernel K[chunk, N_train] is never materialised in full,
        preventing OOM on large test sets.

        Peak GPU allocation per chunk (float64, N_train ≈ 92k):
            512 × 92 000 × 8 bytes ≈ 376 MB
        Reduce score_batch_size if OOM still occurs during scoring.

        For RBF: K(x, x) = 1, so the self-kernel diagonal is a constant 1.
        """
        if (
            self.beta_ is None
            or self.X_train_ is None
            or self.const_ is None
            or self.gamma_used_ is None
        ):
            return torch.zeros(
                X_features_tensor_batch.shape[0], device=self.device, dtype=self.dtype
            )

        X_query = X_features_tensor_batch.to(self.device, self.dtype)
        beta_t  = self.beta_ * self.t_
        gamma   = float(self.gamma_used_)
        const   = self.const_
        bsz     = self.score_batch_size

        N_query = X_query.shape[0]
        scores  = torch.empty(N_query, device=self.device, dtype=self.dtype)

        for start in range(0, N_query, bsz):
            end     = min(start + bsz, N_query)
            chunk   = X_query[start:end]                               # [B, D]
            K_chunk = compute_rbf_kernel(chunk, gamma, self.X_train_)  # [B, N_train]
            # K(x, x) = 1 for RBF so the diagonal term is 1 for every query row
            scores[start:end] = 1.0 - 2.0 * (K_chunk @ beta_t) + const

        return scores

    @torch.no_grad()
    def decision_function_np(self, X_features_np_batch: np.ndarray) -> np.ndarray:
        """NumPy wrapper for decision_function_torch. Uses self.dtype throughout."""
        if self.beta_ is None:
            return np.zeros(X_features_np_batch.shape[0])
        X_tensor = torch.as_tensor(X_features_np_batch, dtype=self.dtype, device=self.device)
        return self.decision_function_torch(X_tensor).cpu().numpy()

    def predict_np(self, X_features_np: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """
        Predict labels in {+1, −1} by thresholding the anomaly score.
        Defaults to r² as the threshold when none is provided.
        """
        if self.r2_ is None:
            return -np.ones(X_features_np.shape[0], dtype=np.int64)
        thr = (
            (self.r2_.item() if isinstance(self.r2_, torch.Tensor) else float(self.r2_))
            if threshold is None
            else float(threshold)
        )
        return np.where(self.decision_function_np(X_features_np) <= thr, 1, -1)

    def score_np(
        self,
        X_features_np: np.ndarray,
        y_np: np.ndarray,
        threshold: Optional[float] = None,
    ) -> float:
        """Balanced accuracy under a chosen threshold."""
        if self.r2_ is None:
            return 0.0
        return balanced_accuracy_score(y_np, self.predict_np(X_features_np, threshold))

    def roc_auc_np(self, X_features_np: np.ndarray, y_np: np.ndarray) -> float:
        """
        ROC-AUC score.
        Scores are negated so larger values correspond to the normal class (+1).
        """
        if len(np.unique(y_np)) < 2:
            return 0.5
        return roc_auc_score(y_np, -self.decision_function_np(X_features_np))