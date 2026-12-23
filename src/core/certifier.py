"""
certifier.py: deterministic l2 robustness certificates for DLM-SVDD, the
large-margin lp-SVDD detector with a Lipschitz-constrained CNN encoder.

Core detector
-------------
For z = phi_omega(x), a = beta * t, and an RBF kernel,

    f(z) = ||Phi(z) - C||_H^2
         = 1 - 2 k(z)^T a + a^T K a,

with the threshold rule normal iff f(z) <= tau.  The radial score

    g_tau(z) = sqrt(tau) - ||Phi(z) - C||_H

is the exact signed distance, in the RKHS, to the learned threshold sphere.
The boundary is the learned RKHS sphere, not necessarily the true support
boundary in pixel space.

Three simultaneously sound feature-space certificate routes are provided and
the largest certified radius is used per sample:

1. Metric/RKHS route:

       |sqrt(f(z')) - sqrt(f(z))|
         <= sqrt(2 (1 - exp(-gamma ||z'-z||^2))).

   For m = |sqrt(f(z)) - sqrt(tau)|, the closed-form radius is

       r_met = sqrt(-log(1 - m^2/2) / gamma),

   with an additional unreachable-boundary refinement from the certified
   Euclidean feature diameter of the SafeL2Norm encoder.

2. Spherical-cap route: exact RBF features have RKHS norm one, so the
   reachable set is contained in a spherical cap rather than an arbitrary
   RKHS ball.  The angular margin to the threshold sphere yields a radius
   that is pointwise no looser than the metric route.

3. Local RBF-gradient route:

       ||grad f(z)|| <= 2 sum_i |a_i| g(||z-z_i||),
       g(r) = 2 gamma r exp(-gamma r^2).

   The supremum of g over each support-vector reachable interval yields a
   nondecreasing local upper bound L_loc(z, delta).  The certified radius is
   the largest delta satisfying

       L_loc(z, delta) * delta < |f(z) - tau|.

   The scalar L_glob is a closed-form certified upper bound, not generally
   the exact Lipschitz constant of the full score.

Input-space composition
-----------------------
The pre-normalisation network has a sound compositional upper bound L_pre,
formed from exact per-layer operator norms.  This product need not equal the
exact end-to-end Lipschitz constant.  The terminal map

    SafeL2Norm(u) = u / max(||u||, tau_sn)

is globally 1/tau_sn-Lipschitz and, on perturbation balls that stay away
from the origin, admits the tighter Dunkl--Williams factor

    min(1/tau_sn, 2/(2||u(x)|| - L_pre*eps)).

Input radii are obtained by bisection on the monotone quantity
L_phi(x,eps)*eps.

Certified metrics
-----------------
Per-input score intervals are the intersection of the metric, spherical-cap,
and local-gradient routes.  A normal/anomaly pair is certified at radius eps
when

    lo_f(anomaly) > hi_f(normal).

This yields an O(n log n) interval certified AUROC lower bound that is no
looser than the corresponding global-scalar shift baseline.

Solver/recovery conventions
---------------------------
The fixed-feature model is the large-margin lp-SVDD primal of Eq. (4) of the
large-margin lp-SVDD paper (Pattern Recognition, 2024).  For q=p/(p-1),
Eq. (8) of that paper gives the class-wise dual slack regularizer

    A_i * sum beta_i^q,
    A_i = (1 - 1/p) * (c_i p)^(-1/(p-1)).

The implementation uses the compact (2 beta)^q representation with the
coefficient A_i / 2^q, so that the implemented objective is algebraically
identical to Eq. (8) and therefore to the Eq. (4) primal.  The corresponding
KKT slack map is Eq. (6):

    eps_i = (beta_i / (c_i p))^(1/(p-1)).

The option fenchel_slack_fix=True selects an alternative compact scaling that
corresponds to effective primal slack penalties c_i/2; the default follows
Eq. (4).

The constrained primal recovery is solved exactly up to one-dimensional
bisection tolerance under the original constraints r^2>=0 and rho^2>=0.  In
boundary variables this is bA>=|bN|.  A useful three-way geometric rejection
band additionally requires bN>=0; margin-band APIs enforce that separate
condition and raise explicitly when it fails.

Frank-Wolfe
-----------
- fixed: the standard 2/(t+2) step rule;
- line_search: exact for p=2 and a convex one-dimensional search otherwise;
- pairwise: a sequential two-block pairwise variant.

The final Frank-Wolfe gap is recomputed after the last update.
refit_converged() additionally synchronizes K(beta*t) and
const = (beta*t)^T K (beta*t) by a fresh blocked matvec, so the saved,
deployed, and certified score functions are identical.

Backbone accounting
-------------------
- exact operator norms for circular stride-1 convolutions via FFT;
- PixelUnshuffle isometry;
- MaxMin/GroupSort-2 nonexpansive activation;
- exact spectral norm for dense layers;
- optional Cayley/Bjorck layers to reduce directional contraction;
- SafeL2Norm guarantees all features lie in the unit ball.

Running this file directly executes the module self-tests.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

SQRT2 = math.sqrt(2.0)
__version__ = "6.3"


# =====================================================================
# RBF helpers
# =====================================================================

def _pairwise_sq_dists_mm(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    x2 = (X * X).sum(dim=1, keepdim=True)
    y2 = (Y * Y).sum(dim=1, keepdim=True).t()
    sq = x2 + y2 - 2.0 * (X @ Y.t())
    return sq.clamp_min_(0.0)


def compute_rbf_kernel(X: torch.Tensor, gamma: float, Y: Optional[torch.Tensor] = None) -> torch.Tensor:
    if Y is None:
        Y = X
    return torch.exp(-gamma * _pairwise_sq_dists_mm(X, Y))


def _rbf_kernel_column(X: torch.Tensor, gamma: float, k: int) -> torch.Tensor:
    sq = ((X - X[k]) ** 2).sum(dim=1)
    return torch.exp(-gamma * sq)


@torch.no_grad()
def _rbf_kernel_matvec(X: torch.Tensor, gamma: float, v: torch.Tensor, block_rows: int = 1024) -> torch.Tensor:
    N = X.shape[0]
    out = torch.empty(N, device=X.device, dtype=X.dtype)
    for i in range(0, N, block_rows):
        xb = X[i: i + block_rows]
        Kb = torch.exp(-gamma * _pairwise_sq_dists_mm(xb, X))
        out[i: i + block_rows] = Kb @ v
    return out


# =====================================================================
# Large-margin lp-SVDD solver (Frank-Wolfe)
# =====================================================================

class LargeMarginLpSVDD_FW:
    """Large-margin lp-SVDD optimised with Frank-Wolfe."""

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
        score_batch_size: int = 512,
        fenchel_slack_fix: bool = False,
        step_rule: str = "line_search",
    ):
        if step_rule not in ("line_search", "fixed", "pairwise"):
            raise ValueError('step_rule must be "line_search", "fixed", '
                             'or "pairwise".')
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
        self.c1, self.c2 = c1, c2
        self.dc1, self.dc2 = float(dc1), float(dc2)
        self.max_fw_iter = int(max_fw_iter)
        self.tol = tol
        self.verbose = verbose

        self.beta_: Optional[torch.Tensor] = None
        self.t_: Optional[torch.Tensor] = None
        self.const_: Optional[torch.Tensor] = None
        self.X_train_: Optional[torch.Tensor] = None
        self.gamma_used_: Optional[float] = None
        self.is_gamma_resolved_: bool = False
        self.n1 = 0
        self.n2 = 0
        self.c1_bar_: Optional[float] = None
        self.c2_bar_: Optional[float] = None
        self.fenchel_slack_fix = bool(fenchel_slack_fix)
        self.step_rule = str(step_rule)
        # FW run diagnostics (populated by update_beta_fw)
        self.fw_iters_run_: int = 0
        self.fw_gap_last_: float = float("nan")
        self.fw_gamma_last_: float = float("nan")

        self.epsilons_: Optional[torch.Tensor] = None
        self.epsilons_paper_: Optional[torch.Tensor] = None
        self.epsilons_fenchel_: Optional[torch.Tensor] = None
        self.r2_: Optional[torch.Tensor] = None
        self.rho2_: Optional[torch.Tensor] = None
        # recovery diagnostics (see _compute_radius_and_margin)
        self.recovery_fallback_: Optional[bool] = None
        self.r2_raw_: Optional[torch.Tensor] = None
        self.rho2_raw_: Optional[torch.Tensor] = None
        self.recovery_AN_: Optional[torch.Tensor] = None
        self.recovery_AA_: Optional[torch.Tensor] = None
        self.n_sv_pos_: int = 0
        self.n_sv_neg_: int = 0
        self.r2_fenchel_raw_: Optional[torch.Tensor] = None
        self.rho2_fenchel_raw_: Optional[torch.Tensor] = None
        self.cached_K_beta_t_: Optional[torch.Tensor] = None
        self.primal_recovery_valid_: Optional[bool] = None
        self.primal_bN_: Optional[float] = None
        self.primal_bA_: Optional[float] = None
        self.primal_margin_band_valid_: Optional[bool] = None
        self.primal_margin_band_reason_: Optional[str] = None
        self.margin_band_valid_: Optional[bool] = None
        self.margin_band_reason_: Optional[str] = None

        self._matvec_block_rows = 1024
        self._max_cached_cols = 256
        self._col_cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    # ------------------------------------------------------------------
    def _initialize_dual(self, y: torch.Tensor) -> None:
        pos_mask = (y == 1)
        neg_mask = (y == -1)
        self.n1 = int(pos_mask.sum().item())
        self.n2 = int(neg_mask.sum().item())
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

        if self.c1 is None:
            self.c1 = self.dc1 / (self.n1 + 1e-12)
        if self.c2 is None:
            self.c2 = self.dc2 / (self.n2 + 1e-12)

        # Eq.(4)/Eq.(8) scaling.  Eq.(8) gives
        #   A_i * sum beta_i^q,
        #   A_i = (1 - 1/p) * (c_i p)^(-1/(p-1)).
        # Since the implementation keeps the compact sum(2 beta)^q form,
        # its coefficient must be A_i / 2^q.
        #
        # fenchel_slack_fix=True selects the alternative coefficient A_i/2,
        # which corresponds to effective primal penalties c_i/2.  The default
        # (False) follows Eq.(4).
        base_factor = 1.0 - 1.0 / self.p
        factor = (
            0.5 * base_factor
            if self.fenchel_slack_fix
            else base_factor / (2.0 ** self.q_)
        )
        self.c1_bar_ = factor * (self.c1 * self.p) ** (-1.0 / (self.p - 1.0))
        self.c2_bar_ = factor * (self.c2 * self.p) ** (-1.0 / (self.p - 1.0))

    def _ensure_beta_initialized(self, y: torch.Tensor, reset_beta: bool) -> None:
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

    def _grad_lp(self, beta: torch.Tensor) -> torch.Tensor:
        # beta is constrained nonnegative.  For every finite p>1, q>1, so
        # d(beta^q)/d beta at beta=0 is exactly zero.  Do not replace exact
        # zeros by 1e-12: when p is large (q near 1) that would create a
        # substantial artificial gradient at theoretically inactive atoms.
        b = beta.clamp_min(0.0)
        pow_term = (2.0 * b).pow(self.q_ - 1.0)
        scale = self.q_ * 2.0 * pow_term
        return torch.where(self.t_ == 1, self.c1_bar_ * scale, self.c2_bar_ * scale)

    def _resolve_gamma_auto(self, X: torch.Tensor, d_factor: float = 1.0) -> float:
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
        return gamma_val

    def _compute_constant(self, beta_t, K_beta_t):
        self.const_ = torch.dot(beta_t, K_beta_t)

    def _compute_epsilons(self):
        # Baseline paper Eq.(6c)-(6d):
        #   eps_i = (beta_i / (c_i p))^(1/(p-1)).
        # Exact zero beta must therefore produce exact zero slack.
        beta_nonneg = self.beta_.clamp_min(0.0)
        exp = 1.0 / (self.p - 1.0)
        eps_pos = torch.pow(beta_nonneg / (self.c1 * self.p), exp)
        eps_neg = torch.pow(beta_nonneg / (self.c2 * self.p), exp)
        self.epsilons_paper_ = torch.where(self.t_ == 1, eps_pos, eps_neg)

        # Effective-c/2 slack map, used when fenchel_slack_fix=True and for
        # diagnostics.
        self.epsilons_fenchel_ = (2.0 ** exp) * self.epsilons_paper_
        self.epsilons_ = (self.epsilons_fenchel_ if self.fenchel_slack_fix
                          else self.epsilons_paper_)

    def _recover_r2_rho2(self, decision_vals, eps):
        """Complementary-slackness recovery for a given slack vector.
        Returns (r2, rho2, A_N, A_A, degenerate) with NO fallback applied.
        degenerate=True when there are no positive support atoms."""
        zero = torch.tensor(0.0, device=self.device, dtype=self.dtype)
        sv_pos_mask = (self.t_ == 1) & (self.beta_ > 1e-8)
        sv_neg_mask = (self.t_ == -1) & (self.beta_ > 1e-8)
        self.n_sv_pos_ = int(sv_pos_mask.sum())
        self.n_sv_neg_ = int(sv_neg_mask.sum())
        if not sv_pos_mask.any():
            return (torch.tensor(1.0, device=self.device, dtype=self.dtype),
                    zero, None, None, True)
        A_N = (decision_vals[sv_pos_mask] - eps[sv_pos_mask]).mean()
        if sv_neg_mask.any():
            A_A = (decision_vals[sv_neg_mask] + eps[sv_neg_mask]).mean()
            return 0.5 * (A_N + A_A), 0.5 * (A_A - A_N), A_N, A_A, False
        return A_N, zero, A_N, None, False

    @staticmethod
    def _band_is_valid_values(r2: float, rho2: float, tol: float = 1e-10):
        """Return (valid, reason) for the geometric band
        bN=r2-rho2, bA=r2+rho2 under 0 <= bN <= bA."""
        vals = (float(r2), float(rho2))
        if not all(math.isfinite(v) for v in vals):
            return False, "non-finite r2/rho2"
        if r2 < -tol:
            return False, "r2 < 0"
        if rho2 < -tol:
            return False, "rho2 < 0"
        bN, bA = r2 - rho2, r2 + rho2
        if bN < -tol:
            return False, "inner boundary bN=r2-rho2 < 0"
        if bA + tol < bN:
            return False, "reversed band bA < bN"
        return True, "ok"

    def _update_margin_band_validity(self) -> None:
        if self.r2_ is None or self.rho2_ is None:
            self.margin_band_valid_ = False
            self.margin_band_reason_ = "missing r2/rho2"
            return
        ok, reason = self._band_is_valid_values(float(self.r2_), float(self.rho2_))
        self.margin_band_valid_ = bool(ok)
        self.margin_band_reason_ = reason

    def _compute_radius_and_margin(self, K_beta_t):
        decision_vals = 1.0 - 2.0 * K_beta_t + self.const_

        # Primary recovery uses the selected slack map: Eq.(6) by default,
        # or the effective-c/2 map when fenchel_slack_fix=True.
        r2, rho2, A_N, A_A, degen = self._recover_r2_rho2(
            decision_vals, self.epsilons_)
        self.r2_raw_, self.rho2_raw_ = r2, rho2
        self.recovery_AN_, self.recovery_AA_ = A_N, A_A

        # Threshold-mode needs only a finite nonnegative r2.  An invalid rho2
        # does not alter the threshold score, but disables all band APIs.
        fallback = degen or (not torch.isfinite(r2)) or (r2.item() < 0)
        self.recovery_fallback_ = bool(fallback)
        if degen:
            self.r2_ = torch.tensor(1.0, device=self.device, dtype=self.dtype)
            self.rho2_ = torch.tensor(0.0, device=self.device, dtype=self.dtype)
        elif fallback:
            all_pos = (self.t_ == 1)
            self.r2_ = (
                torch.quantile(decision_vals[all_pos], 0.9)
                if all_pos.any()
                else torch.tensor(1.0, device=self.device, dtype=self.dtype)
            )
            self.rho2_ = torch.tensor(0.0, device=self.device, dtype=self.dtype)
        else:
            self.r2_, self.rho2_ = r2, rho2

        # Always retain the corrected raw KKT quantities for diagnostics.
        r2f, rho2f, _, _, _ = self._recover_r2_rho2(
            decision_vals, self.epsilons_fenchel_)
        self.r2_fenchel_raw_, self.rho2_fenchel_raw_ = r2f, rho2f
        self._update_margin_band_validity()

    def _finalize(self, beta_t, K_beta_t):
        if self.beta_ is None:
            raise RuntimeError("_finalize called before beta_ was set.")
        if K_beta_t is None:
            raise RuntimeError("_finalize called with K_beta_t=None.")
        self._compute_constant(beta_t, K_beta_t)
        self._compute_epsilons()
        self._compute_radius_and_margin(K_beta_t)

    @staticmethod
    def _bisect_monotone_root(derivative, lo: float, hi: float,
                              iters: int = 100) -> float:
        """Smallest nonnegative root of a continuous nondecreasing
        derivative.  If derivative(lo)>=0, lo is the constrained minimizer.
        The caller must provide hi with derivative(hi)>=0."""
        flo = float(derivative(lo))
        if flo >= 0.0:
            return float(lo)
        fhi = float(derivative(hi))
        if fhi < 0.0:
            raise RuntimeError("root bracket does not contain a sign change")
        a, b = float(lo), float(hi)
        for _ in range(int(iters)):
            m = 0.5 * (a + b)
            if float(derivative(m)) < 0.0:
                a = m
            else:
                b = m
        return 0.5 * (a + b)

    def recover_r2_rho2_primal(self, use_effective_c: Optional[bool] = None,
                               iters: int = 100) -> Tuple[float, float]:
        """Globally valid constrained recovery of (r^2, rho^2).

        The original primal constrains r^2 >= 0 and rho^2 >= 0, but it does
        not require the inner level bN=r^2-rho^2 to be nonnegative.  In the
        boundary variables

            bN = r^2 - rho^2,    bA = r^2 + rho^2,

        the feasible cone is bA >= |bN|.  The objective is

            J(bN,bA) = .5(1+nu)bN + .5(1-nu)bA
                      + c1 sum_pos [f_i-bN]_+^p
                      + c2 sum_neg [bA-f_l]_+^p.

        The unconstrained separable minimizers are found by bisection.  If
        they lie outside bA>=|bN|, convexity implies that the optimum lies on
        one of the two boundary rays: bA=bN>=0 (rho^2=0) or
        bA=-bN>=0 (r^2=0).  Both one-dimensional boundary problems are solved
        and the lower objective is selected.  Thus the result is globally
        valid for the original nonnegative (r^2,rho^2) primal.

        A nonnegative inner level bN is an additional requirement only for
        interpreting (bN,bA) as a useful three-way geometric rejection band;
        margin_band_valid_ records that separate condition.

        By default the recovery uses the same primal convention as the fitted
        dual, with c1,c2 exactly as in Eq.(4).  Setting use_effective_c=True
        uses the penalties c_i/2 of the alternative compact scaling.  This
        method is diagnostic and does not overwrite r2_/rho2_.
        """
        if self.cached_K_beta_t_ is None or self.const_ is None:
            raise RuntimeError("recover_r2_rho2_primal requires a fitted model "
                               "(call update_beta_fw first).")
        f = (1.0 - 2.0 * self.cached_K_beta_t_ + self.const_).detach()
        pos = (self.t_ == 1)
        fp, fn = f[pos], f[~pos]
        if fp.numel() == 0 or fn.numel() == 0:
            raise RuntimeError("both normal and anomalous samples are required")
        if use_effective_c is None:
            use_effective_c = bool(self.fenchel_slack_fix)
        c1 = float(self.c1) / 2.0 if use_effective_c else float(self.c1)
        c2 = float(self.c2) / 2.0 if use_effective_c else float(self.c2)
        p = float(self.p)
        nu = float(self.nu)

        def pow_sum(x: torch.Tensor, power: float) -> float:
            return float(torch.clamp(x, min=0.0).pow(power).sum())

        def dN(b: float) -> float:
            return 0.5 * (1.0 + nu) - c1 * p * pow_sum(fp - b, p - 1.0)

        def dA(b: float) -> float:
            return 0.5 * (1.0 - nu) + c2 * p * pow_sum(b - fn, p - 1.0)

        # Unconstrained bN root on the whole real line.
        loN = min(-1.0, float(fp.min()) - 1.0)
        while dN(loN) >= 0.0:
            loN *= 2.0
            if loN < -1e12:
                raise RuntimeError("failed to bracket normal-boundary root")
        hiN = max(1.0, float(fp.max()) + 1.0)
        while dN(hiN) < 0.0:
            hiN *= 2.0
        bN_u = self._bisect_monotone_root(dN, loN, hiN, iters=iters)

        # bA is nonnegative on the feasible cone.
        hiA = max(1.0, float(fn.max()) + 1.0)
        while dA(hiA) < 0.0:
            hiA *= 2.0
            if hiA > 1e12:
                raise RuntimeError("failed to bracket anomalous-boundary root")
        bA_u = self._bisect_monotone_root(dA, 0.0, hiA, iters=iters)

        def objective(bN: float, bA: float) -> float:
            return (0.5 * (1.0 + nu) * bN
                    + 0.5 * (1.0 - nu) * bA
                    + c1 * pow_sum(fp - bN, p)
                    + c2 * pow_sum(bA - fn, p))

        candidates = []
        if bA_u + 1e-12 >= abs(bN_u):
            candidates.append((bN_u, bA_u))

        # Boundary ray rho^2=0: bN=bA=t>=0.
        def d_rho0(t: float) -> float:
            return (1.0
                    - c1 * p * pow_sum(fp - t, p - 1.0)
                    + c2 * p * pow_sum(t - fn, p - 1.0))

        hi = max(1.0, float(torch.max(torch.cat([fp, fn]))) + 1.0)
        while d_rho0(hi) < 0.0:
            hi *= 2.0
        t_rho0 = self._bisect_monotone_root(d_rho0, 0.0, hi, iters=iters)
        candidates.append((t_rho0, t_rho0))

        # Boundary ray r^2=0: bN=-t, bA=t, t>=0.
        def d_r0(t: float) -> float:
            return (-nu
                    + c1 * p * pow_sum(fp + t, p - 1.0)
                    + c2 * p * pow_sum(t - fn, p - 1.0))

        hi = max(1.0, float(torch.max(torch.cat([fp.abs(), fn.abs()]))) + 1.0)
        while d_r0(hi) < 0.0:
            hi *= 2.0
        t_r0 = self._bisect_monotone_root(d_r0, 0.0, hi, iters=iters)
        candidates.append((-t_r0, t_r0))

        bN, bA = min(candidates, key=lambda q: objective(q[0], q[1]))
        r2p = 0.5 * (bN + bA)
        rho2p = 0.5 * (bA - bN)
        self.primal_bN_ = float(bN)
        self.primal_bA_ = float(bA)
        self.primal_margin_band_valid_ = bool(bN >= -1e-10 and bA >= bN - 1e-10)
        self.primal_margin_band_reason_ = (
            "ok" if self.primal_margin_band_valid_
            else "constrained primal has bN=r2-rho2 < 0")
        self.primal_recovery_valid_ = bool(
            math.isfinite(r2p) and math.isfinite(rho2p)
            and r2p >= -1e-9 and rho2p >= -1e-9)
        if not self.primal_recovery_valid_:
            raise RuntimeError("internal error: constrained primal recovery "
                               "violated r^2>=0 or rho^2>=0")
        return float(max(0.0, r2p)), float(max(0.0, rho2p))

    def _get_cached_col(self, idx: int) -> torch.Tensor:
        if idx in self._col_cache:
            col = self._col_cache.pop(idx)
            self._col_cache[idx] = col
            return col
        col = _rbf_kernel_column(self.X_train_, float(self.gamma_used_), idx)
        self._col_cache[idx] = col
        if len(self._col_cache) > self._max_cached_cols:
            self._col_cache.popitem(last=False)
        return col

    def _fw_line_search(self, gap: float, y_vec: torch.Tensor,
                        K_y_t: torch.Tensor, beta_t: torch.Tensor,
                        K_beta_t: torch.Tensor, itr: int) -> float:
        """Minimise the dual objective along the FW segment
        beta + gamma (y - beta), gamma in [0, 1].

        p = 2: the dual is quadratic, so the minimiser is closed form,
            gamma* = gap / (2 (d.t)' K (d.t) + sum_i 8 cbar_i d_i^2),
        computed in O(N) from quantities already maintained
        (K (d.t) = K_y_t - K_beta_t). Verified against a dense grid argmin.

        p != 2: the 1-D restriction is convex; its derivative root is found
        by bisection and the returned step is safeguarded to be no worse in
        objective value than the classical 2/(itr+2) step.  The usual smooth
        Frank-Wolfe curvature-rate argument applies when the objective has
        finite curvature on the feasible polytope (in particular p=2, used in
        the certified experiments).  No blanket finite-curvature claim is
        made here for every p>1.  Feasibility is automatic for every step in
        [0,1]."""
        d = y_vec - self.beta_
        d_t = y_vec * self.t_ - beta_t
        Kd_t = K_y_t - K_beta_t
        if self.p == 2.0:
            hess_lq = torch.where(
                self.t_ == 1,
                torch.full_like(d, 8.0 * self.c1_bar_),
                torch.full_like(d, 8.0 * self.c2_bar_),
            )
            quad = 2.0 * float(torch.dot(d_t, Kd_t)) \
                 + float(torch.dot(hess_lq, d * d))
            if quad <= 1e-18:
                return 1.0
            return float(min(1.0, max(0.0, gap / quad)))

        pos_mask = (self.t_ == 1)

        def dphi(g: float) -> float:
            b = (self.beta_ + g * d).clamp_min(0.0)
            scale = self.q_ * 2.0 * (2.0 * b).pow(self.q_ - 1.0)
            g_lq = torch.where(pos_mask, self.c1_bar_ * scale,
                               self.c2_bar_ * scale)
            kern = 2.0 * float(torch.dot(K_beta_t + g * Kd_t, d_t))
            return float(torch.dot(g_lq, d)) + kern

        def phi(g: float) -> float:
            b = (self.beta_ + g * d).clamp(min=0.0)
            bt = beta_t + g * d_t
            lq = (self.c1_bar_ * (2.0 * b[pos_mask]).pow(self.q_).sum()
                  + self.c2_bar_ * (2.0 * b[~pos_mask]).pow(self.q_).sum())
            return float(lq + torch.dot(bt, K_beta_t + g * Kd_t))

        if dphi(1.0) <= 0.0:
            g_ls = 1.0
        else:
            lo, hi = 0.0, 1.0          # dphi(0) = -gap < 0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if dphi(mid) <= 0.0:
                    lo = mid
                else:
                    hi = mid
            g_ls = lo
        g_def = 2.0 / (itr + 2.0)
        return g_ls if phi(g_ls) <= phi(g_def) else g_def

    def _current_fw_gap(self, K_beta_t: torch.Tensor) -> float:
        """Recompute the standard Frank-Wolfe duality gap for the current
        beta and a consistent K(beta*t).  This is called after the final
        update so fw_gap_last_ describes the returned iterate."""
        if self.beta_ is None or self.t_ is None:
            return float("nan")
        grad = 2.0 * (K_beta_t * self.t_) + self._grad_lp(self.beta_)
        pos = (self.t_ == 1).nonzero(as_tuple=True)[0]
        neg = (self.t_ == -1).nonzero(as_tuple=True)[0]
        if pos.numel() == 0 or neg.numel() == 0:
            return float("nan")
        y_vec = torch.zeros_like(self.beta_)
        y_vec[pos[torch.argmin(grad[pos])]] = (self.nu + 1.0) / 2.0
        y_vec[neg[torch.argmin(grad[neg])]] = (self.nu - 1.0) / 2.0
        return max(0.0, float(torch.dot(self.beta_ - y_vec, grad)))

    @torch.no_grad()
    def update_beta_fw(self, X_tensor, y_tensor, d_factor: float = 1.0, reset_beta: bool = False) -> None:
        self.cached_K_beta_t_ = None
        self._col_cache = OrderedDict()

        X = X_tensor.to(self.device).to(self.dtype)
        y = y_tensor.to(self.device)
        self._ensure_beta_initialized(y, reset_beta=reset_beta)
        self.X_train_ = X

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
            raise RuntimeError("gamma_used_ was not resolved.")

        pos_indices = (y == 1).nonzero(as_tuple=True)[0]
        neg_indices = (y == -1).nonzero(as_tuple=True)[0]
        if pos_indices.numel() == 0 or neg_indices.numel() == 0:
            raise ValueError("Training data must contain both +1 and -1 samples.")

        beta_t = self.beta_ * self.t_
        K_beta_t = _rbf_kernel_matvec(self.X_train_, float(self.gamma_used_), beta_t,
                                      block_rows=self._matvec_block_rows)

        nu1 = (self.nu + 1.0) / 2.0
        nu2 = (self.nu - 1.0) / 2.0
        self.fw_iters_run_ = 0
        self.fw_gap_last_ = float("nan")
        self.fw_gamma_last_ = float("nan")
        for itr in range(1, self.max_fw_iter + 1):
            grad = 2.0 * (K_beta_t * self.t_) + self._grad_lp(self.beta_)
            k_pos = pos_indices[torch.argmin(grad[pos_indices])]
            k_neg = neg_indices[torch.argmin(grad[neg_indices])]
            y_vec = torch.zeros_like(self.beta_)
            y_vec[k_pos] = nu1
            y_vec[k_neg] = nu2
            # FW duality gap: F(beta) - F* <= gap, valid under ANY step rule.
            gap = float(torch.dot(self.beta_ - y_vec, grad))
            self.fw_iters_run_ = itr
            self.fw_gap_last_ = gap
            if self.tol is not None and self.tol > 0 and gap <= self.tol:
                break
            if self.step_rule == "pairwise":
                # Sequential two-block pairwise update.  Within each class
                # simplex, move mass from the worst active atom v to the FW
                # atom k.  For p=2 the line minimizer has a closed
                # form.  For every other finite p>1, the restriction of the
                # convex dual objective to alpha in [0,beta_v] is a convex
                # one-dimensional function, so its derivative has a monotone
                # root that is solved by bisection.  The resulting step is an
                # exact line minimizer up to bisection tolerance and preserves
                # both class-mass constraints.  This is the same configured
                # dual objective; only the optimization path is changed.
                if gap <= 0.0:
                    break
                moved = 0.0
                for idx_blk, sgn, cbar in ((pos_indices, 1.0, self.c1_bar_),
                                           (neg_indices, -1.0, self.c2_bar_)):
                    g_blk = grad[idx_blk]
                    k_l = idx_blk[torch.argmin(g_blk)]
                    act = self.beta_[idx_blk] > 1e-14
                    if not bool(act.any()):
                        continue
                    v_l = idx_blk[act][torch.argmax(g_blk[act])]
                    if int(v_l) == int(k_l):
                        continue
                    num = float(grad[v_l] - grad[k_l])
                    if num <= 0.0:
                        continue

                    col_k = self._get_cached_col(int(k_l))
                    col_v = self._get_cached_col(int(v_l))
                    max_step = float(self.beta_[v_l])
                    if max_step <= 0.0:
                        continue

                    if self.p == 2.0:
                        quad = float(
                            2.0 * (col_k[k_l] - 2.0 * col_k[v_l] + col_v[v_l])
                            + 16.0 * cbar
                        )
                        step = min(num / max(quad, 1e-18), max_step)
                    else:
                        # d = e_k-e_v in beta space and sgn*d in beta*t.
                        # Along alpha, only beta_k and beta_v change in the
                        # l_q term. The kernel derivative is affine in alpha.
                        bk0 = float(self.beta_[k_l])
                        bv0 = float(self.beta_[v_l])
                        Kd = sgn * (col_k - col_v)
                        dtdKd = float(
                            (col_k[k_l] - 2.0 * col_k[v_l] + col_v[v_l])
                        )
                        q = float(self.q_)
                        lp_scale = float(cbar) * q * 2.0

                        def dphi_pair(alpha: float) -> float:
                            bk = max(0.0, bk0 + float(alpha))
                            bv = max(0.0, bv0 - float(alpha))
                            lp = lp_scale * (
                                (2.0 * bk) ** (q - 1.0)
                                - (2.0 * bv) ** (q - 1.0)
                            )
                            kern = 2.0 * float(
                                sgn * (
                                    (K_beta_t[k_l] - K_beta_t[v_l])
                                )
                            ) + 2.0 * float(alpha) * dtdKd
                            return lp + kern

                        # dphi(0)=grad[k]-grad[v] = -num < 0.  If the
                        # derivative is still nonpositive at the away-mass
                        # cap, the constrained line minimizer is the endpoint.
                        if dphi_pair(max_step) <= 0.0:
                            step = max_step
                        else:
                            lo, hi = 0.0, max_step
                            for _ in range(60):
                                mid = 0.5 * (lo + hi)
                                if dphi_pair(mid) <= 0.0:
                                    lo = mid
                                else:
                                    hi = mid
                            step = 0.5 * (lo + hi)

                    if step <= 0.0:
                        continue
                    self.beta_[k_l] += step
                    self.beta_[v_l] -= step
                    # Remove tiny negative roundoff at the away atom only.
                    if self.beta_[v_l] < 0.0 and self.beta_[v_l] > -1e-14:
                        self.beta_[v_l] = 0.0
                    beta_t[k_l] += sgn * step
                    beta_t[v_l] -= sgn * step
                    K_beta_t = K_beta_t + (sgn * step) * (col_k - col_v)
                    grad = 2.0 * (K_beta_t * self.t_) + self._grad_lp(self.beta_)
                    moved += step
                self.fw_gamma_last_ = float(moved)
                if moved <= 0.0:
                    break
                continue
            col_pos = self._get_cached_col(int(k_pos))
            col_neg = self._get_cached_col(int(k_neg))
            K_y_t = nu1 * col_pos + (-nu2) * col_neg
            if self.step_rule == "fixed":
                step = 2.0 / (itr + 2.0)      # classical schedule
            else:
                if gap <= 0.0:
                    break                     # vertex no better -> optimal
                step = self._fw_line_search(gap, y_vec, K_y_t, beta_t, K_beta_t, itr)
                if step <= 0.0:
                    break
            self.fw_gamma_last_ = float(step)
            self.beta_ = (1.0 - step) * self.beta_ + step * y_vec
            beta_t = (1.0 - step) * beta_t
            beta_t[k_pos] += step * nu1
            beta_t[k_neg] += step * (-nu2)
            K_beta_t = (1.0 - step) * K_beta_t + step * K_y_t

        # Recompute the gap at the returned iterate (the loop stores the
        # pre-update gap of its final iteration).
        self.fw_gap_last_ = self._current_fw_gap(K_beta_t)
        self.cached_K_beta_t_ = K_beta_t
        self._finalize(beta_t, K_beta_t)

    @torch.no_grad()
    def synchronize_exact_state(self) -> float:
        """Recompute K(beta*t), const, recovery quantities, and FW gap from
        scratch. This removes drift from incremental kernel-column updates and
        makes the saved, deployed, and certified score functions identical."""
        if (self.beta_ is None or self.t_ is None or self.X_train_ is None
                or self.gamma_used_ is None):
            raise RuntimeError("synchronize_exact_state requires a fitted model")
        beta_t = self.beta_ * self.t_
        K_beta_t = _rbf_kernel_matvec(
            self.X_train_, float(self.gamma_used_), beta_t,
            block_rows=self._matvec_block_rows)
        self.cached_K_beta_t_ = K_beta_t
        self._finalize(beta_t, K_beta_t)
        self.fw_gap_last_ = self._current_fw_gap(K_beta_t)
        return float(self.fw_gap_last_)

    # NOTE: intentionally NOT decorated with no_grad — the omega-step
    # back-propagates through the query features.
    def decision_function_torch(self, X_features_tensor_batch: torch.Tensor) -> torch.Tensor:
        if (self.beta_ is None or self.X_train_ is None
                or self.const_ is None or self.gamma_used_ is None):
            return torch.zeros(X_features_tensor_batch.shape[0], device=self.device, dtype=self.dtype)
        X_query = X_features_tensor_batch.to(self.device, self.dtype)
        beta_t = self.beta_ * self.t_
        gamma = float(self.gamma_used_)
        const = self.const_
        bsz = self.score_batch_size
        N_query = X_query.shape[0]
        chunks = []
        for start in range(0, N_query, bsz):
            chunk = X_query[start: start + bsz]
            K_chunk = compute_rbf_kernel(chunk, gamma, self.X_train_)
            chunks.append(1.0 - 2.0 * (K_chunk @ beta_t) + const)
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def decision_function_np(self, X_features_np_batch: np.ndarray) -> np.ndarray:
        if self.beta_ is None:
            return np.zeros(X_features_np_batch.shape[0])
        X_tensor = torch.as_tensor(X_features_np_batch, dtype=self.dtype, device=self.device)
        return self.decision_function_torch(X_tensor).cpu().numpy()

    def predict_np(self, X_features_np, threshold: Optional[float] = None):
        if self.r2_ is None:
            return -np.ones(X_features_np.shape[0], dtype=np.int64)
        thr = (float(self.r2_) if threshold is None else float(threshold))
        return np.where(self.decision_function_np(X_features_np) <= thr, 1, -1)

    def score_np(self, X_features_np, y_np, threshold=None) -> float:
        if self.r2_ is None:
            return 0.0
        return balanced_accuracy_score(y_np, self.predict_np(X_features_np, threshold))

    def roc_auc_np(self, X_features_np, y_np) -> float:
        if len(np.unique(y_np)) < 2:
            return 0.5
        return roc_auc_score(y_np, -self.decision_function_np(X_features_np))

    # ------------------------------------------------------------------
    # converged pairwise fixed-feature endgame for every finite p>1
    # ------------------------------------------------------------------
    def refit_converged(self, X_tensor, y_tensor, iters: int = 20000,
                        tol: float = 1e-8) -> float:
        """Warm-started converged fixed-feature refit followed by exact
        kernel-state synchronization.  It uses the sequential two-block
        pairwise solver for every finite p>1.  The p=2 step is the closed-form
        line minimizer; general p uses an exact convex one-dimensional
        bisection line search.  Temporary solver settings are restored.
        """
        old = (self.step_rule, self.max_fw_iter, self.tol)
        final_rule = "pairwise"
        self.step_rule, self.max_fw_iter, self.tol = (
            final_rule, int(iters), float(tol)
        )
        try:
            self.update_beta_fw(X_tensor, y_tensor, reset_beta=False)
            final_gap = self.synchronize_exact_state()
        finally:
            self.step_rule, self.max_fw_iter, self.tol = old
        return float(final_gap)

    # ------------------------------------------------------------------
    # full-state persistence (deploy without a refit)
    # ------------------------------------------------------------------
    _CKPT_FORMAT = 2
    _DTYPE_MAP = {"float64": torch.float64, "float32": torch.float32,
                  "float16": torch.float16, "bfloat16": torch.bfloat16}

    _SVDD_TENSOR_ATTRS = (
        "beta_", "t_", "X_train_", "const_", "cached_K_beta_t_",
        "epsilons_", "epsilons_paper_", "epsilons_fenchel_",
        "r2_", "rho2_", "r2_raw_", "rho2_raw_",
        "recovery_AN_", "recovery_AA_",
        "r2_fenchel_raw_", "rho2_fenchel_raw_",
    )
    _SVDD_SCALAR_ATTRS = (
        "n1", "n2", "c1_bar_", "c2_bar_", "gamma_used_",
        "is_gamma_resolved_", "recovery_fallback_",
        "n_sv_pos_", "n_sv_neg_",
        "fw_iters_run_", "fw_gap_last_", "fw_gamma_last_",
        "primal_recovery_valid_", "primal_bN_", "primal_bA_",
        "primal_margin_band_valid_", "primal_margin_band_reason_",
        "margin_band_valid_", "margin_band_reason_",
    )

    def state_dict_svdd(self) -> dict:
        """Complete fitted state as a CPU dict (see save())."""
        if self.beta_ is None or self.X_train_ is None or self.const_ is None:
            raise RuntimeError("state_dict_svdd requires a fitted solver "
                               "(call update_beta_fw first).")

        def _cpu(v):
            return v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v

        cfg = dict(
            gamma_spec=self.gamma, p=self.p, nu=self.nu,
            c1=self.c1, c2=self.c2, dc1=self.dc1, dc2=self.dc2,
            max_fw_iter=self.max_fw_iter, gamma_max=self.gamma_max,
            tol=self.tol, gamma_subsample=self.gamma_subsample,
            score_batch_size=self.score_batch_size,
            fenchel_slack_fix=self.fenchel_slack_fix,
            step_rule=self.step_rule,
            dtype=str(self.dtype).split(".")[-1],
        )
        state = {
            "format": self._CKPT_FORMAT,
            "module_version": __version__,
            "config": cfg,
            "tensors": {k: _cpu(getattr(self, k, None))
                        for k in self._SVDD_TENSOR_ATTRS},
            "scalars": {k: getattr(self, k, None)
                        for k in self._SVDD_SCALAR_ATTRS},
        }
        return state

    def save(self, path) -> None:
        """Serialise the complete fitted solver so a later load() scores
        byte-identically with NO refit. Stores dual variables, train
        features, const, cached K(beta o t), both slack maps, (r^2, rho^2)
        with all raw recovery diagnostics, and the FW diagnostics."""
        torch.save(self.state_dict_svdd(), path)

    @classmethod
    def load_from_state(cls, state: dict,
                        device: Optional[str] = None) -> "LargeMarginLpSVDD_FW":
        """Reconstruct a fitted solver from a state_dict_svdd() dict."""
        if state.get("format") != cls._CKPT_FORMAT:
            raise RuntimeError(f"unknown checkpoint format "
                               f"{state.get('format')!r} (expected "
                               f"{cls._CKPT_FORMAT})")
        if state.get("module_version") != __version__:
            print(f"[LargeMarginLpSVDD_FW.load] WARNING: checkpoint written "
                  f"by module v{state.get('module_version')}, loading with "
                  f"v{__version__}.")
        cfg = state["config"]
        dev = device if device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu")
        dtype = cls._DTYPE_MAP.get(cfg["dtype"], torch.float64)
        gamma_used = state["scalars"].get("gamma_used_")
        obj = cls(
            gamma=(float(gamma_used) if gamma_used is not None
                   else cfg["gamma_spec"]),
            p=cfg["p"], nu=cfg["nu"], c1=cfg["c1"], c2=cfg["c2"],
            dc1=cfg["dc1"], dc2=cfg["dc2"], max_fw_iter=cfg["max_fw_iter"],
            gamma_max=cfg["gamma_max"], tol=cfg["tol"], device=dev,
            dtype=dtype, verbose=False,
            gamma_subsample=cfg["gamma_subsample"],
            score_batch_size=cfg["score_batch_size"],
            fenchel_slack_fix=cfg.get("fenchel_slack_fix", True),
            step_rule=cfg["step_rule"],
        )
        obj.gamma = cfg["gamma_spec"]          # preserve the original spec
        for k, v in state["scalars"].items():
            setattr(obj, k, v)
        for k, v in state["tensors"].items():
            setattr(obj, k, v.to(obj.device) if isinstance(v, torch.Tensor)
                    else v)
        return obj

    @classmethod
    def load(cls, path, device: Optional[str] = None) -> "LargeMarginLpSVDD_FW":
        """Reconstruct a fitted solver from save(). `device` overrides the
        target device (default: cuda if available, else cpu)."""
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:                      # older torch without the kwarg
            state = torch.load(path, map_location="cpu")
        return cls.load_from_state(state, device=device)


# =====================================================================
# Exact-Lipschitz layers and backbone
# =====================================================================

def circular_conv_spectral_norm(weight: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """EXACT operator norm of the circular-padded stride-1 conv on an HxW map
    (Sedghi et al.): max singular value over per-frequency (co x ci) matrices
    of the 2-D FFT of the zero-padded kernel. Validated to 1e-9 against the
    explicit operator matrix."""
    co, ci, kh, kw = weight.shape
    pad = torch.zeros(co, ci, H, W, device=weight.device, dtype=weight.dtype)
    pad[:, :, :kh, :kw] = weight
    Fw = torch.fft.fft2(pad)                       # (co, ci, H, W) complex
    Fw = Fw.permute(2, 3, 0, 1).reshape(-1, co, ci)
    return torch.linalg.svdvals(Fw)[:, 0].max()


class SNCircularConv2d(nn.Module):
    """Circular-padding stride-1 conv whose weight is divided by its exact
    operator norm every forward -> declared Lipschitz constant 1."""

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int):
        super().__init__()
        self.spatial = int(spatial)
        self.k = int(k)
        w = torch.empty(out_ch, in_ch, k, k)
        nn.init.orthogonal_(w.view(out_ch, -1))
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(out_ch))
        # sigma travels with the checkpoint (registered buffer) and is
        # invalidated on every train()/eval() switch, so the deployed function
        # W/sigma is always self-consistent after load_state_dict, and a
        # reloaded checkpoint scores exactly the function that was certified.
        self.register_buffer("sigma_buf", torch.ones(()))
        self._sigma_fresh: bool = False
        self._sigma_wver: int = -1     # weight._version at last sigma compute

    def train(self, mode: bool = True):
        self._sigma_fresh = False
        return super().train(mode)

    def _sigma(self) -> torch.Tensor:
        # Recompute iff never computed / mode switched / weights changed.
        # sigma depends only on the weights, so reusing it across the
        # multiple forwards of one batch (clean + PGD) is exact, and it
        # avoids in-graph copy_() calls between a forward and its backward.
        stale = (not self._sigma_fresh) or (self.weight._version != self._sigma_wver)
        if stale:
            with torch.no_grad():
                s = circular_conv_spectral_norm(self.weight, self.spatial, self.spatial)
                self.sigma_buf.copy_(s.clamp_min(1e-12).to(self.sigma_buf))
            self._sigma_wver = self.weight._version
            self._sigma_fresh = True
        return self.sigma_buf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # .clone(): the autograd graph saves a snapshot of sigma, so a later
        # buffer copy_() (next batch / eval refresh) can never invalidate a
        # recorded forward -- root cause of the certified_adv crash.
        w = self.weight / self._sigma().clone()
        p = self.k // 2
        x = F.pad(x, (p, p, p, p), mode="circular")
        return F.conv2d(x, w, self.bias, stride=1, padding=0)

    @torch.no_grad()
    def exact_lipschitz(self) -> float:
        """Exact float64 operator norm of the DEPLOYED (already divided) weight."""
        w = (self.weight / self._sigma()).double()
        return float(circular_conv_spectral_norm(w, self.spatial, self.spatial))


class SNLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        w = torch.empty(out_f, in_f)
        nn.init.orthogonal_(w)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(out_f))
        self.register_buffer("sigma_buf", torch.ones(()))
        self._sigma_fresh: bool = False
        self._sigma_wver: int = -1

    def train(self, mode: bool = True):
        self._sigma_fresh = False
        return super().train(mode)

    def _sigma(self) -> torch.Tensor:
        stale = (not self._sigma_fresh) or (self.weight._version != self._sigma_wver)
        if stale:
            with torch.no_grad():
                s = torch.linalg.svdvals(self.weight)[0].clamp_min(1e-12)
                self.sigma_buf.copy_(s.to(self.sigma_buf))
            self._sigma_wver = self.weight._version
            self._sigma_fresh = True
        return self.sigma_buf

    def forward(self, x):
        return F.linear(x, self.weight / self._sigma().clone(), self.bias)

    @torch.no_grad()
    def exact_lipschitz(self) -> float:
        w = (self.weight / self._sigma()).double()
        return float(torch.linalg.svdvals(w)[0])


class MaxMin(nn.Module):
    """GroupSort-2 on channel pairs. Exactly 1-Lipschitz, gradient-norm preserving."""

    def forward(self, x):
        a, b = x[:, 0::2], x[:, 1::2]
        return torch.cat([torch.maximum(a, b), torch.minimum(a, b)], dim=1)


class SafeL2Norm(nn.Module):
    """u -> u / max(||u||, tau). Output always in the closed unit ball."""

    def __init__(self, tau: float = 0.05):
        super().__init__()
        self.tau = float(tau)

    def forward(self, x):
        n = x.norm(dim=1, keepdim=True)
        return x / torch.clamp(n, min=self.tau)


class LipschitzBackbone(nn.Module):
    """1-Lipschitz-by-construction CNN for in_ch x 32 x 32 inputs in [0,1].

    PixelUnshuffle downsampling (isometry) + exact-SN circular convs + MaxMin,
    dense head + safe l2 normalisation. `forward` returns unit-ball features;
    `pre_features` returns pre-normalisation features (needed for the per-input
    Prop-2 factor). `lipschitz_pre` is the certified constant of the
    pre-normalisation stack (exact per-layer norms, x float-tolerance pad)."""

    def __init__(self, in_ch: int = 1, width: int = 32, feat_dim: int = 128, tau_sn: float = 0.05):
        super().__init__()
        self.tau_sn = float(tau_sn)
        w = width
        self.stack = nn.Sequential(
            nn.PixelUnshuffle(2),                                # in*4 x 16 x 16
            SNCircularConv2d(in_ch * 4, w, 3, 16), MaxMin(),
            SNCircularConv2d(w, w, 3, 16), MaxMin(),
            nn.PixelUnshuffle(2),                                # 4w x 8 x 8
            SNCircularConv2d(4 * w, 2 * w, 3, 8), MaxMin(),
            SNCircularConv2d(2 * w, 2 * w, 3, 8), MaxMin(),
            nn.PixelUnshuffle(2),                                # 8w x 4 x 4
            SNCircularConv2d(8 * w, 4 * w, 3, 4), MaxMin(),
            SNCircularConv2d(4 * w, 4 * w, 3, 4), MaxMin(),
            nn.Flatten(),
            SNLinear(4 * w * 16, feat_dim),
        )
        self.safe_norm = SafeL2Norm(tau_sn)

    def pre_features(self, x):
        return self.stack(x)

    def forward(self, x):
        return self.safe_norm(self.stack(x))

    @torch.no_grad()
    def lipschitz_pre(self, float_pad: float = 1e-6) -> float:
        L = 1.0
        for m in self.stack.modules():
            if isinstance(m, (SNCircularConv2d, SNLinear)):
                L *= m.exact_lipschitz()
        return L * (1.0 + float_pad)


# =====================================================================
# Orthogonal (gradient-norm-preserving) layers and backbone.
# Spectral normalisation pins only the top singular value at 1, so across
# many layers the sub-top contractions compound and the effective end-to-end
# Lipschitz constant can collapse while the declared constant stays 1.
# Orthogonal layers keep all singular values close to 1.  Both layers
# subclass the SN layers so lipschitz_pre()'s isinstance logic holds, and
# both divide by the realized sigma and declare exactly 1.0.
# =====================================================================

class BjorckLinear(SNLinear):
    """Bjorck-orthogonalised linear layer (semi-orthogonal rows/cols).
    exact_lipschitz() == 1.0 exactly: the orthogonalised weight is divided
    by its true spectral norm (a hair above/below 1 after Bjorck)."""
    BJORCK_ITERS = 12

    def _ortho(self) -> torch.Tensor:
        W = self.weight
        wide = W.shape[0] <= W.shape[1]
        A = W if wide else W.t()
        # scale into the Bjorck convergence basin (sigma_max < sqrt(3))
        A = A / (torch.linalg.matrix_norm(A, 2).clamp_min(1e-12) * 1.01)
        for _ in range(self.BJORCK_ITERS):
            A = 1.5 * A - 0.5 * A @ (A.t() @ A)
        return A if wide else A.t()

    def forward(self, x):
        W = self._ortho()
        s = torch.linalg.matrix_norm(W, 2).clamp_min(1e-12)
        y = F.linear(x, W / (s * (1.0 + 1e-6)))
        b = getattr(self, "bias", None)
        return y + b if b is not None else y

    def exact_lipschitz(self) -> float:
        return 1.0


class CayleyCircularConv2d(SNCircularConv2d):
    """Per-frequency Cayley transform (Trockman & Kolter style) of the
    skew-Hermitian part of the kernel's frequency response: every frequency
    gets a unitary (sliced to semi-orthogonal for cin != cout), so ALL
    singular values are <= 1 with the top at ~1 in every direction.
    exact_lipschitz() == 1.0 exactly (division by the realized max sigma).
    NOTE: the parent's k x k weight is registered but unused (zero grad);
    it is kept so state_dicts remain forward-compatible."""

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int):
        super().__init__(in_ch, out_ch, k, spatial)
        n = max(in_ch, out_ch)
        self._cin, self._cout, self._k, self._S = in_ch, out_ch, k, spatial
        w = torch.randn(n, n, k, k) * (0.3 / math.sqrt(n * k * k))
        self.cayley_weight = nn.Parameter(w)
        self._q_cache: Optional[torch.Tensor] = None
        self._q_ver: int = -1

        # Exact deployed-norm cache for fixed-weight repeated forwards.
        # This matters inside PGD: l2_pgd_attack() switches the backbone to
        # eval(), so Q is cached and its norm need not be recomputed at every
        # attack step.  The norm depends only
        # on cayley_weight, hence reusing it while weight._version is unchanged
        # is mathematically identical.  The cache is automatically refreshed
        # after every optimiser update because Parameter._version changes.
        self.register_buffer("cayley_sigma_buf", torch.ones(()), persistent=False)
        self._cayley_sigma_fresh: bool = False
        self._cayley_sigma_ver: int = -1

    def _Q(self) -> torch.Tensor:
        if (self._q_cache is not None and not self.training
                and self._q_ver == self.cayley_weight._version):
            return self._q_cache
        S = self._S
        n = self.cayley_weight.shape[0]
        w = F.pad(self.cayley_weight, (0, S - self._k, 0, S - self._k))
        Wf = torch.fft.rfft2(w)                              # (n, n, S, F)
        Wf = Wf.permute(2, 3, 0, 1).reshape(-1, n, n)        # (S*F, n, n)
        A = Wf - Wf.conj().transpose(-2, -1)                 # skew-Hermitian
        I = torch.eye(n, dtype=A.dtype, device=A.device).expand_as(A)
        Q = torch.linalg.solve(I + A, I - A)                 # unitary
        Q = Q[:, : self._cout, : self._cin]                  # semi-orthogonal
        if not self.training:
            self._q_cache = Q.detach()
            self._q_ver = self.cayley_weight._version
        return Q

    def _sigma_max(self) -> torch.Tensor:
        """Exact max singular value of the currently deployed frequency map.

        The value is cached until cayley_weight changes.  This does not
        approximate anything: for fixed weights, every repeated forward uses
        exactly the same Q and therefore exactly the same sigma_max.  The
        returned tensor is detached (computed under torch.no_grad()).
        """
        stale = (
            (not self._cayley_sigma_fresh)
            or (self.cayley_weight._version != self._cayley_sigma_ver)
        )
        if stale:
            with torch.no_grad():
                s = torch.linalg.svdvals(self._Q()).max().clamp_min(1e-12)
                self.cayley_sigma_buf.copy_(s.to(self.cayley_sigma_buf))
            self._cayley_sigma_ver = self.cayley_weight._version
            self._cayley_sigma_fresh = True
        return self.cayley_sigma_buf

    def forward(self, x):
        S = self._S
        Q = self._Q()
        Xf = torch.fft.rfft2(x)                              # (B, cin, S, F)
        B, ci, _, Fr = Xf.shape
        Xf = Xf.permute(2, 3, 0, 1).reshape(-1, B, ci)
        Yf = torch.einsum("foi,fbi->fbo", Q.to(Xf.dtype), Xf)
        Yf = Yf.reshape(S, Fr, B, self._cout).permute(2, 3, 0, 1)
        y = torch.fft.irfft2(Yf, s=(S, S))
        return y / (self._sigma_max().clone() * (1.0 + 1e-6))

    def exact_lipschitz(self) -> float:
        return 1.0

    def train(self, mode: bool = True):
        nn.Module.train(self, mode)
        if mode:
            self._q_cache = None
        return self


class CayleyLipschitzBackbone(LipschitzBackbone):
    """LipschitzBackbone with every SN conv replaced by a Cayley conv
    (identical topology, spatial sizes fixed by construction), with an
    optional Bjorck head (off by default)."""

    def __init__(self, in_ch: int = 1, width: int = 32, feat_dim: int = 128,
                 tau_sn: float = 0.05, bjorck_head: bool = False):
        super().__init__(in_ch=in_ch, width=width, feat_dim=feat_dim,
                         tau_sn=tau_sn)
        self.bjorck_head = bool(bjorck_head)
        w = width
        plan = {1: (in_ch * 4, w, 16), 3: (w, w, 16),
                6: (4 * w, 2 * w, 8), 8: (2 * w, 2 * w, 8),
                11: (8 * w, 4 * w, 4), 13: (4 * w, 4 * w, 4)}
        for idx, (ci, co, S) in plan.items():
            self.stack[idx] = CayleyCircularConv2d(ci, co, 3, S)
        if bjorck_head:
            self.stack[16] = BjorckLinear(4 * w * 16, feat_dim)


# =====================================================================
# one-file detector checkpoint (backbone + fitted solver)
# =====================================================================

def save_detector(backbone: nn.Module, svdd: LargeMarginLpSVDD_FW, path,
                  meta: Optional[dict] = None) -> None:
    """Bundle backbone weights + complete fitted solver state in one file.
    For the built-in LipschitzBackbone the constructor kwargs are inferred
    and stored so load_detector can rebuild it without arguments; for any
    other backbone, pass the same architecture instance to load_detector.
    Layer sigma buffers travel inside the state_dict and are refreshed from
    the (identical) weights on first forward, so the deployed function is
    exactly the certified one."""
    bb_kwargs = None
    if isinstance(backbone, LipschitzBackbone):
        try:
            first_conv = next(m for m in backbone.stack.modules()
                              if isinstance(m, SNCircularConv2d))
            head = next(m for m in reversed(list(backbone.stack.modules()))
                        if isinstance(m, SNLinear))
            bb_kwargs = dict(
                in_ch=int(first_conv.weight.shape[1] // 4),
                width=int(first_conv.weight.shape[0]),
                feat_dim=int(head.weight.shape[0]),
                tau_sn=float(backbone.tau_sn),
            )
            if isinstance(backbone, CayleyLipschitzBackbone):
                bb_kwargs["bjorck_head"] = bool(backbone.bjorck_head)
        except StopIteration:
            bb_kwargs = None
    torch.save({
        "format": LargeMarginLpSVDD_FW._CKPT_FORMAT,
        "module_version": __version__,
        "backbone_class": type(backbone).__name__,
        "backbone_kwargs": bb_kwargs,
        "backbone_state": {k: v.detach().cpu() for k, v in
                           backbone.state_dict().items()},
        "svdd_state": svdd.state_dict_svdd(),
        "meta": dict(meta) if meta else {},
    }, path)


def load_detector(path, device: Optional[str] = None,
                  backbone: Optional[nn.Module] = None
                  ) -> Tuple[nn.Module, LargeMarginLpSVDD_FW, dict]:
    """Reconstruct (backbone, svdd, meta) from save_detector(). The pair
    scores byte-identically to the saved detector with NO refit:
        f = svdd.decision_function_torch(backbone(x));  normal iff f <= r^2
        cert = RBFCertifier(svdd, L_pre=backbone.lipschitz_pre(),
                            tau_sn=backbone.tau_sn)
    Pass `backbone` (uninitialised instance of the right architecture) when
    the checkpoint holds a custom backbone class."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    if blob.get("format") != LargeMarginLpSVDD_FW._CKPT_FORMAT:
        raise RuntimeError(f"unknown detector checkpoint format "
                           f"{blob.get('format')!r}")
    if blob.get("module_version") != __version__:
        print(f"[load_detector] WARNING: checkpoint written by module "
              f"v{blob.get('module_version')}, loading with v{__version__}.")
    dev = device if device is not None else (
        "cuda" if torch.cuda.is_available() else "cpu")
    if backbone is None:
        cls_name = blob["backbone_class"]
        kwargs = blob["backbone_kwargs"]
        if kwargs is None:
            raise RuntimeError(
                f"checkpoint holds a {cls_name!r} backbone without rebuild "
                f"metadata; pass an instance via `backbone=`.")
        if cls_name == "LipschitzBackbone":
            backbone = LipschitzBackbone(**kwargs)
        elif cls_name == "CayleyLipschitzBackbone":
            backbone = CayleyLipschitzBackbone(**kwargs)
        else:
            raise RuntimeError(
                f"checkpoint holds a {cls_name!r} backbone; pass an instance "
                f"of that architecture via `backbone=`.")
    backbone.load_state_dict(blob["backbone_state"], strict=True)
    backbone = backbone.to(dev).eval()
    svdd = LargeMarginLpSVDD_FW.load_from_state(blob["svdd_state"], device=dev)
    return backbone, svdd, blob.get("meta", {})


# =====================================================================
# RBF certifier (threshold-mode, post-hoc)
# =====================================================================

class RBFCertifier:
    """Deterministic l2 certificates for a fitted LargeMarginLpSVDD_FW with the
    Gaussian kernel, composed with a Lipschitz-analysable representation whose
    terminal stage is SafeL2Norm(tau_sn). All tensor math float64."""

    def __init__(self, svdd: LargeMarginLpSVDD_FW, L_pre: float, tau_sn: float,
                 D: float = 2.0 * (1.0 + 1e-6), eps_max: float = 3.0,
                 unit_ball_tol: float = 1e-6, cap_const_tol: float = 1e-8):
        if (svdd.beta_ is None or svdd.t_ is None or svdd.X_train_ is None
                or svdd.const_ is None or svdd.gamma_used_ is None):
            raise RuntimeError("RBFCertifier requires a completely fitted solver")
        if L_pre <= 0.0 or tau_sn <= 0.0 or eps_max <= 0.0:
            raise ValueError("L_pre, tau_sn, and eps_max must be positive")
        self.dev = svdd.device
        self.gamma = float(svdd.gamma_used_)
        if self.gamma <= 0.0:
            raise ValueError("RBF gamma must be positive")
        self.Z = svdd.X_train_.to(self.dev, torch.float64)
        self.a = (svdd.beta_ * svdd.t_).to(self.dev, torch.float64)
        self.unit_ball_tol = float(unit_ball_tol)
        self.cap_const_tol = float(cap_const_tol)
        if self.cap_const_tol <= 0.0:
            raise ValueError("cap_const_tol must be positive")
        with torch.no_grad():
            max_support_norm = float(self.Z.norm(dim=1).max())
        if max_support_norm > 1.0 + self.unit_ball_tol:
            raise ValueError(
                f"stored support features are not in the certified unit ball: "
                f"max norm={max_support_norm:.8f} > {1.0+self.unit_ball_tol:.8f}")
        self.max_support_norm_ = max_support_norm

        # Certification must use the exact same constant as the deployed
        # solver.  The independently recomputed value is diagnostic only.
        self.const = float(svdd.const_)
        with torch.no_grad():
            acc, N = 0.0, self.Z.shape[0]
            for start in range(0, N, 2048):
                Kb = torch.exp(-self.gamma * _pairwise_sq_dists_mm(
                    self.Z[start:start + 2048], self.Z))
                acc += float(((Kb @ self.a) * self.a[start:start + 2048]).sum())
        self.const_exact_ = float(acc)
        self.const_drift_ = abs(self.const_exact_ - self.const)

        self.a_l1 = float(self.a.abs().sum())
        self.L_pre = float(L_pre)
        self.tau_sn = float(tau_sn)
        required_D = 2.0 * (1.0 + self.unit_ball_tol)
        self.feature_diameter = required_D
        if float(D) + 1e-12 < required_D:
            raise ValueError(
                f"D={D} is smaller than the certified unit-ball diameter "
                f"{required_D}; this would make the gradient bound unsound")
        self.D = float(D)
        self.eps_max = float(eps_max)
        self.rstar = 1.0 / math.sqrt(2.0 * self.gamma)
        probe = torch.tensor(min(self.D, self.rstar), dtype=torch.float64,
                             device=self.dev)
        self.L_glob = 2.0 * self.a_l1 * self._g(probe).item()
        if self.L_glob <= 0.0 or not math.isfinite(self.L_glob):
            raise RuntimeError("invalid global RBF-gradient upper bound")

    # -- kernel-gradient envelope ------------------------------------
    def _g(self, r: torch.Tensor) -> torch.Tensor:
        return 2.0 * self.gamma * r * torch.exp(-self.gamma * r * r)

    def _sup_g_interval(self, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        lo = lo.clamp(min=0.0)
        hi = hi.clamp(max=self.D)
        out = torch.where(hi <= self.rstar, self._g(hi),
                          torch.where(lo >= self.rstar, self._g(lo),
                                      torch.full_like(lo, self._g(torch.tensor(self.rstar)).item())))
        return out

    def _L_loc(self, dists: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """dists: (nq, N) distances to SVs; delta: (nq,) -> (nq,) local constants."""
        d = delta.unsqueeze(1)
        sup = self._sup_g_interval(dists - d, dists + d)          # (nq, N)
        return 2.0 * (sup * self.a.abs().unsqueeze(0)).sum(dim=1)

    # -- scores + distances ------------------------------------------
    @torch.no_grad()
    def scores_and_dists(self, Zq: torch.Tensor, chunk: int = 512) -> Tuple[torch.Tensor, torch.Tensor]:
        Zq = Zq.to(self.dev, torch.float64)
        if Zq.numel() and float(Zq.norm(dim=1).max()) > 1.0 + self.unit_ball_tol:
            raise ValueError("query features are outside the certified unit ball")
        fs, ds = [], []
        for s in range(0, Zq.shape[0], chunk):
            zc = Zq[s: s + chunk]
            sq = _pairwise_sq_dists_mm(zc, self.Z)
            k = torch.exp(-self.gamma * sq)
            fs.append((1.0 - 2.0 * (k @ self.a) + self.const).clamp_min(0.0))
            ds.append(sq.sqrt())
        return torch.cat(fs), torch.cat(ds)

    # -- feature-space certified radius (best of three routes) -------
    @staticmethod
    def _validate_threshold(tau: float) -> float:
        tau = float(tau)
        if not math.isfinite(tau) or tau < 0.0:
            raise ValueError("SVDD squared-distance threshold tau must be finite and >= 0")
        return tau

    def _hgamma(self, r: torch.Tensor) -> torch.Tensor:
        """Exact RBF RKHS chord induced by an Euclidean feature movement r."""
        r = r.to(self.dev, torch.float64).clamp_min(0.0)
        return (-2.0 * torch.expm1(-self.gamma * r * r)).clamp_min(0.0).sqrt()

    def _require_cap_geometry(self) -> None:
        if self.const < -1e-12:
            raise RuntimeError("cap geometry requires nonnegative ||C||_H^2")
        if self.const_drift_ > self.cap_const_tol:
            raise RuntimeError(
                "spherical-cap certification requires a synchronized exact "
                f"kernel state: |const_exact-const|={self.const_drift_:.3e} "
                f"> {self.cap_const_tol:.3e}. Call svdd.synchronize_exact_state() "
                "or refit_converged() before constructing the certifier."
            )

    @torch.no_grad()
    def metric_feature_radius(self, f: torch.Tensor, tau: float) -> torch.Tensor:
        """Reverse-triangle/RBF metric route in encoder-feature space.

        The route additionally uses the certified unit-ball diameter of the deployed
        encoder. If the radial gap exceeds the largest RKHS chord reachable by
        any two encoder features in that ball, the threshold is unreachable and
        the returned feature radius is +inf.
        """
        tau = self._validate_threshold(tau)
        f = f.to(self.dev, torch.float64).clamp_min(0.0)
        m_gap = (f.sqrt() - math.sqrt(tau)).abs()
        inner = (1.0 - m_gap.pow(2) / 2.0).clamp(min=1e-300, max=1.0)
        raw = (-torch.log(inner) / self.gamma).clamp_min(0.0).sqrt()
        hD = float(self._hgamma(torch.tensor(self.feature_diameter,
                                             device=self.dev)).item())
        unreachable = m_gap > hD + 1e-12
        return torch.where(unreachable,
                           torch.full_like(raw, float("inf")), raw)

    @torch.no_grad()
    def cap_feature_radius(self, f: torch.Tensor, tau: float) -> torch.Tensor:
        """Spherical-cap feature radius from the RBF unit-sphere geometry.

        Let c=||C||_H, theta be the angle between Phi(z) and C, and psi_tau
        the angular location of the threshold sphere. Crossing the threshold
        requires an RKHS angular movement alpha=|theta-psi_tau|. Because
        ||Phi(z)-Phi(z')|| = h_gamma(||z-z'||), the corresponding encoder-
        feature radius is sqrt(-log(cos(alpha))/gamma) whenever reachable.

        The cap is an outer relaxation of the actually reachable RBF image;
        this is sufficient for soundness. It is pointwise no looser than the
        reverse-triangle metric route.
        """
        tau = self._validate_threshold(tau)
        self._require_cap_geometry()
        f = f.to(self.dev, torch.float64).clamp_min(0.0)
        c2 = max(0.0, float(self.const))
        c = math.sqrt(c2)
        out = torch.empty_like(f)

        # C=0 => exact score f(z)=1 for every RBF feature, hence the deployed
        # threshold decision is constant (synchronization enforced above).
        if c <= 1e-14:
            return torch.full_like(f, float("inf"))

        fmin = (1.0 - c) ** 2
        fmax = (1.0 + c) ** 2
        if tau < fmin or tau >= fmax:
            # tau<fmin: always anomalous; tau>=fmax: always normal.
            return torch.full_like(f, float("inf"))

        cos_theta = ((1.0 + c2 - f) / (2.0 * c)).clamp(-1.0, 1.0)
        theta = torch.acos(cos_theta)
        cos_psi = max(-1.0, min(1.0, (1.0 + c2 - tau) / (2.0 * c)))
        psi = math.acos(cos_psi)
        alpha = (theta - psi).abs()
        cos_alpha = torch.cos(alpha).clamp(-1.0, 1.0)

        zero = alpha <= 1e-14
        # If the required encoder-feature displacement exceeds the certified
        # diameter, the boundary cannot be reached by any deployed feature.
        cos_reach = math.exp(-self.gamma * self.feature_diameter ** 2)
        unreachable = cos_alpha < cos_reach - 1e-15
        safe_cos = cos_alpha.clamp(min=1e-300, max=1.0)
        raw = (-torch.log(safe_cos) / self.gamma).clamp_min(0.0).sqrt()
        out.copy_(raw)
        out = torch.where(unreachable,
                          torch.full_like(out, float("inf")), out)
        out = torch.where(zero, torch.zeros_like(out), out)
        return out

    @torch.no_grad()
    def feature_radius(self, f: torch.Tensor, dists: torch.Tensor,
                       tau: float) -> torch.Tensor:
        """Best sound feature-space radius among metric, cap, and gradient routes."""
        tau = self._validate_threshold(tau)
        f = f.to(self.dev, torch.float64).clamp_min(0.0)
        r_met = self.metric_feature_radius(f, tau)
        r_cap = self.cap_feature_radius(f, tau)

        # Gradient route. Because deployed encoder features lie in the unit
        # ball, no actual feature displacement can exceed feature_diameter.
        gap = (f - tau).abs()
        Dvec = torch.full_like(gap, self.feature_diameter)
        at_D_ok = self._L_loc(dists, Dvec) * Dvec < gap
        lo = torch.zeros_like(gap)
        hi = Dvec.clone()
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            ok = self._L_loc(dists, mid) * mid < gap
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        r_grad = torch.where(at_D_ok,
                             torch.full_like(lo, float("inf")), lo)
        return torch.maximum(torch.maximum(r_met, r_cap), r_grad)

    # -- Dunkl--Williams per-input representation factor --------------
    def _lphi(self, R_pre: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Certified L_phi(x,eps) for SafeL2Norm using Dunkl--Williams.

        If R=||u(x)|| and R-L_pre*eps > tau_sn, all perturbed pre-features
        remain on the pure normalization branch and

            ||u/||u|| - v/||v||||
                <= 2 ||u-v|| / (||u||+||v||)
                <= 2 L_pre ||delta|| / (2R-L_pre eps).

        Otherwise the globally valid L_pre/tau_sn fallback is used.
        """
        R_pre = R_pre.to(self.dev, torch.float64)
        eps = eps.to(self.dev, torch.float64)
        global_fac = torch.full_like(R_pre, 1.0 / self.tau_sn)
        favorable = (R_pre - self.L_pre * eps) > self.tau_sn
        denom = 2.0 * R_pre - self.L_pre * eps
        dw_fac = 2.0 / torch.clamp(denom, min=1e-300)
        fac = torch.where(favorable,
                          torch.minimum(global_fac, dw_fac),
                          global_fac)
        return self.L_pre * fac

    @torch.no_grad()
    def input_radius(self, feat_rad: torch.Tensor,
                     R_pre: torch.Tensor) -> torch.Tensor:
        """Largest eps with L_phi(x,eps)*eps < feat_rad (monotone bisection)."""
        R_pre = R_pre.to(self.dev, torch.float64)
        feat_rad = feat_rad.to(self.dev, torch.float64)
        lo = torch.zeros_like(R_pre)
        hi = torch.full_like(R_pre, self.eps_max)
        inf_mask = torch.isinf(feat_rad)
        fr = torch.where(inf_mask, torch.full_like(feat_rad, 1e300), feat_rad)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            ok = self._lphi(R_pre, mid) * mid < fr
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        # eps_max is an evaluation/search cap, not a mathematical statement
        # that an infinite-radius sample has radius exactly eps_max.
        return torch.where(inf_mask, torch.full_like(lo, float("inf")), lo)

    @torch.no_grad()
    def cap_score_intervals(self, f: torch.Tensor,
                            dz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Threshold-free squared-score intervals from spherical-cap geometry."""
        self._require_cap_geometry()
        f = f.to(self.dev, torch.float64).clamp_min(0.0)
        dz = dz.to(self.dev, torch.float64).clamp_min(0.0)
        c2 = max(0.0, float(self.const))
        c = math.sqrt(c2)
        if c <= 1e-14:
            one = torch.ones_like(f)
            return one, one

        cos_theta = ((1.0 + c2 - f) / (2.0 * c)).clamp(-1.0, 1.0)
        theta = torch.acos(cos_theta)
        dz_eff = torch.minimum(dz, torch.full_like(dz, self.feature_diameter))
        h = self._hgamma(dz_eff).clamp(max=2.0)
        alpha = 2.0 * torch.asin((0.5 * h).clamp(0.0, 1.0))
        th_lo = (theta - alpha).clamp(min=0.0)
        th_hi = (theta + alpha).clamp(max=math.pi)
        lo = (1.0 + c2 - 2.0 * c * torch.cos(th_lo)).clamp_min(0.0)
        hi = (1.0 + c2 - 2.0 * c * torch.cos(th_hi)).clamp_min(0.0)
        return lo, hi

    # -- per-input score intervals at input radius eps ----------------
    @torch.no_grad()
    def score_intervals(self, f: torch.Tensor, dists: torch.Tensor,
                        R_pre: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Intersection of metric, spherical-cap, and local-gradient intervals."""
        if float(eps) < 0.0 or not math.isfinite(float(eps)):
            raise ValueError("eps must be finite and nonnegative")
        f = f.to(self.dev, torch.float64).clamp_min(0.0)
        eps_t = torch.full_like(f, float(eps))
        dz = self._lphi(R_pre.to(self.dev, torch.float64), eps_t) * eps_t
        dz_eff = torch.minimum(dz, torch.full_like(dz, self.feature_diameter))

        # Reverse-triangle metric interval in radial distance.
        m = self._hgamma(dz_eff)
        dH = f.sqrt()
        lo_m = (dH - m).clamp_min(0.0).pow(2)
        hi_m = (dH + m).pow(2)

        # Spherical-cap interval uses the fact that every exact RBF feature
        # has RKHS norm one. It is threshold-free and therefore directly
        # usable for certified AUROC.
        lo_c, hi_c = self.cap_score_intervals(f, dz_eff)

        # Local kernel-gradient interval.
        Ld = self._L_loc(dists, dz_eff) * dz_eff
        lo_g = (f - Ld).clamp_min(0.0)
        hi_g = f + Ld

        lo = torch.maximum(torch.maximum(lo_m, lo_c), lo_g)
        hi = torch.minimum(torch.minimum(hi_m, hi_c), hi_g)
        if bool((lo > hi + 2e-9).any()):
            worst = float((lo - hi).max())
            raise RuntimeError(
                "empty score-interval intersection; check synchronized "
                f"numerical state (worst inversion={worst:.3e})"
            )
        # Remove only sub-tolerance inversions caused by floating-point roundoff.
        lo = torch.minimum(lo, hi)
        return lo, hi

    # -- validated margin-band certification + rejection --------------
    @staticmethod
    def _validate_band(bN: float, bA: float) -> Tuple[float, float]:
        bN, bA = float(bN), float(bA)
        if not (math.isfinite(bN) and math.isfinite(bA)):
            raise ValueError("bN and bA must be finite")
        if bN < -1e-10:
            raise ValueError("invalid SVDD margin band: bN < 0")
        if bA < bN - 1e-10:
            raise ValueError("invalid SVDD margin band: bA < bN")
        return max(0.0, bN), max(bA, bN)

    def band_predict(self, f: torch.Tensor, bN: float, bA: float) -> torch.Tensor:
        """+1 normal (f <= bN), -1 anomalous (f >= bA), 0 abstain.
        Raises when the supplied squared-distance band is not geometric."""
        bN, bA = self._validate_band(bN, bA)
        return torch.where(f <= bN, 1, torch.where(f >= bA, -1, 0))

    @torch.no_grad()
    def band_certificates(self, f: torch.Tensor, dists: torch.Tensor,
                          R_pre: torch.Tensor, bN: float, bA: float):
        """Certified radii against the margin band (bN, bA) = (r2-rho2,
        r2+rho2). Returns (pred, rad_keep, rad_noflip):
          rad_keep   — decision preserved (incl. not falling into the band):
                       normals certified vs bN, anomalies vs bA; 0 on abstain.
          rad_noflip — decision not FLIPPED (may abstain): normals certified
                       vs bA, anomalies vs bN; 0 on abstain.
        Both reuse the best-of-three feature radius (metric, cap, gradient;
        non-crossing of a level set preserves the side the clean score is on)
        composed through the per-input SafeL2Norm bound."""
        bN, bA = self._validate_band(bN, bA)
        pred = self.band_predict(f, bN, bA)
        zeros = torch.zeros_like(f)
        rk_n = self.input_radius(self.feature_radius(f, dists, bN), R_pre)
        rk_a = self.input_radius(self.feature_radius(f, dists, bA), R_pre)
        rad_keep = torch.where(pred == 1, rk_n,
                    torch.where(pred == -1, rk_a, zeros))
        rad_noflip = torch.where(pred == 1, rk_a,
                      torch.where(pred == -1, rk_n, zeros))
        return pred, rad_keep, rad_noflip

    @staticmethod
    def certified_selective_metrics(pred: np.ndarray, rad_keep: np.ndarray,
                                    rad_noflip: np.ndarray, y: np.ndarray,
                                    eps: float) -> dict:
        """Coverage / certified selective risk at radius eps under the
        abstain-in-band rule. covered = decided AND keep-certified at eps;
        risk = wrong-decision fraction among covered; noflip_bacc = balanced
        accuracy counting abstentions as errors but crediting no-flip
        certificates (the conservative choice)."""
        pred = np.asarray(pred); y = np.asarray(y)
        covered = (pred != 0) & (rad_keep > eps)
        cov = float(covered.mean())
        risk = float((pred[covered] != y[covered]).mean()) if covered.any() else 0.0
        ok_nf = (pred == y) & (rad_noflip > eps)
        rec_n = float(ok_nf[y == 1].mean()) if (y == 1).any() else 0.0
        rec_a = float(ok_nf[y == -1].mean()) if (y == -1).any() else 0.0
        return {"coverage": cov, "selective_risk": risk,
                "noflip_bacc": 0.5 * (rec_n + rec_a)}

    # -- curves, global-scalar baseline, selection helper --------------
    @torch.no_grad()
    def certified_auc_curve(self, f: torch.Tensor, dists: torch.Tensor,
                            R_pre: torch.Tensor, y: np.ndarray,
                            eps_list) -> dict:
        out = {}
        for eps in eps_list:
            lo, hi = self.score_intervals(f, dists, R_pre, float(eps))
            out[float(eps)] = self.interval_certified_auc(
                lo.cpu().numpy(), hi.cpu().numpy(), np.asarray(y))
        return out

    def global_score_lipschitz(self, R_min: Optional[float] = None) -> float:
        """Single scalar L_s for the OCSDF-comparable global-shift baseline:
        L_glob * L_pre * kappa, with kappa = 1/tau (worst case) or the
        dataset-level 2/max(R_min, tau) if a verified minimum pre-norm is
        supplied. Per-input certificates are provably no looser."""
        kap = 1.0 / self.tau_sn if R_min is None else \
            min(1.0 / self.tau_sn, 2.0 / max(float(R_min), self.tau_sn))
        return float(self.L_glob) * float(self.L_pre) * kap

    @staticmethod
    def global_shift_certified_auc(scores: np.ndarray, y: np.ndarray,
                                   L_scalar: float, eps: float) -> float:
        """Pair certifies iff s_A - s_N > 2*L*eps (the OCSDF-style global
        condition). Baseline for the per-input interval metric."""
        s = np.asarray(scores, dtype=np.float64); y = np.asarray(y)
        sn = np.sort(s[y == 1]); sa = np.sort(s[y == -1])
        if len(sn) == 0 or len(sa) == 0:
            return 0.0
        thr = sn + 2.0 * L_scalar * eps
        cnt = len(sa) - np.searchsorted(sa, thr, side="right")
        return float(cnt.sum()) / (len(sn) * len(sa))

    @torch.no_grad()
    def val_certified_bacc(self, f: torch.Tensor, dists: torch.Tensor,
                           R_pre: torch.Tensor, tau: float, y: np.ndarray,
                           eps: float) -> float:
        """Certificate-aware model-selection metric:
        validation certified balanced accuracy at the target radius."""
        rad = self.input_radius(self.feature_radius(f, dists, tau), R_pre)
        return self.certified_balanced_accuracy(
            rad.cpu().numpy(), f.cpu().numpy(), tau, np.asarray(y), eps)

    # -- certified metrics --------------------------------------------
    @staticmethod
    def interval_certified_auc(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> float:
        """Fraction of (anomaly, normal) pairs with lo_A > hi_N. O(n log n)."""
        hiN = np.sort(hi[y == 1])
        loA = lo[y == -1]
        if len(hiN) == 0 or len(loA) == 0:
            return 0.5
        cert = np.searchsorted(hiN, loA, side="left").sum()
        return float(cert) / (len(hiN) * len(loA))

    @staticmethod
    def certified_balanced_accuracy(input_rad: np.ndarray, f: np.ndarray, tau: float,
                                    y: np.ndarray, eps: float) -> float:
        pred = np.where(f <= tau, 1, -1)
        cert_correct = (pred == y) & (input_rad > eps)
        accs = [cert_correct[y == c].mean() for c in (1, -1) if (y == c).any()]
        return float(np.mean(accs))


# =====================================================================
# l2-PGD on the deployed score (empirical verification of certificates)
# =====================================================================

# =====================================================================
# reporting + audit utilities
# =====================================================================

def certified_report(input_rad: np.ndarray, f: np.ndarray, tau: float,
                     y: np.ndarray, eps_grid, cap: Optional[float] = None) -> dict:
    """Per-side certified report. On a ~10/90 one-vs-rest split a POOLED
    radius median is essentially the anomaly-class median and can hide a
    collapse on normals — report each side. Radius stats are capped at
    `cap` (e.g. the target eps) so a few huge anomaly radii cannot inflate
    the summary."""
    f = np.asarray(f); y = np.asarray(y); r = np.asarray(input_rad, float)
    rc = np.minimum(r, cap) if cap is not None else r
    out = {}
    for name, m in (("normal", y == 1), ("anomaly", y == -1), ("pooled",
                                                              np.ones_like(y, bool))):
        if not m.any():
            continue
        correct = ((f[m] <= tau) == (y[m] == 1))
        out[name] = {"n": int(m.sum()),
                     "radius_median": float(np.median(rc[m])),
                     "radius_mean": float(rc[m].mean()),
                     "clean_recall": float(correct.mean())}
        for eps in eps_grid:
            out[name][f"cert_recall@{eps:.4f}"] = float(
                (correct & (r[m] > eps)).mean())
    return out


def branch_diagnostics(cert: "RBFCertifier", R_pre: torch.Tensor,
                       eps: float) -> dict:
    """Dunkl--Williams branch usage at radius eps.

    Reports the fraction of inputs whose whole eps-ball remains on the pure
    normalization branch, plus the radius where the global 1/tau fallback
    becomes necessary.
    """
    R = R_pre.to(torch.float64).cpu()
    switch = ((R - cert.tau_sn) / cert.L_pre).clamp_min(0.0)
    favorable = (R - cert.L_pre * eps) > cert.tau_sn
    eps_t = torch.full_like(R, float(eps))
    lphi = cert._lphi(R.to(cert.dev), eps_t.to(cert.dev)).cpu()
    return {"eps": float(eps),
            "frac_on_dw_branch": float(favorable.double().mean()),
            "switch_radius_median": float(switch.median()),
            "switch_radius_min": float(switch.min()),
            "L_phi_median": float(lphi.median()),
            "L_phi_max": float(lphi.max())}


def empirical_lipschitz(fn, X: torch.Tensor, n_points: int = 4,
                        iters: int = 15) -> float:
    """Lower bound on the Lipschitz constant of `fn` (a callable mapping a
    batch tensor to a batch tensor) via jvp/vjp power iteration, with a
    finite-difference fallback. Measure the map you cite: for comparison
    against lipschitz_pre(), pass backbone.pre_features — the FULL forward
    includes SafeL2Norm whose per-input gain legitimately reaches 1/tau and
    is NOT covered by L_pre."""
    best = 0.0
    for i in range(min(n_points, len(X))):
        x0 = X[i:i + 1]
        try:
            from torch.func import jvp, vjp
            v = torch.randn_like(x0); v = v / v.norm().clamp_min(1e-12)
            sig = 0.0
            for _ in range(iters):
                _, u = jvp(fn, (x0,), (v,))
                _, vjp_fn = vjp(fn, x0)
                (w,) = vjp_fn(u)
                sig = float(u.norm().detach())
                v = w / w.norm().clamp_min(1e-12)
            best = max(best, sig)
        except Exception:
            with torch.no_grad():
                for _ in range(iters):
                    d = torch.randn_like(x0); d = d / d.norm().clamp_min(1e-12)
                    h = 1e-3
                    best = max(best, float((fn(x0 + h * d) - fn(x0)).norm() / h))
    return best


def audit_backbone(backbone: nn.Module, X: torch.Tensor,
                   n_points: int = 4, iters: int = 15) -> dict:
    """Apples-to-apples audit: empirical PRE-NORMALISATION Lipschitz vs the
    declared lipschitz_pre(), with the SafeL2Norm per-input factor reported
    separately (it belongs to the certificate's kappa, not to L_pre)."""
    backbone.eval()
    emp_pre = empirical_lipschitz(lambda z: backbone.pre_features(z),
                                  X, n_points, iters)
    with torch.no_grad():
        R = backbone.pre_features(X[:256].to(next(backbone.parameters()).device)
                                  ).norm(dim=1)
        tau = float(getattr(backbone, "tau_sn", 0.05))
        # Dunkl--Williams small-budget factor: at eps=0 the favorable
        # branch is min(1/tau, 1/R).
        kap = torch.minimum(torch.full_like(R, 1.0 / tau),
                            1.0 / R.clamp(min=tau))
    dec = float(backbone.lipschitz_pre())
    return {"emp_lipschitz_pre": emp_pre, "declared_L_pre": dec,
            "utilisation": emp_pre / max(dec, 1e-12),
            "kappa_median": float(kap.median()),
            "kappa_max": float(kap.max()),
            "R_pre_min": float(R.min())}


def l2_pgd_attack(backbone: nn.Module, svdd: LargeMarginLpSVDD_FW,
                  x: torch.Tensor, y_pm1: Optional[torch.Tensor], eps: float,
                  steps: int = 50, restarts: int = 3,
                  step_frac: float = 0.25, target_mode: str = "label",
                  threshold: Optional[float] = None,
                  return_examples: bool = False):
    """Bidirectional multi-restart l2-PGD on the deployed SVDD score.

    target_mode="label" (robustness/AUROC mode):
        y=+1 normal -> maximize f; y=-1 anomaly -> minimize f.

    target_mode="decision" (theorem-validation mode):
        choose the direction from the CLEAN deployed threshold decision,
        independently of the ground-truth label. Clean-normal predictions are
        pushed upward and clean-anomalous predictions downward. This is the
        correct empirical stress test for the theorem's decision-preservation
        statement, including clean-misclassified samples.

    Returns the strongest adversarial score found for each sample. If
    return_examples=True, returns (scores, adversarial_examples), which is
    useful for auditing every inequality in the deterministic theorem.
    """
    if target_mode not in ("label", "decision"):
        raise ValueError('target_mode must be "label" or "decision"')
    if eps < 0.0 or not math.isfinite(float(eps)):
        raise ValueError("eps must be finite and nonnegative")
    backbone.eval()
    device = x.device
    with torch.no_grad():
        clean = svdd.decision_function_torch(backbone(x)).to(torch.float64)
    if target_mode == "label":
        if y_pm1 is None:
            raise ValueError("y_pm1 is required for target_mode='label'")
        sign = torch.where(y_pm1.to(device) == 1, 1.0, -1.0).to(device)
    else:
        tau = float(svdd.r2_) if threshold is None else float(threshold)
        if not math.isfinite(tau) or tau < 0.0:
            raise ValueError("decision-targeted PGD requires finite tau >= 0")
        sign = torch.where(clean <= tau, 1.0, -1.0).to(device)

    best = clean.clone()
    best_x = x.detach().clone()
    for r in range(max(1, int(restarts))):
        delta = torch.randn_like(x) if r > 0 else torch.zeros_like(x)
        if r > 0 and eps > 0.0:
            flat = delta.flatten(1)
            delta = (flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
                     * (eps * torch.rand(x.shape[0], 1, device=device))).view_as(x)
        delta = ((x + delta).clamp(0, 1) - x).detach().requires_grad_(True)
        for _ in range(max(0, int(steps))):
            scores = svdd.decision_function_torch(backbone(x + delta))
            loss = (scores.to(torch.float32) * sign).sum()
            grad, = torch.autograd.grad(loss, delta)
            g = grad.flatten(1)
            g = g / g.norm(dim=1, keepdim=True).clamp_min(1e-12)
            with torch.no_grad():
                delta += (step_frac * eps) * g.view_as(delta)
                flat = delta.flatten(1)
                n = flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
                delta.copy_((flat * torch.clamp(eps / n, max=1.0)).view_as(delta))
                delta.copy_((x + delta).clamp(0, 1) - x)
            delta.requires_grad_(True)
        with torch.no_grad():
            sc = svdd.decision_function_torch(
                backbone(x + delta.detach())).to(torch.float64)
            worse = (sc - best) * sign.to(torch.float64) > 0
            best = torch.where(worse, sc, best)
            view = worse.view(-1, *([1] * (x.ndim - 1)))
            cand_x = (x + delta.detach()).clamp(0, 1)
            best_x = torch.where(view, cand_x, best_x)
    return (best, best_x) if return_examples else best


# =====================================================================
# Self-test (run `python3 core/certifier.py` on any torch machine)
# =====================================================================

def _self_test(device: str = "cpu") -> list:
    torch.manual_seed(0)
    fails = []

    def check(name, ok, detail=""):
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails.append(name)

    dev = torch.device(device)

    # 1. exact FFT conv norm vs explicit operator matrix (unit-vector probing)
    conv = SNCircularConv2d(2, 3, 3, spatial=6).to(dev).eval()
    with torch.no_grad():
        conv.bias.zero_()
        cols = []
        for c in range(2):
            for yy in range(6):
                for xx in range(6):
                    e = torch.zeros(1, 2, 6, 6, device=dev)
                    e[0, c, yy, xx] = 1.0
                    cols.append(conv(e).flatten())
        M = torch.stack(cols, dim=1).double()
        explicit = torch.linalg.svdvals(M)[0].item()
    declared = conv.exact_lipschitz()
    check("conv: explicit op norm <= declared exact norm (+1e-6)",
          explicit <= declared * (1 + 1e-6), f"explicit={explicit:.8f} declared={declared:.8f}")

    # 2. MaxMin 1-Lipschitz
    mm = MaxMin()
    u, v = torch.randn(4000, 8), torch.randn(4000, 8)
    r = (mm(u) - mm(v)).norm(dim=1) / (u - v).norm(dim=1).clamp_min(1e-12)
    check("MaxMin 1-Lipschitz", float(r.max()) <= 1 + 1e-6, f"worst={float(r.max()):.6f}")

    # 3. backbone empirical Lipschitz <= L_pre (pre-normalisation stack)
    bb = LipschitzBackbone(in_ch=1, width=8, feat_dim=32).to(dev).eval()
    Lpre = bb.lipschitz_pre()
    with torch.no_grad():
        x1 = torch.rand(64, 1, 32, 32, device=dev)
        x2 = (x1 + 0.05 * torch.randn_like(x1)).clamp(0, 1)
        num = (bb.pre_features(x1) - bb.pre_features(x2)).norm(dim=1)
        den = (x1 - x2).flatten(1).norm(dim=1).clamp_min(1e-12)
        ratio = float((num / den).max())
    check("backbone: empirical Lipschitz <= certified L_pre",
          ratio <= Lpre * (1 + 1e-4), f"empirical={ratio:.4f} L_pre={Lpre:.4f}")
    with torch.no_grad():
        check("backbone features in unit ball",
              float(bb(x1).norm(dim=1).max()) <= 1 + 1e-5)

    # regression: the certified_adv pattern -- clean forward, several extra
    # grad-enabled forwards (PGD inner loop + adversarial scoring), THEN the
    # clean term's backward (no in-graph sigma copy_ may occur).
    try:
        bb.train()
        xb_r = torch.rand(8, 1, 32, 32, device=dev)
        loss_clean = bb(xb_r).square().sum()
        for _ in range(3):                     # mimic PGD inner forwards
            dlt = torch.zeros_like(xb_r, requires_grad=True)
            s = bb(xb_r + dlt).sum()
            torch.autograd.grad(s, dlt)
        loss_clean.backward()
        bb.zero_grad(set_to_none=True)
        adv_ok = True
    except RuntimeError as e:
        adv_ok = False
        print("   adv-pattern error:", e)
    finally:
        bb.eval()
    check("multi-forward-then-backward (certified_adv pattern) safe", adv_ok)

    # 4. end-to-end certification soundness on synthetic data
    n_tr = 160
    y_tr = torch.cat([torch.ones(120), -torch.ones(40)]).long().to(dev)
    x_tr = torch.rand(n_tr, 1, 32, 32, device=dev)
    x_tr[y_tr == -1] = (x_tr[y_tr == -1] + 0.8).clamp(0, 1)   # separable-ish
    with torch.no_grad():
        Ztr = bb(x_tr).double()
    svdd = LargeMarginLpSVDD_FW(gamma="auto", p=2.0, nu=1.2, max_fw_iter=300,
                                device=device, dtype=torch.float64)
    svdd.update_beta_fw(Ztr, y_tr, reset_beta=True)

    # primal recovery diagnostics and slack-map comparison
    check("module version tag", __version__ == "6.3")
    ratio = (svdd.epsilons_fenchel_ / svdd.epsilons_paper_.clamp_min(1e-300))
    check("fenchel slack ratio == 2^{1/(p-1)}",
          bool(torch.allclose(ratio, torch.full_like(ratio, 2.0 ** (1.0 / (svdd.p - 1.0))))),
          f"ratio={float(ratio.mean()):.6f}")
    check("default deploys the Eq.(6) slack map",
          svdd.fenchel_slack_fix is False
          and bool(torch.equal(svdd.epsilons_, svdd.epsilons_paper_)))
    # Large-p numerical regression: theoretical beta=0 must remain exactly
    # zero in both the lp gradient and recovered paper slack.
    svdd_p100 = LargeMarginLpSVDD_FW(gamma=1.0, p=100.0, nu=1.2,
                                     max_fw_iter=1, device=device,
                                     dtype=torch.float64)
    y_p100 = torch.tensor([1, 1, -1, -1], device=dev)
    svdd_p100._initialize_dual(y_p100)
    b_probe = torch.zeros(4, device=dev, dtype=torch.float64)
    g_probe = svdd_p100._grad_lp(b_probe)
    svdd_p100.beta_ = b_probe.clone()
    svdd_p100._compute_epsilons()
    check("large-p exact-zero beta gives exact-zero gradient/slack",
          bool(torch.equal(g_probe, torch.zeros_like(g_probe)))
          and bool(torch.equal(svdd_p100.epsilons_paper_,
                               torch.zeros_like(svdd_p100.epsilons_paper_))))
    check("recovery diagnostics recorded",
          isinstance(svdd.recovery_fallback_, bool)
          and svdd.r2_raw_ is not None and svdd.rho2_raw_ is not None,
          f"fallback={svdd.recovery_fallback_} n_sv=({svdd.n_sv_pos_},{svdd.n_sv_neg_})")
    r2p, rho2p = svdd.recover_r2_rho2_primal()
    check("constrained primal recovery is finite and geometric",
          math.isfinite(r2p) and math.isfinite(rho2p)
          and r2p >= -1e-12 and rho2p >= -1e-12
          and svdd.primal_recovery_valid_ is True,
          f"r2={r2p:.6f} rho2={rho2p:.6f} bN={svdd.primal_bN_:.6f} "
          f"bA={svdd.primal_bA_:.6f}")
    # primal objective at the primal-consistent point must be <= at (r2_, rho2_)
    with torch.no_grad():
        ftr = 1.0 - 2.0 * svdd.cached_K_beta_t_ + svdd.const_
        tp = (svdd.t_ == 1)

        def pobj(r2v, rho2v):
            return float(r2v - svdd.nu * rho2v
                         + svdd.c1 * torch.relu(ftr[tp] - (r2v - rho2v)).pow(svdd.p).sum()
                         + svdd.c2 * torch.relu((r2v + rho2v) - ftr[~tp]).pow(svdd.p).sum())
    check("primal recovery is a (weak) improvement",
          pobj(r2p, rho2p) <= pobj(float(svdd.r2_), float(svdd.rho2_)) + 1e-9,
          f"obj(primal)={pobj(r2p, rho2p):.6f} obj(reported)={pobj(float(svdd.r2_), float(svdd.rho2_)):.6f}")

    # line-search Frank-Wolfe (default rule) vs classical fixed schedule
    svdd_fx = LargeMarginLpSVDD_FW(gamma=float(svdd.gamma_used_), p=2.0, nu=1.2,
                                   max_fw_iter=300, device=device,
                                   dtype=torch.float64, step_rule="fixed")
    svdd_fx.update_beta_fw(Ztr, y_tr, reset_beta=True)

    def dual_obj(m):
        b = m.beta_
        bt = b * m.t_
        Kd_full = compute_rbf_kernel(m.X_train_, float(m.gamma_used_))
        lq = (m.c1_bar_ * (2.0 * b[m.t_ == 1]).pow(m.q_).sum()
              + m.c2_bar_ * (2.0 * b[m.t_ == -1]).pow(m.q_).sum())
        return float(lq + bt @ (Kd_full @ bt))

    check("line-search dual objective <= fixed schedule (equal iters)",
          dual_obj(svdd) <= dual_obj(svdd_fx) + 1e-10,
          f"ls={dual_obj(svdd):.8f} fixed={dual_obj(svdd_fx):.8f}")
    check("line-search feasibility (beta>=0, 1'b=nu, t'b=1)",
          bool((svdd.beta_ >= -1e-12).all())
          and abs(float(svdd.beta_.sum()) - svdd.nu) < 1e-9
          and abs(float((svdd.beta_ * svdd.t_).sum()) - 1.0) < 1e-9)
    check("fw diagnostics recorded (iters > 0, gap finite)",
          svdd.fw_iters_run_ > 0 and math.isfinite(svdd.fw_gap_last_),
          f"iters={svdd.fw_iters_run_} gap={svdd.fw_gap_last_:.3e} "
          f"gamma_last={svdd.fw_gamma_last_:.3e}")

    # closed-form step equals a dense grid argmin along the segment, taken at
    # a NON-converged state (the fixed-schedule iterate, gap typically > 0)
    with torch.no_grad():
        m = svdd_fx
        Kd_full = compute_rbf_kernel(m.X_train_, float(m.gamma_used_))
        bt = m.beta_ * m.t_
        Kbt = Kd_full @ bt
        g = 2.0 * (Kbt * m.t_) + m._grad_lp(m.beta_)
        pos_i = (y_tr == 1).nonzero(as_tuple=True)[0]
        neg_i = (y_tr == -1).nonzero(as_tuple=True)[0]
        kp = pos_i[torch.argmin(g[pos_i])]
        kn = neg_i[torch.argmin(g[neg_i])]
        yv = torch.zeros_like(m.beta_)
        yv[kp] = (m.nu + 1.0) / 2.0
        yv[kn] = (m.nu - 1.0) / 2.0
        gap_t = float(torch.dot(m.beta_ - yv, g))
        if gap_t > 0:
            Kyt = (m.nu + 1.0) / 2.0 * Kd_full[:, kp] \
                - (m.nu - 1.0) / 2.0 * Kd_full[:, kn]
            g_cf = m._fw_line_search(gap_t, yv, Kyt, bt, Kbt, itr=1)
            dseg = yv - m.beta_
            grid = torch.linspace(0.0, 1.0, 2001, dtype=torch.float64, device=dev)
            vals = []
            for gg in grid:
                b2 = m.beta_ + gg * dseg
                bt2 = b2 * m.t_
                lq = (m.c1_bar_ * (2.0 * b2[m.t_ == 1]).pow(m.q_).sum()
                      + m.c2_bar_ * (2.0 * b2[m.t_ == -1]).pow(m.q_).sum())
                vals.append(float(lq + bt2 @ (Kd_full @ bt2)))
            g_grid = float(grid[int(np.argmin(np.array(vals)))])
            check("closed-form line-search step == dense grid argmin",
                  abs(g_cf - g_grid) < 6e-4, f"cf={g_cf:.6f} grid={g_grid:.6f}")
        else:
            check("closed-form line-search step == dense grid argmin", True,
                  "(fixed iterate already optimal; skipped)")

    cert = RBFCertifier(svdd, L_pre=Lpre, tau_sn=bb.tau_sn)
    check("certifier const drift vs solver < 1e-8",
          cert.const_drift_ < 1e-8, f"drift={cert.const_drift_:.3e}")
    tau = float(svdd.r2_)

    x_te = torch.rand(48, 1, 32, 32, device=dev)
    x_te[24:] = (x_te[24:] + 0.8).clamp(0, 1)
    with torch.no_grad():
        Zte = bb(x_te).double()
        Rpre = bb.pre_features(x_te).norm(dim=1).double()
    f, dists = cert.scores_and_dists(Zte)
    frad = cert.feature_radius(f, dists, tau)
    irad = cert.input_radius(frad, Rpre)
    rmet = cert.metric_feature_radius(f, tau)
    rcap = cert.cap_feature_radius(f, tau)
    check("cap radius pointwise >= metric radius",
          bool(((rcap >= rmet - 1e-10) | (torch.isinf(rcap) & torch.isinf(rmet))).all()),
          f"min(cap-metric finite)={float((rcap[torch.isfinite(rcap)&torch.isfinite(rmet)]-rmet[torch.isfinite(rcap)&torch.isfinite(rmet)]).min()) if bool((torch.isfinite(rcap)&torch.isfinite(rmet)).any()) else float('nan'):.3e}")
    check("combined feature radius >= cap and metric",
          bool(((frad >= rcap - 1e-10) | torch.isinf(frad)).all())
          and bool(((frad >= rmet - 1e-10) | torch.isinf(frad)).all()))
    _c = math.sqrt(max(0.0, cert.const))
    if _c > 1e-10:
        _theta_syn = torch.linspace(0.15, math.pi - 0.15, 31,
                                    dtype=torch.float64, device=dev)
        _f_syn = 1.0 + _c * _c - 2.0 * _c * torch.cos(_theta_syn)
        _tau_syn = 1.0 + _c * _c  # psi_tau = pi/2
        _rm_syn = cert.metric_feature_radius(_f_syn, _tau_syn)
        _rc_syn = cert.cap_feature_radius(_f_syn, _tau_syn)
        _fin = torch.isfinite(_rm_syn) & torch.isfinite(_rc_syn)
        check("cap dominance on finite synthetic angular cases",
              bool(_fin.any())
              and bool((_rc_syn[_fin] >= _rm_syn[_fin] - 1e-10).all()),
              f"finite_cases={int(_fin.sum())}")
    else:
        check("cap dominance on finite synthetic angular cases", True,
              "center degenerate; skipped")
    check("gradient-route feature radius >= global-constant radius",
          bool((frad + 1e-12 >= 0.999 * (f - tau).abs() / cert.L_glob).all()))

    # feature-space probes at 0.999*feature_radius never flip
    ok = True
    side = (f <= tau)
    for i in range(Zte.shape[0]):
        if not torch.isfinite(frad[i]):
            continue
        for _ in range(25):
            d = torch.randn_like(Zte[i]); d /= d.norm()
            z2 = Zte[i] + 0.999 * frad[i] * d
            if z2.norm() > 1:
                z2 = z2 / z2.norm()
            f2 = cert.scores_and_dists(z2.unsqueeze(0))[0][0]
            ok &= bool((f2 <= tau) == side[i])
    check("feature-space probes at 0.999*radius never flip", ok)

    # input-space PGD at 0.98*input_radius never flips certified decisions
    eps_probe = float(irad.median().clamp(min=1e-4, max=1.0))
    adv = l2_pgd_attack(bb, svdd, x_te, None, eps_probe,
                        steps=25, restarts=2, target_mode="decision",
                        threshold=tau)
    certified = (irad > eps_probe).cpu().numpy()
    flipped = ((adv.cpu().numpy() <= tau) != side.cpu().numpy())
    viol = int((certified & flipped).sum())
    check("decision-targeted PGD never flips a certified sample", viol == 0, f"violations={viol}")

    # interval AUC: eps=0 equals strict clean AUC; dominates global shift.
    # Use the CONSTRUCTION ground-truth labels (always both classes); the
    # side-derived labels can be single-class when the random contracted
    # backbone puts every probe on one side of tau (empty-slice NaN).
    y_np = np.r_[np.ones(24, dtype=np.int64), -np.ones(24, dtype=np.int64)]
    f_np = f.cpu().numpy()
    lo0, hi0 = f_np, f_np
    clean_strict = float((f_np[y_np == -1][:, None] > f_np[y_np == 1][None, :]).mean())
    check("interval AUC at eps=0 == strict clean AUC",
          abs(RBFCertifier.interval_certified_auc(lo0, hi0, y_np) - clean_strict) < 1e-12)
    _eps_int = 0.05
    _eps_t = torch.full_like(f, _eps_int)
    _dz = cert._lphi(Rpre, _eps_t) * _eps_t
    _dz_eff = torch.minimum(_dz, torch.full_like(_dz, cert.feature_diameter))
    _m = cert._hgamma(_dz_eff)
    _sm = f.sqrt()
    _lo_metric = (_sm - _m).clamp_min(0.0).pow(2)
    _hi_metric = (_sm + _m).pow(2)
    _lo_cap, _hi_cap = cert.cap_score_intervals(f, _dz_eff)
    check("cap intervals are contained in reverse-triangle intervals",
          bool((_lo_cap >= _lo_metric - 2e-9).all())
          and bool((_hi_cap <= _hi_metric + 2e-9).all()))
    lo, hi = cert.score_intervals(f, dists, Rpre, eps=_eps_int)
    lo_np, hi_np = lo.cpu().numpy(), hi.cpu().numpy()
    Dm = float((hi_np - f_np).max())
    glob = float(((f_np[y_np == -1][:, None] - Dm) > (f_np[y_np == 1][None, :] + Dm)).mean())
    ia = RBFCertifier.interval_certified_auc(lo_np, hi_np, y_np)
    check("interval certified AUC >= global-shift certified AUC", ia >= glob - 1e-12,
          f"interval={ia:.4f} global={glob:.4f}")

    # ---- Dunkl--Williams safe-normalization regression --------
    _R = torch.tensor([0.06, 0.50], dtype=torch.float64, device=dev)
    _e_small = torch.tensor([1e-4, 1e-4], dtype=torch.float64, device=dev)
    _e_big = torch.tensor([0.20, 0.20], dtype=torch.float64, device=dev)
    _l_small = cert._lphi(_R, _e_small)
    _l_big = cert._lphi(_R, _e_big)
    _exp0 = cert.L_pre * min(
        1.0 / cert.tau_sn,
        2.0 / (2.0 * float(_R[0]) - cert.L_pre * float(_e_small[0])))
    _exp1 = cert.L_pre * min(
        1.0 / cert.tau_sn,
        2.0 / (2.0 * float(_R[1]) - cert.L_pre * float(_e_small[1])))
    check("DW branch: exact favorable factor",
          abs(float(_l_small[0]) - _exp0) < 1e-9
          and abs(float(_l_small[1]) - _exp1) < 1e-9)
    check("DW branch: 1/tau fallback when r_min <= tau",
          abs(float(_l_big[0]) - cert.L_pre / cert.tau_sn) < 1e-9,
          f"lphi={float(_l_big[0]):.4f} expected={cert.L_pre/cert.tau_sn:.4f}")
    check("DW branch: L_phi(x,eps)*eps nondecreasing",
          bool((_l_big * _e_big >= _l_small * _e_small - 1e-12).all()))

    # Direct randomized Dunkl--Williams inequality check.
    _u = torch.randn(10000, 9, dtype=torch.float64, device=dev)
    _v = torch.randn(10000, 9, dtype=torch.float64, device=dev)
    _nu = _u.norm(dim=1).clamp_min(1e-12)
    _nv = _v.norm(dim=1).clamp_min(1e-12)
    _lhs = (_u / _nu[:, None] - _v / _nv[:, None]).norm(dim=1)
    _rhs = 2.0 * (_u - _v).norm(dim=1) / (_nu + _nv)
    check("Dunkl-Williams inequality randomized audit",
          bool((_lhs <= _rhs + 1e-12).all()),
          f"worst slack={float((_rhs-_lhs).min()):.3e}")

    # ---- pairwise FW converges and dominates ------------------
    svdd_pw = LargeMarginLpSVDD_FW(gamma=float(svdd.gamma_used_), p=2.0,
                                   nu=1.2, max_fw_iter=5000, tol=1e-10,
                                   device=device, dtype=torch.float64,
                                   step_rule="pairwise")
    svdd_pw.update_beta_fw(Ztr, y_tr, reset_beta=True)
    check("pairwise FW: near-optimal gap on tiny problem",
          svdd_pw.fw_gap_last_ < 1e-6, f"gap={svdd_pw.fw_gap_last_:.3e}")
    check("pairwise FW: feasibility preserved",
          bool((svdd_pw.beta_ >= -1e-12).all())
          and abs(float(svdd_pw.beta_.sum()) - svdd_pw.nu) < 1e-9
          and abs(float((svdd_pw.beta_ * svdd_pw.t_).sum()) - 1.0) < 1e-9)
    check("pairwise FW: dual objective <= line-search solution",
          dual_obj(svdd_pw) <= dual_obj(svdd) + 1e-10,
          f"pw={dual_obj(svdd_pw):.8f} ls={dual_obj(svdd):.8f}")
    _gap_before = float(svdd_pw.fw_gap_last_)
    _gap_end = svdd_pw.refit_converged(Ztr, y_tr, iters=2000, tol=1e-10)
    check("refit_converged: final gap recomputed and not worse",
          _gap_end <= _gap_before + 1e-12
          and abs(_gap_end - svdd_pw.fw_gap_last_) < 1e-15
          and svdd_pw.step_rule == "pairwise",
          f"before={_gap_before:.3e} after={_gap_end:.3e}")
    _r2pw, _rhopw = svdd_pw.recover_r2_rho2_primal()
    check("constrained primal validity recorded",
          svdd_pw.primal_recovery_valid_ is True
          and _r2pw >= 0 and _rhopw >= 0)
    check("converged paper-KKT agrees with constrained primal",
          abs(float(svdd_pw.r2_) - _r2pw) < 2e-5
          and abs(float(svdd_pw.rho2_) - _rhopw) < 2e-5,
          f"KKT=({float(svdd_pw.r2_):.6f},{float(svdd_pw.rho2_):.6f}) "
          f"primal=({_r2pw:.6f},{_rhopw:.6f}) gap={_gap_end:.3e}")
    check("exact-state synchronization removes const drift",
          RBFCertifier(svdd_pw, L_pre=Lpre, tau_sn=bb.tau_sn).const_drift_ < 1e-10)

    # ---- Bjorck / Cayley exact-norm probes --------------------
    bl = BjorckLinear(12, 6).to(dev).eval()
    with torch.no_grad():
        _s = torch.linalg.matrix_norm(bl._ortho(), 2)
        _E = torch.eye(12, device=dev)
        _real = torch.linalg.matrix_norm(bl(_E) - (bl(torch.zeros(1, 12,
                device=dev)) if bl.bias is not None else 0.0), 2).detach()
    check("Bjorck: realized op norm <= declared 1.0",
          float(_real) <= 1.0 + 1e-5, f"sigma={float(_real):.6f}")
    cc = CayleyCircularConv2d(2, 3, 3, spatial=6).to(dev).eval()
    with torch.no_grad():
        cols = []
        for c in range(2):
            for yy in range(6):
                for xx in range(6):
                    e = torch.zeros(1, 2, 6, 6, device=dev)
                    e[0, c, yy, xx] = 1.0
                    cols.append(cc(e).flatten())
        Mc = torch.stack(cols, dim=1).double()
        cc_norm = float(torch.linalg.svdvals(Mc)[0])
    check("Cayley conv: explicit op norm <= declared 1.0",
          cc_norm <= 1.0 + 1e-5, f"explicit={cc_norm:.6f}")
    cbb = CayleyLipschitzBackbone(in_ch=1, width=8, feat_dim=32).to(dev).eval()
    with torch.no_grad():
        xa = torch.rand(32, 1, 32, 32, device=dev)
        xb2 = (xa + 0.05 * torch.randn_like(xa)).clamp(0, 1)
        _num = (cbb.pre_features(xa) - cbb.pre_features(xb2)).norm(dim=1)
        _den = (xa - xb2).flatten(1).norm(dim=1).clamp_min(1e-12)
        _ratio = float((_num / _den).max())
    _Lc = cbb.lipschitz_pre()
    check("Cayley backbone: empirical <= certified L_pre, unit ball",
          _ratio <= _Lc * (1 + 1e-4)
          and float(cbb(xa).norm(dim=1).max().detach()) <= 1 + 1e-5,
          f"emp={_ratio:.4f} L_pre={_Lc:.4f}")
    _aud = audit_backbone(cbb, xa.cpu(), n_points=2, iters=8)
    check("audit_backbone: pre-norm probe below declared",
          _aud["emp_lipschitz_pre"] <= _aud["declared_L_pre"] * (1 + 1e-3),
          f"emp={_aud['emp_lipschitz_pre']:.4f} "
          f"decl={_aud['declared_L_pre']:.4f} util={_aud['utilisation']:.3f}")

    # ---- general-p pairwise refit ------------------------------
    # On a tiny fixed-feature problem, the new general-p pairwise exact line
    # search should converge much more tightly than standard FW at equal
    # iteration budget while preserving feasibility.
    torch.manual_seed(703)
    _Zgp = torch.randn(30, 5, dtype=torch.float64, device=dev)
    _Zgp = _Zgp / _Zgp.norm(dim=1, keepdim=True).clamp_min(1e-12)
    _ygp = torch.cat([torch.ones(20), -torch.ones(10)]).long().to(dev)
    _gp = LargeMarginLpSVDD_FW(
        gamma=0.5, p=1.1, nu=1.2, max_fw_iter=500, tol=1e-7,
        device=device, dtype=torch.float64, step_rule="pairwise"
    )
    _gp.update_beta_fw(_Zgp, _ygp, reset_beta=True)
    _ggp = _gp.synchronize_exact_state()
    check("general-p pairwise: p=1.1 reaches tight FW gap",
          _ggp <= 1e-6, f"gap={_ggp:.3e} iters={_gp.fw_iters_run_}")
    check("general-p pairwise: feasibility preserved",
          float(_gp.beta_.min()) >= -1e-12
          and abs(float(_gp.beta_[_gp.t_ == 1].sum()) - 1.1) < 1e-10
          and abs(float(_gp.beta_[_gp.t_ == -1].sum()) - 0.1) < 1e-10)

    # ---- validated band certificates --------------------------
    # Use an explicitly valid nonnegative score band for API consistency;
    # the recovered primal band may legitimately have bN<0 under the original
    # DLM-SVDD constraints, in which case it is not a useful rejection band.
    _bN = max(0.0, 0.8 * float(svdd.r2_))
    _bA = max(_bN, 1.2 * float(svdd.r2_))
    _pred, _rk, _rnf = cert.band_certificates(f, dists, Rpre, _bN, _bA)
    _rn_direct = cert.input_radius(cert.feature_radius(f, dists, _bN), Rpre)
    _mask_n = _pred == 1
    check("band: keep-radius equals own-boundary radius (normals)",
          bool(torch.allclose(_rk[_mask_n], _rn_direct[_mask_n],
                              atol=1e-10)) if _mask_n.any() else True)
    check("band: abstain samples carry zero radii",
          bool((_rk[_pred == 0] == 0).all())
          and bool((_rnf[_pred == 0] == 0).all()))
    _y_band = torch.cat([torch.ones(24), -torch.ones(24)]).long()
    _sm = RBFCertifier.certified_selective_metrics(
        _pred.cpu().numpy(), _rk.cpu().numpy(), _rnf.cpu().numpy(),
        _y_band.numpy(), 0.01)
    check("band: selective metrics well-formed",
          0.0 <= _sm["coverage"] <= 1.0 and 0.0 <= _sm["noflip_bacc"] <= 1.0)
    try:
        cert.band_predict(f, -0.1, 0.2)
        _invalid_band_rejected = False
    except ValueError:
        _invalid_band_rejected = True
    check("band: invalid negative inner boundary rejected",
          _invalid_band_rejected)

    # ---- persistence round trips (scores must survive save->load
    # unchanged; no refit anywhere) --------------------------------------
    import os as _os
    import tempfile as _tempfile
    with _tempfile.TemporaryDirectory() as _td:
        _ps = _os.path.join(_td, "svdd_final.pt")
        svdd.save(_ps)
        svdd_r = LargeMarginLpSVDD_FW.load(_ps, device=device)
        with torch.no_grad():
            s_a = svdd.decision_function_torch(Zte)
            s_b = svdd_r.decision_function_torch(Zte)
        check("svdd save/load: identical scores",
              bool(torch.allclose(s_a, s_b, rtol=0.0, atol=1e-12)),
              f"max|diff|={float((s_a - s_b).abs().max()):.3e}")
        check("svdd save/load: r2/rho2/diagnostics preserved",
              float(svdd_r.r2_) == float(svdd.r2_)
              and float(svdd_r.rho2_) == float(svdd.rho2_)
              and svdd_r.recovery_fallback_ == svdd.recovery_fallback_
              and svdd_r.cached_K_beta_t_ is not None)
        _r2p_a = svdd.recover_r2_rho2_primal()
        _r2p_b = svdd_r.recover_r2_rho2_primal()
        check("svdd save/load: primal recovery works on loaded object",
              abs(_r2p_a[0] - _r2p_b[0]) < 1e-8
              and abs(_r2p_a[1] - _r2p_b[1]) < 1e-8)

        _pd = _os.path.join(_td, "detector.pt")
        save_detector(bb, svdd, _pd, meta={"note": "self-test"})
        bb_r, svdd_d, _meta = load_detector(_pd, device=device)
        with torch.no_grad():
            f_a = bb(x_te)
            f_b = bb_r(x_te)
            sc_a = svdd.decision_function_torch(f_a)
            sc_b = svdd_d.decision_function_torch(f_b)
        check("detector save/load: identical features",
              bool(torch.allclose(f_a, f_b, rtol=0.0, atol=1e-6)),
              f"max|diff|={float((f_a - f_b).abs().max()):.3e}")
        check("detector save/load: identical deployed scores",
              bool(torch.allclose(sc_a, sc_b, rtol=0.0, atol=1e-9)),
              f"max|diff|={float((sc_a - sc_b).abs().max()):.3e}")
        check("detector save/load: meta round-trips",
              _meta.get("note") == "self-test")

        _pc = _os.path.join(_td, "detector_cayley.pt")
        save_detector(cbb, svdd, _pc, meta={"kind": "cayley"})
        cbb_r, svdd_c, _meta_c = load_detector(_pc, device=device)
        with torch.no_grad():
            cf_a = cbb(x_te)
            cf_b = cbb_r(x_te)
            cs_a = svdd.decision_function_torch(cf_a)
            cs_b = svdd_c.decision_function_torch(cf_b)
        check("Cayley detector auto rebuild: identical features/scores",
              isinstance(cbb_r, CayleyLipschitzBackbone)
              and bool(torch.allclose(cf_a, cf_b, rtol=0.0, atol=1e-6))
              and bool(torch.allclose(cs_a, cs_b, rtol=0.0, atol=1e-9))
              and _meta_c.get("kind") == "cayley")

    print("\n" + ("ALL PASS" if not fails else f"FAILURES: {fails}"))
    return fails


if __name__ == "__main__":
    _self_test("cuda" if torch.cuda.is_available() else "cpu")
