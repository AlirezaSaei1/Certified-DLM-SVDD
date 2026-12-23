"""
backbones.py: certifiable image encoders for certified DLM-SVDD.

Every encoder subclasses the layers of certifier.py, so that the existing API
(lipschitz_pre, pre_features, safe_norm, tau_sn, save_detector, RBFCertifier,
audit_backbone, l2_pgd_attack) works unchanged.

Design contract (identical for every encoder)
---------------------------------------------
    x in [0,1]^{in_ch x 32 x 32}
      -> PixelUnshuffle(2)             (isometry)
      -> conv(in_ch*4 -> w, 3x3, S=16) -> MaxMin
      -> conv(w -> w,      3x3, S=16) -> MaxMin
      -> PixelUnshuffle(2)
      -> conv(4w -> 2w,    3x3, S=8)  -> MaxMin
      -> conv(2w -> 2w,    3x3, S=8)  -> MaxMin
      -> PixelUnshuffle(2)
      -> conv(8w -> 4w,    3x3, S=4)  -> MaxMin
      -> conv(4w -> 4w,    3x3, S=4)  -> MaxMin
      -> Flatten -> SNLinear(4w*16 -> feat_dim)      (= u(x), pre-normalisation)
      -> SafeL2Norm(tau_sn)                          (= phi(x), unit ball)

This is exactly the macro-architecture of CayleyLipschitzBackbone in
certifier.py (same depth, channel widths, feature dimension, activation,
downsampling, head and safe normalisation).  The only thing that changes
between encoders is the parameterisation of the six stride-1 circular 3x3
convolutions.

Declared-constant discipline (soundness)
----------------------------------------
Every convolution below is a stride-1 *circular* convolution on a fixed SxS
grid.  Such an operator is block-diagonalised by the 2-D DFT into S*(S//2+1)
independent (c_out x c_in) complex matrices H(omega), so its EXACT operator
norm is max_omega sigma_max(H(omega)) (Sedghi, Gupta & Long, 2019).  Each
layer divides its deployed output by that exact norm (computed in float64 on
the deployed float32 operator) times (1+1e-6) and declares exact_lipschitz()
== 1.0, like the Cayley layer of certifier.py.  Therefore:

  * L_pre = prod exact_lipschitz() = 1 for every encoder, regardless of how
    well the orthogonalisation converged (LOT Newton iterations, SOC Taylor
    truncation, Bjorck iterations, the BRO ridge).  Non-convergence only costs
    *tightness* (sigma_min < 1, i.e. directional contraction), never
    soundness; it is exposed by conv_layer_diagnostics().
  * The certificate machinery of certifier.py is used unchanged.

Encoders (registry key -> mechanism)
------------------------------------
  cayley    : per-frequency Cayley transform of a skew-Hermitian matrix
              (Trockman & Kolter, ICLR 2021), implemented in certifier.py.
  bro       : Block Reflector Orthogonal conv, W = I - 2 V (V^* V)^{-1} V^* per
              frequency with a low-rank V (Lai, Huang, Kung & Chen, ICML 2025).
              Approximation-free; ridge 1e-5*mean(diag) as in the official code.
  lot       : Layer-wise Orthogonal Training, W = (V V^*)^{-1/2} V per frequency
              via the coupled Newton-Schulz inverse-square-root iteration
              (Xu, Li & Li, NeurIPS 2022).
  soc       : Skew Orthogonal Convolution, exp(L) with L = 0.5 (A - A^T-flip),
              L rescaled to norm 0.7 (official 'correction'), truncated Taylor
              series with 5 terms in train mode and 12 in eval mode (Singla &
              Feizi, ICML 2021).  Evaluated per frequency, which on a circular
              grid is algebraically identical to the official spatial iteration.
  soc_exact : same skew parameterisation, exact per-frequency matrix exponential
              (no truncation, no rescaling).
  bcop      : BCOP construction (Li et al., NeurIPS 2019) with Bjorck
              orthogonalisation.
  aol       : Almost-Orthogonal Lipschitz rescaling of an unconstrained kernel
              (Prach & Lampert, ECCV 2022): 1-Lipschitz but NOT orthogonal.
  spectral  : exact-spectral-norm encoder of certifier.py (negative control).

Running this file directly executes the module self-tests.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import certifier as dlm

__version__ = "6.4.1-backbones"
if getattr(dlm, "__version__", None) != "6.3":
    raise RuntimeError(
        f"backbones.py requires certifier.py version 6.3, found "
        f"{getattr(dlm, '__version__', None)!r}"
    )

_FLOAT_PAD = 1e-6   # same deployed-norm safety factor as the Cayley layer

# ---------------------------------------------------------------------
# Working precision of the DIFFERENTIABLE construction path (_H_raw /
# _kernel_raw).  float64 is the default.  float32 is available because on
# many GPUs float64 runs far slower than float32, and complex128
# solve/svdvals/matrix_exp can then dominate the wall clock of LOT and SOC.
#
# SOUNDNESS IS UNAFFECTED by this switch: the deployed operator is always
# measured in float64/complex128 by _sigma_max() AFTER rounding to the dtype
# that forward() actually applies, and the layer is divided by that measured
# norm.  Lower construction precision can only cost tightness (sigma_min < 1),
# which is reported by conv_layer_diagnostics() as `ortho_defect_raw`.
_WORK_DTYPE = torch.float64


def set_work_dtype(dtype) -> None:
    """Set the construction-path precision ('float32'/'float64' or a torch dtype)."""
    global _WORK_DTYPE
    if isinstance(dtype, str):
        dtype = {"float32": torch.float32, "float64": torch.float64,
                 "fp32": torch.float32, "fp64": torch.float64}[dtype]
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("work dtype must be float32 or float64")
    _WORK_DTYPE = dtype


def work_dtype() -> torch.dtype:
    return _WORK_DTYPE


# =====================================================================
# Fourier-domain helpers for circular stride-1 convolutions on an SxS grid
# =====================================================================

def freq_response(kernel: torch.Tensor, S: int) -> torch.Tensor:
    """Per-frequency response H(omega) of the circular cross-correlation
    y = F.conv2d(F.pad(x, circular, k//2), kernel) on an SxS grid.

    kernel: (co, ci, k, k) real.  Returns (S*(S//2+1), co, ci) complex with
    the same real dtype as `kernel` (float32 -> complex64, float64 ->
    complex128).  For every real kernel, apply_freq(x, freq_response(K, S))
    reproduces the spatial circular conv2d exactly (verified in self_test).
    With this convention the centred identity kernel maps to H = I.
    """
    co, ci, k, k2 = kernel.shape
    if k != k2:
        raise ValueError("square kernels only")
    if k > S:
        raise ValueError(f"kernel {k} larger than grid {S}")
    c = k // 2
    hp = F.pad(kernel, (0, S - k, 0, S - k))
    hp = torch.roll(hp, shifts=(-c, -c), dims=(-2, -1))
    Hf = torch.fft.rfft2(hp).conj()                     # (co, ci, S, F)
    return Hf.permute(2, 3, 0, 1).reshape(-1, co, ci)


def apply_freq(x: torch.Tensor, H: torch.Tensor, cout: int, S: int) -> torch.Tensor:
    """y = irfft2( H(omega) rfft2(x)(omega) ) for x of shape (B, ci, S, S)."""
    Xf = torch.fft.rfft2(x)                             # (B, ci, S, F)
    B, ci, _, Fr = Xf.shape
    Xf = Xf.permute(2, 3, 0, 1).reshape(-1, B, ci)      # (S*F, B, ci)
    Yf = torch.einsum("foi,fbi->fbo", H.to(Xf.dtype), Xf)
    Yf = Yf.reshape(S, Fr, B, cout).permute(2, 3, 0, 1)
    return torch.fft.irfft2(Yf, s=(S, S))


@torch.no_grad()
def freq_sigma_max(H: torch.Tensor) -> torch.Tensor:
    """Exact max singular value over all frequencies of a per-frequency stack.

    Uses the Hermitian Gram matrix and eigvalsh rather than svdvals: for the
    LARGEST singular value the two agree to machine precision (verified in
    self_test), but eigvalsh is roughly twice as fast and, on CUDA, avoids the
    batched complex128 SVD path in cuSOLVER, which is the single most expensive
    operation in a training step for these layers.  This is a speed change
    only -- the value divided out, and therefore the declared constant, is
    unchanged."""
    Hc = H.to(torch.complex128)
    if Hc.shape[-1] <= Hc.shape[-2]:
        G = Hc.conj().transpose(-2, -1) @ Hc
    else:
        G = Hc @ Hc.conj().transpose(-2, -1)
    lam = torch.linalg.eigvalsh(G)[:, -1].clamp_min(0.0)
    return lam.max().sqrt()


@torch.no_grad()
def freq_sigma_stats(H: torch.Tensor) -> Tuple[float, float]:
    """Exact (float64) max and min singular values over all frequencies of a
    stack of per-frequency matrices.  For circular convolutions this is the
    exact operator norm and the exact smallest singular value."""
    sv = torch.linalg.svdvals(H.to(torch.complex128))
    return float(sv[:, 0].max()), float(sv[:, -1].min())


def transpose_filter(w: torch.Tensor) -> torch.Tensor:
    """Kernel of the adjoint convolution (channel transpose + spatial flip)."""
    return torch.flip(w.transpose(0, 1), dims=(2, 3))


def compose_kernels(m1: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
    """Kernel of conv(m2) o conv(m1) (both cross-correlations, stride 1).
    m1: (c2, c1, k, k), m2: (c3, c2, l, l) -> (c3, c1, k+l-1, k+l-1).
    Same algebra as the BCOP block-convolution operator."""
    c2, c1, k, _ = m1.shape
    c3, c2b, l, _ = m2.shape
    if c2 != c2b:
        raise ValueError("channel mismatch in compose_kernels")
    r = F.conv2d(m1.transpose(0, 1), m2.flip(-2, -1), padding=(l - 1, l - 1))
    return r.transpose(0, 1).contiguous()


def bjorck_orthogonalise(W: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """Batched Bjorck orthogonalisation of (..., m, n) matrices (orthonormal
    columns if m >= n, orthonormal rows otherwise).  Pre-scaled into the
    convergence basin by the spectral norm, as in certifier.BjorckLinear."""
    m, n = W.shape[-2], W.shape[-1]
    tall = m >= n
    A = W if tall else W.transpose(-2, -1)
    s = torch.linalg.matrix_norm(A, ord=2).clamp_min(1e-12) * 1.01
    A = A / s.unsqueeze(-1).unsqueeze(-1)
    for _ in range(int(iters)):
        A = 1.5 * A - 0.5 * A @ (A.transpose(-2, -1) @ A)
    return A if tall else A.transpose(-2, -1)


def _identity_kernel(co: int, ci: int, k: int, noise: float = 0.0) -> torch.Tensor:
    w = torch.zeros(co, ci, k, k)
    n = min(co, ci)
    w[torch.arange(n), torch.arange(n), k // 2, k // 2] = 1.0
    if noise > 0:
        w = w + noise * torch.randn_like(w)
    return w


# =====================================================================
# Base class: circular conv defined by a per-frequency operator H(omega)
# =====================================================================

class FreqOrthoConv2d(dlm.SNCircularConv2d):
    """Circular stride-1 convolution whose deployed operator is defined in
    the Fourier domain by a per-frequency matrix stack H(omega) derived from
    unconstrained parameters.  Subclasses implement `_param()` (the tensor
    whose `_version` invalidates caches) and `_H_raw()` (complex128 stack of
    shape (S*F, cout, cin)).

    The parent's k x k `weight`/`bias` are registered but unused (zero
    gradient), exactly as in certifier.CayleyCircularConv2d, so that
    save_detector() can still infer (in_ch, width) from the first layer and
    LipschitzBackbone.lipschitz_pre() picks the layer up via isinstance.
    """

    KIND = "freq_base"

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int):
        super().__init__(in_ch, out_ch, k, spatial)
        self._cin, self._cout, self._k, self._S = int(in_ch), int(out_ch), int(k), int(spatial)
        if self._k > self._S:
            raise ValueError("kernel larger than spatial grid")
        # The parent's k x k weight/bias are structurally unused by this layer
        # (kept only so that save_detector() can infer in_ch/width and so that
        # LipschitzBackbone.lipschitz_pre() picks the layer up via isinstance).
        # Freezing them makes that explicit and keeps them out of the optimiser.
        self.weight.requires_grad_(False)
        self.bias.requires_grad_(False)
        self._H_cache: Optional[torch.Tensor] = None
        self._H_ver: tuple = ()
        self.register_buffer("deploy_sigma_buf", torch.ones(()), persistent=False)
        self._deploy_sigma_fresh: bool = False
        self._deploy_sigma_ver: tuple = ()

    # -- abstract -----------------------------------------------------
    def _param(self) -> torch.Tensor:
        raise NotImplementedError

    def _H_raw(self) -> torch.Tensor:
        raise NotImplementedError

    # -- cache key ----------------------------------------------------
    def _param_version(self) -> tuple:
        """Cache key covering EVERY parameter of the layer.

        A key on a single representative parameter would become stale
        whenever another parameter of the same layer moves on its own (frozen
        sub-parameter, per-parameter learning rates, manual surgery).  A stale
        key would mean the deployed function is not the certified one, so the
        key covers all parameters, recursively."""
        return tuple(q._version for q in self.parameters(recurse=True))

    # -- caching (eval mode only, keyed on the parameter version) ------
    def _H(self) -> torch.Tensor:
        ver = self._param_version()
        if (self._H_cache is not None and not self.training
                and self._H_ver == ver):
            return self._H_cache
        H = self._H_raw()
        if not self.training:
            self._H_cache = H.detach()
            self._H_ver = ver
        return H

    def _sigma_max(self, H: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact float64 operator norm of the deployed complex64 operator,
        cached until the parameters change (mathematically identical for
        fixed weights).

        `H` lets the caller hand in an operator it has already constructed.
        In TRAIN mode `_H()` is deliberately not cached, so calling it again
        here would rebuild the whole parameterisation a second time per step --
        a full extra Bjorck/Newton/Taylor/orthogonalisation pass per layer per
        batch.  Reusing the caller's tensor is exact (the construction is
        deterministic for fixed parameters) and halves the per-step cost."""
        ver = self._param_version()
        stale = (not self._deploy_sigma_fresh) or (ver != self._deploy_sigma_ver)
        if stale:
            with torch.no_grad():
                src = self._H() if H is None else H
                Hd = src.detach().to(torch.complex64)
                s = freq_sigma_max(Hd).clamp_min(1e-12)
                self.deploy_sigma_buf.copy_(s.to(self.deploy_sigma_buf))
            self._deploy_sigma_ver = ver
            self._deploy_sigma_fresh = True
        return self.deploy_sigma_buf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = self._H()
        y = apply_freq(x, H.to(torch.complex64), self._cout, self._S)
        return y / (self._sigma_max(H).clone() * (1.0 + _FLOAT_PAD))

    def exact_lipschitz(self) -> float:
        return 1.0

    def train(self, mode: bool = True):
        # The cached deployed norm MUST be dropped on EVERY mode change, not
        # only when entering train mode: for a layer whose operator depends on
        # the mode (SOC uses `terms_train` vs `terms_eval`), a train->eval
        # switch otherwise leaves the eval-mode operator divided by the
        # train-mode norm, i.e. the deployed constant is no longer the
        # certified one.  With terms_train > terms_eval that is provably
        # unsound (measured: deployed norm 1.000133 against a declared 1.0).
        changed = (bool(mode) != bool(self.training))
        nn.Module.train(self, mode)
        self._sigma_fresh = False
        if mode or changed:
            self._H_cache = None
            self._deploy_sigma_fresh = False
        return self

    @torch.no_grad()
    def deployed_freq_operator(self) -> torch.Tensor:
        """The exact deployed per-frequency operator (complex128 view of what
        forward() applies, including the norm division)."""
        H = self._H().detach().to(torch.complex64).to(torch.complex128)
        return H / (self._sigma_max(H).to(torch.float64) * (1.0 + _FLOAT_PAD))

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        was_training = self.training
        self.eval()
        raw_max, raw_min = freq_sigma_stats(self._H().detach())
        dep_max, dep_min = freq_sigma_stats(self.deployed_freq_operator())
        out = {
            "kind": self.KIND,
            "cin": self._cin, "cout": self._cout, "spatial": self._S,
            "sigma_max_raw": raw_max, "sigma_min_raw": raw_min,
            "sigma_max_deployed": dep_max, "sigma_min_deployed": dep_min,
            "ortho_defect_raw": max(abs(raw_max - 1.0), abs(raw_min - 1.0)),
        }
        out.update(self._extra_diagnostics())
        self.train(was_training)
        return out

    def _extra_diagnostics(self) -> Dict[str, float]:
        return {}


# =====================================================================
# BRO: Block Reflector Orthogonal convolution (Lai et al., ICML 2025)
# =====================================================================

class BROCircularConv2d(FreqOrthoConv2d):
    """Per frequency:  W = I - 2 V (V^* V + eps I)^{-1} V^*,  V in C^{c x r}.

    c = max(cin, cout).  For channel-changing layers r = min(cin, cout)
    (official code permutes V to (max, min)); for square layers r =
    round(rank_frac * c), clipped to [1, c-1] to avoid the degenerate W = -I.
    W is then truncated to [:cout, :cin] (semi-orthogonal, Appendix A.3).
    eps = ridge * mean(diag(V^* V)) reproduces the official `perturb_ratio`.
    With ridge > 0 the reflector is a very slight contraction on range(V);
    it never exceeds norm 1, and the deployed-norm division keeps the
    declared constant exact either way."""

    KIND = "bro"

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int,
                 rank_frac: float = 0.5, ridge: float = 1e-5,
                 init: str = "identity"):
        super().__init__(in_ch, out_ch, k, spatial)
        c = max(in_ch, out_ch)
        if in_ch != out_ch:
            r = min(in_ch, out_ch)
        else:
            r = int(round(float(rank_frac) * c))
            r = max(1, min(r, c - 1))
        self.rank = int(r)
        self.ridge = float(ridge)
        self.init_mode = str(init)
        if init == "identity":
            V = torch.zeros(c, r, k, k)
            V[torch.arange(r), torch.arange(r), k // 2, k // 2] = 1.0
        elif init == "random":
            V = torch.randn(c, r, k, k) / math.sqrt(c * k * k)
        else:
            raise ValueError(f"unknown BRO init {init!r}")
        self.bro_weight = nn.Parameter(V)

    def _param(self) -> torch.Tensor:
        return self.bro_weight

    def _H_raw(self) -> torch.Tensor:
        S = self._S
        Vf = freq_response(self.bro_weight.to(work_dtype()), S)     # (SF, c, r)
        G = Vf.conj().transpose(-2, -1) @ Vf                       # (SF, r, r)
        if self.ridge > 0.0:
            eps = G.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1) * self.ridge
            I_r = torch.eye(self.rank, dtype=G.dtype, device=G.device)
            G = G + eps.view(-1, 1, 1).to(G.dtype) * I_r
        M = torch.linalg.solve(G, Vf.conj().transpose(-2, -1))    # (SF, r, c)
        c = Vf.shape[1]
        I_c = torch.eye(c, dtype=Vf.dtype, device=Vf.device)
        W = I_c - 2.0 * (Vf @ M)
        return W[:, : self._cout, : self._cin]

    def _extra_diagnostics(self) -> Dict[str, float]:
        return {"rank": float(self.rank), "ridge": self.ridge}


# =====================================================================
# LOT: Layer-wise Orthogonal Training (Xu, Li & Li, NeurIPS 2022)
# =====================================================================

class LOTCircularConv2d(FreqOrthoConv2d):
    """Per frequency the polar factor of V:  W = (V V^*)^{-1/2} V.

    The inverse square root is computed with the coupled Newton-Schulz
    iteration used by LOT (Y0 = A, Z0 = I; Y <- Y(3I - ZY)/2, Z <- (3I - ZY)Z/2,
    Z -> A^{-1/2}), after rescaling V by its spectral norm so that all
    eigenvalues of A lie in (0, 1] (the result is scale invariant).  For
    cout > cin the numerically equivalent right polar form V (V^* V)^{-1/2}
    is used so that A is always full rank (LOT's own construction relies on
    the singular directions dropping out of Z V).  Computed in float64 as LOT
    recommends for its evaluation-time pre-computation."""

    KIND = "lot"

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int,
                 newton_iters: int = 10, init: str = "identity",
                 init_noise: float = 0.0):
        super().__init__(in_ch, out_ch, k, spatial)
        self.newton_iters = int(newton_iters)
        self.init_mode = str(init)
        if init == "identity":
            V = _identity_kernel(out_ch, in_ch, k, noise=float(init_noise))
        elif init == "random":
            V = torch.randn(out_ch, in_ch, k, k) / math.sqrt(in_ch * k * k)
        else:
            raise ValueError(f"unknown LOT init {init!r}")
        self.lot_weight = nn.Parameter(V)

    def _param(self) -> torch.Tensor:
        return self.lot_weight

    @staticmethod
    def _inv_sqrt_newton(A: torch.Tensor, iters: int) -> torch.Tensor:
        n = A.shape[-1]
        I = torch.eye(n, dtype=A.dtype, device=A.device).expand_as(A)
        Y, Z = A, I
        for _ in range(int(iters)):
            T = 0.5 * (3.0 * I - Z @ Y)
            Y = Y @ T
            Z = T @ Z
        return Z

    def _H_raw(self) -> torch.Tensor:
        Vf = freq_response(self.lot_weight.to(work_dtype()), self._S)   # (SF, cout, cin)
        s = torch.linalg.matrix_norm(Vf, ord=2).clamp_min(1e-12)          # per-frequency spectral norm
        Vn = Vf / s.view(-1, 1, 1).to(Vf.dtype)
        if self._cout <= self._cin:
            A = Vn @ Vn.conj().transpose(-2, -1)
            W = self._inv_sqrt_newton(A, self.newton_iters) @ Vn
        else:
            A = Vn.conj().transpose(-2, -1) @ Vn
            W = Vn @ self._inv_sqrt_newton(A, self.newton_iters)
        return W

    def _extra_diagnostics(self) -> Dict[str, float]:
        return {"newton_iters": float(self.newton_iters)}


# =====================================================================
# SOC: Skew Orthogonal Convolution (Singla & Feizi, ICML 2021)
# =====================================================================

class SOCCircularConv2d(FreqOrthoConv2d):
    """exp(L) with L the skew-symmetric convolution operator built from an
    unconstrained (c x c x k x k) kernel A as L = 0.5 (A - A^T-flip), c =
    max(cin, cout).  As in the official implementation, L is rescaled to
    operator norm `correction` (0.7) -- here by its EXACT circular norm
    instead of the Fantastic-Four upper bound -- and exp(L) is approximated by
    the truncated Taylor series with `terms_train` terms in train mode and
    `terms_eval` terms in eval mode (official 5 / 12).  cin < cout is handled
    by zero-padding input channels and cout < cin by dropping output channels,
    which is exactly the [:cout, :cin] truncation of the c x c operator.

    The polynomial is evaluated per frequency; on a circular SxS grid this is
    algebraically identical to the official spatial iteration
    z <- z + conv(z, L)/i (verified in self_test).  The deployed operator is
    the eval-mode polynomial, whose exact norm is what the certificate uses."""

    KIND = "soc"

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int,
                 terms_train: int = 5, terms_eval: int = 12,
                 correction: float = 0.7):
        super().__init__(in_ch, out_ch, k, spatial)
        c = max(in_ch, out_ch)
        self.terms_train = int(terms_train)
        self.terms_eval = int(terms_eval)
        self.correction = float(correction)
        self.soc_weight = nn.Parameter(torch.randn(c, c, k, k) / math.sqrt(c))

    def _param(self) -> torch.Tensor:
        return self.soc_weight

    def _skew_freq(self) -> torch.Tensor:
        A = self.soc_weight.to(work_dtype())
        skew = 0.5 * (A - transpose_filter(A))
        Lf = freq_response(skew, self._S)                          # skew-Hermitian per frequency
        with torch.no_grad():
            sig = torch.linalg.svdvals(Lf)[:, 0].max().clamp_min(1e-12)
        return Lf * (self.correction / sig)

    def _taylor(self, Lf: torch.Tensor, terms: int) -> torch.Tensor:
        n = Lf.shape[-1]
        I = torch.eye(n, dtype=Lf.dtype, device=Lf.device).expand_as(Lf)
        P, term = I, I
        for i in range(1, int(terms) + 1):
            term = (term @ Lf) / float(i)
            P = P + term
        return P

    def _H_raw(self) -> torch.Tensor:
        Lf = self._skew_freq()
        terms = self.terms_train if self.training else self.terms_eval
        P = self._taylor(Lf, terms)
        return P[:, : self._cout, : self._cin]

    @torch.no_grad()
    def _extra_diagnostics(self) -> Dict[str, float]:
        Lf = self._skew_freq()
        Pk = self._taylor(Lf, self.terms_eval)
        E = torch.linalg.matrix_exp(Lf)
        err = torch.linalg.matrix_norm(E - Pk, ord=2).max()
        skew_def = torch.linalg.matrix_norm(Lf + Lf.conj().transpose(-2, -1), ord=2).max()
        return {
            "terms_eval": float(self.terms_eval),
            "terms_train": float(self.terms_train),
            "skew_operator_norm": self.correction,
            "taylor_truncation_error_eval": float(err),
            "skew_hermitian_defect": float(skew_def),
        }


class SOCExactCircularConv2d(FreqOrthoConv2d):
    """Exact per-frequency matrix exponential of the skew-Hermitian response
    of a skew-symmetric kernel: exactly unitary at every frequency, no
    truncation and no norm rescaling (covers all of SU(c) per frequency)."""

    KIND = "soc_exact"

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int,
                 init_scale: float = 0.3):
        super().__init__(in_ch, out_ch, k, spatial)
        c = max(in_ch, out_ch)
        self.soc_weight = nn.Parameter(
            torch.randn(c, c, k, k) * (float(init_scale) / math.sqrt(c * k * k)))

    def _param(self) -> torch.Tensor:
        return self.soc_weight

    def _H_raw(self) -> torch.Tensor:
        A = self.soc_weight.to(work_dtype())
        skew = 0.5 * (A - transpose_filter(A))
        Lf = freq_response(skew, self._S)
        E = torch.linalg.matrix_exp(Lf)
        return E[:, : self._cout, : self._cin]


# =====================================================================
# Spatial-kernel layers (explicit kernel, applied with circular padding)
# =====================================================================

class SpatialKernelConv2d(dlm.SNCircularConv2d):
    """Circular stride-1 convolution with an explicit realised kernel
    produced by `_kernel_raw()` (float64) from unconstrained parameters.
    The deployed kernel is divided by its exact circular operator norm
    (certifier.circular_conv_spectral_norm, float64) times (1+1e-6)."""

    KIND = "spatial_base"

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int):
        super().__init__(in_ch, out_ch, k, spatial)
        self._cin, self._cout, self._k, self._S = int(in_ch), int(out_ch), int(k), int(spatial)
        self.weight.requires_grad_(False)
        self.bias.requires_grad_(False)
        self._K_cache: Optional[torch.Tensor] = None
        self._K_ver: tuple = ()
        self.register_buffer("deploy_sigma_buf", torch.ones(()), persistent=False)
        self._deploy_sigma_fresh: bool = False
        self._deploy_sigma_ver: tuple = ()

    def _param(self) -> torch.Tensor:
        raise NotImplementedError

    def _kernel_raw(self) -> torch.Tensor:
        raise NotImplementedError

    def _param_version(self) -> tuple:
        """Cache key covering every parameter of the layer (see FreqOrthoConv2d)."""
        return tuple(q._version for q in self.parameters(recurse=True))

    def _kernel(self) -> torch.Tensor:
        ver = self._param_version()
        if (self._K_cache is not None and not self.training and self._K_ver == ver):
            return self._K_cache
        K = self._kernel_raw()
        if not self.training:
            self._K_cache = K.detach()
            self._K_ver = ver
        return K

    def _sigma_max(self, K: Optional[torch.Tensor] = None) -> torch.Tensor:
        """See FreqOrthoConv2d._sigma_max: `K` avoids rebuilding the kernel a
        second time per training step, which for the explicit-kernel families
        (BCOP) means a second full orthogonalisation pass."""
        ver = self._param_version()
        stale = (not self._deploy_sigma_fresh) or (ver != self._deploy_sigma_ver)
        if stale:
            with torch.no_grad():
                src = self._kernel() if K is None else K
                Kd = src.detach().to(torch.float32).to(torch.float64)
                s = freq_sigma_max(freq_response(Kd, self._S)).clamp_min(1e-12)
                self.deploy_sigma_buf.copy_(s.to(self.deploy_sigma_buf))
            self._deploy_sigma_ver = ver
            self._deploy_sigma_fresh = True
        return self.deploy_sigma_buf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self._kernel()
        sig = self._sigma_max(K).clone().to(x.dtype)
        K = K.to(x.dtype) / (sig * (1.0 + _FLOAT_PAD))
        pad = self._k // 2
        xp = F.pad(x, (pad, pad, pad, pad), mode="circular")
        return F.conv2d(xp, K, None, stride=1, padding=0)

    def exact_lipschitz(self) -> float:
        return 1.0

    def train(self, mode: bool = True):
        changed = (bool(mode) != bool(self.training))
        nn.Module.train(self, mode)
        self._sigma_fresh = False
        if mode or changed:
            self._K_cache = None
            self._deploy_sigma_fresh = False
        return self

    @torch.no_grad()
    def deployed_kernel(self) -> torch.Tensor:
        K = self._kernel().detach().to(torch.float32).to(torch.float64)
        return K / (self._sigma_max(K).to(torch.float64) * (1.0 + _FLOAT_PAD))

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        was_training = self.training
        self.eval()
        raw = self._kernel().detach().to(torch.float64)
        raw_max, raw_min = freq_sigma_stats(freq_response(raw, self._S))
        dep_max, dep_min = freq_sigma_stats(freq_response(self.deployed_kernel(), self._S))
        out = {
            "kind": self.KIND,
            "cin": self._cin, "cout": self._cout, "spatial": self._S,
            "sigma_max_raw": raw_max, "sigma_min_raw": raw_min,
            "sigma_max_deployed": dep_max, "sigma_min_deployed": dep_min,
            "ortho_defect_raw": max(abs(raw_max - 1.0), abs(raw_min - 1.0)),
        }
        out.update(self._extra_diagnostics())
        self.train(was_training)
        return out

    def _extra_diagnostics(self) -> Dict[str, float]:
        return {}


class BCOPCircularConv2d(SpatialKernelConv2d):
    """Self-contained BCOP (Li et al., NeurIPS 2019): a k x k orthogonal
    kernel is the block-convolution of one 1x1 orthogonal matrix P (Bjorck)
    and (k-1) 2x2 'symmetric projector' kernels built from orthogonal
    projectors A_i = U_i U_i^T, B_i = Q_i Q_i^T (U_i, Q_i with c/2 orthonormal
    columns):  K_i[:, :, a, b] = A_i^{(a)} B_i^{(b)} with A^{(0)} = A,
    A^{(1)} = I - A.  Per frequency the response is
    P prod_i (A_i + e^{-i w1}(I - A_i))(B_i + e^{-i w2}(I - B_i)), unitary for
    every omega.  c = max(cin, cout); the kernel is truncated to [:cout, :cin]."""

    KIND = "bcop"

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int,
                 bjorck_iters: int = 12):
        super().__init__(in_ch, out_ch, k, spatial)
        c = max(in_ch, out_ch)
        self.c = int(c)
        self.bjorck_iters = int(bjorck_iters)
        half = max(1, c // 2)
        P = torch.empty(c, c)
        nn.init.orthogonal_(P)
        U = torch.empty(2 * (k - 1), c, half)
        for i in range(U.shape[0]):
            nn.init.orthogonal_(U[i])
        self.bcop_P = nn.Parameter(P)
        self.bcop_U = nn.Parameter(U)

    def _param(self) -> torch.Tensor:
        return self.bcop_P

    def _kernel_raw(self) -> torch.Tensor:
        P = bjorck_orthogonalise(self.bcop_P.to(work_dtype()), self.bjorck_iters)
        U = bjorck_orthogonalise(self.bcop_U.to(work_dtype()), self.bjorck_iters)
        c = self.c
        I = torch.eye(c, dtype=P.dtype, device=P.device)
        kernel = P.view(c, c, 1, 1)
        for i in range(self._k - 1):
            A = U[2 * i] @ U[2 * i].transpose(-2, -1)
            B = U[2 * i + 1] @ U[2 * i + 1].transpose(-2, -1)
            K2 = torch.stack([
                torch.stack([A @ B, A @ (I - B)], dim=-1),
                torch.stack([(I - A) @ B, (I - A) @ (I - B)], dim=-1),
            ], dim=-2)                                             # (c, c, 2, 2)
            kernel = compose_kernels(kernel, K2)
        return kernel[: self._cout, : self._cin]

    def _extra_diagnostics(self) -> Dict[str, float]:
        return {"bjorck_iters": float(self.bjorck_iters)}


class AOLCircularConv2d(SpatialKernelConv2d):
    """Almost-Orthogonal Lipschitz convolution (Prach & Lampert, ECCV 2022).
    For an unconstrained kernel W the input channels are rescaled by
    d_i = ( sum_j sum_offsets |(W^T * W)_{ij}(offset)| )^{-1/2}, where W^T * W
    is the kernel self-correlation over channels and spatial shifts; the
    rescaled convolution is provably 1-Lipschitz (AOL Theorem) but not
    orthogonal.  The exact-norm division then only rescales the top singular
    value from <= 1 up to exactly 1."""

    KIND = "aol"

    def __init__(self, in_ch: int, out_ch: int, k: int, spatial: int,
                 init: str = "identity", init_noise: float = 0.05):
        super().__init__(in_ch, out_ch, k, spatial)
        if init == "identity":
            W = _identity_kernel(out_ch, in_ch, k, noise=float(init_noise))
        elif init == "random":
            W = torch.randn(out_ch, in_ch, k, k) / math.sqrt(in_ch * k * k)
        else:
            raise ValueError(f"unknown AOL init {init!r}")
        self.aol_weight = nn.Parameter(W)

    def _param(self) -> torch.Tensor:
        return self.aol_weight

    def _kernel_raw(self) -> torch.Tensor:
        W = self.aol_weight.to(work_dtype())
        # kernel of conv(W)^T o conv(W): (cin, cin, 2k-1, 2k-1)
        wtw = compose_kernels(W, transpose_filter(W))
        colsum = wtw.abs().sum(dim=(0, 2, 3))                      # (cin,)
        d = torch.rsqrt(colsum.clamp_min(1e-24))
        return W * d.view(1, -1, 1, 1)


# =====================================================================

LAYER_KINDS: Dict[str, type] = {
    "bro": BROCircularConv2d,
    "lot": LOTCircularConv2d,
    "soc": SOCCircularConv2d,
    "soc_exact": SOCExactCircularConv2d,
    "bcop": BCOPCircularConv2d,
    "aol": AOLCircularConv2d,
}


class OrthoLipschitzBackbone(dlm.LipschitzBackbone):
    """LipschitzBackbone macro-architecture with every SN conv replaced by
    one of the layers in LAYER_KINDS (identical topology and spatial sizes to
    CayleyLipschitzBackbone)."""

    def __init__(self, layer_kind: str, in_ch: int = 1, width: int = 32,
                 feat_dim: int = 128, tau_sn: float = 0.05,
                 bjorck_head: bool = False,
                 layer_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__(in_ch=in_ch, width=width, feat_dim=feat_dim, tau_sn=tau_sn)
        if layer_kind not in LAYER_KINDS:
            raise ValueError(f"unknown layer kind {layer_kind!r}; known: {sorted(LAYER_KINDS)}")
        self.layer_kind = str(layer_kind)
        self.layer_kwargs = dict(layer_kwargs or {})
        self.bjorck_head = bool(bjorck_head)
        cls = LAYER_KINDS[layer_kind]
        w = width
        plan = {1: (in_ch * 4, w, 16), 3: (w, w, 16),
                6: (4 * w, 2 * w, 8), 8: (2 * w, 2 * w, 8),
                11: (8 * w, 4 * w, 4), 13: (4 * w, 4 * w, 4)}
        for idx, (ci, co, S) in plan.items():
            self.stack[idx] = cls(ci, co, 3, S, **self.layer_kwargs)
        if bjorck_head:
            self.stack[16] = dlm.BjorckLinear(4 * w * 16, feat_dim)


# =====================================================================
# Registry / factory / persistence helpers
# =====================================================================

# Each entry is part of the per-encoder protocol hash of exp_encoders.py, so
# its fields are kept exactly as they were when the reported runs were made.
BACKBONE_SPECS: Dict[str, Dict[str, Any]] = {
    "cayley": {
        "kind": "cayley", "family": "orthogonal (Fourier, Cayley transform)",
        "layer_kwargs": {}, "requires": None,
        "cite": "Trockman & Kolter, ICLR 2021",
        # The Cayley encoder is the reference implementation in runner.py.
        "note": "v6.3 reference backbone (CayleyLipschitzBackbone).",
    },
    "bro": {
        "kind": "bro", "family": "orthogonal (Fourier, block reflector)",
        "layer_kwargs": {"rank_frac": 0.5, "ridge": 1e-5, "init": "identity"},
        "requires": None, "cite": "Lai, Huang, Kung & Chen, ICML 2025 (BRONet)",
        "note": "BRO layer only; the BRONet logit-annealing loss is NOT used.",
    },
    "lot": {
        "kind": "lot", "family": "orthogonal (Fourier, inverse square root)",
        "layer_kwargs": {"newton_iters": 10, "init": "identity", "init_noise": 0.0},
        "requires": None, "cite": "Xu, Li & Li, NeurIPS 2022",
        "note": "No LOT residual connections (kept out to keep the topology identical).",
    },
    "soc": {
        "kind": "soc", "family": "orthogonal (skew exponential, Taylor)",
        "layer_kwargs": {"terms_train": 5, "terms_eval": 12, "correction": 0.7},
        "requires": None, "cite": "Singla & Feizi, ICML 2021",
        "note": "Exact circular norm replaces the Fantastic-Four bound for the 0.7 rescale.",
    },
    "soc_exact": {
        "kind": "soc_exact", "family": "orthogonal (skew exponential, exact)",
        "layer_kwargs": {"init_scale": 0.3}, "requires": None,
        "cite": "variant of Singla & Feizi, ICML 2021",
        "note": "Exact per-frequency matrix exponential.",
    },
    "bcop": {
        "kind": "bcop", "family": "orthogonal (explicit kernel, BCOP)",
        "layer_kwargs": {"bjorck_iters": 12}, "requires": None,
        "cite": "Li, Haque, Anil, Lucas, Grosse & Jacobsen, NeurIPS 2019",
        "note": "Explicit-kernel orthogonal convolution.",
    },
    "aol": {
        "kind": "aol", "family": "1-Lipschitz, almost orthogonal (rescaling)",
        "layer_kwargs": {"init": "identity", "init_noise": 0.05}, "requires": None,
        "cite": "Prach & Lampert, ECCV 2022",
        "note": "Not orthogonal: probes whether 'almost' orthogonal suffices.",
    },
    "spectral": {
        "kind": "spectral", "family": "1-Lipschitz (exact spectral normalisation)",
        "layer_kwargs": {}, "requires": None,
        "cite": "LipschitzBackbone in certifier.py",
        "note": "Negative control (compositional contraction).",
    },
}

# The five encoders compared in the paper.  `aol` is 1-Lipschitz but NOT
# orthogonal and serves as a control.
DEFAULT_CAMPAIGN = ("cayley", "bro", "lot", "soc", "aol")


def available_backbones() -> List[str]:
    return list(BACKBONE_SPECS)


def backbone_requirement_ok(name: str) -> Tuple[bool, str]:
    req = BACKBONE_SPECS[name].get("requires")
    if req is None:
        return True, ""
    try:
        __import__(req)
    except Exception as exc:
        return False, f"{name} requires the `{req}` package ({exc})"
    return True, ""


def build_backbone(name: str, in_ch: int, width: int, feat_dim: int,
                   tau_sn: float, bjorck_head: bool = False,
                   layer_overrides: Optional[Dict[str, Any]] = None) -> nn.Module:
    if name not in BACKBONE_SPECS:
        raise ValueError(f"unknown backbone {name!r}; known: {available_backbones()}")
    ok, msg = backbone_requirement_ok(name)
    if not ok:
        raise ImportError(msg)
    kw = dict(BACKBONE_SPECS[name]["layer_kwargs"])
    kw.update(layer_overrides or {})
    if name == "cayley":
        return dlm.CayleyLipschitzBackbone(in_ch=in_ch, width=width, feat_dim=feat_dim,
                                           tau_sn=tau_sn, bjorck_head=bjorck_head)
    if name == "spectral":
        return dlm.LipschitzBackbone(in_ch=in_ch, width=width, feat_dim=feat_dim, tau_sn=tau_sn)
    return OrthoLipschitzBackbone(BACKBONE_SPECS[name]["kind"], in_ch=in_ch, width=width,
                                  feat_dim=feat_dim, tau_sn=tau_sn,
                                  bjorck_head=bjorck_head, layer_kwargs=kw)


def backbone_name_of(model: nn.Module) -> str:
    if isinstance(model, OrthoLipschitzBackbone):
        return model.layer_kind
    if isinstance(model, dlm.CayleyLipschitzBackbone):
        return "cayley"
    if isinstance(model, dlm.LipschitzBackbone):
        return "spectral"
    return type(model).__name__


def backbone_kwargs_of(model: nn.Module) -> Dict[str, Any]:
    """Constructor description stored in the detector meta so that
    load_detector_any() can rebuild the architecture."""
    first_conv = next(m for m in model.stack.modules() if isinstance(m, dlm.SNCircularConv2d))
    head = next(m for m in reversed(list(model.stack.modules())) if isinstance(m, dlm.SNLinear))
    kw = {
        "name": backbone_name_of(model),
        "in_ch": int(first_conv.weight.shape[1] // 4),
        "width": int(first_conv.weight.shape[0]),
        "feat_dim": int(head.weight.shape[0]),
        "tau_sn": float(model.tau_sn),
        "bjorck_head": bool(getattr(model, "bjorck_head", False)),
        "layer_kwargs": dict(getattr(model, "layer_kwargs", {})),
    }
    return kw


def rebuild_backbone(kw: Dict[str, Any]) -> nn.Module:
    return build_backbone(kw["name"], in_ch=int(kw["in_ch"]), width=int(kw["width"]),
                          feat_dim=int(kw["feat_dim"]), tau_sn=float(kw["tau_sn"]),
                          bjorck_head=bool(kw.get("bjorck_head", False)),
                          layer_overrides=dict(kw.get("layer_kwargs", {})))


def save_detector(model: nn.Module, svdd, path, meta: Optional[dict] = None) -> None:
    """dlm.save_detector with the backbone description added to meta."""
    meta = dict(meta or {})
    meta.setdefault("backbone", backbone_name_of(model))
    meta["backbone_kwargs"] = backbone_kwargs_of(model)
    meta["backbones_module_version"] = __version__
    dlm.save_detector(model, svdd, path, meta=meta)


def load_detector_any(path, device: Optional[str] = None):
    """load_detector for every backbone in this registry (and for the
    built-ins of certifier.py).  Returns (backbone, svdd, meta)."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    cls_name = blob.get("backbone_class")
    meta = blob.get("meta", {}) or {}
    if cls_name in ("LipschitzBackbone", "CayleyLipschitzBackbone") and blob.get("backbone_kwargs"):
        return dlm.load_detector(path, device=device)
    kw = meta.get("backbone_kwargs")
    if kw is None:
        raise RuntimeError(f"{path}: checkpoint of class {cls_name!r} carries no backbone_kwargs meta")
    inst = rebuild_backbone(kw)
    return dlm.load_detector(path, device=device, backbone=inst)


# =====================================================================
# Diagnostics
# =====================================================================

def unused_parent_parameters(model: nn.Module) -> List[torch.Tensor]:
    """The parent SNCircularConv2d weight/bias of every layer that overrides
    forward() and therefore never reads them.  They exist only so that
    dlm.save_detector() can infer (in_ch, width) and so that
    LipschitzBackbone.lipschitz_pre() finds the layer via isinstance."""
    out: List[torch.Tensor] = []
    stack = getattr(model, "stack", None)
    if stack is None:
        return out
    for m in stack.modules():
        if isinstance(m, (FreqOrthoConv2d, SpatialKernelConv2d,
                          dlm.CayleyCircularConv2d)):
            out.append(m.weight)
            if getattr(m, "bias", None) is not None:
                out.append(m.bias)
    return out


def count_params(model: nn.Module, trainable_only: bool = False,
                 exclude_unused: bool = True) -> int:
    """Parameter count.

    `exclude_unused=True` (the default) removes the structurally dead parent
    conv weights.  Counting them makes every re-parameterised backbone look
    ~142k parameters heavier than it is while leaving `spectral` -- the only
    backbone that actually uses its parent weight -- counted honestly, which
    biases the cost column of the ablation against the orthogonal families."""
    dead = {id(p) for p in unused_parent_parameters(model)} if exclude_unused else set()
    return int(sum(p.numel() for p in model.parameters()
                   if id(p) not in dead and (p.requires_grad or not trainable_only)))


@torch.no_grad()
def conv_layer_diagnostics(model: nn.Module) -> List[Dict[str, Any]]:
    """Per-convolution exact singular-value statistics for any backbone in
    the registry (sigma_max/sigma_min over frequencies of the raw and of the
    deployed operator).  Works for the Cayley/SN layers of certifier.py too."""
    rows = []
    idx = 0
    for m in model.stack.modules():
        if isinstance(m, (FreqOrthoConv2d, SpatialKernelConv2d)):
            d = m.diagnostics()
        elif isinstance(m, dlm.CayleyCircularConv2d):
            was = m.training
            m.eval()
            Q = m._Q().detach().to(torch.complex128)
            dep = Q / (m._sigma_max().to(torch.float64) * (1.0 + 1e-6))
            rmax, rmin = freq_sigma_stats(Q)
            dmax, dmin = freq_sigma_stats(dep)
            d = {"kind": "cayley", "cin": m._cin, "cout": m._cout, "spatial": m._S,
                 "sigma_max_raw": rmax, "sigma_min_raw": rmin,
                 "sigma_max_deployed": dmax, "sigma_min_deployed": dmin,
                 "ortho_defect_raw": max(abs(rmax - 1.0), abs(rmin - 1.0))}
            m.train(was)
        elif isinstance(m, dlm.SNCircularConv2d):
            was = m.training
            m.eval()
            w = (m.weight / m._sigma()).detach().to(torch.float64)
            dmax, dmin = freq_sigma_stats(freq_response(w, m.spatial))
            d = {"kind": "spectral", "cin": int(w.shape[1]), "cout": int(w.shape[0]),
                 "spatial": m.spatial, "sigma_max_raw": dmax, "sigma_min_raw": dmin,
                 "sigma_max_deployed": dmax, "sigma_min_deployed": dmin,
                 "ortho_defect_raw": max(abs(dmax - 1.0), abs(dmin - 1.0))}
            m.train(was)
        else:
            continue
        d["layer_index"] = idx
        idx += 1
        rows.append(d)
    return rows


@torch.no_grad()
def representation_norm_stats(model: nn.Module, x: torch.Tensor, batch: int = 256,
                              eps_list=(8 / 255, 16 / 255, 36 / 255, 72 / 255)) -> Dict[str, float]:
    """Statistics of R(x) = ||u(x)|| (pre-normalisation norm) and of the
    Dunkl-Williams safe-normalisation factor, which governs how much of the
    kernel certificate survives the encoder."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    R = []
    for s in range(0, len(x), batch):
        R.append(model.pre_features(x[s:s + batch].to(dev)).norm(dim=1).double().cpu())
    R = torch.cat(R)
    tau = float(model.tau_sn)
    Lpre = float(model.lipschitz_pre())
    out = {
        "R_pre_min": float(R.min()), "R_pre_q05": float(torch.quantile(R, 0.05)),
        "R_pre_q10": float(torch.quantile(R, 0.10)), "R_pre_median": float(R.median()),
        "R_pre_mean": float(R.mean()), "R_pre_max": float(R.max()),
        "R_pre_frac_le_tau": float((R <= tau).double().mean()),
        "L_pre": Lpre, "tau_sn": tau,
    }
    for e in eps_list:
        fav = (R - Lpre * e) > tau
        local = 2.0 * Lpre / (2.0 * R - Lpre * e).clamp_min(1e-15)
        lphi = torch.where(fav, torch.minimum(torch.full_like(R, Lpre / tau), local),
                           torch.full_like(R, Lpre / tau))
        k = int(round(e * 255))
        out[f"Lphi_median_{k}"] = float(lphi.median())
        out[f"Lphi_frac_fallback_{k}"] = float((~fav).double().mean())
    model.train(was_training)
    return out


@torch.no_grad()
def inference_timing(model: nn.Module, x: torch.Tensor, batch: int = 256,
                     warmup: int = 2, reps: int = 5) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    xb = x[:batch].to(dev)
    for _ in range(warmup):
        model(xb)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        model(xb)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    per_batch = (time.perf_counter() - t0) / reps
    model.train(was_training)
    return {"infer_ms_per_batch": 1000.0 * per_batch, "infer_batch": int(xb.shape[0]),
            "infer_us_per_image": 1e6 * per_batch / max(1, xb.shape[0])}


def backbone_summary(model: nn.Module) -> Dict[str, Any]:
    return {
        "backbone": backbone_name_of(model),
        "n_params": count_params(model),
        "n_trainable_params": count_params(model, trainable_only=True),
        "n_params_incl_unused": count_params(model, exclude_unused=False),
        "L_pre": float(model.lipschitz_pre()),
        "layer_diagnostics": conv_layer_diagnostics(model),
    }


def training_step_timing(model: nn.Module, x: torch.Tensor, batch: int = 128,
                         warmup: int = 2, reps: int = 3,
                         lr: float = 1e-3) -> Dict[str, float]:
    """Wall clock of a forward+backward+Adam step on the FULL backbone.

    This is the per-step construction+autograd cost of the re-parameterisation
    itself (the SVDD/kernel side is identical across backbones), and it is what
    makes the training-cost column of the ablation comparable."""
    was_training = model.training
    dev = next(model.parameters()).device
    xb = x[:batch].to(dev)
    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=lr)
    model.train()
    for _ in range(max(1, warmup)):
        model(xb).square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(max(1, reps)):
        model(xb).square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / max(1, reps)
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return {"train_ms_per_step_probe": 1000.0 * per, "train_probe_batch": int(xb.shape[0])}


def backbone_report(model: nn.Module, x: torch.Tensor, *,
                    audit_points: int = 4, audit_iters: int = 15,
                    timing: bool = True, timing_batch: int = 128,
                    norm_batch: int = 256,
                    eps_list=(8 / 255, 16 / 255, 36 / 255, 72 / 255)
                    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """One FLAT row of backbone diagnostics (CSV-ready) plus the per-layer rows.

    The flat row carries everything the backbone ablation needs that is not
    already a detection metric:

      * capacity      : n_params (unused parent weights excluded)
      * conditioning  : sigma_min over the six deployed convs (min/median) and
                        the worst orthogonality defect -- the direct, per-layer
                        measurement of the compositional contraction that made
                        the spectral backbone fail
      * proof headroom: emp_lipschitz_pre / declared_L_pre, i.e. how much of the
                        certified encoder allowance the representation actually
                        uses, plus R_pre statistics and the median Dunkl-Williams
                        Lphi at each evaluation radius
      * cost          : train ms/step and inference us/image

    `x` should be a modest batch of real inputs on any device (it is moved to
    the model's device internally)."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    x = x.to(dev)

    layers = conv_layer_diagnostics(model)
    smin = [float(r["sigma_min_deployed"]) for r in layers]
    smax = [float(r["sigma_max_deployed"]) for r in layers]
    defect = [float(r["ortho_defect_raw"]) for r in layers]
    smin_t = torch.tensor(smin, dtype=torch.float64) if smin else torch.zeros(1, dtype=torch.float64)

    row: Dict[str, Any] = {
        "backbone": backbone_name_of(model),
        "backbones_module_version": __version__,
        "work_dtype": str(work_dtype()).replace("torch.", ""),
        "n_params": count_params(model),
        "n_params_incl_unused": count_params(model, exclude_unused=False),
        "n_conv_layers": len(layers),
        "sigma_min_deployed_min": min(smin) if smin else float("nan"),
        "sigma_min_deployed_median": float(smin_t.median()) if smin else float("nan"),
        "sigma_min_deployed_prod": float(torch.tensor(smin, dtype=torch.float64).prod()) if smin else float("nan"),
        "sigma_max_deployed_max": max(smax) if smax else float("nan"),
        "ortho_defect_raw_max": max(defect) if defect else float("nan"),
    }
    row.update(dlm.audit_backbone(model, x, n_points=int(audit_points),
                                 iters=int(audit_iters)))
    row.update(representation_norm_stats(model, x, batch=int(norm_batch),
                                         eps_list=eps_list))
    if timing:
        row.update(inference_timing(model, x, batch=min(int(norm_batch), len(x))))
        row.update(training_step_timing(model, x, batch=min(int(timing_batch), len(x))))

    for i, r in enumerate(layers):
        r["backbone"] = row["backbone"]
        r["layer_index"] = i
    model.train(was_training)
    return row, layers


# =====================================================================
# Self-test
# =====================================================================

def _power_iteration_norm(fn, shape, iters: int = 40, device: str = "cpu") -> float:
    """Lower bound on the operator norm of the LINEAR map fn via power
    iteration on fn^T fn (fn must be linear; uses autograd for the adjoint)."""
    v = torch.randn(1, *shape, device=device)
    v = v / v.norm()
    sig = 0.0
    for _ in range(iters):
        v = v.detach().requires_grad_(True)
        u = fn(v)
        sig = float(u.norm())
        (w,) = torch.autograd.grad(u, v, grad_outputs=u)
        v = w / w.norm().clamp_min(1e-12)
    return sig


def self_test(device: str = "cpu", verbose: bool = True) -> List[str]:
    torch.manual_seed(0)
    fails: List[str] = []

    def check(name, ok, detail=""):
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails.append(name)

    # 1. freq_response reproduces circular conv2d exactly.
    for (co, ci, k, S) in [(5, 3, 3, 8), (4, 4, 3, 16), (2, 6, 3, 4)]:
        w = torch.randn(co, ci, k, k, dtype=torch.float64, device=device)
        x = torch.randn(3, ci, S, S, dtype=torch.float64, device=device)
        y_sp = F.conv2d(F.pad(x, (k // 2,) * 4, mode="circular"), w)
        y_fr = apply_freq(x, freq_response(w, S), co, S)
        err = float((y_sp - y_fr).abs().max())
        check(f"freq_response==circular conv2d ({co},{ci},k{k},S{S})", err < 1e-9, f"err={err:.2e}")
        nrm_fft = float(dlm.circular_conv_spectral_norm(w, S, S))
        nrm_fr, _ = freq_sigma_stats(freq_response(w, S))
        check("exact norm agrees with circular_conv_spectral_norm",
              abs(nrm_fft - nrm_fr) < 1e-9, f"{nrm_fft:.6f} vs {nrm_fr:.6f}")
        nrm_eig = float(freq_sigma_max(freq_response(w, S)))
        check("freq_sigma_max (eigvalsh) == svdvals norm",
              abs(nrm_fft - nrm_eig) < 1e-9, f"{nrm_fft:.9f} vs {nrm_eig:.9f}")

    # identity kernel -> identity operator
    Hid = freq_response(_identity_kernel(4, 4, 3).to(torch.float64), 8)
    check("identity kernel -> H = I", float((Hid - torch.eye(4, dtype=Hid.dtype)).abs().max()) < 1e-12)

    # 2. every layer kind: soundness of the declared constant, isometry where expected.
    shapes = [(4, 16, 16), (16, 16, 16), (64, 32, 8), (128, 64, 4), (12, 16, 16)]
    kinds = list(LAYER_KINDS)
    for kind in kinds:
        cls = LAYER_KINDS[kind]
        kw = dict(BACKBONE_SPECS[kind]["layer_kwargs"])
        for (ci, co, S) in shapes:
            layer = cls(ci, co, 3, S, **kw).to(device)
            # perturb parameters so that we are not testing the initial point only
            with torch.no_grad():
                for p in layer.parameters():
                    if p.requires_grad and p.dim() >= 2:
                        p.add_(0.3 * torch.randn_like(p) * p.abs().mean().clamp_min(1e-3))
            layer.eval()
            x = torch.randn(2, ci, S, S, device=device)
            y = layer(x)
            check(f"{kind} ({ci}->{co},S{S}) finite output", bool(torch.isfinite(y).all()))
            L_dec = layer.exact_lipschitz()
            emp = _power_iteration_norm(lambda z: layer(z), (ci, S, S), device=device)
            check(f"{kind} ({ci}->{co},S{S}) declared constant is sound",
                  emp <= L_dec * (1.0 + 1e-4), f"emp={emp:.6f} dec={L_dec:.6f}")
            d = layer.diagnostics()
            if kind != "aol":
                check(f"{kind} ({ci}->{co},S{S}) near-orthogonal raw operator",
                      d["ortho_defect_raw"] < 1e-3,
                      f"sigma_max={d['sigma_max_raw']:.6f} sigma_min={d['sigma_min_raw']:.6f}")
                if ci <= co:
                    ratio = float(y.flatten(1).norm(dim=1).mean() / x.flatten(1).norm(dim=1).mean())
                    check(f"{kind} ({ci}->{co},S{S}) isometry on expanding/square layer",
                          abs(ratio - 1.0) < 2e-3, f"||y||/||x||={ratio:.6f}")
            else:
                check(f"aol ({ci}->{co},S{S}) AOL bound holds (sigma_max_raw <= 1)",
                      d["sigma_max_raw"] <= 1.0 + 1e-9, f"sigma_max_raw={d['sigma_max_raw']:.6f}")
            # train-mode forward + backward works
            layer.train()
            x.requires_grad_(False)
            loss = layer(x).square().mean()
            loss.backward()
            g_ok = all(torch.isfinite(p.grad).all() for p in layer.parameters()
                       if p.grad is not None)
            check(f"{kind} ({ci}->{co},S{S}) backward finite", g_ok)
            layer.zero_grad(set_to_none=True)

    # 3. SOC per-frequency polynomial == official spatial Taylor iteration.
    soc = SOCCircularConv2d(16, 16, 3, 8).to(device).eval()
    with torch.no_grad():
        A = soc.soc_weight.to(torch.float64)
        skew = 0.5 * (A - transpose_filter(A))
        Lf = freq_response(skew, 8)
        sig = float(torch.linalg.svdvals(Lf)[:, 0].max())
        Ln = (skew * (soc.correction / sig)).to(torch.float64)
        x = torch.randn(2, 16, 8, 8, dtype=torch.float64, device=device)
        z = x.clone()
        cur = x.clone()
        for i in range(1, soc.terms_eval + 1):
            cur = F.conv2d(F.pad(cur, (1, 1, 1, 1), mode="circular"), Ln) / float(i)
            z = z + cur
        H = soc._H_raw()
        y = apply_freq(x, H, 16, 8)
        err = float((y - z).abs().max())
    check("SOC Fourier polynomial == spatial Taylor iteration", err < 1e-9, f"err={err:.2e}")
    d = soc.diagnostics()
    check("SOC skew-Hermitian response", d["skew_hermitian_defect"] < 1e-10)
    check("SOC 12-term truncation error small", d["taylor_truncation_error_eval"] < 1e-8,
          f"{d['taylor_truncation_error_eval']:.2e}")

    # 3b. REGRESSION: the deployed norm must follow a train->eval mode switch.
    #     A mode-dependent operator (SOC) must never be divided by the norm of
    #     the other mode.
    for (tt, te) in ((5, 12), (12, 5)):
        lay = SOCCircularConv2d(16, 16, 3, 8, terms_train=tt, terms_eval=te).to(device)
        opt = torch.optim.Adam([q for q in lay.parameters() if q.requires_grad], lr=1e-3)
        lay.train()
        xs = torch.randn(4, 16, 8, 8, device=device)
        lay(xs).square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        lay.train()
        _ = lay(xs)                      # caches the train-mode norm
        lay.eval()                       # operator changes; norm must follow
        n = float(torch.linalg.svdvals(lay.deployed_freq_operator())[:, 0].max())
        check(f"SOC({tt}/{te}) deployed norm sound after train->eval",
              n <= 1.0 + 1e-9, f"norm={n:.9f}")

    # 3c. REGRESSION: the cache key must cover EVERY parameter of the layer.
    #     Moving bcop_U alone must refresh the kernel, otherwise the deployed
    #     function would differ from the certified one.
    lay = BCOPCircularConv2d(16, 16, 3, 8).to(device).eval()
    xs = torch.randn(2, 16, 8, 8, device=device)
    y_before = lay(xs)
    with torch.no_grad():
        lay.bcop_U.add_(0.5 * torch.randn_like(lay.bcop_U))
    moved = float((lay(xs) - y_before).abs().max())
    check("BCOP cache tracks bcop_U as well as bcop_P", moved > 1e-6, f"delta={moved:.3e}")

    # 3d. lower construction precision must cost tightness, never soundness.
    prev_dtype = work_dtype()
    try:
        set_work_dtype(torch.float32)
        for kind in ("bro", "lot", "soc", "bcop", "aol"):
            lay = LAYER_KINDS[kind](16, 16, 3, 8,
                                    **BACKBONE_SPECS[kind]["layer_kwargs"]).to(device).eval()
            emp = _power_iteration_norm(lambda z: lay(z), (16, 8, 8), device=device)
            check(f"{kind} sound with float32 construction path",
                  emp <= 1.0 + 1e-4, f"emp={emp:.6f}")
    finally:
        set_work_dtype(prev_dtype)

    # 4. full backbones: build, lipschitz_pre, audit, save/load round trip, certifier.
    for name in available_backbones():
        ok, msg = backbone_requirement_ok(name)
        if not ok:
            if verbose:
                print(f"[SKIP] {name}: {msg}")
            continue
        for in_ch in (1, 3):
            bb = build_backbone(name, in_ch=in_ch, width=8, feat_dim=16, tau_sn=0.05).to(device)
            x = torch.rand(6, in_ch, 32, 32, device=device)
            bb.eval()
            z = bb(x)
            check(f"{name} in_ch={in_ch} unit-ball features",
                  float(z.norm(dim=1).max()) <= 1.0 + 1e-6)
            Lp = float(bb.lipschitz_pre())
            check(f"{name} in_ch={in_ch} lipschitz_pre == 1 (+pad)", abs(Lp - 1.0) < 1e-5, f"L_pre={Lp:.8f}")
            emp = dlm.empirical_lipschitz(lambda t: bb.pre_features(t), x[:2], n_points=1, iters=8)
            check(f"{name} in_ch={in_ch} empirical pre-norm gain <= declared",
                  emp <= Lp * (1.0 + 1e-3), f"emp={emp:.5f}")
            kw = backbone_kwargs_of(bb)
            bb2 = rebuild_backbone(kw).to(device)
            bb2.load_state_dict(bb.state_dict(), strict=True)
            bb2.eval()
            z2 = bb2(x)
            check(f"{name} in_ch={in_ch} rebuild+state_dict reproduces features",
                  float((z - z2).abs().max()) < 1e-5)
            diag = conv_layer_diagnostics(bb)
            check(f"{name} in_ch={in_ch} layer diagnostics (6 convs)", len(diag) == 6)
            if in_ch == 1:
                # fit a tiny solver and round-trip through the detector file
                y = torch.tensor([1, 1, 1, 1, -1, -1], device=device)
                with torch.no_grad():
                    Z = bb(x).double()
                svdd = dlm.LargeMarginLpSVDD_FW(gamma="auto_once", p=2.0, nu=2.0, dc1=1.0, dc2=1.0,
                                                max_fw_iter=50, tol=None, device=device,
                                                dtype=torch.float64, fenchel_slack_fix=False,
                                                step_rule="line_search")
                svdd.update_beta_fw(Z, y, d_factor=0.25, reset_beta=True)
                svdd.synchronize_exact_state()
                import tempfile, os
                with tempfile.TemporaryDirectory() as td:
                    p = os.path.join(td, "det.pt")
                    save_detector(bb, svdd, p, meta={"test": True})
                    bb3, svdd3, meta = load_detector_any(p, device=device)
                    with torch.no_grad():
                        f1 = svdd.decision_function_torch(bb(x)).double()
                        f3 = svdd3.decision_function_torch(bb3(x)).double()
                    check(f"{name} detector save/load_detector_any round trip",
                          float((f1 - f3).abs().max()) < 1e-6 and meta.get("backbone") == name)
                cert = dlm.RBFCertifier(svdd, L_pre=Lp, tau_sn=bb.tau_sn, eps_max=4.0)
                check(f"{name} RBFCertifier constructs", cert.L_glob > 0)
                bb.train()
                rep_row, rep_layers = backbone_report(bb, x, audit_points=1,
                                                      audit_iters=4, timing=True,
                                                      timing_batch=4, norm_batch=4)
                flat = all(not isinstance(v, (list, dict)) for v in rep_row.values())
                check(f"{name} backbone_report is flat and complete",
                      flat and len(rep_layers) == 6
                      and "utilisation" in rep_row
                      and "train_ms_per_step_probe" in rep_row
                      and rep_row["n_params"] <= rep_row["n_params_incl_unused"])
                check(f"{name} backbone_report restores training mode", bb.training)
                bb.eval()
    if verbose:
        print(f"\nself_test: {len(fails)} failure(s)")
    return fails


if __name__ == "__main__":
    import sys
    res = self_test(device=os.environ.get("DLM_SELFTEST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    sys.exit(1 if res else 0)
