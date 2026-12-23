#!/usr/bin/env python3
"""
exp_ocsdf.py: OCSDF baselines (Table 4, OCSDF rows), evaluated with exactly
the same protocol as certified DLM-SVDD.

    python3 baselines/exp_ocsdf.py --out-root runs/ocsdf
    python3 baselines/exp_ocsdf.py --out-root runs/ocsdf_labels --use-labeled-anomalies

The first command trains the one-class OCSDF of Bethune et al. (ICML 2023);
the second trains the supervision-matched variant, which also receives the
labeled anomalies of the training pool as negatives.  Both runs are
resumable, at epoch granularity during training and at batch granularity
inside the attacks.

SHARED WITH CERTIFIED DLM-SVDD (imported from runner.py, not re-implemented)
---------------------------------------------------------------------------
  * datasets and preprocessing         base.load_data
        Fashion-MNIST 28x28 padded to 32x32, raw [0,1]; CIFAR-10 raw [0,1]
  * one-class splits                   base._split_one_class via base.load_data
        stratified 80/20 val split, train pool = normals + 10% anomalies,
        same numpy seeding, same shuffling
  * loaders and batch order            base.make_loaders (same generator seed)
  * validation subset                  base.fixed_split_subset,
        subset_seed = 1_000_000 + seed, val_cert_per_side = 300
  * test certified subset              base.fixed_split_subset,
        subset_seed = 2_000_000 + 1000*seed + cls, test_cert_per_side = 500
  * tightness subset                   base.fixed_split_subset,
        subset_seed = 2_700_000 + 10_000*ds + 1000*seed + cls, 50/side
  * perturbation radii                 base.CFG["eval_eps"] = 8,16,36,72 /255
  * checkpoint-selection rule          validation cAUC@8/255 first, clean
        validation AUROC second, evaluated every base.CFG["eval_every"] epochs
  * strict cAUC semantics              dlm.RBFCertifier.interval_certified_auc
        (strict lo_A > hi_N pairs; touching intervals are NOT certified) and
        base.strict_auc for the eps=0 endpoint; the cAUC area uses the same
        trapezoid rule normalised by 72/255
  * empirical flip-radius protocol     base.run_existing_pgd_search (variable-
        radius decision PGD: stress test at 0.98*R_cert inside the
        certificate, bracketing, max-radius pass, bisection, directional
        refinement) and base.fmn_style_l2_search (FMN minimum-norm search),
        combined by base.choose_combined_attack:
        R_flip_combined = min(successful PGD, successful FMN).  Same attack
        seeds, attack constants, and per-batch resumability.

Nothing in runner.py is patched except the NumPy-2 np.trapz alias.

OCSDF
-----
Following "Robust One-Class Classification with Signed Distance Function
using 1-Lipschitz Neural Networks":

  * scalar 1-Lipschitz-by-construction network f(x), the signed-distance
    normality score.  Decision: normal iff f(x) >= 0.  The shared tooling is
    written for a dissimilarity score with "normal iff score <= tau", so the
    deployed anomaly score is
        s(x) = -f(x),   tau = 0,
    an order-preserving relabelling: every metric is invariant to it and the
    attacks target exactly the sign boundary of OCSDF.
  * Hinge Kantorovich-Rubinstein (HKR) loss
        L(y f) = lambda * max(0, m - y f) - y f
    with margin m and regularisation lambda.
  * negative sampling by the Adapted Newton-Raphson method of the OCSDF paper
    (its Algorithm 1): z0 ~ U(B) with B = [0,1]^d, a per-sample random
    learning rate eta ~ U([0,1]) and T refinement steps
        z <- Pi_B( z - (eta/T) * (f(z)+m) * grad f(z) / ||grad f(z)||^2 ),
    inside the alternating scheme of its Algorithm 3: one fresh negative batch
    per positive minibatch, warm-start epochs with T=0.
  * per-dataset hyperparameters from the OCSDF paper, rescaled to the [0,1]^d
    box (m = c * sqrt(d) with c = 0.02 for MNIST-like data and c = 0.002 for
    CIFAR-10):
        fashionmnist: m=0.02*sqrt(1024) =0.64,  lambda=200,  T=16, 40 epochs
        cifar10:      m=0.002*sqrt(3072)~0.1109, lambda=1000, T=32, 60 epochs
    RMSprop, batch 128, linear LR decay 1e-3 -> 1e-6 (Fashion-MNIST) and
    2.5e-4 -> 2.5e-7 (CIFAR-10), 10 warm-start epochs.
  * one-class OCSDF uses only NORMAL training samples as the positive class;
    the labeled anomalies of the shared training pool are not shown to it.
    The pool and every split/subset seed are still built by base.load_data,
    so the evaluation population is identical.  --use-labeled-anomalies adds
    the labeled anomalies to the negative batch (the supervision-matched
    variant; changes the protocol hash).

ARCHITECTURE
------------
The OCSDF network reuses the certifiable encoder of DLM-SVDD:
bk.build_backbone(<arm>) with width=16, feat_dim=64 (PixelUnshuffle
downsampling, six certifiable 3x3 circular convs, MaxMin = GroupSort-2,
SNLinear head), followed by a scalar head MaxMin + SNLinear(feat_dim, 1).
There is NO SafeL2Norm in the score path: the OCSDF score is the raw scalar
output.  Default encoders: bro and lot.

The declared score Lipschitz constant
    L_s = prod(exact per-layer operator norms) * (1 + 1e-6)  (~1.0)
is verified to be ~1 at construction.

CERTIFICATE
-----------
    |s(x+d) - s(x)| <= L_s * ||d||_2
=>  per-sample certified radius     R_cert(x) = |s(x) - tau| / L_s
=>  certified score interval at eps [s - L_s*eps, s + L_s*eps]
This reduces exactly to the certified-AUROC condition of OCSDF,
s_A - s_N > 2*L_s*eps, evaluated strictly and pairwise, i.e. the same cAUC
statistic as for DLM-SVDD.

TIGHTNESS REPORT
----------------
Per selected test sample: R_cert <= R_true <= R_flip_combined, with
R_flip_PGD, R_flip_FMN, R_flip_combined, the winner, certificate violations
(any flip strictly inside R_cert), and proof utilisation at the combined
flip.  OCSDF has a single (global-Lipschitz) certificate route, so
    q_lip = |s(x') - s(x)| / (L_s * ||d||)
is the whole proof-utilisation decomposition; it is emitted as
q_lip_at_flip and, for column compatibility with the DLM-SVDD tables, as
q_enc_at_flip and q_full_at_flip.  q_RBF_at_flip and the Dunkl-Williams
route columns are NaN by construction.  R_metric_global == R_cert_final.

OUTPUT
------
    <out-root>/
      campaign_manifest.json
      arms/<arm>/                              per encoder, protocol-hash protected
        arm_manifest.json
        runs/<dataset>/ocsdf_hkr/c<c>_s<s>/    summary.json, detector_ocsdf.pt,
                                               history.json, test_metrics.json,
                                               progress.pt (while training)
        tightness/<dataset>/ocsdf_hkr/c<c>_s<s>/ samples.csv, state/...
      reports/
        ocsdf_per_run.csv        one row per (encoder, dataset, class, seed)
        ocsdf_summary.csv        aggregated per (encoder, dataset)
        tightness_per_sample.csv
        tightness_summary.csv
        REPORT.txt               summary tables, optionally side by side with
                                 the DLM-SVDD results

USAGE (from src/)
    python3 baselines/exp_ocsdf.py                          # everything
    python3 baselines/exp_ocsdf.py --arms bro               # one encoder
    python3 baselines/exp_ocsdf.py --phase tightness        # resume a later phase
    python3 baselines/exp_ocsdf.py --phase report \
        --dlm-campaign-root runs/encoders        # side-by-side table
    python3 baselines/exp_ocsdf.py --smoke                  # tiny end-to-end check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

try:
    import certifier as dlm
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Could not import certifier.py. Run this script from the src/ directory."
    ) from exc

try:
    import backbones as bk
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Could not import backbones.py. Run this script from the src/ directory."
    ) from exc

try:
    import runner as base
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Could not import runner.py, which provides the shared data, "
        "evaluation, and attack pipeline. Run this script from the src/ directory."
    ) from exc

if getattr(dlm, "__version__", None) != "6.3":
    raise RuntimeError(f"expected certifier.py version 6.3, got {dlm.__version__!r}")
if not str(getattr(bk, "__version__", "")).startswith("6.4"):
    raise RuntimeError(f"expected backbones.py version 6.4, got {bk.__version__!r}")

RUNNER_VERSION = "6.5.0-ocsdf-baseline"
METHOD = "ocsdf_hkr"

# The two encoders used for the comparison with certified DLM-SVDD.
DEFAULT_ARMS = ("bro", "lot")


def _numpy2_compat() -> None:
    """NumPy 2 removed np.trapz, which runner.py uses for the cAUC area.
    Restoring the alias keeps the shared code unchanged (np.trapezoid is the
    same function)."""
    if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
        np.trapz = np.trapezoid  # type: ignore[attr-defined]


# =============================================================================
# OCSDF configuration (the method's own hyperparameters; everything else is
# inherited from base.CFG and never redefined here)
# =============================================================================

OCSDF_CFG: Dict[str, Any] = {
    # OCSDF paper hyperparameters, rescaled to the [0,1]^d image box.
    "per_dataset": {
        "fashionmnist": {
            "margin": 0.02 * math.sqrt(1 * 32 * 32),     # 0.64
            "hkr_lambda": 200.0,
            "newton_steps": 16,
            "epochs": 40,
            "warm_epochs": 10,                            # T=0 warm start
            "lr_start": 1e-3,
            "lr_end": 1e-6,
        },
        "cifar10": {
            "margin": 0.002 * math.sqrt(3 * 32 * 32),    # ~0.11085
            "hkr_lambda": 1000.0,
            "newton_steps": 32,
            "epochs": 60,
            "warm_epochs": 10,
            "lr_start": 2.5e-4,
            "lr_end": 2.5e-7,
        },
    },
    "batch_train": 128,          # paper batch size (== base.CFG["batch_train"])
    "optimizer": "rmsprop",      # paper optimiser, default hyperparameters
    "grad_clip": 0.0,            # paper uses none
    # Numerical guards for the Newton-Raphson step (projection to B already
    # bounds the iterate; these only prevent inf/nan from a vanishing input
    # gradient, they never change a well-behaved step).
    "newton_grad_floor": 1e-12,
    "newton_max_step_mult": 4.0,  # cap one step at 4*sqrt(d) (4 box diameters)
    # Deployment: the paper's sign rule.
    "tau": 0.0,
    "tau_source": "ocsdf_sign_zero",
}


def dataset_cfg(dataset: str) -> Dict[str, Any]:
    return dict(OCSDF_CFG["per_dataset"][dataset])


# =============================================================================
# OCSDF network: certifiable encoder of backbones.py + scalar 1-Lipschitz head
# =============================================================================


class OCSDFNet(nn.Module):
    """Scalar signed-distance network f(x).

    encoder = bk.build_backbone(<arm>).stack   (the certifiable stack:
        PixelUnshuffle + six certifiable 3x3 circular convs + MaxMin +
        SNLinear -> feat_dim), NO SafeL2Norm;
    head    = MaxMin (GroupSort-2, exactly 1-Lipschitz) + SNLinear(feat_dim,1).

    forward(x) -> f(x) of shape (B,), the OCSDF normality score.
    score_lipschitz() is the certified product bound over every deployed
    SNCircularConv2d / SNLinear operator, x float-tolerance pad, i.e. exactly
    the declared-constant discipline of the DLM-SVDD encoders.
    """

    def __init__(self, arm: str, in_ch: int, width: int, feat_dim: int):
        super().__init__()
        self.arm = str(arm)
        self.in_ch = int(in_ch)
        self.width = int(width)
        self.feat_dim = int(feat_dim)
        # tau_sn/bjorck_head are irrelevant here (SafeL2Norm is never applied),
        # but build_backbone requires them; use the shared values for identical
        # construction RNG behaviour.
        bb = bk.build_backbone(
            arm,
            in_ch=in_ch,
            width=width,
            feat_dim=feat_dim,
            tau_sn=float(base.CFG["tau_sn"]),
            bjorck_head=bool(base.CFG["bjorck_head"]),
        )
        self.stack = bb.stack
        self.head = nn.Sequential(dlm.MaxMin(), dlm.SNLinear(feat_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stack(x)).reshape(-1)

    @torch.no_grad()
    def score_lipschitz(self, float_pad: float = 1e-6) -> float:
        L = 1.0
        for m in self.modules():
            if isinstance(m, (dlm.SNCircularConv2d, dlm.SNLinear)):
                L *= m.exact_lipschitz()
        return float(L) * (1.0 + float(float_pad))

    def net_kwargs(self) -> Dict[str, Any]:
        return {
            "arm": self.arm,
            "in_ch": self.in_ch,
            "width": self.width,
            "feat_dim": self.feat_dim,
        }


class NegatedScalarScore:
    """Adapter that lets the shared attack machinery of runner.py drive OCSDF.

    Every base attack/refinement function evaluates
        svdd.decision_function_torch(model(x))
    and treats the result as a dissimilarity score with the convention
    "normal iff score <= tau".  For OCSDF, model(x)=f(x) and the deployed
    anomaly score is s = -f with tau = 0, so this adapter is a pure sign
    relabelling of the OCSDF decision rule and is differentiable, which the
    PGD/FMN searches require."""

    fenchel_slack_fix = False  # invariant checked by helpers in runner.py

    def decision_function_torch(self, v: torch.Tensor) -> torch.Tensor:
        return (-v).reshape(-1)


SCORE = NegatedScalarScore()


@torch.no_grad()
def scores_from_loader(model: OCSDFNet, loader, device) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    ss, yy = [], []
    for xb, yb in loader:
        ss.append(SCORE.decision_function_torch(model(xb.to(device))).double().cpu())
        yy.append(yb.cpu())
    return torch.cat(ss), torch.cat(yy)


@torch.no_grad()
def scores_from_tensor(model: OCSDFNet, x: torch.Tensor, device) -> torch.Tensor:
    model.eval()
    out = []
    B = int(base.CFG["batch_eval"])
    for s0 in range(0, len(x), B):
        xb = x[s0 : s0 + B].to(device)
        out.append(SCORE.decision_function_torch(model(xb)).double().cpu())
    return torch.cat(out)


# =============================================================================
# OCSDF negative sampling: Adapted Newton-Raphson (paper Algorithm 1)
# =============================================================================


def sample_complementary_batch(
    model: OCSDFNet,
    n: int,
    shape: Tuple[int, ...],
    steps: int,
    margin: float,
    device: torch.device,
) -> torch.Tensor:
    """One negative batch z ~ Q_t.

    z0 ~ U([0,1]^d); per-sample eta ~ U([0,1]); T Newton-Raphson refinements
    toward the level set f^{-1}({-m}), each followed by projection onto B
    (clamp to [0,1]).  steps==0 reproduces the paper's warm start (pure
    uniform negatives).  Gradients are taken w.r.t. the INPUT only; the
    returned batch is detached."""
    model.eval()
    z = torch.rand((n, *shape), device=device)
    if steps <= 0:
        return z.detach()
    eta = torch.rand(n, device=device)
    d = float(np.prod(shape))
    max_step = float(OCSDF_CFG["newton_max_step_mult"]) * math.sqrt(d)
    for _ in range(int(steps)):
        z = z.detach().requires_grad_(True)
        f = model(z)
        (g,) = torch.autograd.grad(f.sum(), z)
        with torch.no_grad():
            gflat = g.flatten(1)
            g2 = gflat.pow(2).sum(dim=1).clamp_min(float(OCSDF_CFG["newton_grad_floor"]))
            coef = (eta / float(steps)) * (f.detach() + float(margin)) / g2
            step = coef.view(-1, *([1] * (z.ndim - 1))) * g
            sn = step.flatten(1).norm(dim=1).clamp_min(1e-12)
            scale = torch.clamp(max_step / sn, max=1.0)
            step = step * scale.view(-1, *([1] * (z.ndim - 1)))
            z = (z.detach() - step).clamp_(0.0, 1.0)
    return z.detach()


def hkr_loss(f: torch.Tensor, y: torch.Tensor, margin: float, lam: float) -> torch.Tensor:
    """Hinge Kantorovich-Rubinstein loss, class-balanced as in the paper's
    population risk (mean over positives + mean over negatives)."""
    yf = y.to(f.dtype) * f
    per = float(lam) * torch.relu(float(margin) - yf) - yf
    terms = []
    for side in (1, -1):
        m = y == side
        if bool(m.any()):
            terms.append(per[m].mean())
    if not terms:
        raise RuntimeError("empty OCSDF training batch")
    return sum(terms)


# =============================================================================
# Certified interval metrics (identical statistics to base, OCSDF certificate)
# =============================================================================


def cert_radius_np(s: np.ndarray, tau: float, L: float) -> np.ndarray:
    if not (math.isfinite(L) and L > 0):
        raise RuntimeError(f"invalid declared score Lipschitz constant {L!r}")
    return np.abs(s - float(tau)) / float(L)


def ocsdf_interval_metrics(
    model: OCSDFNet,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    eps_list: Sequence[float],
    tau: float,
    L: float,
) -> dict:
    """Same fields/semantics as base.cert_interval_metrics_tensors, with the
    RKHS interval replaced by the exact OCSDF Lipschitz interval
    [s - L*eps, s + L*eps]."""
    s = scores_from_tensor(model, x, device).numpy().astype(np.float64)
    yn = y.detach().cpu().numpy()
    out: Dict[str, Any] = {
        "clean_auc_subset": base.clean_auc(y, torch.from_numpy(s)),
        "strict_clean_auc_subset": base.strict_auc(y, s),
    }
    for eps in eps_list:
        e = int(round(float(eps) * 255))
        lo = s - float(L) * float(eps)
        hi = s + float(L) * float(eps)
        out[f"cauc_{e}"] = float(dlm.RBFCertifier.interval_certified_auc(lo, hi, yn))
        normal = yn == 1
        anomaly = yn == -1
        n_ok = hi[normal] <= float(tau)
        a_ok = lo[anomaly] > float(tau)
        nr = float(n_ok.mean()) if normal.any() else float("nan")
        ar = float(a_ok.mean()) if anomaly.any() else float("nan")
        out[f"normal_cert_recall_{e}"] = nr
        out[f"anomaly_cert_recall_{e}"] = ar
        out[f"cbacc_{e}"] = 0.5 * (nr + ar)
        out[f"certfrac_{e}"] = float(((hi <= float(tau)) | (lo > float(tau))).mean())
    xs = [0.0] + [float(e) for e in eps_list]
    ys = [float(out["strict_clean_auc_subset"])] + [
        float(out[f"cauc_{int(round(float(e) * 255))}"]) for e in eps_list
    ]
    out["cauc_area_0_72"] = float(
        np.trapz(np.asarray(ys), np.asarray(xs)) / max(xs[-1], 1e-15)
    )
    return out


def quick_validation_ocsdf(
    model: OCSDFNet,
    data: dict,
    device: torch.device,
    seed: int,
    tau: float,
    L: float,
) -> Tuple[float, float, float]:
    """Frozen selection metric: same validation subset (seed 1_000_000+seed,
    val_cert_per_side per side) and the same (cAUC@8, cAUC@16) pair."""
    x, yv, _ = base.fixed_split_subset(
        data, "val", int(base.CFG["val_cert_per_side"]),
        subset_seed=1_000_000 + int(seed),
    )
    m = ocsdf_interval_metrics(model, x, yv, device, (8 / 255, 16 / 255), tau, L)
    return float(m["clean_auc_subset"]), float(m["cauc_8"]), float(m["cauc_16"])


# =============================================================================
# Protocol hash / paths / manifests
# =============================================================================


def science_protocol_ocsdf(args: argparse.Namespace, arm: str) -> dict:
    """The scientific configuration protected by the per-cell hash.

    It embeds the shared protocol settings this baseline reuses (data
    protocol, radii, subset sizes, selection cadence, full attack constants),
    so any drift in the shared measurement code refuses to resume, as for
    DLM-SVDD."""
    shared_cfg_keys = (
        "val_split", "neg_to_pos_ratio", "batch_eval",
        "val_cert_per_side", "test_cert_per_side", "eval_eps", "eval_every",
        "tightness_per_side", "tightness_batch",
        "inside_cert_fraction", "min_start_eps", "start_multiplier_over_cert",
        "bracket_growth", "max_bracket_rounds", "binary_rounds",
        "search_max_eps", "pgd_steps", "pgd_restarts", "pgd_step_frac",
        "unresolved_steps", "unresolved_restarts", "unresolved_step_frac",
        "direction_refine_rounds", "score_tol",
        "fmn_steps", "fmn_runs", "fmn_alpha_end", "fmn_gamma_end",
        "fmn_min_eps",
        "width", "feat_dim",
    )
    return {
        "runner": RUNNER_VERSION,
        "method": METHOD,
        "solver_module": dlm.__version__,
        "backbones_module": bk.__version__,
        "arm": arm,
        "arm_spec": bk.BACKBONE_SPECS[arm],
        "datasets": list(args.datasets),
        "classes": list(args.classes),
        "seeds": list(args.seeds),
        "ocsdf_cfg": {
            **{k: v for k, v in OCSDF_CFG.items() if k != "per_dataset"},
            "per_dataset": OCSDF_CFG["per_dataset"],
        },
        "use_labeled_anomalies": bool(args.use_labeled_anomalies),
        "shared_v63_cfg": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in base.CFG.items() if k in shared_cfg_keys
        },
        "score_convention": "s=-f, tau=0, normal iff s<=tau (paper sign rule)",
        "certificate": "global score-Lipschitz: R_cert=|s-tau|/L_s; "
                       "intervals [s-L*eps, s+L*eps]",
        "selection": "validation cAUC@8 then clean AUROC (frozen v6.3 rule)",
        "tightness_combination":
            "min(successful existing-PGD, successful FMN-style L2)",
        "runtime_protocol_overrides": {
            "tightness_per_side": int(args.tightness_per_side),
            "tightness_batch": int(args.tightness_batch),
        },
    }


def arm_hash(args: argparse.Namespace, arm: str) -> str:
    blob = json.dumps(science_protocol_ocsdf(args, arm), sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


def arm_root(args: argparse.Namespace, arm: str) -> Path:
    return args.out_root / "arms" / arm


def cell_dir(args: argparse.Namespace, arm: str, dataset: str, cls: int, seed: int) -> Path:
    return arm_root(args, arm) / "runs" / dataset / METHOD / f"c{cls}_s{seed}"


def tightness_dir(args: argparse.Namespace, arm: str, dataset: str, cls: int, seed: int) -> Path:
    return arm_root(args, arm) / "tightness" / dataset / METHOD / f"c{cls}_s{seed}"


def cell_name(arm: str, dataset: str, cls: int, seed: int) -> str:
    return f"{arm}__{dataset}__{METHOD}__c{int(cls)}__s{int(seed)}"


# =============================================================================
# Detector persistence
# =============================================================================


def save_ocsdf_detector(model: OCSDFNet, path: Path, meta: dict) -> None:
    blob = {
        "format": 1,
        "kind": "ocsdf_detector",
        "runner_version": RUNNER_VERSION,
        "net_kwargs": model.net_kwargs(),
        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "meta": meta,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    base.atomic_torch_save(blob, tmp)
    os.replace(tmp, path)


def load_ocsdf_detector(path: Path, device: torch.device) -> Tuple[OCSDFNet, dict]:
    blob = base.torch_load_cpu(path)
    if blob.get("kind") != "ocsdf_detector":
        raise RuntimeError(f"{path}: not an OCSDF detector checkpoint")
    kw = blob["net_kwargs"]
    model = OCSDFNet(kw["arm"], int(kw["in_ch"]), int(kw["width"]), int(kw["feat_dim"]))
    model.load_state_dict(blob["model_state"], strict=True)
    return model.to(device).eval(), dict(blob.get("meta") or {})


# =============================================================================
# Training (one cell), epoch-resumable with full RNG capture
# =============================================================================


def save_progress(path: Path, *, phash: str, epoch: int, model, opt,
                  best_key, best_state, best_epoch, best_metrics,
                  history, loaders) -> None:
    blob = {
        "format": 1,
        "protocol_hash": phash,
        "epoch": int(epoch),
        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state": opt.state_dict(),
        "best_key": tuple(best_key),
        "best_state": best_state,
        "best_epoch": int(best_epoch),
        "best_metrics": best_metrics,
        "history": history,
        "python_rng": __import__("random").getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": base._rng_byte_cpu(torch.get_rng_state(), "torch_rng").clone(),
        "cuda_rng": base._cuda_rng_states_cpu(),
        "loader_rng": base._rng_byte_cpu(
            loaders["train_shuffle"].generator.get_state(), "loader_rng"
        ).clone(),
    }
    base.atomic_torch_save(blob, path)


def load_progress(path: Path, *, phash: str, model, opt, device, loaders) -> dict:
    blob = base.torch_load_cpu(path)
    base.require_hash(blob, phash, path)
    if int(blob.get("format", -1)) != 1:
        raise RuntimeError(f"unsupported OCSDF progress format in {path}")
    model.load_state_dict(blob["model_state"], strict=True)
    opt.load_state_dict(blob["optimizer_state"])
    base._move_optimizer_state(opt, device)
    import random as _random
    _random.setstate(blob["python_rng"])
    np.random.set_state(blob["numpy_rng"])
    torch.set_rng_state(base._rng_byte_cpu(blob["torch_rng"], "torch_rng"))
    base._restore_cuda_rng_states(blob.get("cuda_rng"))
    loaders["train_shuffle"].generator.set_state(
        base._rng_byte_cpu(blob["loader_rng"], "loader_rng")
    )
    return blob


def lr_at_epoch(epoch: int, epochs: int, lr0: float, lr1: float) -> float:
    """Paper: linear LR decay from lr_start to lr_end over training."""
    if epochs <= 1:
        return float(lr1)
    t = (epoch - 1) / float(epochs - 1)
    return float(lr0) + (float(lr1) - float(lr0)) * t


def train_one(*, args, arm: str, phash: str, dataset: str, normal_class: int,
              seed: int, device: torch.device) -> dict:
    rdir = cell_dir(args, arm, dataset, normal_class, seed)
    summary_path = rdir / "summary.json"
    detector_path = rdir / "detector_ocsdf.pt"
    progress_path = rdir / "progress.pt"
    cname = cell_name(arm, dataset, normal_class, seed)

    if summary_path.exists() and detector_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        base.require_hash(s, phash, summary_path)
        print(f"[resume completed training] {cname}")
        return s

    rdir.mkdir(parents=True, exist_ok=True)
    dcfg = dataset_cfg(dataset)
    epochs = int(args.epochs_override or dcfg["epochs"])
    warm = min(int(dcfg["warm_epochs"]), epochs)
    tau = float(OCSDF_CFG["tau"])

    # Same data pipeline as for DLM-SVDD.
    base.set_seed(seed)
    data = base.load_data(dataset, normal_class, seed, args.data_root)
    loaders = base.make_loaders(data, seed)
    img_shape = tuple(data["xtr"].shape[1:])

    model = OCSDFNet(arm, int(data["in_ch"]), int(base.CFG["width"]),
                     int(base.CFG["feat_dim"])).to(device)
    # Different parameterisations draw different amounts of RNG at
    # construction; re-seed so the training stream itself is arm-independent
    # (same rationale and placement as in exp_encoders.py).
    base.set_seed(seed)

    L_declared = float(model.score_lipschitz())
    if not (abs(L_declared - 1.0) < 1e-3):
        raise RuntimeError(
            f"{cname}: declared score Lipschitz L_s={L_declared:.8f} is not ~1; "
            "the network is not 1-Lipschitz-by-construction and every "
            "certificate downstream would be against the wrong constant."
        )

    opt = torch.optim.RMSprop(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(dcfg["lr_start"]),
    )

    best_key = (-float("inf"), -float("inf"))
    best_state = None
    best_epoch = -1
    best_metrics = None
    history: List[dict] = []
    start_epoch = 1

    if progress_path.exists():
        prog = load_progress(progress_path, phash=phash, model=model, opt=opt,
                             device=device, loaders=loaders)
        best_key = tuple(prog["best_key"])
        best_state = prog["best_state"]
        best_epoch = int(prog["best_epoch"])
        best_metrics = prog["best_metrics"]
        history = list(prog["history"])
        start_epoch = int(prog["epoch"]) + 1
        print(f"\n=== RESUME {cname} from epoch {start_epoch} ===")
    else:
        print(f"\n=== TRAIN {cname} ===")
        print(f"    m={dcfg['margin']:.5f} lambda={dcfg['hkr_lambda']:.0f} "
              f"T={dcfg['newton_steps']} epochs={epochs} warm={warm} "
              f"L_s={L_declared:.6f} pure_one_class={not args.use_labeled_anomalies}")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        lr = lr_at_epoch(epoch, epochs, float(dcfg["lr_start"]), float(dcfg["lr_end"]))
        for g in opt.param_groups:
            g["lr"] = lr
        T_now = 0 if epoch <= warm else int(dcfg["newton_steps"])

        losses, pos_scores, neg_scores = [], [], []
        n_pos_seen = 0
        for xb, yb in loaders["train_shuffle"]:
            # OCSDF is one-class: the shared pool's labelled anomalies are
            # dropped unless --use-labeled-anomalies.
            xb = xb.to(device)
            yb = yb.to(device)
            pos = xb[yb == 1]
            real_neg = xb[yb == -1] if args.use_labeled_anomalies else xb[:0]
            if pos.shape[0] == 0:
                continue
            n_pos_seen += int(pos.shape[0])

            # Fresh complementary batch per positive minibatch (lazy Alg. 3).
            z = sample_complementary_batch(
                model, int(pos.shape[0]), img_shape, T_now,
                float(dcfg["margin"]), device,
            )
            neg = torch.cat([z, real_neg], dim=0) if real_neg.shape[0] else z

            model.train()
            opt.zero_grad(set_to_none=True)
            xcat = torch.cat([pos, neg], dim=0)
            ycat = torch.cat([
                torch.ones(pos.shape[0], device=device, dtype=torch.long),
                -torch.ones(neg.shape[0], device=device, dtype=torch.long),
            ])
            f = model(xcat)
            loss = hkr_loss(f, ycat, float(dcfg["margin"]), float(dcfg["hkr_lambda"]))
            loss.backward()
            if float(OCSDF_CFG["grad_clip"]) > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    float(OCSDF_CFG["grad_clip"]),
                )
            opt.step()

            losses.append(float(loss.detach()))
            with torch.no_grad():
                pos_scores.append(float(f[: pos.shape[0]].mean()))
                neg_scores.append(float(f[pos.shape[0]:].mean()))

        if n_pos_seen == 0:
            raise RuntimeError(f"{cname}: no positive samples in the training pool")

        L_epoch = float(model.score_lipschitz())
        val_auc = val_cauc8 = val_cauc16 = None
        if epoch % int(base.CFG["eval_every"]) == 0 or epoch == epochs:
            fv, yv = scores_from_loader(model, loaders["val"], device)
            val_auc = base.clean_auc(yv, fv)
            _, val_cauc8, val_cauc16 = quick_validation_ocsdf(
                model, data, device, seed, tau, L_epoch
            )
            key = (float(val_cauc8), float(val_auc))
            if key > best_key:
                best_key = key
                best_epoch = int(epoch)
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_metrics = {
                    "val_auroc": float(val_auc),
                    "val_cauc8": float(val_cauc8),
                    "val_cauc16": float(val_cauc16),
                    "L_score": float(L_epoch),
                }

        row = {
            "epoch": int(epoch),
            "lr": float(lr),
            "newton_steps": int(T_now),
            "loss": base.mean(losses),
            "mean_f_pos": base.mean(pos_scores),
            "mean_f_neg": base.mean(neg_scores),
            "L_score": L_epoch,
            "val_auroc": val_auc,
            "val_cauc8": val_cauc8,
            "val_cauc16": val_cauc16,
            "runtime_sec": time.time() - t0,
        }
        history.append(row)
        msg = (f"ep {epoch:03d}/{epochs} loss={row['loss']:.5f} "
               f"f+={row['mean_f_pos']:+.4f} f-={row['mean_f_neg']:+.4f} "
               f"T={T_now} lr={lr:.2e} L={L_epoch:.5f}")
        if val_auc is not None:
            msg += (f" val_auc={val_auc:.5f} cAUC8={val_cauc8:.5f} "
                    f"cAUC16={val_cauc16:.5f}")
        msg += f" best@{best_epoch} {row['runtime_sec']:.1f}s"
        print(msg)

        save_progress(progress_path, phash=phash, epoch=epoch, model=model,
                      opt=opt, best_key=best_key, best_state=best_state,
                      best_epoch=best_epoch, best_metrics=best_metrics,
                      history=history, loaders=loaders)

    if best_state is None or best_metrics is None:
        raise RuntimeError("no validation checkpoint selected")

    model.load_state_dict(best_state, strict=True)
    model = model.to(device).eval()
    L_final = float(model.score_lipschitz())

    ft, yt = scores_from_loader(model, loaders["test"], device)
    pred = torch.where(ft <= tau, 1, -1)
    test_auc = base.clean_auc(yt, ft)
    test_bacc = float(balanced_accuracy_score(yt.numpy(), pred.numpy()))

    meta = {
        "protocol_hash": phash,
        "runner_version": RUNNER_VERSION,
        "method": METHOD,
        "arm": arm,
        "dataset": dataset,
        "normal_class": int(normal_class),
        "seed": int(seed),
        "ocsdf": {**dcfg, "epochs_used": epochs, "warm_epochs_used": warm,
                  "use_labeled_anomalies": bool(args.use_labeled_anomalies)},
        "tau": tau,
        "tau_source": OCSDF_CFG["tau_source"],
        "L_score": L_final,
        "best_epoch": int(best_epoch),
        "best_metrics": best_metrics,
    }
    save_ocsdf_detector(model, detector_path, meta)

    summary = {
        "complete": True,
        "protocol_hash": phash,
        "runner_version": RUNNER_VERSION,
        "method": METHOD,
        "arm": arm,
        "arm_family": bk.BACKBONE_SPECS[arm]["family"],
        "dataset": dataset,
        "normal_class": int(normal_class),
        "seed": int(seed),
        "margin": float(dcfg["margin"]),
        "hkr_lambda": float(dcfg["hkr_lambda"]),
        "newton_steps": int(dcfg["newton_steps"]),
        "epochs": epochs,
        "use_labeled_anomalies": bool(args.use_labeled_anomalies),
        "best_epoch": int(best_epoch),
        "best_val_auroc": float(best_metrics["val_auroc"]),
        "best_val_cauc8": float(best_metrics["val_cauc8"]),
        "best_val_cauc16": float(best_metrics["val_cauc16"]),
        "test_auroc": float(test_auc),
        "test_bacc_deployed": float(test_bacc),
        "tau": tau,
        "tau_source": OCSDF_CFG["tau_source"],
        "L_score": L_final,
        "detector_path": str(detector_path.resolve()),
        "history_path": str((rdir / "history.json").resolve()),
    }
    base.atomic_json(history, rdir / "history.json")
    base.atomic_json(summary, summary_path)
    if progress_path.exists():
        progress_path.unlink()

    print(f"FINAL {cname}: AUROC={test_auc:.5f} BAcc={test_bacc:.5f} "
          f"L_s={L_final:.6f} tau={OCSDF_CFG['tau_source']}")
    del model, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# =============================================================================
# Deterministic evaluation per completed detector
# =============================================================================


def evaluate_one(*, args, arm: str, phash: str, dataset: str, cls: int,
                 seed: int, device: torch.device) -> dict:
    rdir = cell_dir(args, arm, dataset, cls, seed)
    sp = rdir / "summary.json"
    dp = rdir / "detector_ocsdf.pt"
    rp = rdir / "test_metrics.json"
    cname = cell_name(arm, dataset, cls, seed)
    if rp.exists():
        r = json.loads(rp.read_text(encoding="utf-8"))
        base.require_hash(r, phash, rp)
        print(f"[resume completed eval] {cname}")
        return r
    if not sp.exists() or not dp.exists():
        raise FileNotFoundError(f"missing completed training cell {cname}")
    summary = json.loads(sp.read_text(encoding="utf-8"))
    base.require_hash(summary, phash, sp)

    model, meta = load_ocsdf_detector(dp, device)
    tau = float(meta["tau"])
    L = float(model.score_lipschitz())

    data = base.load_data(dataset, cls, seed, args.data_root)
    loaders = base.make_loaders(data, seed)
    full_s, full_y = scores_from_loader(model, loaders["test"], device)
    pred = torch.where(full_s <= tau, 1, -1)
    full_auc = base.clean_auc(full_y, full_s)
    full_bacc = float(balanced_accuracy_score(full_y.numpy(), pred.numpy()))

    # Same certified test subset as for DLM-SVDD.
    x, y, _ = base.fixed_split_subset(
        data, "test", int(base.CFG["test_cert_per_side"]),
        subset_seed=2_000_000 + 1000 * int(seed) + int(cls),
    )
    cm = ocsdf_interval_metrics(model, x, y, device, base.CFG["eval_eps"], tau, L)

    row = {
        "complete": True,
        "protocol_hash": phash,
        "method": METHOD,
        "arm": arm,
        "backbone": arm,           # column parity with the DLM-SVDD tables
        "dataset": dataset,
        "class": int(cls),
        "seed": int(seed),
        "tau": tau,
        "tau_source": str(meta.get("tau_source", OCSDF_CFG["tau_source"])),
        "deploy_fallback": False,   # OCSDF's sign threshold needs no geometry
        "certificate_defined": True,
        "positive_radius_geometry": True,   # column parity: the OCSDF
        "strict_interior_geometry": True,   # certificate has no geometric
        "L_score": L,                        # validity precondition
        "test_auroc": float(full_auc),
        "test_bacc_deployed": float(full_bacc),
        **cm,
    }
    base.atomic_json(row, rp)
    print(f"[eval] {cname}: AUROC={full_auc:.5f} "
          f"c8={cm['cauc_8']:.4f} c16={cm['cauc_16']:.4f} "
          f"c36={cm['cauc_36']:.4f} c72={cm['cauc_72']:.4f} "
          f"area={cm['cauc_area_0_72']:.4f}")
    del model, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


# =============================================================================
# Tightness: combined PGD+FMN searches against the OCSDF certificate
# =============================================================================


def run_tightness_one(*, args, arm: str, phash: str, dataset: str, cls: int,
                      seed: int, device: torch.device) -> List[dict]:
    rdir = cell_dir(args, arm, dataset, cls, seed)
    sp = rdir / "summary.json"
    dp = rdir / "detector_ocsdf.pt"
    cname = cell_name(arm, dataset, cls, seed)
    if not sp.exists() or not dp.exists():
        raise FileNotFoundError(f"missing detector {cname}")
    summary = json.loads(sp.read_text(encoding="utf-8"))
    base.require_hash(summary, phash, sp)

    model, meta = load_ocsdf_detector(dp, device)
    tau = float(meta["tau"])
    L = float(model.score_lipschitz())

    tdir = tightness_dir(args, arm, dataset, cls, seed)
    samples_path = tdir / "samples.csv"
    state_root = tdir / "state"
    existing = base.read_csv(samples_path)
    for r in existing:
        base.require_hash(r, phash, samples_path)

    data = base.load_data(dataset, cls, seed, args.data_root)
    # Same tightness subset seed as for DLM-SVDD.
    xall, yall, test_indices = base.fixed_split_subset(
        data, "test", int(args.tightness_per_side),
        subset_seed=2_700_000
        + 10_000 * (1 if dataset == "fashionmnist" else 2)
        + 1000 * int(seed) + int(cls),
    )
    done = {int(r["test_index"]) for r in existing}
    batch_size = int(args.tightness_batch)

    for b0 in range(0, len(xall), batch_size):
        b1 = min(len(xall), b0 + batch_size)
        idx_np = test_indices[b0:b1]
        if all(int(i) in done for i in idx_np):
            print(f"[tightness resume batch] {cname} b{b0}:{b1} already complete")
            continue

        xb = xall[b0:b1].to(device)
        yb = yall[b0:b1].to(device)

        with torch.no_grad():
            s_clean = SCORE.decision_function_torch(model(xb)).to(torch.float64)
        clean_normal = s_clean <= tau
        rcert = (s_clean - tau).abs() / L    # OCSDF deterministic certificate

        # Frozen decision-targeted variable-radius PGD (stage-resumable).
        state_path = state_root / f"pgd_b{b0:04d}.pt"
        pgd = base.run_existing_pgd_search(
            dataset=dataset, normal_class=cls, data_seed=seed, batch_start=b0,
            model=model, svdd=SCORE, x=xb, cert_radius=rcert, tau=tau,
            state_path=state_path, phash=phash,
        )

        # Frozen FMN-style minimum-norm search (batch-resumable).
        fmn_path = state_root / f"fmn_b{b0:04d}.pt"
        if fmn_path.exists():
            fmn_raw = base.torch_load_cpu(fmn_path)
            base.require_hash(fmn_raw, phash, fmn_path)
            fmn = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                   for k, v in fmn_raw.items() if k != "protocol_hash"}
        else:
            fmn = base.fmn_style_l2_search(
                dataset=dataset, normal_class=cls, data_seed=seed,
                batch_start=b0, model=model, svdd=SCORE, x=xb, tau=tau,
            )
            base.save_attack_state(fmn_path, fmn, phash)

        combined = base.choose_combined_attack(xb, pgd, fmn)

        # Proof utilisation at the selected combined flip (single-route
        # decomposition of the OCSDF certificate).
        n = xb.shape[0]
        nan = torch.full((n,), float("nan"), dtype=torch.float64, device=device)
        delta_norm = nan.clone()
        D_score = nan.clone()
        B_lip = nan.clone()
        q_lip = nan.clone()
        found = combined["found"]
        if bool(found.any()):
            with torch.no_grad():
                idx = torch.nonzero(found, as_tuple=False).flatten()
                xa = combined["best_adv"][idx]
                s_adv = SCORE.decision_function_torch(model(xa)).to(torch.float64)
                dn = (xa - xb[idx]).flatten(1).norm(dim=1).to(torch.float64)
                ds = (s_adv - s_clean[idx]).abs()
                bl = L * dn
                delta_norm[idx] = dn
                D_score[idx] = ds
                B_lip[idx] = bl
                q_lip[idx] = ds / bl.clamp_min(1e-15)

        pred = torch.where(clean_normal, 1, -1).to(yb.dtype)
        clean_correct = pred == yb

        new_rows = []
        for i, test_index in enumerate(idx_np):
            if int(test_index) in done:
                continue
            found_pgd = bool(pgd["found"][i].item())
            found_fmn = bool(fmn["found"][i].item())
            fnd = bool(combined["found"][i].item())
            r_pgd = float(pgd["best_norm"][i]) if found_pgd else float("nan")
            r_fmn = float(fmn["best_norm"][i]) if found_fmn else float("nan")
            r_flip = float(combined["best_norm"][i]) if fnd else float("nan")
            r_cert = float(rcert[i])

            violation = bool(pgd["certificate_violation"][i].item())
            if fnd and math.isfinite(r_cert):
                violation = violation or (r_flip < r_cert - 1e-8)

            ql = float(q_lip[i])
            row = {
                "protocol_hash": phash,
                "method": METHOD,
                "arm": arm,
                "backbone": arm,
                "dataset": dataset,
                "class": int(cls),
                "seed": int(seed),
                "test_index": int(test_index),
                "y_pm1": int(yb[i].item()),
                "clean_score": float(s_clean[i]),
                "clean_f": float(-s_clean[i]),
                "clean_decision": "normal" if bool(clean_normal[i]) else "anomalous",
                "clean_correct": bool(clean_correct[i]),
                "tau": tau,
                "tau_source": str(meta.get("tau_source", OCSDF_CFG["tau_source"])),
                "positive_radius_geometry": True,
                "certificate_defined": True,
                "L_score": L,

                # Certificate routes: OCSDF has a single global-Lipschitz
                # route, so the global-metric route IS the final certificate;
                # DW / cap / gradient routes do not exist (no SafeL2Norm, no
                # kernel), reported NaN for column parity with the DLM tables.
                "R_metric_global": r_cert,
                "R_final_global": r_cert,
                "R_metric_DW": float("nan"),
                "R_cap_DW": float("nan"),
                "R_grad_DW": float("nan"),
                "R_cert_final": r_cert,

                # Frozen combined empirical search.
                "inside_cert_eps": float(pgd["inside_eps"][i]),
                "inside_cert_flip": bool(pgd["inside_flip"][i]),
                "flip_found_pgd": found_pgd,
                "R_flip_PGD": r_pgd,
                "pgd_attack_calls": int(pgd["attack_calls"][i]),
                "flip_found_fmn": found_fmn,
                "R_flip_FMN": r_fmn,
                "fmn_attack_calls": int(fmn["attack_calls"][i]),
                "fmn_variant": fmn["variant"],
                "flip_found_combined": fnd,
                "R_flip_combined": r_flip,
                "combined_attack_winner": combined["winner"][i],
                "R_cert_over_R_flip_combined": base.safe_ratio(r_cert, r_flip),
                "R_flip_combined_minus_R_cert": (
                    r_flip - r_cert
                    if fnd and math.isfinite(r_cert) and math.isfinite(r_flip)
                    else float("nan")
                ),
                "certificate_violation": bool(violation),

                # Proof utilisation at the selected combined flip.
                "flip_delta_norm": float(delta_norm[i]),
                "D_score_at_flip": float(D_score[i]),
                "B_lip_at_flip": float(B_lip[i]),
                "q_lip_at_flip": ql,
                # Column parity: the encoder IS the entire certificate here.
                "q_enc_at_flip": ql,
                "q_RBF_at_flip": float("nan"),
                "q_full_at_flip": ql,
            }
            for k in ("R_metric_global", "R_final_global", "R_metric_DW",
                      "R_cap_DW", "R_grad_DW", "R_cert_final"):
                row[f"{k}_over_R_flip_combined"] = (
                    base.safe_ratio(row[k], r_flip) if fnd else float("nan")
                )
            new_rows.append(row)
            done.add(int(test_index))

        existing.extend(new_rows)
        existing.sort(key=lambda r: int(r["test_index"]))
        base.write_csv(existing, samples_path)
        print(f"[tightness saved] {cname} batch {b0}:{b1} rows={len(existing)}")

    del model, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return existing


# =============================================================================
# Aggregation and reporting (same table layout as exp_encoders.py)
# =============================================================================

EVAL_KEYS = (
    "test_auroc", "test_bacc_deployed",
    "cauc_8", "cauc_16", "cauc_36", "cauc_72", "cauc_area_0_72",
    "cbacc_8", "cbacc_16", "cbacc_36", "cbacc_72",
    "certfrac_8", "certfrac_16", "certfrac_36", "certfrac_72",
    "normal_cert_recall_8", "anomaly_cert_recall_8",
)
TIGHT_UTIL_KEYS = ("q_lip_at_flip", "q_enc_at_flip", "q_RBF_at_flip", "q_full_at_flip")
TIGHT_EXTRA_KEYS = ("R_flip_PGD", "R_flip_FMN")


def collect_all(args, arms: Sequence[str]) -> Dict[str, List[dict]]:
    evals: List[dict] = []
    tights: List[dict] = []
    for arm in arms:
        phash = arm_hash(args, arm)
        for dataset in args.datasets:
            for cls in args.classes:
                for seed in args.seeds:
                    p = cell_dir(args, arm, dataset, cls, seed) / "test_metrics.json"
                    if p.exists():
                        r = json.loads(p.read_text(encoding="utf-8"))
                        base.require_hash(r, phash, p)
                        evals.append(r)
                    tp = tightness_dir(args, arm, dataset, cls, seed) / "samples.csv"
                    for r in base.read_csv(tp):
                        base.require_hash(r, phash, tp)
                        tights.append(r)
    return {"eval": evals, "tight": tights}


def summarize_eval(rows: List[dict]) -> List[dict]:
    buckets: Dict[Tuple, List[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["dataset"], r["arm"])].append(r)
    out = []
    for (ds, arm), rr in sorted(buckets.items(), key=lambda kv: [str(x) for x in kv[0]]):
        d: Dict[str, Any] = {"dataset": ds, "arm": arm, "backbone": arm,
                             "method": METHOD, "n_runs": len(rr)}
        for k in EVAL_KEYS:
            vals = [base.fval(r.get(k)) for r in rr if base.finite(r.get(k))]
            d[f"{k}_mean"] = base.mean(vals)
            d[f"{k}_std"] = base.std(vals)
            d[f"{k}_median"] = base.median(vals)
        d["L_score_mean"] = base.mean(base.fval(r.get("L_score")) for r in rr)
        out.append(d)
    return out


def summarize_tightness(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    tsumm: List[dict] = []
    routes: List[dict] = []
    buckets: Dict[Tuple, List[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r.get("dataset"), r.get("arm"))].append(r)
    for (ds, arm), rr in sorted(buckets.items(), key=lambda kv: [str(x) for x in kv[0]]):
        row: Dict[str, Any] = {"dataset": ds, "arm": arm, "backbone": arm,
                               "method": METHOD, "n_samples": len(rr)}
        row["n_models"] = len({(int(r["class"]), int(r["seed"])) for r in rr})
        row["R_cert_median"] = base.median(
            [base.fval(r.get("R_cert_final")) for r in rr
             if base.finite(r.get("R_cert_final"))]
        )
        ok = [base.fval(r.get("R_flip_combined")) for r in rr
              if base.finite(r.get("R_flip_combined"))]
        row["flip_found"] = len(ok)
        row["R_flip_median"] = base.median(ok)
        v = [base.fval(r.get("R_cert_over_R_flip_combined")) for r in rr
             if base.finite(r.get("R_cert_over_R_flip_combined"))
             and base.as_bool(r.get("flip_found_combined"))]
        row["T_R_n"] = len(v)
        row["T_R_median"] = base.median(v)
        for q in (0.10, 0.25, 0.75, 0.90):
            row[f"T_R_q{int(q * 100)}"] = base.quantile(v, q)
        for k in (*TIGHT_UTIL_KEYS, *TIGHT_EXTRA_KEYS):
            row[f"{k}_median"] = base.median(
                [base.fval(r.get(k)) for r in rr if base.finite(r.get(k))]
            )
        row["flip_found_pgd"] = sum(base.as_bool(r.get("flip_found_pgd")) for r in rr)
        row["flip_found_fmn"] = sum(base.as_bool(r.get("flip_found_fmn")) for r in rr)
        row["combined_winner_pgd"] = sum(r.get("combined_attack_winner") == "pgd" for r in rr)
        row["combined_winner_fmn"] = sum(r.get("combined_attack_winner") == "fmn" for r in rr)
        row["violations"] = sum(base.as_bool(r.get("certificate_violation")) for r in rr)
        tsumm.append(row)

        for k in ("R_metric_global", "R_cert_final"):
            ratios = [base.fval(r.get(f"{k}_over_R_flip_combined")) for r in rr
                      if base.finite(r.get(f"{k}_over_R_flip_combined"))
                      and base.as_bool(r.get("flip_found_combined"))]
            routes.append({"dataset": ds, "arm": arm, "route": k, "n": len(ratios),
                           "median_ratio_to_flip": base.median(ratios)})
    return tsumm, routes


def _read_external_csv(path: Path) -> List[dict]:
    try:
        return base.read_csv(path)
    except Exception:
        return []


def generate_reports(args, arms: Sequence[str]) -> None:
    rdir = args.out_root / "reports"
    rdir.mkdir(parents=True, exist_ok=True)
    coll = collect_all(args, arms)
    ev, tg = coll["eval"], coll["tight"]

    base.write_csv(ev, rdir / "ocsdf_per_run.csv")
    eval_summ = summarize_eval(ev)
    base.write_csv(eval_summ, rdir / "ocsdf_summary.csv")
    base.write_csv(tg, rdir / "tightness_per_sample.csv")
    tsumm, routes = summarize_tightness(tg)
    base.write_csv(tsumm, rdir / "tightness_summary.csv")
    base.write_csv(routes, rdir / "tightness_routes.csv")

    # Optional side-by-side with the DLM-SVDD reports of exp_encoders.py.
    dlm_eval_rows: List[dict] = []
    dlm_tight_rows: List[dict] = []
    if args.dlm_campaign_root is not None:
        droot = Path(args.dlm_campaign_root).expanduser().resolve() / "reports"
        dlm_eval_rows = _read_external_csv(droot / "backbone_summary.csv")
        dlm_tight_rows = _read_external_csv(droot / "tightness_summary.csv")
        if not dlm_eval_rows:
            print(f"[report] no DLM campaign summary found under {droot}")

    L: List[str] = []
    add = L.append
    add("=" * 110)
    add("OCSDF CERTIFIED BASELINE -- shared DLM-SVDD protocol")
    add("=" * 110)
    add(f"runner {RUNNER_VERSION} | solver v{dlm.__version__} | backbones v{bk.__version__}")
    add(f"arms: {', '.join(arms)} | datasets: {', '.join(args.datasets)} | "
        f"classes: {args.classes} | seeds: {args.seeds}")
    add("method: OCSDF (1-Lipschitz signed distance, HKR loss, Newton-Raphson "
        "negative sampling); pure one-class"
        + (" + labelled anomalies" if args.use_labeled_anomalies else "")
        + "; decision: sign(f), tau=0")
    add("certificate: |s(x+d)-s(x)| <= L_s ||d||_2, R_cert = |s-tau|/L_s; "
        "interval cAUC (strict pairs), radii 8/16/36/72 / 255")
    add("splits, subsets, selection rule and attack protocol are imported "
        "from runner.py.")
    add("")

    add("DETECTION AND CERTIFIED RANKING (mean over classes x seeds)")
    add("-" * 110)
    hdr = (f"{'dataset':<14}{'model':<22}{'n':>4}"
           f"{'AUROC':>9}{'cAUC@8':>9}{'cAUC@16':>9}{'cAUC@36':>9}{'cAUC@72':>9}{'cAUCarea':>10}")
    add(hdr)
    for r in eval_summ:
        add(f"{str(r['dataset']):<14}{('ocsdf/' + str(r['arm'])):<22}{r['n_runs']:>4}"
            f"{r.get('test_auroc_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_8_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_16_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_36_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_72_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_area_0_72_mean', float('nan')):>10.4f}")
    for r in dlm_eval_rows:
        add(f"{str(r.get('dataset')):<14}{('dlm/' + str(r.get('backbone'))):<22}"
            f"{base.fval(r.get('n_runs')):>4.0f}"
            f"{base.fval(r.get('test_auroc_mean')):>9.4f}"
            f"{base.fval(r.get('cauc_8_mean')):>9.4f}"
            f"{base.fval(r.get('cauc_16_mean')):>9.4f}"
            f"{base.fval(r.get('cauc_36_mean')):>9.4f}"
            f"{base.fval(r.get('cauc_72_mean')):>9.4f}"
            f"{base.fval(r.get('cauc_area_0_72_mean')):>10.4f}")
    add("")

    if tsumm or dlm_tight_rows:
        add("CERTIFICATE TIGHTNESS   R_cert <= R_true <= R_flip (combined PGD+FMN)")
        add("-" * 110)
        add(f"{'dataset':<14}{'model':<22}{'n':>6}{'flips':>7}{'R_cert':>10}"
            f"{'R_flip':>10}{'T_R med':>10}{'q_lip':>8}{'viol':>6}")
        for r in tsumm:
            add(f"{str(r['dataset']):<14}{('ocsdf/' + str(r['arm'])):<22}{r['n_samples']:>6}"
                f"{r.get('flip_found', 0):>7}"
                f"{r.get('R_cert_median', float('nan')):>10.4f}"
                f"{r.get('R_flip_median', float('nan')):>10.4f}"
                f"{r.get('T_R_median', float('nan')):>10.4f}"
                f"{r.get('q_lip_at_flip_median', float('nan')):>8.4f}"
                f"{r.get('violations', 0):>6}")
        for r in dlm_tight_rows:
            add(f"{str(r.get('dataset')):<14}{('dlm/' + str(r.get('backbone'))):<22}"
                f"{base.fval(r.get('n_samples')):>6.0f}"
                f"{base.fval(r.get('flip_found')):>7.0f}"
                f"{base.fval(r.get('R_cert_median')):>10.4f}"
                f"{base.fval(r.get('R_flip_median')):>10.4f}"
                f"{base.fval(r.get('T_R_median')):>10.4f}"
                f"{base.fval(r.get('q_enc_at_flip_median')):>8.4f}"
                f"{base.fval(r.get('violations')):>6.0f}")
        tot_v = sum(int(r.get("violations", 0)) for r in tsumm)
        add("")
        add(f"TOTAL OCSDF CERTIFICATE VIOLATIONS: {tot_v}"
            + ("  <-- INVESTIGATE BEFORE REPORTING" if tot_v else "  (none)"))
        add("")

    add("NOTES")
    add("-" * 110)
    add("1. Every OCSDF number above is produced under the SAME splits, subset")
    add("   seeds, radii, strict-cAUC semantics, checkpoint-selection rule and")
    add("   combined PGD+FMN attack protocol as the BRO/LOT DLM-SVDD")
    add("   models, so rows are directly comparable across the two tables.")
    add("2. OCSDF's certificate is the single global-Lipschitz route; its")
    add("   q_lip_at_flip is comparable to the DLM q_enc/q_full utilisations,")
    add("   while q_RBF and the Dunkl-Williams routes do not exist for OCSDF.")
    add("3. OCSDF is pure one-class: unlike DLM-SVDD it does not see the pool's")
    add("   10% labelled anomalies (unless --use-labeled-anomalies was set,")
    add("   which is stamped into the protocol hash and this manifest).")
    add("4. T_R is a conservative diagnostic, not exact tightness: a stronger")
    add("   attack could still find a smaller decision-changing perturbation.")
    add("5. Any nonzero violation count invalidates the OCSDF certificate for")
    add("   that cell and must be resolved before the numbers are used.")
    add("")
    add("Files: " + ", ".join(sorted(p.name for p in rdir.glob("*.csv"))))

    text = "\n".join(L)
    base.atomic_text(text, rdir / "REPORT.txt")
    base.atomic_json(
        {
            "runner_version": RUNNER_VERSION,
            "arms": list(arms),
            "arm_hashes": {a: arm_hash(args, a) for a in arms},
            "dlm_campaign_root": (str(args.dlm_campaign_root)
                                  if args.dlm_campaign_root else None),
            "generated_files": sorted(p.name for p in rdir.glob("*")),
        },
        rdir / "manifest.json",
    )
    print("\n" + text)


# =============================================================================
# Phases / CLI / main
# =============================================================================


def _cells(args) -> Iterable[Tuple[str, int, int]]:
    for dataset in args.datasets:
        for cls in args.classes:
            for seed in args.seeds:
                yield dataset, cls, seed


def run_phase(args, arms: Sequence[str], device: torch.device, phase: str) -> None:
    per_arm = len(args.datasets) * len(args.classes) * len(args.seeds)
    total = per_arm * len(arms)
    n = 0
    for arm in arms:
        phash = arm_hash(args, arm)
        aroot = arm_root(args, arm)
        aroot.mkdir(parents=True, exist_ok=True)
        mpath = aroot / "arm_manifest.json"
        if mpath.exists():
            old = json.loads(mpath.read_text(encoding="utf-8"))
            base.require_hash(old, phash, mpath)
            if old.get("arm") != arm:
                raise RuntimeError(f"{mpath}: arm directory belongs to {old.get('arm')!r}")
        else:
            base.atomic_json(
                {
                    "protocol_hash": phash,
                    "arm": arm,
                    "protocol": science_protocol_ocsdf(args, arm),
                    "created_unix": time.time(),
                },
                mpath,
            )
        for dataset, cls, seed in _cells(args):
            n += 1
            tag = f"[{phase} {n}/{total}] arm={arm} dataset={dataset} c={cls} s={seed}"
            if phase in ("train", "tightness"):
                print("\n" + "=" * 96)
                print(tag)
                print("=" * 96)
            else:
                print(tag)
            if phase == "train":
                train_one(args=args, arm=arm, phash=phash, dataset=dataset,
                          normal_class=cls, seed=seed, device=device)
            elif phase == "eval":
                evaluate_one(args=args, arm=arm, phash=phash, dataset=dataset,
                             cls=cls, seed=seed, device=device)
            elif phase == "tightness":
                run_tightness_one(args=args, arm=arm, phash=phash,
                                  dataset=dataset, cls=cls, seed=seed,
                                  device=device)
            else:
                raise ValueError(phase)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OCSDF certified baseline under the DLM-SVDD protocol "
                    "(identical splits, subsets, "
                    "radii, selection rule and PGD+FMN attack machinery).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--phase", default="all",
                   choices=("all", "train", "eval", "tightness", "report"))
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS),
                   help=f"certifiable conv arms for the OCSDF encoder; "
                        f"known: {bk.available_backbones()}")
    p.add_argument("--datasets", nargs="+", default=["fashionmnist", "cifar10"],
                   choices=("fashionmnist", "cifar10"))
    p.add_argument("--classes", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--work-dtype", default="float32", choices=("float32", "float64"),
                   help="precision of the certifiable-conv CONSTRUCTION path; float32 is "
                        "the default and the precision of the reported runs "
                        "(see exp_encoders.py --help)")
    p.add_argument("--data-root", type=Path,
                   default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    p.add_argument("--out-root", type=Path,
                   default=Path(os.environ.get(
                       "OCSDF_BASELINE_OUT",
                       str(Path("runs") / "ocsdf"))))
    p.add_argument("--dlm-campaign-root", type=Path, default=None,
                   help="optional path to the output folder of exp_encoders.py; "
                        "its reports are appended to REPORT.txt side-by-side")
    p.add_argument("--tightness-per-side", type=int,
                   default=int(base.CFG["tightness_per_side"]))
    p.add_argument("--tightness-batch", type=int,
                   default=int(base.CFG["tightness_batch"]))
    p.add_argument("--use-labeled-anomalies", action="store_true",
                   help="supervision-matched variant (changes the protocol "
                        "hash): also feed the pool's 10%% labeled anomalies "
                        "to OCSDF as real negatives. Default off = one-class "
                        "OCSDF.")
    p.add_argument("--epochs-override", type=int, default=None,
                   help="override the per-dataset OCSDF epoch budget "
                        "(changes the protocol hash)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny end-to-end check: 1 dataset, 1 class, 1 seed, "
                        "2 epochs, small subsets. Writes to <out-root>/smoke.")
    a = p.parse_args()

    a.data_root = a.data_root.expanduser().resolve()
    a.out_root = a.out_root.expanduser().resolve()
    a.classes = sorted(set(int(c) for c in a.classes))
    a.seeds = sorted(set(int(s) for s in a.seeds))
    a.datasets = list(dict.fromkeys(a.datasets))
    a.arms = list(dict.fromkeys(a.arms))
    for arm in a.arms:
        if arm not in bk.BACKBONE_SPECS:
            p.error(f"unknown arm {arm!r}; known: {bk.available_backbones()}")
        ok, msg = bk.backbone_requirement_ok(arm)
        if not ok:
            p.error(msg)
    if any(c < 0 or c > 9 for c in a.classes):
        p.error("--classes must be between 0 and 9")
    if any(s < 0 for s in a.seeds):
        p.error("--seeds must be nonnegative")
    if a.tightness_per_side <= 0 or a.tightness_batch <= 0:
        p.error("tightness sizes must be positive")
    if a.smoke:
        a.out_root = a.out_root / "smoke"
        a.datasets = a.datasets[:1]
        a.classes = a.classes[:1]
        a.seeds = a.seeds[:1]
        a.arms = a.arms[:1]
        a.epochs_override = a.epochs_override or 2
        a.tightness_per_side = min(a.tightness_per_side, 3)
        a.tightness_batch = min(a.tightness_batch, 3)
    return a


def main() -> None:
    args = parse_args()
    _numpy2_compat()
    bk.set_work_dtype(args.work_dtype)

    if args.smoke:
        # Same smoke reductions of the shared attack constants as
        # exp_encoders.py (smoke check only; results are not scientific output).
        base.CFG["val_cert_per_side"] = 25
        base.CFG["test_cert_per_side"] = 25
        base.CFG["pgd_steps"] = 12
        base.CFG["pgd_restarts"] = 1
        base.CFG["max_bracket_rounds"] = 6
        base.CFG["binary_rounds"] = 3
        base.CFG["unresolved_steps"] = 16
        base.CFG["unresolved_restarts"] = 1
        base.CFG["direction_refine_rounds"] = 6
        base.CFG["fmn_steps"] = 30
        base.CFG["fmn_runs"] = ((0.05, 5.0),)
        OCSDF_CFG["per_dataset"]["fashionmnist"]["warm_epochs"] = 1
        OCSDF_CFG["per_dataset"]["cifar10"]["warm_epochs"] = 1

    device = torch.device(args.device)
    args.out_root.mkdir(parents=True, exist_ok=True)

    man = {
        "runner_version": RUNNER_VERSION,
        "method": METHOD,
        "arms": list(args.arms),
        "arm_hashes": {a: arm_hash(args, a) for a in args.arms},
        "datasets": list(args.datasets),
        "classes": list(args.classes),
        "seeds": list(args.seeds),
        "use_labeled_anomalies": bool(args.use_labeled_anomalies),
        "ocsdf_cfg": OCSDF_CFG,
        "work_dtype": str(bk.work_dtype()).replace("torch.", ""),
    }
    mpath = args.out_root / "campaign_manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        for a in args.arms:
            o = (old.get("arm_hashes") or {}).get(a)
            if o is not None and o != man["arm_hashes"][a]:
                raise RuntimeError(
                    f"Refusing to reuse {args.out_root}: the scientific "
                    f"configuration for arm {a!r} changed (stored {o!r}, "
                    f"current {man['arm_hashes'][a]!r}). Use a new --out-root."
                )
        merged = dict(old)
        merged["arm_hashes"] = {**(old.get("arm_hashes") or {}), **man["arm_hashes"]}
        merged["arms"] = sorted(set(old.get("arms", [])) | set(args.arms))
        merged["last_run_unix"] = time.time()
        base.atomic_json(merged, mpath)
    else:
        base.atomic_json({**man, "created_unix": time.time()}, mpath)

    print("=" * 96)
    print("OCSDF CERTIFIED BASELINE")
    print("=" * 96)
    print("device:      ", device)
    print("output:      ", args.out_root)
    print("arms:        ", ", ".join(args.arms))
    print("datasets:    ", args.datasets)
    print("classes:     ", args.classes)
    print("seeds:       ", args.seeds)
    print("one-class:   ", "one-class OCSDF" if not args.use_labeled_anomalies
          else "with labeled anomalies (supervision-matched variant)")
    print("cells/arm:   ", len(args.datasets) * len(args.classes) * len(args.seeds),
          f"| total {len(args.arms) * len(args.datasets) * len(args.classes) * len(args.seeds)}")
    if args.smoke:
        print("MODE:         SMOKE REHEARSAL -- results are not scientific output")

    t0 = time.time()
    for phase in ("train", "eval", "tightness"):
        if args.phase in ("all", phase):
            print("\n" + "#" * 96)
            print(f"# PHASE: {phase.upper()}")
            print("#" * 96)
            run_phase(args, args.arms, device, phase)
    if args.phase in ("all", "report"):
        print("\n" + "#" * 96)
        print("# PHASE: REPORT")
        print("#" * 96)
        generate_reports(args, args.arms)

    print(f"\nDONE in {(time.time() - t0) / 3600:.2f} h. "
          f"Reports: {args.out_root / 'reports'}")


if __name__ == "__main__":
    main()
