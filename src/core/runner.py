#!/usr/bin/env python3
"""
runner.py: shared training, evaluation, and tightness pipeline for certified
DLM-SVDD.

The experiment scripts (exp_encoders.py, exp_loss_ablation.py, exp_ocsdf.py,
exp_cifar100.py) import this module and reuse its data loading, training
loop, checkpoint selection, final boundary fit, certification, and attacks,
so that every reported number is produced by the same code.  Run on its own,
it trains the Cayley encoder with the representation losses listed below.

PROTOCOL
--------
Datasets:
    Fashion-MNIST (28x28 padded to 32x32, raw [0,1])
    CIFAR-10      (32x32, raw [0,1])

One-class protocol:
    normal class = one class (+1), all other classes = anomaly (-1)
    10 classes x 3 seeds per dataset
    training pool = all normal examples + 10% as many anomalous examples
    validation split = 20% of the original training set, stratified

Model:
    CayleyLipschitzBackbone
    width=16, feat_dim=64, tau_sn=4 (floor of the safe normalization;
    environment variable DLM_TAU_SN), no Bjorck head

DLM-SVDD (certifier.py, version 6.3):
    fenchel_slack_fix=False (Eq. (4) convention)
    p = 2
    nu = 10
    dc1 = dc2 = 1
    gamma = auto_once with eta=0.25, resolved at the first boundary fit and
            then frozen for the whole run

Representation loss:
    radius_integral_b0.5      (the certified-area loss of the paper)

The clean representation term is a balanced margin-softplus term, the original
DLM-SVDD loss.  The total representation loss is
    clean + 0.5 * radius-integral.
The loss ablation (exp_loss_ablation.py and the clean configurations of
exp_cifar100.py) trains with the clean term alone.

Checkpoint selection:
    validation cAUC@8/255 first, clean AUROC second.
This is threshold-free, so a temporary radius-recovery issue in an
intermediate epoch cannot win or lose merely because of a deployment
fallback.

Final fixed-feature fit:
    restore the selected representation;
    build a fresh p=2, nu=10 solver at the selected frozen gamma;
    fit from scratch and pairwise-refit until the FW gap is <= 1e-7 or the
    iteration budget is exhausted;
    record raw/interior geometry and constrained-primal recovery.

Deployment convention:
    healthy positive-radius geometry -> tau = learned raw r^2
    otherwise -> tau = q90(normal training scores), flagged as a fallback
                 geometry.
    An invalid radius is never negated or clipped, and tau=0 is never
    deployed silently.  AUROC and cAUC are threshold-free and are reported
    either way.

TEST REPORT
-----------
Per run and aggregated by dataset/loss:
    geometry diagnostics, tau source, AUROC, deployed BAcc,
    cAUC@8/16/36/72, cBAcc@8/16/36/72, certified fraction,
    normal/anomaly certified recall, cAUC area 0..72/255,
    r^2, rho^2, bN=r^2-rho^2, bA=r^2+rho^2.

TIGHTNESS REPORT
----------------
Tightness is evaluated on healthy positive-radius geometry unless
--include-fallback-tightness is supplied.  For each selected test point,

    R_cert <= R_true <= R_flip.

R_flip is the MINIMUM successful radius of two complementary searches:

  (A) Decision-targeted variable-radius L2 PGD:
      - attack at 0.98 * R_cert as a soundness stress test;
      - grow the budget until a decision change is found;
      - a stronger pass at the maximum radius for unresolved points;
      - bisection plus clean-to-adversarial directional refinement.

  (B) Decision-targeted FMN minimum-norm search (Pintor et al., 2021),
      implemented for the scalar decision of the detector:
      - several (gamma0, alpha0) settings;
      - the L2 budget shrinks after a success and expands after a failure;
      - every successful point is directionally refined to the threshold.

The script stores R_flip_PGD, R_flip_FMN, and
    R_flip_combined = min(successful PGD, successful FMN),
and uses the corresponding adversarial point for q_enc/q_RBF/q_full.

Certificate decomposition against the same combined flip:
    global SafeL2Norm bound + metric
    global SafeL2Norm bound + best geometric route
    per-input Dunkl-Williams bound + metric
    per-input Dunkl-Williams bound + spherical cap
    per-input Dunkl-Williams bound + local gradient
    per-input Dunkl-Williams bound + final best-of-three
plus q_enc, q_RBF, q_full at the refined flip.

RESUMING
--------
Every stage is resumable:

  * training: atomic progress.pt after every epoch, including model, solver,
    optimizer, best checkpoint, Python/NumPy/Torch/CUDA RNG and DataLoader RNG;
  * a completed cell (final detector + summary) is skipped;
  * test metrics: one atomic JSON result per cell;
  * tightness: completed sample rows are stored per model and skipped; PGD
    stores its per-batch stage state after every stage, and FMN results are
    saved after each completed batch.

A protocol hash protects resumability: if the scientific configuration
changes, an old progress/result file is not silently reused.

RUN
---
From the src/ directory:

    python3 core/runner.py                      # all phases
    python3 core/runner.py --phase train
    python3 core/runner.py --phase eval
    python3 core/runner.py --phase tightness
    python3 core/runner.py --phase report       # regenerate reports only

Options:
    --datasets fashionmnist cifar10
    --classes 0 1 2 ...
    --seeds 0 1 2
    --device cuda
    --data-root ./data
    --out-root runs/runner
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

# NumPy 2 removed np.trapz, which is used below for the area under the
# certified AUROC curve; np.trapezoid is the same function.
if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
    np.trapz = np.trapezoid  # type: ignore[attr-defined]

try:
    from scipy.stats import rankdata, wilcoxon
except Exception:  # reports still work; inferential columns become NaN
    rankdata = None
    wilcoxon = None

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

try:
    import certifier as dlm
except Exception as exc:
    raise RuntimeError(
        "Could not import certifier.py. Run this script from the src/ "
        "directory that contains certifier.py."
    ) from exc

if getattr(dlm, "__version__", None) != "6.3":
    raise RuntimeError(
        f"Expected certifier.py version 6.3, got "
        f"{getattr(dlm, '__version__', None)!r}."
    )


# =============================================================================
# Frozen scientific configuration
# =============================================================================

METHODS = (
    "radius_integral_b0.5",
)

AUTO_ETA = 0.25
ROBUST_BETA = 0.5
RADIUS_GRID_MAX = 32 / 255
RADIUS_GRID_BINS = 16
RADIUS_SIGMOID_TEMPERATURE = 0.02

CFG: Dict[str, Any] = {
    # Data protocol
    "val_split": 0.20,
    "neg_to_pos_ratio": 0.10,

    # Backbone / representation training
    "width": 16,
    "feat_dim": 64,
    # Floor of the safe normalization.  4 is the value selected on validation
    # data in the paper; set the environment variable DLM_TAU_SN to use another
    # one.  exp_floor_ablation.py changes this entry for the floor ablation.
    "tau_sn": float(os.environ.get("DLM_TAU_SN", "4.0")),
    "bjorck_head": False,
    "epochs": 25,
    "eval_every": 2,
    "batch_train": 128,
    "batch_eval": 256,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "grad_clip": 5.0,

    # Corrected DLM-SVDD formulation
    "p": 2.0,
    "nu": 10.0,
    "dc1": 1.0,
    "dc2": 1.0,
    "fw_iters_train": 300,
    "final_refit_chunk": 10_000,
    "final_refit_max_total": 120_000,
    "final_fw_gap_target": 1e-7,
    "final_fw_gap_hard_fail": 1e-5,
    "recovery_match_tol": 2e-4,
    "interior_tol": 1e-10,
    "fallback_quantile": 0.90,

    # Robust representation update
    "eps_anneal_epochs": 10,
    "eps_num": 1e-10,

    # Validation selection / final evaluation
    "val_cert_per_side": 300,
    "test_cert_per_side": 500,
    "eval_eps": (8 / 255, 16 / 255, 36 / 255, 72 / 255),

    # Tightness subset
    "tightness_per_side": 50,
    "tightness_batch": 16,

    # Existing PGD flip-radius protocol
    "inside_cert_fraction": 0.98,
    "min_start_eps": 1.0 / 255.0,
    "start_multiplier_over_cert": 1.10,
    "bracket_growth": 1.60,
    "max_bracket_rounds": 18,
    "binary_rounds": 8,
    "search_max_eps": 2.0,
    "pgd_steps": 60,
    "pgd_restarts": 3,
    "pgd_step_frac": 0.15,
    "unresolved_steps": 120,
    "unresolved_restarts": 5,
    "unresolved_step_frac": 0.10,
    "direction_refine_rounds": 24,
    "score_tol": 1e-10,

    # FMN minimum-norm search for the scalar score
    # Four FMN runs over (gamma0, alpha0) values from the ranges recommended
    # for L2 by Pintor et al.; the minimum successful norm is kept.
    "fmn_steps": 150,
    "fmn_runs": ((0.05, 1.0), (0.05, 5.0), (0.05, 10.0), (0.30, 5.0)),
    "fmn_alpha_end": 1e-5,
    "fmn_gamma_end": 1e-4,
    "fmn_min_eps": 1e-8,

    # Certifier numerical search cap
    "cert_eps_max": 32.0,
}


# =============================================================================
# Generic helpers / atomic persistence
# =============================================================================

def finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def fval(x: Any, default: float = float("nan")) -> float:
    try:
        if isinstance(x, torch.Tensor):
            return float(x.detach().cpu().item())
        return float(x)
    except Exception:
        return float(default)


def as_bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float, np.integer, np.floating)):
        return bool(x)
    s = str(x).strip().lower()
    if s in {"true", "1", "yes", "y", "t"}:
        return True
    if s in {"false", "0", "no", "n", "f", "", "none", "nan"}:
        return False
    raise ValueError(f"cannot parse boolean {x!r}")


def mean(vals: Iterable[Any]) -> float:
    a = [float(v) for v in vals if finite(v)]
    return float(np.mean(a)) if a else float("nan")


def std(vals: Iterable[Any]) -> float:
    a = [float(v) for v in vals if finite(v)]
    return float(np.std(a, ddof=0)) if a else float("nan")


def median(vals: Iterable[Any]) -> float:
    a = [float(v) for v in vals if finite(v)]
    return float(np.median(a)) if a else float("nan")


def quantile(vals: Iterable[Any], q: float) -> float:
    a = np.asarray([float(v) for v in vals if finite(v)], dtype=np.float64)
    return float(np.quantile(a, float(q))) if a.size else float("nan")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_json(obj: Any, path: Path) -> None:
    atomic_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=True), path
    )


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def torch_load_cpu(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def write_csv(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        atomic_text("", path)
        return
    keys: List[str] = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_csv(path: Path) -> List[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def safe_ratio(a: Any, b: Any) -> float:
    if finite(a) and finite(b) and float(b) > 0:
        return float(a) / float(b)
    return float("nan")


def science_protocol(args: argparse.Namespace) -> dict:
    return {
        "module_version": dlm.__version__,
        "datasets": list(args.datasets),
        "methods": list(METHODS),
        "classes": list(args.classes),
        "seeds": list(args.seeds),
        "auto_eta": AUTO_ETA,
        "robust_beta": ROBUST_BETA,
        "radius_integral": {
            "max_eps": RADIUS_GRID_MAX,
            "bins": RADIUS_GRID_BINS,
            "temperature": RADIUS_SIGMOID_TEMPERATURE,
        },
        "cfg": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in CFG.items()
        },
        # Label of the DLM-SVDD formulation used here (the scaling of the
        # large-margin lp-SVDD paper).  It is part of the protocol hash.
        "formulation": "v6.3 baseline-paper scaling; fenchel_slack_fix=False",
        "gamma": "auto_once eta=0.25 resolved at first boundary fit and frozen",
        "selection": "validation cAUC@8 then clean AUROC",
        "tightness_combination": "min(successful existing-PGD, successful self-contained FMN-style L2)",
        "runtime_protocol_overrides": {
            "tightness_per_side": int(args.tightness_per_side),
            "tightness_batch": int(args.tightness_batch),
            "include_fallback_tightness": bool(args.include_fallback_tightness),
        },
    }


def protocol_hash(args: argparse.Namespace) -> str:
    blob = json.dumps(science_protocol(args), sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


def require_hash(obj: dict, expected: str, path: Path) -> None:
    old = obj.get("protocol_hash")
    if old != expected:
        raise RuntimeError(
            f"Refusing to reuse incompatible result/progress {path}. "
            f"stored protocol_hash={old!r}, current={expected!r}. "
            "Use a new --out-root or remove the incompatible cell."
        )


# =============================================================================
# Data
# =============================================================================

class TensorDatasetIndexed(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor, indices: np.ndarray):
        self.x = x
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        return self.x[j], self.y[j]


def _split_one_class(
    ytr_cls: np.ndarray,
    yte_cls: np.ndarray,
    normal_class: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ytr = np.where(ytr_cls == int(normal_class), 1, -1).astype(np.int64)
    yte = np.where(yte_cls == int(normal_class), 1, -1).astype(np.int64)

    all_idx = np.arange(len(ytr))
    train_pool, val_idx = train_test_split(
        all_idx,
        test_size=float(CFG["val_split"]),
        stratify=ytr,
        random_state=int(seed),
    )
    yp = ytr[train_pool]
    pos = train_pool[yp == 1]
    neg = train_pool[yp == -1]
    nneg = min(
        len(neg),
        int(round(len(pos) * float(CFG["neg_to_pos_ratio"]))),
    )
    rng = np.random.default_rng(int(seed))
    neg = rng.choice(neg, size=nneg, replace=False)
    train_idx = np.concatenate([pos, neg])
    rng.shuffle(train_idx)
    return ytr, yte, train_idx, val_idx


def load_data(
    dataset: str,
    normal_class: int,
    seed: int,
    data_root: Path,
) -> dict:
    dataset = dataset.lower()
    if dataset == "fashionmnist":
        tr = datasets.FashionMNIST(
            root=str(data_root), train=True, download=True
        )
        te = datasets.FashionMNIST(
            root=str(data_root), train=False, download=True
        )
        xtr = F.pad(
            tr.data.unsqueeze(1).float() / 255.0,
            (2, 2, 2, 2),
        ).contiguous()
        xte = F.pad(
            te.data.unsqueeze(1).float() / 255.0,
            (2, 2, 2, 2),
        ).contiguous()
        ytr_cls = tr.targets.numpy().astype(np.int64)
        yte_cls = te.targets.numpy().astype(np.int64)
        in_ch = 1
    elif dataset == "cifar10":
        tr = datasets.CIFAR10(
            root=str(data_root), train=True, download=True
        )
        te = datasets.CIFAR10(
            root=str(data_root), train=False, download=True
        )
        xtr = (
            torch.from_numpy(np.asarray(tr.data).copy())
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
            .contiguous()
        )
        xte = (
            torch.from_numpy(np.asarray(te.data).copy())
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
            .contiguous()
        )
        ytr_cls = np.asarray(tr.targets, dtype=np.int64)
        yte_cls = np.asarray(te.targets, dtype=np.int64)
        in_ch = 3
    else:
        raise ValueError(f"unknown dataset {dataset!r}")

    ytr, yte, train_idx, val_idx = _split_one_class(
        ytr_cls, yte_cls, normal_class, seed
    )
    return {
        "dataset": dataset,
        "in_ch": in_ch,
        "xtr": xtr,
        "ytr": torch.tensor(ytr, dtype=torch.long),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "xte": xte,
        "yte": torch.tensor(yte, dtype=torch.long),
    }


def make_loaders(data: dict, seed: int) -> dict:
    ds_train_fixed = TensorDatasetIndexed(
        data["xtr"], data["ytr"], data["train_idx"]
    )
    ds_train_shuffle = TensorDatasetIndexed(
        data["xtr"], data["ytr"], data["train_idx"]
    )
    ds_val = TensorDatasetIndexed(
        data["xtr"], data["ytr"], data["val_idx"]
    )
    ds_test = TensorDatasetIndexed(
        data["xte"], data["yte"], np.arange(len(data["yte"]))
    )
    g = torch.Generator().manual_seed(int(seed))
    kwargs = dict(num_workers=0, pin_memory=torch.cuda.is_available())
    return {
        "train_fixed": DataLoader(
            ds_train_fixed,
            batch_size=int(CFG["batch_eval"]),
            shuffle=False,
            **kwargs,
        ),
        "train_shuffle": DataLoader(
            ds_train_shuffle,
            batch_size=int(CFG["batch_train"]),
            shuffle=True,
            generator=g,
            **kwargs,
        ),
        "val": DataLoader(
            ds_val,
            batch_size=int(CFG["batch_eval"]),
            shuffle=False,
            **kwargs,
        ),
        "test": DataLoader(
            ds_test,
            batch_size=int(CFG["batch_eval"]),
            shuffle=False,
            **kwargs,
        ),
    }


def balanced_subset_indices(
    y_pm1: torch.Tensor,
    per_side: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    y = y_pm1.detach().cpu().numpy()
    chosen = []
    for side in (1, -1):
        idx = np.flatnonzero(y == side)
        if per_side > 0 and len(idx) > int(per_side):
            idx = rng.choice(idx, size=int(per_side), replace=False)
        chosen.append(np.asarray(idx, dtype=np.int64))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def fixed_split_subset(
    data: dict,
    split: str,
    per_side: int,
    subset_seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    if split == "val":
        base = torch.from_numpy(data["val_idx"])
        x = data["xtr"][base]
        y = data["ytr"][base]
        original_indices = np.asarray(data["val_idx"], dtype=np.int64)
    elif split == "test":
        x = data["xte"]
        y = data["yte"]
        original_indices = np.arange(len(y), dtype=np.int64)
    else:
        raise ValueError(split)

    loc = balanced_subset_indices(y, int(per_side), int(subset_seed))
    ii = torch.from_numpy(loc)
    return x[ii], y[ii], original_indices[loc]


# =============================================================================
# Model / solver / scores
# =============================================================================


def build_solver(device: torch.device, gamma_spec: str | float):
    return dlm.LargeMarginLpSVDD_FW(
        gamma=gamma_spec,
        p=float(CFG["p"]),
        nu=float(CFG["nu"]),
        dc1=float(CFG["dc1"]),
        dc2=float(CFG["dc2"]),
        max_fw_iter=int(CFG["fw_iters_train"]),
        tol=None,
        device=str(device),
        dtype=torch.float64,
        fenchel_slack_fix=False,
        step_rule="line_search",
    )


@torch.no_grad()
def extract_features(model, loader, device: torch.device) -> torch.Tensor:
    model.eval()
    out = []
    for xb, _ in loader:
        out.append(model(xb.to(device)).double())
    return torch.cat(out, dim=0)


@torch.no_grad()
def score_loader(
    model,
    svdd,
    loader,
    device: torch.device,
    need_pre: bool = False,
):
    model.eval()
    ss, yy, rr = [], [], []
    for xb, yb in loader:
        xb = xb.to(device)
        if need_pre:
            pre = model.pre_features(xb)
            z = model.safe_norm(pre)
            rr.append(pre.norm(dim=1).double().cpu())
        else:
            z = model(xb)
        ss.append(svdd.decision_function_torch(z).double().cpu())
        yy.append(yb.cpu())
    if need_pre:
        return torch.cat(ss), torch.cat(yy), torch.cat(rr)
    return torch.cat(ss), torch.cat(yy)


def clean_auc(y_pm1: torch.Tensor | np.ndarray, scores) -> float:
    y = (
        y_pm1.detach().cpu().numpy()
        if isinstance(y_pm1, torch.Tensor)
        else np.asarray(y_pm1)
    )
    s = (
        scores.detach().cpu().numpy()
        if isinstance(scores, torch.Tensor)
        else np.asarray(scores)
    )
    return float(roc_auc_score((y == -1).astype(np.int64), s))


def strict_auc(y_pm1: torch.Tensor | np.ndarray, scores) -> float:
    """Strict anomaly-normal pair fraction, matching cAUC tie semantics."""
    y = (
        y_pm1.detach().cpu().numpy()
        if isinstance(y_pm1, torch.Tensor)
        else np.asarray(y_pm1)
    )
    s = (
        scores.detach().cpu().numpy()
        if isinstance(scores, torch.Tensor)
        else np.asarray(scores)
    ).astype(np.float64)
    sn = s[y == 1]
    sa = s[y == -1]
    if len(sn) == 0 or len(sa) == 0:
        return 0.5
    # O(n log n), strict sa > sn.
    sn_sorted = np.sort(sn)
    return float(np.searchsorted(sn_sorted, sa, side="left").sum()) / float(len(sn) * len(sa))


# =============================================================================
# Safe-normalization theorem bound and representation losses
# =============================================================================


def dw_lphi(
    R: torch.Tensor,
    eps: torch.Tensor,
    Lpre: float,
    tau_sn: float,
) -> torch.Tensor:
    R = R.to(torch.float64)
    eps = eps.to(torch.float64)
    Lpre = float(Lpre)
    tau_sn = float(tau_sn)
    global_l = torch.full_like(R, Lpre / tau_sn)
    favorable = R - Lpre * eps > tau_sn
    denom = (2.0 * R - Lpre * eps).clamp_min(1e-15)
    local = 2.0 * Lpre / denom
    return torch.where(favorable, torch.minimum(global_l, local), global_l)


def hgamma_t(r: torch.Tensor, gamma: float) -> torch.Tensor:
    r = r.to(torch.float64).clamp_min(0.0)
    return (
        -2.0 * torch.expm1(-float(gamma) * r.square())
    ).clamp_min(0.0).sqrt()


def balanced_softplus(
    normal_term: torch.Tensor,
    anomaly_term: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    terms = []
    mp = y == 1
    ma = y == -1
    if bool(mp.any()):
        terms.append(F.softplus(normal_term[mp]).mean())
    if bool(ma.any()):
        terms.append(F.softplus(anomaly_term[ma]).mean())
    if not terms:
        raise RuntimeError("empty training batch")
    return sum(terms)


def clean_margin_loss(
    f: torch.Tensor,
    y: torch.Tensor,
    bN: float,
    bA: float,
) -> torch.Tensor:
    return balanced_softplus(f - float(bN), float(bA) - f, y)


def theorem_shift_vector(
    model,
    pre: torch.Tensor,
    svdd,
    eps: float,
    Lpre_fixed: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    gamma = float(svdd.gamma_used_)
    R = pre.norm(dim=1).detach().to(torch.float64)
    e = torch.full_like(R, float(eps))
    lphi = dw_lphi(
        R, e, float(Lpre_fixed), float(model.tau_sn)
    ).detach()
    dz = torch.minimum(
        lphi * float(eps), torch.full_like(lphi, 2.0)
    )
    return hgamma_t(dz, gamma).to(dtype).detach()


def pair_score_gap_matrix(
    f: torch.Tensor,
    y: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s = torch.sqrt(
        torch.clamp(f, min=0.0) + float(CFG["eps_num"])
    )
    a = y == -1
    n = y == 1
    if not bool(a.any()) or not bool(n.any()):
        return s.new_zeros((0, 0)), a, n
    return s[a][:, None] - s[n][None, :], a, n


def soft_pair_radius_loss(
    model,
    pre: torch.Tensor,
    f: torch.Tensor,
    y: torch.Tensor,
    svdd,
    radius_scale: float,
    Lpre_fixed: float,
) -> torch.Tensor:
    d, a, n = pair_score_gap_matrix(f, y)
    if d.numel() == 0:
        return f.sum() * 0.0

    current_max = max(
        1e-8, float(RADIUS_GRID_MAX) * float(radius_scale)
    )
    delta = current_max / int(RADIUS_GRID_BINS)
    radii = [
        (j + 0.5) * delta for j in range(int(RADIUS_GRID_BINS))
    ]
    probs = []
    for eps_t in radii:
        B = theorem_shift_vector(
            model, pre, svdd, eps_t, Lpre_fixed, f.dtype
        )
        robust_gap = d - B[a][:, None] - B[n][None, :]
        probs.append(
            torch.sigmoid(
                robust_gap / float(RADIUS_SIGMOID_TEMPERATURE)
            )
        )
    soft_radius = delta * torch.stack(probs, dim=0).sum(dim=0)
    return 1.0 - (soft_radius / current_max).mean()


def method_spec(method: str) -> dict:
    if method == "radius_integral_b0.5":
        return {
            "kind": "radius_integral",
            "beta": ROBUST_BETA,
            "grid_max": RADIUS_GRID_MAX,
            "grid_bins": RADIUS_GRID_BINS,
            "temperature": RADIUS_SIGMOID_TEMPERATURE,
        }
    raise ValueError(method)


# =============================================================================
# Geometry / final refit / deployment threshold
# =============================================================================


def geometry_diagnostics(svdd) -> dict:
    r2p, rho2p = svdd.recover_r2_rho2_primal()
    raw_r2 = fval(svdd.r2_raw_)
    raw_rho2 = fval(svdd.rho2_raw_)
    r2 = fval(svdd.r2_)
    rho2 = fval(svdd.rho2_)
    gap = fval(svdd.fw_gap_last_)

    dual_target = finite(gap) and gap <= float(CFG["final_fw_gap_target"])
    dual_acceptable = finite(gap) and gap <= float(
        CFG["final_fw_gap_hard_fail"]
    )
    recovery_match = (
        (not bool(svdd.recovery_fallback_))
        and finite(r2)
        and finite(rho2)
        and abs(r2 - float(r2p)) <= float(CFG["recovery_match_tol"])
        and abs(rho2 - float(rho2p)) <= float(CFG["recovery_match_tol"])
    )
    positive_radius = (
        dual_acceptable
        and (not bool(svdd.recovery_fallback_))
        and recovery_match
        and finite(raw_r2)
        and raw_r2 > float(CFG["interior_tol"])
        and float(r2p) > float(CFG["interior_tol"])
    )
    strict_interior = (
        positive_radius
        and finite(raw_rho2)
        and raw_rho2 > float(CFG["interior_tol"])
        and float(rho2p) > float(CFG["interior_tol"])
    )

    if not dual_acceptable:
        primary_reason = "dual_gap_not_acceptable"
    elif float(r2p) <= float(CFG["interior_tol"]):
        primary_reason = "active_r2_zero_boundary"
    elif bool(svdd.recovery_fallback_):
        primary_reason = "kkt_recovery_fallback"
    elif not recovery_match:
        primary_reason = "kkt_primal_mismatch"
    else:
        primary_reason = "valid_positive_radius"

    return {
        "fw_gap": gap,
        "dual_converged_target": bool(dual_target),
        "dual_acceptable": bool(dual_acceptable),
        "recovery_fallback": bool(svdd.recovery_fallback_),
        "recovery_match": bool(recovery_match),
        "r2": r2,
        "rho2": rho2,
        "r2_raw": raw_r2,
        "rho2_raw": raw_rho2,
        "primal_r2": float(r2p),
        "primal_rho2": float(rho2p),
        "primal_r2_active": float(r2p) <= float(CFG["interior_tol"]),
        "primal_rho2_active": float(rho2p) <= float(CFG["interior_tol"]),
        "positive_radius_geometry": bool(positive_radius),
        "strict_interior_geometry": bool(strict_interior),
        "rho_boundary": float(rho2p) <= float(CFG["interior_tol"]),
        "failure_reason": primary_reason,
        "bN_raw": raw_r2 - raw_rho2 if finite(raw_r2) and finite(raw_rho2) else float("nan"),
        "bA_raw": raw_r2 + raw_rho2 if finite(raw_r2) and finite(raw_rho2) else float("nan"),
        "primal_bN": fval(getattr(svdd, "primal_bN_", None)),
        "primal_bA": fval(getattr(svdd, "primal_bA_", None)),
        "margin_band_valid": bool(getattr(svdd, "margin_band_valid_", False)),
        "margin_band_reason": str(getattr(svdd, "margin_band_reason_", "")),
        "n_sv_pos": int(getattr(svdd, "n_sv_pos_", 0)),
        "n_sv_neg": int(getattr(svdd, "n_sv_neg_", 0)),
    }


def strict_final_refit(svdd, Z: torch.Tensor, y: torch.Tensor) -> dict:
    total = 0
    rounds: List[dict] = []
    target = float(CFG["final_fw_gap_target"])
    hard = int(CFG["final_refit_max_total"])
    chunk = int(CFG["final_refit_chunk"])

    while total < hard:
        req = min(chunk, hard - total)
        gap = svdd.refit_converged(Z, y, iters=req, tol=target)
        ran = int(svdd.fw_iters_run_)
        total += max(1, ran)
        r2p, rho2p = svdd.recover_r2_rho2_primal()
        rounds.append(
            {
                "round": len(rounds) + 1,
                "iters_requested": req,
                "iters_run": ran,
                "total_iters": total,
                "fw_gap": float(gap),
                "r2_raw": fval(svdd.r2_raw_),
                "rho2_raw": fval(svdd.rho2_raw_),
                "primal_r2": float(r2p),
                "primal_rho2": float(rho2p),
                "fallback": bool(svdd.recovery_fallback_),
            }
        )
        print(
            f"  final-refit round {len(rounds)}: pairwise iters={ran} "
            f"total~{total} gap={float(gap):.3e} "
            f"r2raw={fval(svdd.r2_raw_):+.6g} "
            f"rho2raw={fval(svdd.rho2_raw_):+.6g} "
            f"fallback={bool(svdd.recovery_fallback_)}"
        )
        if float(gap) <= target or ran <= 0:
            break

    svdd.synchronize_exact_state()
    geom = geometry_diagnostics(svdd)
    geom["pairwise_iters_total"] = int(total)
    geom["rounds"] = rounds
    return geom


@torch.no_grad()
def deployment_threshold(svdd, geom: dict) -> Tuple[float, str]:
    if bool(geom["positive_radius_geometry"]):
        return float(geom["r2_raw"]), "dlm_r2"
    f_train = (
        1.0 - 2.0 * svdd.cached_K_beta_t_ + svdd.const_
    ).detach()
    pos = svdd.t_ == 1
    if not bool(pos.any()):
        raise RuntimeError("cannot form q90 fallback without normal training samples")
    tau = torch.quantile(
        f_train[pos], float(CFG["fallback_quantile"])
    )
    return max(0.0, float(tau)), "normal_q90_fallback"


# =============================================================================
# Certificate evaluation
# =============================================================================


def _extract_x_features_pre(
    model,
    x: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    Z, R = [], []
    with torch.no_grad():
        model.eval()
        for s in range(0, len(x), int(CFG["batch_eval"])):
            xb = x[s : s + int(CFG["batch_eval"])].to(device)
            pre = model.pre_features(xb)
            Z.append(model.safe_norm(pre).double())
            R.append(pre.norm(dim=1).double())
    return torch.cat(Z), torch.cat(R)


@torch.no_grad()
def cert_interval_metrics_tensors(
    model,
    svdd,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    eps_list: Sequence[float],
    tau: float,
) -> dict:
    svdd.synchronize_exact_state()
    Z, R = _extract_x_features_pre(model, x, device)
    cert = dlm.RBFCertifier(
        svdd,
        L_pre=float(model.lipschitz_pre()),
        tau_sn=float(model.tau_sn),
        eps_max=max(2.0, 4.0 * max(float(e) for e in eps_list)),
    )
    f, dists = cert.scores_and_dists(Z)
    yn = y.detach().cpu().numpy()
    out: Dict[str, Any] = {
        "clean_auc_subset": clean_auc(y, f.detach().cpu()),
        "strict_clean_auc_subset": strict_auc(y, f.detach().cpu()),
    }

    for eps in eps_list:
        lo, hi = cert.score_intervals(f, dists, R, float(eps))
        e = int(round(float(eps) * 255))
        lo_np = lo.detach().cpu().numpy()
        hi_np = hi.detach().cpu().numpy()

        # Threshold-free pairwise certified AUROC, strict anomaly-low > normal-high.
        out[f"cauc_{e}"] = float(
            dlm.RBFCertifier.interval_certified_auc(
                lo_np, hi_np, yn
            )
        )

        normal = yn == 1
        anomaly = yn == -1
        normal_cert_correct = hi_np[normal] <= float(tau)
        anomaly_cert_correct = lo_np[anomaly] > float(tau)
        nr = float(normal_cert_correct.mean()) if normal.any() else float("nan")
        ar = float(anomaly_cert_correct.mean()) if anomaly.any() else float("nan")
        out[f"normal_cert_recall_{e}"] = nr
        out[f"anomaly_cert_recall_{e}"] = ar
        out[f"cbacc_{e}"] = 0.5 * (nr + ar)

        persistent = (hi_np <= float(tau)) | (lo_np > float(tau))
        out[f"certfrac_{e}"] = float(persistent.mean())

    xs = [0.0] + [float(e) for e in eps_list]
    ys = [float(out["strict_clean_auc_subset"])] + [
        float(out[f"cauc_{int(round(float(e)*255))}"])
        for e in eps_list
    ]
    # Normalize by the endpoint so the area remains on the [0,1] scale.
    out["cauc_area_0_72"] = float(
        np.trapz(np.asarray(ys), np.asarray(xs)) / max(xs[-1], 1e-15)
    )
    return out


def quick_validation(
    model,
    svdd,
    data: dict,
    device: torch.device,
    seed: int,
) -> Tuple[float, float, float]:
    # cAUC is threshold-free.  tau is needed only by other fields returned by
    # the generic evaluator, and the current nonnegative svdd.r2_ is adequate
    # for these throwaway checkpoint-selection diagnostics.
    x, y, _ = fixed_split_subset(
        data,
        "val",
        int(CFG["val_cert_per_side"]),
        subset_seed=1_000_000 + int(seed),
    )
    tau_tmp = max(0.0, fval(svdd.r2_, 0.0))
    m = cert_interval_metrics_tensors(
        model,
        svdd,
        x,
        y,
        device,
        (8 / 255, 16 / 255),
        tau_tmp,
    )
    return (
        float(m["clean_auc_subset"]),
        float(m["cauc_8"]),
        float(m["cauc_16"]),
    )


# =============================================================================
# Robust epoch checkpointing
# =============================================================================


def _rng_byte_cpu(x, name: str) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.detach().to(device="cpu", dtype=torch.uint8)
    else:
        t = torch.as_tensor(x, dtype=torch.uint8, device="cpu")
    if t.ndim != 1:
        t = t.reshape(-1)
    if t.numel() == 0:
        raise RuntimeError(f"{name} is empty")
    return t.contiguous()


def _cuda_rng_states_cpu():
    if not torch.cuda.is_available():
        return None
    return [
        _rng_byte_cpu(s, f"cuda_rng[{i}]").clone()
        for i, s in enumerate(torch.cuda.get_rng_state_all())
    ]


def _restore_cuda_rng_states(raw) -> None:
    if not torch.cuda.is_available() or raw is None:
        return
    if isinstance(raw, torch.Tensor):
        raw = [raw]
    n_now = torch.cuda.device_count()
    for i in range(min(n_now, len(raw))):
        torch.cuda.set_rng_state(
            _rng_byte_cpu(raw[i], f"cuda_rng[{i}]"), device=i
        )


def _move_optimizer_state(opt, device: torch.device) -> None:
    for state in opt.state.values():
        for k, v in list(state.items()):
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


def save_training_progress(
    path: Path,
    *,
    phash: str,
    epoch: int,
    model,
    opt,
    svdd,
    best_key,
    best_state,
    best_epoch,
    best_gamma,
    best_metrics,
    history,
    loaders,
) -> None:
    blob = {
        "format": 3,
        "protocol_hash": phash,
        "epoch": int(epoch),
        "model_state": {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        },
        "optimizer_state": opt.state_dict(),
        "svdd_state": svdd.state_dict_svdd(),
        "best_key": tuple(best_key),
        "best_state": best_state,
        "best_epoch": int(best_epoch),
        "best_gamma": best_gamma,
        "best_metrics": best_metrics,
        "history": history,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": _rng_byte_cpu(torch.get_rng_state(), "torch_rng").clone(),
        "cuda_rng": _cuda_rng_states_cpu(),
        "loader_rng": _rng_byte_cpu(
            loaders["train_shuffle"].generator.get_state(), "loader_rng"
        ).clone(),
    }
    atomic_torch_save(blob, path)


def load_training_progress(
    path: Path,
    *,
    phash: str,
    model,
    opt,
    device: torch.device,
    loaders,
):
    blob = torch_load_cpu(path)
    require_hash(blob, phash, path)
    if int(blob.get("format", -1)) != 3:
        raise RuntimeError(f"unsupported progress format in {path}")
    model.load_state_dict(blob["model_state"], strict=True)
    opt.load_state_dict(blob["optimizer_state"])
    _move_optimizer_state(opt, device)
    svdd = dlm.LargeMarginLpSVDD_FW.load_from_state(
        blob["svdd_state"], device=str(device)
    )
    # Invariant: this protocol uses the Eq. (4) convention only.
    if bool(svdd.fenchel_slack_fix):
        raise RuntimeError("resume checkpoint uses fenchel_slack_fix=True, which this protocol does not allow")
    if abs(float(svdd.p) - 2.0) > 1e-12 or abs(float(svdd.nu) - 10.0) > 1e-12:
        raise RuntimeError("resume checkpoint p/nu does not match p=2, nu=10")

    random.setstate(blob["python_rng"])
    np.random.set_state(blob["numpy_rng"])
    torch.set_rng_state(_rng_byte_cpu(blob["torch_rng"], "torch_rng"))
    _restore_cuda_rng_states(blob.get("cuda_rng"))
    loaders["train_shuffle"].generator.set_state(
        _rng_byte_cpu(blob["loader_rng"], "loader_rng")
    )
    return svdd, blob


# =============================================================================
# Paths
# =============================================================================


def cell_name(dataset: str, method: str, cls: int, seed: int) -> str:
    return f"{dataset}__{method}__c{int(cls)}__s{int(seed)}"


def cell_dir(
    out_root: Path,
    dataset: str,
    method: str,
    cls: int,
    seed: int,
) -> Path:
    return out_root / "runs" / dataset / method / f"c{cls}_s{seed}"


# =============================================================================
# Full alternating training
# =============================================================================


def train_one(
    *,
    args: argparse.Namespace,
    phash: str,
    dataset: str,
    method: str,
    normal_class: int,
    seed: int,
    device: torch.device,
) -> dict:
    rdir = cell_dir(args.out_root, dataset, method, normal_class, seed)
    summary_path = rdir / "summary.json"
    # Stored DLM-SVDD detector.  The file name is a fixed format label that all
    # scripts of this repository read.
    detector_path = rdir / "detector_v63.pt"
    progress_path = rdir / "progress.pt"

    if summary_path.exists() and detector_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        require_hash(s, phash, summary_path)
        print(f"[resume completed training] {cell_name(dataset, method, normal_class, seed)}")
        return s

    rdir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    data = load_data(dataset, normal_class, seed, args.data_root)
    loaders = make_loaders(data, seed)
    y_train = data["ytr"][torch.from_numpy(data["train_idx"])].to(device)

    model = dlm.CayleyLipschitzBackbone(
        in_ch=int(data["in_ch"]),
        width=int(CFG["width"]),
        feat_dim=int(CFG["feat_dim"]),
        tau_sn=float(CFG["tau_sn"]),
        bjorck_head=bool(CFG["bjorck_head"]),
    ).to(device)
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(CFG["lr"]),
        weight_decay=float(CFG["weight_decay"]),
    )
    svdd = build_solver(device, "auto_once")

    best_key = (-float("inf"), -float("inf"))
    best_state = None
    best_epoch = -1
    best_gamma = None
    best_metrics = None
    history: List[dict] = []
    start_epoch = 1

    if progress_path.exists():
        svdd, prog = load_training_progress(
            progress_path,
            phash=phash,
            model=model,
            opt=opt,
            device=device,
            loaders=loaders,
        )
        best_key = tuple(prog["best_key"])
        best_state = prog["best_state"]
        best_epoch = int(prog["best_epoch"])
        best_gamma = prog["best_gamma"]
        best_metrics = prog["best_metrics"]
        history = list(prog["history"])
        start_epoch = int(prog["epoch"]) + 1
        print(
            f"\n=== RESUME {cell_name(dataset, method, normal_class, seed)} "
            f"from epoch {start_epoch} ==="
        )
    else:
        print(f"\n=== TRAIN {cell_name(dataset, method, normal_class, seed)} ===")

    spec = method_spec(method)

    for epoch in range(start_epoch, int(CFG["epochs"]) + 1):
        t0 = time.time()
        with torch.no_grad():
            Z = extract_features(model, loaders["train_fixed"], device)
        svdd.update_beta_fw(
            Z,
            y_train,
            d_factor=AUTO_ETA,
            reset_beta=(epoch == 1),
        )
        if bool(svdd.fenchel_slack_fix):
            raise RuntimeError("invariant broken: fenchel_slack_fix=True is active")

        bN = fval(svdd.r2_) - fval(svdd.rho2_)
        bA = fval(svdd.r2_) + fval(svdd.rho2_)
        Lpre_epoch = float(model.lipschitz_pre())
        radius_scale = min(
            1.0, epoch / max(1, int(CFG["eps_anneal_epochs"]))
        )

        model.train()
        losses, clean_losses, robust_losses = [], [], []

        for xb, yb in loaders["train_shuffle"]:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad(set_to_none=True)
            pre = model.pre_features(xb)
            z = model.safe_norm(pre)
            f = svdd.decision_function_torch(z).float()
            clean_l = clean_margin_loss(f, yb, bN, bA)

            if spec["kind"] == "radius_integral":
                robust_l = soft_pair_radius_loss(
                    model,
                    pre,
                    f,
                    yb,
                    svdd,
                    radius_scale,
                    Lpre_epoch,
                )
            else:
                raise RuntimeError(spec["kind"])

            loss = clean_l + float(spec["beta"]) * robust_l
            loss.backward()
            if float(CFG["grad_clip"]) > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(CFG["grad_clip"])
                )
            opt.step()

            losses.append(float(loss.detach()))
            clean_losses.append(float(clean_l.detach()))
            robust_losses.append(float(robust_l.detach()))

        val_auc = val_cauc8 = val_cauc16 = None
        if (
            epoch % int(CFG["eval_every"]) == 0
            or epoch == int(CFG["epochs"])
        ):
            with torch.no_grad():
                Zsync = extract_features(model, loaders["train_fixed"], device)
            svdd.update_beta_fw(
                Zsync,
                y_train,
                d_factor=AUTO_ETA,
                reset_beta=False,
            )
            # Full validation AUROC for tie-breaking/reporting.
            fv, yv = score_loader(model, svdd, loaders["val"], device)
            val_auc = clean_auc(yv, fv)
            _, val_cauc8, val_cauc16 = quick_validation(
                model, svdd, data, device, seed
            )
            key = (float(val_cauc8), float(val_auc))
            if key > best_key:
                best_key = key
                best_epoch = int(epoch)
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                best_gamma = float(svdd.gamma_used_)
                best_metrics = {
                    "val_auroc": float(val_auc),
                    "val_cauc8": float(val_cauc8),
                    "val_cauc16": float(val_cauc16),
                }

        row = {
            "epoch": int(epoch),
            "loss": mean(losses),
            "clean_loss": mean(clean_losses),
            "robust_loss": mean(robust_losses),
            "radius_scale": float(radius_scale),
            "gamma": fval(svdd.gamma_used_),
            "fw_gap": fval(svdd.fw_gap_last_),
            "r2": fval(svdd.r2_),
            "rho2": fval(svdd.rho2_),
            "r2_raw": fval(svdd.r2_raw_),
            "rho2_raw": fval(svdd.rho2_raw_),
            "bN": bN,
            "bA": bA,
            "recovery_fallback": bool(svdd.recovery_fallback_),
            "val_auroc": val_auc,
            "val_cauc8": val_cauc8,
            "val_cauc16": val_cauc16,
            "runtime_sec": time.time() - t0,
        }
        history.append(row)
        msg = (
            f"ep {epoch:03d}/{CFG['epochs']} loss={row['loss']:.5f} "
            f"rob={row['robust_loss']:.5f} gamma={row['gamma']:.5g} "
            f"fw={row['fw_gap']:.2e} r2raw={row['r2_raw']:+.5f} "
            f"rho2raw={row['rho2_raw']:+.5f} bN={row['bN']:+.5f} "
            f"fallback={row['recovery_fallback']}"
        )
        if val_auc is not None:
            msg += (
                f" val_auc={val_auc:.5f} cAUC8={val_cauc8:.5f} "
                f"cAUC16={val_cauc16:.5f}"
            )
        msg += f" best@{best_epoch} {row['runtime_sec']:.1f}s"
        print(msg)

        save_training_progress(
            progress_path,
            phash=phash,
            epoch=epoch,
            model=model,
            opt=opt,
            svdd=svdd,
            best_key=best_key,
            best_state=best_state,
            best_epoch=best_epoch,
            best_gamma=best_gamma,
            best_metrics=best_metrics,
            history=history,
            loaders=loaders,
        )

    if best_state is None or best_gamma is None or best_metrics is None:
        raise RuntimeError("no validation checkpoint selected")

    # Restore the best representation and fit a fresh solver there.
    model.load_state_dict(best_state, strict=True)
    model = model.to(device).eval()
    with torch.no_grad():
        Zfinal = extract_features(model, loaders["train_fixed"], device)

    final_svdd = build_solver(device, float(best_gamma))
    final_svdd.update_beta_fw(Zfinal, y_train, reset_beta=True)
    refit = strict_final_refit(final_svdd, Zfinal, y_train)
    tau, tau_source = deployment_threshold(final_svdd, refit)

    # Full clean test metrics at deployed threshold.
    ft, yt = score_loader(model, final_svdd, loaders["test"], device)
    pred = torch.where(ft <= float(tau), 1, -1)
    test_auc = clean_auc(yt, ft)
    test_bacc = float(
        balanced_accuracy_score(yt.numpy(), pred.numpy())
    )

    meta = {
        "protocol_hash": phash,
        "dataset": dataset,
        "method": method,
        "normal_class": int(normal_class),
        "seed": int(seed),
        "p": 2.0,
        "nu": 10.0,
        "auto_eta": AUTO_ETA,
        "gamma_resolved": float(final_svdd.gamma_used_),
        "best_epoch": int(best_epoch),
        "best_metrics": best_metrics,
        "final_geometry": refit,
        "tau": float(tau),
        "tau_source": tau_source,
    }
    tmp_det = detector_path.with_suffix(detector_path.suffix + ".tmp")
    dlm.save_detector(model, final_svdd, tmp_det, meta=meta)
    os.replace(tmp_det, detector_path)

    summary = {
        "complete": True,
        "protocol_hash": phash,
        "dataset": dataset,
        "method": method,
        "method_spec": spec,
        "normal_class": int(normal_class),
        "seed": int(seed),
        "p": 2.0,
        "nu": 10.0,
        "auto_eta": AUTO_ETA,
        "gamma_resolved": float(final_svdd.gamma_used_),
        "best_epoch": int(best_epoch),
        "best_val_auroc": float(best_metrics["val_auroc"]),
        "best_val_cauc8": float(best_metrics["val_cauc8"]),
        "best_val_cauc16": float(best_metrics["val_cauc16"]),
        "test_auroc": float(test_auc),
        "test_bacc_deployed": float(test_bacc),
        "tau": float(tau),
        "tau_source": tau_source,
        "L_pre": float(model.lipschitz_pre()),
        "final_geometry": refit,
        "detector_path": str(detector_path.resolve()),
        "history_path": str((rdir / "history.json").resolve()),
    }
    atomic_json(history, rdir / "history.json")
    atomic_json(summary, summary_path)
    if progress_path.exists():
        progress_path.unlink()

    print(
        f"FINAL {cell_name(dataset, method, normal_class, seed)}: "
        f"AUROC={test_auc:.5f} BAcc={test_bacc:.5f} "
        f"gap={refit['fw_gap']:.3e} "
        f"positive_radius={refit['positive_radius_geometry']} "
        f"tau={tau_source}"
    )
    return summary


# =============================================================================
# Final deterministic evaluation per completed detector
# =============================================================================


def evaluate_one(
    *,
    args: argparse.Namespace,
    phash: str,
    dataset: str,
    method: str,
    cls: int,
    seed: int,
    device: torch.device,
) -> dict:
    rdir = cell_dir(args.out_root, dataset, method, cls, seed)
    sp = rdir / "summary.json"
    dp = rdir / "detector_v63.pt"
    rp = rdir / "test_metrics.json"
    if rp.exists():
        r = json.loads(rp.read_text(encoding="utf-8"))
        require_hash(r, phash, rp)
        print(f"[resume completed eval] {cell_name(dataset, method, cls, seed)}")
        return r
    if not sp.exists() or not dp.exists():
        raise FileNotFoundError(
            f"missing completed training cell {cell_name(dataset, method, cls, seed)}"
        )
    summary = json.loads(sp.read_text(encoding="utf-8"))
    require_hash(summary, phash, sp)

    model, svdd, _ = dlm.load_detector(dp, device=str(device))
    if bool(svdd.fenchel_slack_fix):
        raise RuntimeError("loaded detector uses fenchel_slack_fix=True")
    svdd.synchronize_exact_state()
    geom = geometry_diagnostics(svdd)
    tau, tau_source = deployment_threshold(svdd, geom)

    data = load_data(dataset, cls, seed, args.data_root)
    loaders = make_loaders(data, seed)
    full_f, full_y = score_loader(model, svdd, loaders["test"], device)
    pred = torch.where(full_f <= float(tau), 1, -1)
    full_auc = clean_auc(full_y, full_f)
    full_bacc = float(
        balanced_accuracy_score(full_y.numpy(), pred.numpy())
    )

    x, y, _ = fixed_split_subset(
        data,
        "test",
        int(CFG["test_cert_per_side"]),
        subset_seed=2_000_000 + 1000 * int(seed) + int(cls),
    )
    cm = cert_interval_metrics_tensors(
        model,
        svdd,
        x,
        y,
        device,
        CFG["eval_eps"],
        tau,
    )

    row = {
        "complete": True,
        "protocol_hash": phash,
        "dataset": dataset,
        "method": method,
        "class": int(cls),
        "seed": int(seed),
        "gamma": float(svdd.gamma_used_),
        "tau": float(tau),
        "tau_source": tau_source,
        "deploy_fallback": tau_source != "dlm_r2",
        "test_auroc": float(full_auc),
        "test_bacc_deployed": float(full_bacc),
        **{k: v for k, v in geom.items() if k != "rounds"},
        **cm,
    }
    atomic_json(row, rp)
    del model, svdd, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


# =============================================================================
# Tightness: certificate route decomposition
# =============================================================================


@torch.no_grad()
def gradient_feature_radius(
    cert,
    f: torch.Tensor,
    dists: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    f = f.to(cert.dev, torch.float64).clamp_min(0.0)
    gap = (f - float(tau)).abs()
    Dvec = torch.full_like(gap, cert.feature_diameter)
    at_D_ok = cert._L_loc(dists, Dvec) * Dvec < gap
    lo = torch.zeros_like(gap)
    hi = Dvec.clone()
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        ok = cert._L_loc(dists, mid) * mid < gap
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid)
    return torch.where(
        at_D_ok, torch.full_like(lo, float("inf")), lo
    )


@torch.no_grad()
def certificate_routes(
    model,
    svdd,
    xb: torch.Tensor,
    tau: float,
) -> Dict[str, Any]:
    model.eval()
    svdd.synchronize_exact_state()
    pre = model.pre_features(xb)
    z = model.safe_norm(pre).double()
    R_pre = pre.norm(dim=1).double()

    cert = dlm.RBFCertifier(
        svdd,
        L_pre=float(model.lipschitz_pre()),
        tau_sn=float(model.tau_sn),
        eps_max=float(CFG["cert_eps_max"]),
    )
    f, dists = cert.scores_and_dists(z)
    feat_metric = cert.metric_feature_radius(f, float(tau))
    feat_cap = cert.cap_feature_radius(f, float(tau))
    feat_grad = gradient_feature_radius(cert, f, dists, float(tau))
    feat_final = cert.feature_radius(f, dists, float(tau))
    feat_manual = torch.maximum(
        torch.maximum(feat_metric, feat_cap), feat_grad
    )

    finite_mask = torch.isfinite(feat_final) & torch.isfinite(feat_manual)
    if bool(finite_mask.any()):
        err = (feat_final[finite_mask] - feat_manual[finite_mask]).abs().max()
        if float(err) > 1e-8:
            raise RuntimeError(
                f"feature-radius route decomposition mismatch: {float(err):.3e}"
            )
    if not torch.equal(torch.isinf(feat_final), torch.isinf(feat_manual)):
        raise RuntimeError("feature-radius infinity masks disagree")

    r_metric_dw = cert.input_radius(feat_metric, R_pre)
    r_cap_dw = cert.input_radius(feat_cap, R_pre)
    r_grad_dw = cert.input_radius(feat_grad, R_pre)
    r_final_dw = cert.input_radius(feat_final, R_pre)

    Lphi_global = float(model.lipschitz_pre()) / float(model.tau_sn)

    def global_radius(fr: torch.Tensor) -> torch.Tensor:
        return torch.where(
            torch.isinf(fr),
            torch.full_like(fr, float("inf")),
            fr / float(Lphi_global),
        )

    return {
        "certifier": cert,
        "pre": pre,
        "z": z,
        "R_pre": R_pre,
        "f": f,
        "dists": dists,
        "feat_metric": feat_metric,
        "feat_cap": feat_cap,
        "feat_grad": feat_grad,
        "feat_final": feat_final,
        "r_metric_global": global_radius(feat_metric),
        "r_final_global": global_radius(feat_final),
        "r_metric_dw": r_metric_dw,
        "r_cap_dw": r_cap_dw,
        "r_grad_dw": r_grad_dw,
        "r_final_dw": r_final_dw,
    }


# =============================================================================
# Tightness: decision-targeted variable-radius PGD search
# =============================================================================


def stable_attack_seed(
    dataset: str,
    normal_class: int,
    data_seed: int,
    batch_start: int,
    stage_code: int,
    round_idx: int,
) -> int:
    ds_code = 1 if dataset == "fashionmnist" else 2
    return int(
        9_000_000
        + 1_000_000 * ds_code
        + 100_000 * int(data_seed)
        + 5_000 * int(normal_class)
        + 17 * int(batch_start)
        + 131 * int(stage_code)
        + int(round_idx)
    )


def seed_torch(seed: int, device: torch.device) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))


def _project_variable_l2(
    delta: torch.Tensor,
    eps_vec: torch.Tensor,
) -> torch.Tensor:
    flat = delta.flatten(1)
    n = flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    eps_col = eps_vec.to(delta.device, delta.dtype).view(-1, 1)
    scale = torch.clamp(eps_col / n, max=1.0)
    return (flat * scale).view_as(delta)


def decision_flip_mask(
    score: torch.Tensor,
    clean_normal: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    tol = float(CFG["score_tol"])
    score = score.to(torch.float64)
    clean_normal = clean_normal.to(score.device)
    return (
        clean_normal & (score > float(tau) + tol)
    ) | (
        (~clean_normal) & (score <= float(tau) - tol)
    )


def variable_eps_decision_pgd(
    model,
    svdd,
    x: torch.Tensor,
    eps_vec: torch.Tensor,
    *,
    tau: float,
    steps: int,
    restarts: int,
    step_frac: float,
    rng_seed: int,
    warm_adv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    device = x.device
    eps_vec = eps_vec.to(device=device, dtype=x.dtype).clamp_min(0.0)
    eps_view = eps_vec.view(-1, *([1] * (x.ndim - 1)))
    with torch.no_grad():
        clean_score = svdd.decision_function_torch(model(x)).to(torch.float64)
    clean_normal = clean_score <= float(tau)
    sign = torch.where(
        clean_normal,
        torch.ones_like(clean_score),
        -torch.ones_like(clean_score),
    ).to(device=device, dtype=torch.float32)

    best_score = clean_score.clone()
    best_adv = x.detach().clone()
    seed_torch(int(rng_seed), device)

    for r in range(max(1, int(restarts))):
        if r == 0 and warm_adv is not None:
            delta = (warm_adv.to(device) - x).detach()
            delta = _project_variable_l2(delta, eps_vec)
            delta = ((x + delta).clamp(0, 1) - x).detach()
        elif r == 0:
            delta = torch.zeros_like(x)
        else:
            d = torch.randn_like(x)
            flat = d.flatten(1)
            flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
            dim = flat.shape[1]
            rad = torch.rand(
                x.shape[0], 1, device=device, dtype=x.dtype
            ).pow(1.0 / max(1, dim))
            flat = flat * rad * eps_vec.view(-1, 1)
            delta = flat.view_as(x)
            delta = ((x + delta).clamp(0, 1) - x).detach()

        delta.requires_grad_(True)
        for _ in range(max(0, int(steps))):
            score = svdd.decision_function_torch(model(x + delta))
            loss = (score.to(torch.float32) * sign).sum()
            (grad,) = torch.autograd.grad(loss, delta)
            g = grad.flatten(1)
            g = g / g.norm(dim=1, keepdim=True).clamp_min(1e-12)
            with torch.no_grad():
                delta += float(step_frac) * eps_view * g.view_as(delta)
                delta.copy_(_project_variable_l2(delta, eps_vec))
                delta.copy_((x + delta).clamp(0, 1) - x)
            delta.requires_grad_(True)

        with torch.no_grad():
            cand_adv = (x + delta.detach()).clamp(0, 1)
            cand_score = svdd.decision_function_torch(model(cand_adv)).to(torch.float64)
            better = (cand_score - best_score) * sign.to(torch.float64) > 0
            best_score = torch.where(better, cand_score, best_score)
            view = better.view(-1, *([1] * (x.ndim - 1)))
            best_adv = torch.where(view, cand_adv, best_adv)

    flip = decision_flip_mask(best_score, clean_normal, float(tau))
    return best_score, best_adv, flip


@torch.no_grad()
def refine_successful_directions(
    model,
    svdd,
    x: torch.Tensor,
    adv: torch.Tensor,
    success_mask: torch.Tensor,
    *,
    tau: float,
    rounds: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    success_mask = success_mask.to(x.device)
    clean_score = svdd.decision_function_torch(model(x)).to(torch.float64)
    clean_normal = clean_score <= float(tau)
    delta = adv - x
    lo = torch.zeros(x.shape[0], device=x.device, dtype=torch.float64)
    hi = torch.ones_like(lo)

    for _ in range(int(rounds)):
        mid = 0.5 * (lo + hi)
        xm = (
            x
            + mid.to(x.dtype).view(-1, *([1] * (x.ndim - 1))) * delta
        ).clamp(0, 1)
        sm = svdd.decision_function_torch(model(xm)).to(torch.float64)
        flips = decision_flip_mask(sm, clean_normal, float(tau)) & success_mask
        hi = torch.where(success_mask & flips, mid, hi)
        lo = torch.where(success_mask & (~flips), mid, lo)

    refined = (
        x
        + hi.to(x.dtype).view(-1, *([1] * (x.ndim - 1))) * delta
    ).clamp(0, 1)
    score = svdd.decision_function_torch(model(refined)).to(torch.float64)
    final_flip = decision_flip_mask(score, clean_normal, float(tau))
    keep = success_mask & final_flip
    view = keep.view(-1, *([1] * (x.ndim - 1)))
    out_adv = torch.where(view, refined, adv)
    fallback_score = svdd.decision_function_torch(model(adv)).to(torch.float64)
    out_score = torch.where(keep, score, fallback_score)
    out_norm = (out_adv - x).flatten(1).norm(dim=1).to(torch.float64)
    return out_adv, out_score, out_norm


def save_attack_state(path: Path, state: dict, phash: str) -> None:
    cpu = {"protocol_hash": phash}
    for k, v in state.items():
        cpu[k] = v.detach().cpu() if isinstance(v, torch.Tensor) else v
    atomic_torch_save(cpu, path)


def load_attack_state(path: Path, device: torch.device, phash: str) -> dict:
    raw = torch_load_cpu(path)
    require_hash(raw, phash, path)
    raw.pop("protocol_hash", None)
    out = {}
    for k, v in raw.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def initialize_pgd_search(
    x: torch.Tensor,
    cert_radius: torch.Tensor,
) -> dict:
    n = x.shape[0]
    device = x.device
    finite_cert = torch.isfinite(cert_radius)
    inside_eps = torch.zeros(n, dtype=torch.float64, device=device)
    inside_eps[finite_cert] = (
        float(CFG["inside_cert_fraction"]) * cert_radius[finite_cert]
    )
    inside_eps[~finite_cert] = min(
        8 / 255, float(CFG["search_max_eps"])
    )
    probe = torch.full(
        (n,), float(CFG["min_start_eps"]), dtype=torch.float64, device=device
    )
    probe[finite_cert] = torch.maximum(
        probe[finite_cert],
        float(CFG["start_multiplier_over_cert"]) * cert_radius[finite_cert],
    )
    probe = torch.minimum(
        probe,
        torch.full_like(probe, float(CFG["search_max_eps"])),
    )
    return {
        "stage": "inside",
        "inside_eps": inside_eps,
        "inside_flip": torch.zeros(n, dtype=torch.bool, device=device),
        "certificate_violation": torch.zeros(n, dtype=torch.bool, device=device),
        "probe_eps": probe,
        "found": torch.zeros(n, dtype=torch.bool, device=device),
        "best_adv": x.detach().clone(),
        "best_score": torch.full((n,), float("nan"), dtype=torch.float64, device=device),
        "best_norm": torch.full((n,), float("inf"), dtype=torch.float64, device=device),
        "search_low": torch.where(
            finite_cert, cert_radius.clone(), torch.zeros_like(cert_radius)
        ),
        "bracket_round": 0,
        "binary_round": 0,
        "unresolved_confirmed": False,
        "attack_calls": torch.zeros(n, dtype=torch.long, device=device),
    }


def update_success(
    model,
    svdd,
    x: torch.Tensor,
    state: dict,
    candidate_score: torch.Tensor,
    candidate_adv: torch.Tensor,
    candidate_flip: torch.Tensor,
    *,
    tau: float,
) -> None:
    if not bool(candidate_flip.any()):
        return
    refined_adv, refined_score, refined_norm = refine_successful_directions(
        model,
        svdd,
        x,
        candidate_adv,
        candidate_flip,
        tau=float(tau),
        rounds=int(CFG["direction_refine_rounds"]),
    )
    better = candidate_flip & (
        (~state["found"]) | (refined_norm < state["best_norm"])
    )
    if bool(better.any()):
        state["found"] = state["found"] | better
        state["best_norm"] = torch.where(
            better, refined_norm, state["best_norm"]
        )
        state["best_score"] = torch.where(
            better, refined_score, state["best_score"]
        )
        view = better.view(-1, *([1] * (x.ndim - 1)))
        state["best_adv"] = torch.where(view, refined_adv, state["best_adv"])


def run_existing_pgd_search(
    *,
    dataset: str,
    normal_class: int,
    data_seed: int,
    batch_start: int,
    model,
    svdd,
    x: torch.Tensor,
    cert_radius: torch.Tensor,
    tau: float,
    state_path: Path,
    phash: str,
) -> dict:
    if state_path.exists():
        state = load_attack_state(state_path, x.device, phash)
    else:
        state = initialize_pgd_search(x, cert_radius)
        save_attack_state(state_path, state, phash)

    with torch.no_grad():
        clean_score = svdd.decision_function_torch(model(x)).to(torch.float64)
        clean_normal = clean_score <= float(tau)

    # Stage 1: attack strictly inside the certificate.
    if state["stage"] == "inside":
        idx = torch.arange(x.shape[0], device=x.device)
        sc, adv, flip = variable_eps_decision_pgd(
            model,
            svdd,
            x,
            state["inside_eps"].to(x.dtype),
            tau=float(tau),
            steps=int(CFG["pgd_steps"]),
            restarts=int(CFG["pgd_restarts"]),
            step_frac=float(CFG["pgd_step_frac"]),
            rng_seed=stable_attack_seed(
                dataset, normal_class, data_seed, batch_start, 1, 0
            ),
        )
        state["attack_calls"][idx] += 1
        state["inside_flip"] = flip
        finite_cert = torch.isfinite(cert_radius)
        state["certificate_violation"] |= flip & finite_cert
        state["certificate_violation"] |= flip & (~finite_cert)
        update_success(
            model, svdd, x, state, sc, adv, flip, tau=float(tau)
        )
        state["stage"] = "bracket"
        save_attack_state(state_path, state, phash)

    # Stage 2: grow budget until a flip is found.
    while (
        state["stage"] == "bracket"
        and int(state["bracket_round"]) < int(CFG["max_bracket_rounds"])
    ):
        unresolved = ~state["found"]
        if not bool(unresolved.any()):
            state["stage"] = "unresolved"
            save_attack_state(state_path, state, phash)
            break
        idx = torch.nonzero(unresolved, as_tuple=False).flatten()
        eps_probe = state["probe_eps"][idx]
        sc, adv, flip = variable_eps_decision_pgd(
            model,
            svdd,
            x[idx],
            eps_probe.to(x.dtype),
            tau=float(tau),
            steps=int(CFG["pgd_steps"]),
            restarts=int(CFG["pgd_restarts"]),
            step_frac=float(CFG["pgd_step_frac"]),
            rng_seed=stable_attack_seed(
                dataset,
                normal_class,
                data_seed,
                batch_start,
                2,
                int(state["bracket_round"]),
            ),
        )
        state["attack_calls"][idx] += 1
        full_sc = torch.full_like(state["best_score"], float("nan"))
        full_adv = x.detach().clone()
        full_flip = torch.zeros_like(state["found"])
        full_sc[idx] = sc
        full_adv[idx] = adv
        full_flip[idx] = flip
        update_success(
            model, svdd, x, state, full_sc, full_adv, full_flip, tau=float(tau)
        )
        failed = ~flip
        if bool(failed.any()):
            fidx = idx[failed]
            state["search_low"][fidx] = torch.maximum(
                state["search_low"][fidx], eps_probe[failed]
            )
            grown = state["probe_eps"][fidx] * float(CFG["bracket_growth"])
            state["probe_eps"][fidx] = torch.minimum(
                grown,
                torch.full_like(grown, float(CFG["search_max_eps"])),
            )
        state["bracket_round"] = int(state["bracket_round"]) + 1
        save_attack_state(state_path, state, phash)

    if state["stage"] == "bracket":
        state["stage"] = "unresolved"
        save_attack_state(state_path, state, phash)

    # Stage 3: one stronger max-radius pass for unresolved samples.
    if state["stage"] == "unresolved" and not bool(state["unresolved_confirmed"]):
        unresolved = ~state["found"]
        if bool(unresolved.any()):
            idx = torch.nonzero(unresolved, as_tuple=False).flatten()
            eps_vec = torch.full(
                (len(idx),),
                float(CFG["search_max_eps"]),
                device=x.device,
                dtype=x.dtype,
            )
            sc, adv, flip = variable_eps_decision_pgd(
                model,
                svdd,
                x[idx],
                eps_vec,
                tau=float(tau),
                steps=int(CFG["unresolved_steps"]),
                restarts=int(CFG["unresolved_restarts"]),
                step_frac=float(CFG["unresolved_step_frac"]),
                rng_seed=stable_attack_seed(
                    dataset, normal_class, data_seed, batch_start, 3, 0
                ),
            )
            state["attack_calls"][idx] += 1
            full_sc = torch.full_like(state["best_score"], float("nan"))
            full_adv = x.detach().clone()
            full_flip = torch.zeros_like(state["found"])
            full_sc[idx] = sc
            full_adv[idx] = adv
            full_flip[idx] = flip
            update_success(
                model, svdd, x, state, full_sc, full_adv, full_flip, tau=float(tau)
            )
            failed = ~flip
            if bool(failed.any()):
                fidx = idx[failed]
                state["search_low"][fidx] = torch.maximum(
                    state["search_low"][fidx],
                    torch.full_like(
                        state["search_low"][fidx], float(CFG["search_max_eps"])
                    ),
                )
        state["unresolved_confirmed"] = True
        state["stage"] = "binary"
        save_attack_state(state_path, state, phash)

    # Stage 4: attack-level bisection.  High is always a real successful point.
    while (
        state["stage"] == "binary"
        and int(state["binary_round"]) < int(CFG["binary_rounds"])
    ):
        found = state["found"]
        if not bool(found.any()):
            state["stage"] = "done"
            save_attack_state(state_path, state, phash)
            break
        high = state["best_norm"].clone()
        low = state["search_low"].clone()
        bad = low >= high
        if bool(bad.any()):
            finite_cert = torch.isfinite(cert_radius)
            fallback_low = torch.where(
                finite_cert,
                torch.minimum(cert_radius, 0.999 * high),
                torch.zeros_like(high),
            )
            low = torch.where(bad, fallback_low, low)
        mid = 0.5 * (low + high)
        idx = torch.nonzero(found, as_tuple=False).flatten()
        sc, adv, flip = variable_eps_decision_pgd(
            model,
            svdd,
            x[idx],
            mid[idx].to(x.dtype),
            tau=float(tau),
            steps=int(CFG["pgd_steps"]),
            restarts=int(CFG["pgd_restarts"]),
            step_frac=float(CFG["pgd_step_frac"]),
            rng_seed=stable_attack_seed(
                dataset,
                normal_class,
                data_seed,
                batch_start,
                4,
                int(state["binary_round"]),
            ),
            warm_adv=state["best_adv"][idx],
        )
        state["attack_calls"][idx] += 1
        failed = ~flip
        if bool(failed.any()):
            fidx = idx[failed]
            state["search_low"][fidx] = torch.maximum(
                state["search_low"][fidx], mid[fidx]
            )
        full_sc = torch.full_like(state["best_score"], float("nan"))
        full_adv = x.detach().clone()
        full_flip = torch.zeros_like(state["found"])
        full_sc[idx] = sc
        full_adv[idx] = adv
        full_flip[idx] = flip
        update_success(
            model, svdd, x, state, full_sc, full_adv, full_flip, tau=float(tau)
        )
        state["binary_round"] = int(state["binary_round"]) + 1
        save_attack_state(state_path, state, phash)

    if state["stage"] == "binary":
        state["stage"] = "done"
        save_attack_state(state_path, state, phash)

    # Critical final check on actual refined perturbations.
    finite_cert = torch.isfinite(cert_radius)
    empirical_violation = (
        state["found"]
        & finite_cert
        & (state["best_norm"] < cert_radius - 1e-8)
    ) | (state["found"] & (~finite_cert))
    state["certificate_violation"] |= empirical_violation
    save_attack_state(state_path, state, phash)
    return state


# =============================================================================
# Tightness: FMN minimum-norm L2 search for the scalar score
# =============================================================================


def cosine_interp(start: float, end: float, t: int, T: int) -> float:
    if T <= 1:
        return float(end)
    w = 0.5 * (1.0 + math.cos(math.pi * float(t) / float(T - 1)))
    return float(end) + (float(start) - float(end)) * w


def fmn_style_l2_search(
    *,
    dataset: str,
    normal_class: int,
    data_seed: int,
    batch_start: int,
    model,
    svdd,
    x: torch.Tensor,
    tau: float,
) -> dict:
    """Decision-targeted L2 FMN adaptation for the scalar SVDD boundary.

    We implement the two FMN steps from Pintor et al. directly for the scalar
    decision loss

        L(x') = - sign_clean * (f(x') - tau),

    where L>=0 is non-adversarial and L<0 is on the opposite decision side.
    Thus the normalized *negative* gradient of L is exactly the normalized
    gradient of sign_clean*(f-tau).  The epsilon update follows FMN:

      non-adversarial, no success yet:
          eps = ||delta||_2 + L / ||grad L||_2
      non-adversarial, success found before:
          eps <- eps * (1 + gamma_k)
      adversarial:
          update best; eps <- min(eps*(1-gamma_k), ||delta_best||_2)

    gamma_k and alpha_k use cosine annealing.  The delta step is an absolute
    normalized-gradient step followed by projection to the adaptive L2 ball
    and the [0,1] image box.  A small set of (gamma0, alpha0) settings is run
    and the minimum successful norm is kept.

    The original attack is written for multi-class logit differences; here it
    is applied to the one scalar score of the detector and its threshold.
    The FMN optimization mechanism itself is unchanged.
    """
    model.eval()
    device = x.device
    n = x.shape[0]
    max_eps = float(CFG["search_max_eps"])
    min_eps = float(CFG["fmn_min_eps"])
    K = int(CFG["fmn_steps"])

    with torch.no_grad():
        clean_score = svdd.decision_function_torch(model(x)).to(torch.float64)
        clean_normal = clean_score <= float(tau)
    # m<0 at the clean decided side; m>0 after a decision flip.
    sign = torch.where(
        clean_normal,
        torch.ones_like(clean_score),
        -torch.ones_like(clean_score),
    ).to(device=device, dtype=torch.float32)

    best_found = torch.zeros(n, dtype=torch.bool, device=device)
    best_norm = torch.full((n,), float("inf"), dtype=torch.float64, device=device)
    best_adv = x.detach().clone()
    best_score = clean_score.clone()
    total_calls = torch.zeros(n, dtype=torch.long, device=device)

    hp_runs = list(CFG["fmn_runs"])
    for run_idx, (gamma0, alpha0) in enumerate(hp_runs):
        seed_torch(
            stable_attack_seed(
                dataset, normal_class, data_seed, batch_start, 10, run_idx
            ),
            device,
        )
        delta = torch.zeros_like(x)
        eps = torch.zeros(n, dtype=torch.float64, device=device)
        found_this_run = torch.zeros(n, dtype=torch.bool, device=device)
        best_norm_run = torch.full_like(best_norm, float("inf"))

        for t in range(K):
            delta = delta.detach().requires_grad_(True)
            score = svdd.decision_function_torch(model(x + delta)).to(torch.float32)
            margin = sign * (score - float(tau))
            # Original FMN loss convention: L>=0 is non-adversarial, L<0 adv.
            loss_fmn = -margin
            (grad_margin,) = torch.autograd.grad(margin.sum(), delta)
            gflat = grad_margin.flatten(1)
            gnorm = gflat.norm(dim=1).clamp_min(1e-12).to(torch.float64)
            gunit = gflat / gflat.norm(dim=1, keepdim=True).clamp_min(1e-12)

            with torch.no_grad():
                score64 = score.to(torch.float64)
                flip = decision_flip_mask(score64, clean_normal, float(tau))
                total_calls += 1
                norm_now = delta.flatten(1).norm(dim=1).to(torch.float64)

                # Update per-run and global best before shrinking epsilon.
                better_run = flip & ((~found_this_run) | (norm_now < best_norm_run))
                found_this_run |= flip
                best_norm_run = torch.where(better_run, norm_now, best_norm_run)

                better_global = flip & ((~best_found) | (norm_now < best_norm))
                if bool(better_global.any()):
                    best_found |= better_global
                    best_norm = torch.where(better_global, norm_now, best_norm)
                    best_score = torch.where(better_global, score64, best_score)
                    view = better_global.view(-1, *([1] * (x.ndim - 1)))
                    best_adv = torch.where(view, (x + delta).clamp(0, 1), best_adv)

                gamma_k = cosine_interp(
                    float(gamma0),
                    float(CFG["fmn_gamma_end"]),
                    t,
                    K,
                )
                alpha_k = cosine_interp(
                    float(alpha0),
                    float(CFG["fmn_alpha_end"]),
                    t,
                    K,
                )

                nonadv = ~flip
                never_found = ~found_this_run
                # First-order FMN boundary estimate for samples with no
                # successful adversarial encountered in this execution yet.
                Lpos = loss_fmn.detach().to(torch.float64).clamp_min(0.0)
                eps_linear = norm_now + Lpos / gnorm
                eps_expand = eps * (1.0 + gamma_k)
                eps_nonadv = torch.where(never_found, eps_linear, eps_expand)

                # If current point is adversarial, contract and never exceed
                # the best norm observed in this execution/global execution.
                best_cap = torch.minimum(best_norm_run, best_norm)
                eps_adv = torch.minimum(eps * (1.0 - gamma_k), best_cap)
                # eps=0 can occur at t=0; when adversarial this can only be a
                # numerical/equality corner, so min_eps keeps projection sane.
                eps = torch.where(nonadv, eps_nonadv, eps_adv).clamp(
                    min=min_eps, max=max_eps
                )

                # FMN delta-step: absolute alpha_k normalized ascent in margin
                # (= normalized descent in L), then adaptive-ball projection.
                delta = delta.detach() + float(alpha_k) * gunit.view_as(delta)
                delta = _project_variable_l2(delta, eps.to(x.dtype))
                delta = ((x + delta).clamp(0, 1) - x).detach()

        # Evaluate the last iterate.
        with torch.no_grad():
            sfin = svdd.decision_function_torch(model(x + delta)).to(torch.float64)
            ffin = decision_flip_mask(sfin, clean_normal, float(tau))
            nfin = delta.flatten(1).norm(dim=1).to(torch.float64)
            better = ffin & ((~best_found) | (nfin < best_norm))
            if bool(better.any()):
                best_found |= better
                best_norm = torch.where(better, nfin, best_norm)
                best_score = torch.where(better, sfin, best_score)
                view = better.view(-1, *([1] * (x.ndim - 1)))
                best_adv = torch.where(view, (x + delta).clamp(0, 1), best_adv)

    # Refine every successful FMN direction to the closest flipping point on
    # that discovered segment.  The refined high endpoint remains a real flip.
    if bool(best_found.any()):
        adv_ref, sc_ref, n_ref = refine_successful_directions(
            model,
            svdd,
            x,
            best_adv,
            best_found,
            tau=float(tau),
            rounds=int(CFG["direction_refine_rounds"]),
        )
        better = best_found & (n_ref <= best_norm + 1e-12)
        best_norm = torch.where(better, n_ref, best_norm)
        best_score = torch.where(better, sc_ref, best_score)
        view = better.view(-1, *([1] * (x.ndim - 1)))
        best_adv = torch.where(view, adv_ref, best_adv)

    return {
        "found": best_found,
        "best_norm": best_norm,
        "best_adv": best_adv,
        "best_score": best_score,
        "attack_calls": total_calls,
        "variant": (
            "decision-targeted L2 FMN adaptation to scalar SVDD score; "
            "cosine epsilon/delta steps; min across paper-style hyperparameter runs"
        ),
    }


# =============================================================================
# Tightness: selected flip and proof-utilization decomposition
# =============================================================================


@torch.no_grad()
def flip_point_decomposition(
    model,
    svdd,
    cert,
    x: torch.Tensor,
    adv: torch.Tensor,
    R_pre: torch.Tensor,
    found: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    n = x.shape[0]
    device = x.device
    nan = torch.full((n,), float("nan"), dtype=torch.float64, device=device)
    out = {
        k: nan.clone()
        for k in (
            "delta_norm",
            "D_enc",
            "B_enc",
            "D_rad",
            "B_RBF",
            "B_full",
            "q_enc",
            "q_RBF",
            "q_full",
        )
    }
    if not bool(found.any()):
        return out

    idx = torch.nonzero(found, as_tuple=False).flatten()
    xc, xa = x[idx], adv[idx]
    pre_c = model.pre_features(xc)
    pre_a = model.pre_features(xa)
    z_c = model.safe_norm(pre_c).double()
    z_a = model.safe_norm(pre_a).double()
    f_c = svdd.decision_function_torch(z_c).to(torch.float64).clamp_min(0.0)
    f_a = svdd.decision_function_torch(z_a).to(torch.float64).clamp_min(0.0)
    delta_norm = (xa - xc).flatten(1).norm(dim=1).to(torch.float64)
    D_enc = (z_a - z_c).norm(dim=1)
    lphi = cert._lphi(
        R_pre[idx].to(cert.dev), delta_norm.to(cert.dev)
    )
    B_enc = lphi * delta_norm.to(cert.dev)
    D_rad = (f_a.sqrt() - f_c.sqrt()).abs()
    B_RBF = cert._hgamma(D_enc)
    B_full = cert._hgamma(
        torch.minimum(
            B_enc,
            torch.full_like(B_enc, cert.feature_diameter),
        )
    )
    tiny = 1e-15
    q_enc = D_enc / B_enc.clamp_min(tiny)
    q_rbf = D_rad / B_RBF.clamp_min(tiny)
    q_full = D_rad / B_full.clamp_min(tiny)

    vals = {
        "delta_norm": delta_norm,
        "D_enc": D_enc,
        "B_enc": B_enc,
        "D_rad": D_rad,
        "B_RBF": B_RBF,
        "B_full": B_full,
        "q_enc": q_enc,
        "q_RBF": q_rbf,
        "q_full": q_full,
    }
    for k, v in vals.items():
        out[k][idx] = v
    return out


def choose_combined_attack(
    x: torch.Tensor,
    pgd: dict,
    fmn: dict,
) -> dict:
    pgd_found = pgd["found"]
    fmn_found = fmn["found"]
    pgd_norm = pgd["best_norm"]
    fmn_norm = fmn["best_norm"]
    use_fmn = fmn_found & ((~pgd_found) | (fmn_norm < pgd_norm))
    use_pgd = pgd_found & (~use_fmn)
    found = pgd_found | fmn_found
    best_norm = torch.where(use_fmn, fmn_norm, pgd_norm)
    best_norm = torch.where(
        found, best_norm, torch.full_like(best_norm, float("inf"))
    )
    view = use_fmn.view(-1, *([1] * (x.ndim - 1)))
    best_adv = torch.where(view, fmn["best_adv"], pgd["best_adv"])
    winner = []
    for i in range(len(found)):
        if not bool(found[i]):
            winner.append("none")
        elif bool(pgd_found[i]) and bool(fmn_found[i]):
            d = abs(float(pgd_norm[i]) - float(fmn_norm[i]))
            if d <= 1e-9:
                winner.append("tie")
            elif bool(use_fmn[i]):
                winner.append("fmn")
            else:
                winner.append("pgd")
        elif bool(fmn_found[i]):
            winner.append("fmn")
        else:
            winner.append("pgd")
    return {
        "found": found,
        "best_norm": best_norm,
        "best_adv": best_adv,
        "winner": winner,
        "use_fmn": use_fmn,
        "use_pgd": use_pgd,
    }


# =============================================================================
# Tightness per model
# =============================================================================


def tightness_paths(
    args: argparse.Namespace,
    dataset: str,
    method: str,
    cls: int,
    seed: int,
) -> Tuple[Path, Path]:
    root = args.out_root / "tightness" / dataset / method / f"c{cls}_s{seed}"
    return root / "samples.csv", root / "state"


def run_tightness_one(
    *,
    args: argparse.Namespace,
    phash: str,
    dataset: str,
    method: str,
    cls: int,
    seed: int,
    device: torch.device,
) -> List[dict]:
    rdir = cell_dir(args.out_root, dataset, method, cls, seed)
    sp = rdir / "summary.json"
    dp = rdir / "detector_v63.pt"
    if not sp.exists() or not dp.exists():
        raise FileNotFoundError(f"missing detector {cell_name(dataset, method, cls, seed)}")
    summary = json.loads(sp.read_text(encoding="utf-8"))
    require_hash(summary, phash, sp)

    model, svdd, _ = dlm.load_detector(dp, device=str(device))
    svdd.synchronize_exact_state()
    geom = geometry_diagnostics(svdd)
    tau, tau_source = deployment_threshold(svdd, geom)

    samples_path, state_root = tightness_paths(args, dataset, method, cls, seed)
    existing = read_csv(samples_path)
    for r in existing:
        require_hash(r, phash, samples_path)

    if (not bool(geom["positive_radius_geometry"])) and (
        not args.include_fallback_tightness
    ):
        skip = {
            "protocol_hash": phash,
            "dataset": dataset,
            "method": method,
            "class": int(cls),
            "seed": int(seed),
            "reason": "non-primary geometry; use --include-fallback-tightness to diagnose deployed q90 threshold",
            "tau_source": tau_source,
            **{k: v for k, v in geom.items() if k != "rounds"},
        }
        atomic_json(skip, samples_path.parent / "skipped.json")
        print(f"[tightness skip invalid geometry] {cell_name(dataset, method, cls, seed)}")
        del model, svdd
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return existing

    data = load_data(dataset, cls, seed, args.data_root)
    xall, yall, test_indices = fixed_split_subset(
        data,
        "test",
        int(args.tightness_per_side),
        subset_seed=2_700_000 + 10_000 * (1 if dataset == "fashionmnist" else 2) + 1000 * int(seed) + int(cls),
    )
    done = {int(r["test_index"]) for r in existing}
    batch_size = int(args.tightness_batch)

    for b0 in range(0, len(xall), batch_size):
        b1 = min(len(xall), b0 + batch_size)
        idx_np = test_indices[b0:b1]
        if all(int(i) in done for i in idx_np):
            print(
                f"[tightness resume batch] {cell_name(dataset, method, cls, seed)} "
                f"b{b0}:{b1} already complete"
            )
            continue

        xb = xall[b0:b1].to(device)
        yb = yall[b0:b1].to(device)
        cert_data = certificate_routes(model, svdd, xb, tau)
        rcert = cert_data["r_final_dw"].detach()

        state_path = state_root / f"pgd_b{b0:04d}.pt"
        pgd = run_existing_pgd_search(
            dataset=dataset,
            normal_class=cls,
            data_seed=seed,
            batch_start=b0,
            model=model,
            svdd=svdd,
            x=xb,
            cert_radius=rcert,
            tau=tau,
            state_path=state_path,
            phash=phash,
        )

        # The FMN batch result is resumable at completed-batch level.
        fmn_path = state_root / f"fmn_b{b0:04d}.pt"
        if fmn_path.exists():
            fmn_raw = torch_load_cpu(fmn_path)
            require_hash(fmn_raw, phash, fmn_path)
            fmn = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in fmn_raw.items()
                if k != "protocol_hash"
            }
        else:
            fmn = fmn_style_l2_search(
                dataset=dataset,
                normal_class=cls,
                data_seed=seed,
                batch_start=b0,
                model=model,
                svdd=svdd,
                x=xb,
                tau=tau,
            )
            save_attack_state(fmn_path, fmn, phash)

        combined = choose_combined_attack(xb, pgd, fmn)
        flip_diag = flip_point_decomposition(
            model,
            svdd,
            cert_data["certifier"],
            xb,
            combined["best_adv"],
            cert_data["R_pre"],
            combined["found"],
        )

        with torch.no_grad():
            clean_score = cert_data["f"].to(torch.float64)
            clean_normal = clean_score <= float(tau)
            pred = torch.where(clean_normal, 1, -1).to(yb.dtype)
            clean_correct = pred == yb

        new_rows = []
        for i, test_index in enumerate(idx_np):
            if int(test_index) in done:
                continue
            found_pgd = bool(pgd["found"][i].item())
            found_fmn = bool(fmn["found"][i].item())
            found = bool(combined["found"][i].item())
            r_pgd = float(pgd["best_norm"][i]) if found_pgd else float("nan")
            r_fmn = float(fmn["best_norm"][i]) if found_fmn else float("nan")
            r_flip = float(combined["best_norm"][i]) if found else float("nan")
            r_cert = float(rcert[i])

            violation = bool(pgd["certificate_violation"][i].item())
            if found:
                if math.isfinite(r_cert):
                    violation = violation or (r_flip < r_cert - 1e-8)
                else:
                    violation = True

            row = {
                "protocol_hash": phash,
                "dataset": dataset,
                "method": method,
                "class": int(cls),
                "seed": int(seed),
                "test_index": int(test_index),
                "y_pm1": int(yb[i].item()),
                "clean_score": float(clean_score[i]),
                "clean_decision": "normal" if bool(clean_normal[i]) else "anomalous",
                "clean_correct": bool(clean_correct[i]),
                "tau": float(tau),
                "tau_source": tau_source,
                "positive_radius_geometry": bool(geom["positive_radius_geometry"]),
                "gamma": float(svdd.gamma_used_),
                "L_pre": float(model.lipschitz_pre()),
                "tau_sn": float(model.tau_sn),
                "R_pre": float(cert_data["R_pre"][i]),

                # Feature-radius routes.
                "feat_radius_metric": float(cert_data["feat_metric"][i]),
                "feat_radius_cap": float(cert_data["feat_cap"][i]),
                "feat_radius_grad": float(cert_data["feat_grad"][i]),
                "feat_radius_final": float(cert_data["feat_final"][i]),

                # Input-radius route decomposition.
                "R_metric_global": float(cert_data["r_metric_global"][i]),
                "R_final_global": float(cert_data["r_final_global"][i]),
                "R_metric_DW": float(cert_data["r_metric_dw"][i]),
                "R_cap_DW": float(cert_data["r_cap_dw"][i]),
                "R_grad_DW": float(cert_data["r_grad_dw"][i]),
                "R_cert_final": r_cert,

                # Existing PGD search.
                "inside_cert_eps": float(pgd["inside_eps"][i]),
                "inside_cert_flip": bool(pgd["inside_flip"][i]),
                "flip_found_pgd": found_pgd,
                "R_flip_PGD": r_pgd,
                "pgd_attack_calls": int(pgd["attack_calls"][i]),

                # FMN search.
                "flip_found_fmn": found_fmn,
                "R_flip_FMN": r_fmn,
                "fmn_attack_calls": int(fmn["attack_calls"][i]),
                "fmn_variant": fmn["variant"],

                # Requested minimum of the two empirical upper bounds.
                "flip_found_combined": found,
                "R_flip_combined": r_flip,
                "combined_attack_winner": combined["winner"][i],
                "R_cert_over_R_flip_combined": safe_ratio(r_cert, r_flip),
                "R_flip_combined_minus_R_cert": (
                    r_flip - r_cert
                    if found and math.isfinite(r_cert) and math.isfinite(r_flip)
                    else float("nan")
                ),
                "certificate_violation": bool(violation),

                # Proof utilization at the selected minimum empirical flip.
                "flip_delta_norm": float(flip_diag["delta_norm"][i]),
                "D_enc_at_flip": float(flip_diag["D_enc"][i]),
                "B_enc_at_flip": float(flip_diag["B_enc"][i]),
                "D_rad_at_flip": float(flip_diag["D_rad"][i]),
                "B_RBF_at_flip": float(flip_diag["B_RBF"][i]),
                "B_full_at_flip": float(flip_diag["B_full"][i]),
                "q_enc_at_flip": float(flip_diag["q_enc"][i]),
                "q_RBF_at_flip": float(flip_diag["q_RBF"][i]),
                "q_full_at_flip": float(flip_diag["q_full"][i]),
            }

            # Refinement gains and route tightness against the SAME combined flip.
            row["DW_gain_over_global_metric"] = safe_ratio(
                row["R_metric_DW"], row["R_metric_global"]
            )
            row["cap_gain_over_metric_DW"] = safe_ratio(
                max(row["R_metric_DW"], row["R_cap_DW"]), row["R_metric_DW"]
            )
            row["final_gain_over_metric_cap_DW"] = safe_ratio(
                row["R_cert_final"], max(row["R_metric_DW"], row["R_cap_DW"])
            )
            for k in (
                "R_metric_global",
                "R_final_global",
                "R_metric_DW",
                "R_cap_DW",
                "R_grad_DW",
                "R_cert_final",
            ):
                row[f"{k}_over_R_flip_combined"] = (
                    safe_ratio(row[k], r_flip) if found else float("nan")
                )
            new_rows.append(row)
            done.add(int(test_index))

        existing.extend(new_rows)
        # Stable ordering makes repeated/report runs deterministic.
        existing.sort(key=lambda r: int(r["test_index"]))
        write_csv(existing, samples_path)
        print(
            f"[tightness saved] {cell_name(dataset, method, cls, seed)} "
            f"batch {b0}:{b1} rows={len(existing)}"
        )

    del model, svdd, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return existing


# =============================================================================
# Statistical / aggregate reports
# =============================================================================


def rank_biserial_from_diffs(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    d = d[d != 0]
    if d.size == 0 or rankdata is None:
        return float("nan") if rankdata is None else 0.0
    ranks = rankdata(np.abs(d), method="average")
    wp = float(ranks[d > 0].sum())
    wn = float(ranks[d < 0].sum())
    return (wp - wn) / (wp + wn) if (wp + wn) > 0 else 0.0


def safe_wilcoxon(d: np.ndarray) -> Tuple[float, float]:
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if wilcoxon is None:
        return float("nan"), float("nan")
    if d.size == 0 or np.all(d == 0):
        return 0.0, 1.0
    r = wilcoxon(
        d,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        method="auto",
    )
    return float(r.statistic), float(r.pvalue)


def collect_eval_rows(args: argparse.Namespace, phash: str) -> List[dict]:
    rows = []
    for dataset in args.datasets:
        for method in METHODS:
            for cls in args.classes:
                for seed in args.seeds:
                    p = cell_dir(args.out_root, dataset, method, cls, seed) / "test_metrics.json"
                    if p.exists():
                        r = json.loads(p.read_text(encoding="utf-8"))
                        require_hash(r, phash, p)
                        rows.append(r)
    return rows


def summarize_eval(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    method_summary = []
    class_summary = []

    for (dataset, method), rr in sorted(
        defaultdict(list, {
            k: [r for r in rows if (r["dataset"], r["method"]) == k]
            for k in sorted({(r["dataset"], r["method"]) for r in rows})
        }).items()
    ):
        d = {
            "dataset": dataset,
            "method": method,
            "n_runs": len(rr),
            "n_positive_radius_geometry": sum(as_bool(r["positive_radius_geometry"]) for r in rr),
            "positive_radius_geometry_fraction": mean(as_bool(r["positive_radius_geometry"]) for r in rr),
            "strict_interior_geometry_fraction": mean(as_bool(r["strict_interior_geometry"]) for r in rr),
            "fallback_fraction": mean(as_bool(r["deploy_fallback"]) for r in rr),
            "mean_test_auroc": mean(r["test_auroc"] for r in rr),
            "std_test_auroc": std(r["test_auroc"] for r in rr),
            "mean_test_bacc_deployed": mean(r["test_bacc_deployed"] for r in rr),
            "mean_cauc_area_0_72": mean(r["cauc_area_0_72"] for r in rr),
            "median_r2_raw": median(r["r2_raw"] for r in rr),
            "median_rho2_raw": median(r["rho2_raw"] for r in rr),
            "median_bN_raw": median(r["bN_raw"] for r in rr),
            "median_bA_raw": median(r["bA_raw"] for r in rr),
            "mean_fw_gap": mean(r["fw_gap"] for r in rr),
        }
        for e in (8, 16, 36, 72):
            for stem in ("cauc", "cbacc", "certfrac", "normal_cert_recall", "anomaly_cert_recall"):
                d[f"mean_{stem}_{e}"] = mean(r[f"{stem}_{e}"] for r in rr)
        method_summary.append(d)

    for dataset in sorted({r["dataset"] for r in rows}):
        for method in METHODS:
            for cls in sorted({int(r["class"]) for r in rows if r["dataset"] == dataset}):
                rr = [
                    r for r in rows
                    if r["dataset"] == dataset and r["method"] == method and int(r["class"]) == cls
                ]
                if not rr:
                    continue
                class_summary.append({
                    "dataset": dataset,
                    "method": method,
                    "class": cls,
                    "n_seeds": len(rr),
                    "valid_geometry": sum(as_bool(r["positive_radius_geometry"]) for r in rr),
                    "mean_auroc": mean(r["test_auroc"] for r in rr),
                    "mean_cauc_8": mean(r["cauc_8"] for r in rr),
                    "mean_cauc_16": mean(r["cauc_16"] for r in rr),
                    "mean_cauc_36": mean(r["cauc_36"] for r in rr),
                    "mean_cauc_72": mean(r["cauc_72"] for r in rr),
                    "mean_cauc_area_0_72": mean(r["cauc_area_0_72"] for r in rr),
                })

    return method_summary, class_summary


def collect_tightness_rows(args: argparse.Namespace, phash: str) -> List[dict]:
    out = []
    for dataset in args.datasets:
        for method in METHODS:
            for cls in args.classes:
                for seed in args.seeds:
                    p, _ = tightness_paths(args, dataset, method, cls, seed)
                    rr = read_csv(p)
                    for r in rr:
                        require_hash(r, phash, p)
                    out.extend(rr)
    return out


def summarize_tightness(rows: List[dict]) -> Tuple[List[dict], List[dict], List[dict]]:
    summary, routes, attack_cmp = [], [], []
    route_names = (
        "R_metric_global",
        "R_final_global",
        "R_metric_DW",
        "R_cap_DW",
        "R_grad_DW",
        "R_cert_final",
    )

    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["method"])].append(r)

    for (dataset, method), rr in sorted(groups.items()):
        found = [r for r in rr if as_bool(r["flip_found_combined"])]
        both = [
            r for r in rr
            if as_bool(r["flip_found_pgd"]) and as_bool(r["flip_found_fmn"])
        ]
        d = {
            "dataset": dataset,
            "method": method,
            "n_rows": len(rr),
            "n_models": len({(int(r["class"]), int(r["seed"])) for r in rr}),
            "n_primary_geometry_rows": sum(as_bool(r["positive_radius_geometry"]) for r in rr),
            "pgd_flip_count": sum(as_bool(r["flip_found_pgd"]) for r in rr),
            "fmn_flip_count": sum(as_bool(r["flip_found_fmn"]) for r in rr),
            "combined_flip_count": len(found),
            "right_censored_count": len(rr) - len(found),
            "certificate_violations": sum(as_bool(r["certificate_violation"]) for r in rr),
            "combined_winner_pgd": sum(r["combined_attack_winner"] == "pgd" for r in rr),
            "combined_winner_fmn": sum(r["combined_attack_winner"] == "fmn" for r in rr),
            "combined_winner_tie": sum(r["combined_attack_winner"] == "tie" for r in rr),
            "median_R_cert": median(r["R_cert_final"] for r in rr),
            "mean_R_cert": mean(r["R_cert_final"] for r in rr),
            "median_R_flip_combined": median(r["R_flip_combined"] for r in found),
            "mean_R_flip_combined": mean(r["R_flip_combined"] for r in found),
            "median_gap": median(r["R_flip_combined_minus_R_cert"] for r in found),
            "mean_gap": mean(r["R_flip_combined_minus_R_cert"] for r in found),
            "median_Rcert_over_Rflip": median(r["R_cert_over_R_flip_combined"] for r in found),
            "mean_Rcert_over_Rflip": mean(r["R_cert_over_R_flip_combined"] for r in found),
            "ratio_q10": quantile((r["R_cert_over_R_flip_combined"] for r in found), 0.10),
            "ratio_q25": quantile((r["R_cert_over_R_flip_combined"] for r in found), 0.25),
            "ratio_q50": quantile((r["R_cert_over_R_flip_combined"] for r in found), 0.50),
            "ratio_q75": quantile((r["R_cert_over_R_flip_combined"] for r in found), 0.75),
            "ratio_q90": quantile((r["R_cert_over_R_flip_combined"] for r in found), 0.90),
            "median_q_enc_at_flip": median(r["q_enc_at_flip"] for r in found),
            "median_q_RBF_at_flip": median(r["q_RBF_at_flip"] for r in found),
            "median_q_full_at_flip": median(r["q_full_at_flip"] for r in found),
            "median_DW_gain_over_global_metric": median(r["DW_gain_over_global_metric"] for r in rr),
            "median_cap_gain_over_metric_DW": median(r["cap_gain_over_metric_DW"] for r in rr),
            "median_final_gain_over_metric_cap_DW": median(r["final_gain_over_metric_cap_DW"] for r in rr),
        }
        summary.append(d)

        for route in route_names:
            route_found = [r for r in found if finite(r.get(route))]
            routes.append({
                "dataset": dataset,
                "method": method,
                "route": route,
                "n_combined_flips": len(found),
                "n_finite_route": len(route_found),
                "median_route_radius": median(r[route] for r in route_found),
                "mean_route_radius": mean(r[route] for r in route_found),
                "median_route_over_Rflip_combined": median(
                    r[f"{route}_over_R_flip_combined"] for r in found
                ),
                "q25_route_over_Rflip_combined": quantile(
                    (r[f"{route}_over_R_flip_combined"] for r in found), 0.25
                ),
                "q75_route_over_Rflip_combined": quantile(
                    (r[f"{route}_over_R_flip_combined"] for r in found), 0.75
                ),
            })

        attack_cmp.append({
            "dataset": dataset,
            "method": method,
            "n_both_attacks_successful": len(both),
            "median_R_flip_PGD_common": median(r["R_flip_PGD"] for r in both),
            "median_R_flip_FMN_common": median(r["R_flip_FMN"] for r in both),
            "median_combined_common": median(r["R_flip_combined"] for r in both),
            "fmn_smaller": sum(float(r["R_flip_FMN"]) < float(r["R_flip_PGD"]) - 1e-9 for r in both),
            "pgd_smaller": sum(float(r["R_flip_PGD"]) < float(r["R_flip_FMN"]) - 1e-9 for r in both),
            "ties": sum(abs(float(r["R_flip_PGD"]) - float(r["R_flip_FMN"])) <= 1e-9 for r in both),
        })

    return summary, routes, attack_cmp


def generate_reports(args: argparse.Namespace, phash: str) -> None:
    report_dir = args.out_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    eval_rows = collect_eval_rows(args, phash)
    write_csv(eval_rows, report_dir / "test_per_run.csv")
    method_summary, class_summary = summarize_eval(eval_rows)
    write_csv(method_summary, report_dir / "test_dataset_method_summary.csv")
    write_csv(class_summary, report_dir / "test_class_summary.csv")
    write_csv(
        [r for r in eval_rows if not as_bool(r["positive_radius_geometry"])],
        report_dir / "geometry_failures.csv",
    )

    tight_rows = collect_tightness_rows(args, phash)
    write_csv(tight_rows, report_dir / "tightness_all_samples.csv")
    tsummary, routes, attack_cmp = summarize_tightness(tight_rows)
    write_csv(tsummary, report_dir / "tightness_summary.csv")
    write_csv(routes, report_dir / "tightness_route_decomposition.csv")
    write_csv(attack_cmp, report_dir / "tightness_attack_comparison.csv")

    lines = []
    lines.append("=" * 96)
    lines.append("CERTIFIED DLM-SVDD, p=2, nu=10")
    lines.append("=" * 96)
    lines.append(f"protocol_hash: {phash}")
    lines.append(f"datasets: {', '.join(args.datasets)}")
    lines.append(f"methods: {', '.join(METHODS)}")
    lines.append(f"classes: {args.classes}")
    lines.append(f"seeds: {args.seeds}")
    lines.append("")
    lines.append("GENERAL TEST RESULTS")
    lines.append("-" * 96)
    if not method_summary:
        lines.append("No completed test rows yet.")
    for r in method_summary:
        lines.append(
            f"{r['dataset']:12s} {r['method']:30s} "
            f"valid={r['n_positive_radius_geometry']}/{r['n_runs']} "
            f"AUROC={r['mean_test_auroc']:.4f} "
            f"c8={r['mean_cauc_8']:.4f} c16={r['mean_cauc_16']:.4f} "
            f"c36={r['mean_cauc_36']:.4f} c72={r['mean_cauc_72']:.4f} "
            f"area={r['mean_cauc_area_0_72']:.4f}"
        )

    lines.append("")
    lines.append("TIGHTNESS: min(FMN, PGD)")
    lines.append("-" * 96)
    if not tsummary:
        lines.append("No completed tightness rows yet.")
    for r in tsummary:
        lines.append(
            f"{r['dataset']:12s} {r['method']:30s} "
            f"flip={r['combined_flip_count']}/{r['n_rows']} "
            f"viol={r['certificate_violations']} "
            f"med Rcert={r['median_R_cert']:.4f} "
            f"med Rflip={r['median_R_flip_combined']:.4f} "
            f"med ratio={r['median_Rcert_over_Rflip']:.4f} "
            f"qenc={r['median_q_enc_at_flip']:.4f} "
            f"qRBF={r['median_q_RBF_at_flip']:.4f} "
            f"qfull={r['median_q_full_at_flip']:.4f}"
        )

    lines.append("")
    lines.append("DECOMPOSED TIGHTNESS ROUTES")
    lines.append("-" * 96)
    for r in routes:
        lines.append(
            f"{r['dataset']:12s} {r['method']:30s} {r['route']:18s} "
            f"median(route/Rflip)={r['median_route_over_Rflip_combined']:.4f}"
        )

    lines.append("")
    lines.append("INTERPRETATION WARNING")
    lines.append("-" * 96)
    lines.append(
        "Every successful attack radius is an empirical UPPER bound on the unknown true minimum "
        "flip radius.  Therefore R_cert/R_flip is a conservative empirical diagnostic, not the "
        "exact true tightness.  A finite attack flip below R_cert is a certificate violation."
    )
    atomic_text("\n".join(lines) + "\n", report_dir / "full_report.txt")

    atomic_json(
        {
            "protocol_hash": phash,
            "protocol": science_protocol(args),
            "output_root": str(args.out_root),
            "generated_files": [
                "test_per_run.csv",
                "test_dataset_method_summary.csv",
                "test_class_summary.csv",
                "geometry_failures.csv",
                "tightness_all_samples.csv",
                "tightness_summary.csv",
                "tightness_route_decomposition.csv",
                "tightness_attack_comparison.csv",
                "full_report.txt",
            ],
            "tightness_note": (
                "R_flip_combined=min(successful R_flip_PGD, successful R_flip_FMN). "
                "FMN column: decision-targeted FMN applied to the scalar score."
            ),
        },
        report_dir / "manifest.json",
    )
    print(f"[reports] wrote {report_dir}")


# =============================================================================
# Campaign orchestration
# =============================================================================


def run_training_phase(
    args: argparse.Namespace,
    phash: str,
    device: torch.device,
) -> None:
    total = len(args.datasets) * len(METHODS) * len(args.classes) * len(args.seeds)
    n = 0
    for dataset in args.datasets:
        for cls in args.classes:
            for seed in args.seeds:
                for method in METHODS:
                    n += 1
                    print("\n" + "=" * 96)
                    print(
                        f"TRAIN CELL {n}/{total}: dataset={dataset} class={cls} "
                        f"seed={seed} method={method}"
                    )
                    print("=" * 96)
                    train_one(
                        args=args,
                        phash=phash,
                        dataset=dataset,
                        method=method,
                        normal_class=cls,
                        seed=seed,
                        device=device,
                    )


def run_eval_phase(
    args: argparse.Namespace,
    phash: str,
    device: torch.device,
) -> None:
    total = len(args.datasets) * len(METHODS) * len(args.classes) * len(args.seeds)
    n = 0
    for dataset in args.datasets:
        for cls in args.classes:
            for seed in args.seeds:
                for method in METHODS:
                    n += 1
                    print(
                        f"[eval {n}/{total}] dataset={dataset} c={cls} s={seed} method={method}"
                    )
                    evaluate_one(
                        args=args,
                        phash=phash,
                        dataset=dataset,
                        method=method,
                        cls=cls,
                        seed=seed,
                        device=device,
                    )


def run_tightness_phase(
    args: argparse.Namespace,
    phash: str,
    device: torch.device,
) -> None:
    total = len(args.datasets) * len(METHODS) * len(args.classes) * len(args.seeds)
    n = 0
    for dataset in args.datasets:
        for cls in args.classes:
            for seed in args.seeds:
                for method in METHODS:
                    n += 1
                    print("\n" + "=" * 96)
                    print(
                        f"TIGHTNESS CELL {n}/{total}: dataset={dataset} c={cls} "
                        f"s={seed} method={method}"
                    )
                    print("=" * 96)
                    run_tightness_one(
                        args=args,
                        phash=phash,
                        dataset=dataset,
                        method=method,
                        cls=cls,
                        seed=seed,
                        device=device,
                    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Certified DLM-SVDD (p=2, nu=10) on Fashion-MNIST and CIFAR-10 with tightness evaluation."
    )
    p.add_argument(
        "--phase",
        choices=("all", "train", "eval", "tightness", "report"),
        default="all",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=("fashionmnist", "cifar10"),
        default=["fashionmnist", "cifar10"],
    )
    p.add_argument(
        "--classes",
        nargs="+",
        type=int,
        default=list(range(10)),
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument(
        "--device",
        default=("cuda" if torch.cuda.is_available() else "cpu"),
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("DLM_DATA_ROOT", "./data")),
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path(
            os.environ.get(
                "DLM_FULLTRAIN_OUT",
                str(Path("runs") / "runner"),
            )
        ),
    )
    p.add_argument(
        "--tightness-per-side",
        type=int,
        default=int(CFG["tightness_per_side"]),
    )
    p.add_argument(
        "--tightness-batch",
        type=int,
        default=int(CFG["tightness_batch"]),
    )
    p.add_argument(
        "--include-fallback-tightness",
        action="store_true",
        help=(
            "Also run tightness on geometry-invalid cells using their explicit "
            "q90 deployment threshold. Default skips them from the primary tightness analysis."
        ),
    )
    p.add_argument(
        "--run-module-self-test",
        action="store_true",
        help="Run the certifier.py self-test before training.",
    )
    args = p.parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.out_root = args.out_root.expanduser().resolve()
    args.classes = sorted(set(int(c) for c in args.classes))
    args.seeds = sorted(set(int(s) for s in args.seeds))
    args.datasets = list(dict.fromkeys(args.datasets))
    if any(c < 0 or c > 9 for c in args.classes):
        p.error("--classes must be between 0 and 9")
    if any(s < 0 for s in args.seeds):
        p.error("--seeds must be nonnegative")
    if args.tightness_per_side <= 0 or args.tightness_batch <= 0:
        p.error("tightness sizes must be positive")
    return args


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    phash = protocol_hash(args)

    manifest_path = args.out_root / "protocol_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        require_hash(old, phash, manifest_path)
    else:
        atomic_json(
            {
                "protocol_hash": phash,
                "protocol": science_protocol(args),
                "created_unix": time.time(),
            },
            manifest_path,
        )

    print("=" * 96)
    print("CERTIFIED DLM-SVDD")
    print("=" * 96)
    print("device:", device)
    print("output:", args.out_root)
    print("protocol_hash:", phash)
    print("datasets:", args.datasets)
    print("classes:", args.classes)
    print("seeds:", args.seeds)
    print("methods:", METHODS)
    print("p=2, nu=10, Eq. (4) formulation, eta=0.25 auto-once")

    if args.run_module_self_test:
        fn = getattr(dlm, "self_test", None) or getattr(dlm, "_self_test", None)
        if fn is None:
            print("[warning] module has no callable self-test; skipping")
        else:
            print("[module self-test]")
            result = fn(device=str(device))
            if isinstance(result, list) and result:
                raise RuntimeError(f"certifier self-test failures: {result[:5]}")

    if args.phase in ("all", "train"):
        run_training_phase(args, phash, device)
    if args.phase in ("all", "eval"):
        run_eval_phase(args, phash, device)
    if args.phase in ("all", "tightness"):
        run_tightness_phase(args, phash, device)
    if args.phase in ("all", "report"):
        generate_reports(args, phash)

    print("\nCOMPLETE / CURRENT PHASE COMPLETE")
    print("Reports:", args.out_root / "reports")


if __name__ == "__main__":
    main()
