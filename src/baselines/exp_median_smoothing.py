#!/usr/bin/env python3
"""
exp_median_smoothing.py: median-smoothing baseline (Table 4, smoothing rows).

A standard DLM-SVDD detector with an unconstrained ResNet-50 encoder, certified
probabilistically with median smoothing (Chiang et al., 2020).  The rows in
the paper use a clean base model smoothed after training:

    python3 baselines/exp_median_smoothing.py --train-mode posthoc --storage local \
        --out-root runs/smoothing

This evaluates sigma in {0.12, 0.25, 0.50}; sigma is selected on the
validation split.  It depends only on certifier.py and ordinary
Python/PyTorch/torchvision/scikit-learn/SciPy.  It runs as a plain script
and also as the first cell of a Jupyter/Colab notebook (edit NOTEBOOK_ARGS
below).

Training modes
--------------
  posthoc  one clean ResNet-50 + DLM-SVDD base model per class and seed,
           smoothed after training at every sigma (the setting reported in
           the paper).
  noise    one base model PER SIGMA trained with Gaussian input noise
           x + sigma*N(0,I) in the representation update (Cohen et al.,
           2019); the boundary fit uses features of one fixed noisy draw of
           the training set per epoch, and checkpoint selection uses a
           smoothed validation AUROC.

Monte-Carlo settings
--------------------
  * n_cert = 10,000 samples per input.  With fewer samples, the
    confidence-adjusted order statistics at the largest radius cover the whole
    sample range and cAUC@72/255 becomes structurally zero; the sampling
    ceiling R_max(n, sigma) is reported explicitly.
  * The cAUC-curve area is anchored at eps=0 by the certified interval cAUC
    (cauc_0); the point-anchored value is kept as cauc_area_0_72_pointanchor.

Shared DLM-SVDD protocol
------------------------
  * Fashion-MNIST (padded 32x32) and CIFAR-10, raw [0,1] pixels; noise and
    perturbation radii live in THIS space (before the internal 128px upsample
    and ImageNet normalisation), so eps is comparable to the certified
    DLM-SVDD results.
  * same one-class split construction (80/20 stratified validation, 10%
    labeled anomalies), same fixed test and tightness subset seeds.
  * solver: p=2, nu=10, dc1=dc2=1, fenchel_slack_fix=False (Eq. (4)
    convention), line-search FW plus converged pairwise final refit.
  * gamma = auto_once eta=0.25, resolved at the first boundary fit, frozen.
  * clean balanced DLM-SVDD softplus representation loss (on noisy inputs in
    noise mode).  The certified-area (radius-integral) loss is not used: it
    needs a certified encoder Lipschitz bound, which ResNet-50 does not have.
  * tau = r^2 for healthy positive-radius geometry, q90 normal-score fallback
    only for threshold-dependent metrics (flagged).

Probability statements
----------------------
For each input and each sigma:
  * the whole predeclared cAUC/cBAcc interval grid {0,8,16,36,72}/255 holds
    simultaneously with probability >= 1-alpha_curve (Bonferroni per input);
  * the continuous decision radius has pointwise confidence >= 1-alpha_radius;
  * the two final attack confirmations have family confidence
    >= 1-alpha_confirm.
A confirmed flip inside the radius therefore occurs by statistical failure
with union-bound probability <= alpha_radius+alpha_confirm per sample.  This
is a PROBABILISTIC certificate, not a deterministic one.

Resuming
--------
  * training  : atomic progress.pt after every epoch (model, optimiser,
                solver, best checkpoint, all RNG states incl. CUDA and
                DataLoader generator);
  * eval      : per-batch Monte-Carlo score cache (eval_cache/*.npy, removed
                once the cell JSON is written) and a cached full-test
                smoothed-median file;
  * tightness : per-batch PGD/FMN candidate state and per-sample CSV rows;
  * every artefact is protected by a protocol hash, so an old file is never
    reused under changed settings.  All writes are write-tmp-then-rename.

Usage (from src/)
-----------------
    python3 baselines/exp_median_smoothing.py --train-mode posthoc --phase all
    python3 baselines/exp_median_smoothing.py --train-mode posthoc --phase report
    python3 baselines/exp_median_smoothing.py --train-mode noise --phase train --sigmas 0.25
    python3 baselines/exp_median_smoothing.py --storage drive --experiment-name ms_run1  # Colab
"""

from __future__ import annotations

# ----------------------------------------------------------------------------
# Notebook / Colab configuration.  Only used when the file is executed inside a
# notebook cell (Jupyter/Colab); ignored when run as a normal script.
# ----------------------------------------------------------------------------
NOTEBOOK_ARGS = (
    "--phase all --train-mode posthoc --storage drive --experiment-name median_smoothing "
    "--device cuda"
)

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shlex
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

try:
    from scipy.special import betaincinv, ndtr, ndtri
    from scipy.stats import binom as scipy_binom
    from scipy.stats import wilcoxon
    HAVE_SCIPY = True
except Exception:  # pragma: no cover
    betaincinv = ndtr = ndtri = scipy_binom = wilcoxon = None
    HAVE_SCIPY = False

RUNNER_VERSION = "4.0-resnet50-median-smoothing"
METHOD = "resnet50_median_smoothing"
AUTO_ETA = 0.25
DEFAULT_SIGMAS = (0.12, 0.25, 0.50)
DLM_MODULE = "certifier"
dlm = None  # imported in import_dlm() after the search paths are known

CFG: Dict[str, Any] = {
    # data / one-class protocol
    "val_split": 0.20,
    "neg_to_pos_ratio": 0.10,
    "batch_train": 64,
    "batch_eval": 256,
    # ResNet / representation
    "feat_dim": 64,
    "tau_sn": 0.05,
    "resnet_input_size": 128,
    "pretrained": True,
    "imagenet_weights": "IMAGENET1K_V2",
    "finetune": "all",  # all | layer4 | head
    "epochs": 25,
    "eval_every": 2,
    "lr_backbone": 1e-4,
    "lr_head": 1e-3,
    "weight_decay": 1e-5,
    "grad_clip": 5.0,
    # posthoc (the setting of the paper): clean base model, smoothing applied
    # after training.  noise: one noise-augmented base model per sigma;
    # train_sigma is then set per arm.
    "train_mode": "posthoc",    # posthoc | noise
    "n_val_median": 16,         # MC draws for the smoothed checkpoint-selection AUROC
    # DLM-SVDD solver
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
    # exact matched evaluation population
    "val_cert_per_side": 300,
    "test_cert_per_side": 500,
    "eval_eps": (8/255, 16/255, 36/255, 72/255),
    "tightness_per_side": 50,
    "tightness_batch": 8,
    # MC smoothing
    "n_cert": 10_000,
    "n_full_median": 64,
    "alpha_curve": 1e-3,
    "alpha_radius": 1e-3,
    "n_confirm": 1000,
    "alpha_confirm": 1e-3,  # family budget across final PGD+FMN candidates
    "mc_chunk_images": 512,
    "clamp_noise": False,
    # search-only MC; no statistical claim attached
    "n_search_decision": 64,
    # median/quantile EOT attacks
    "eot_draws": 9,
    "pgd_steps": 40,
    "pgd_restarts": 2,
    "pgd_step_frac": 0.15,
    "max_bracket_rounds": 14,
    "binary_rounds": 6,
    "bracket_growth": 1.60,
    "search_max_eps": 2.0,
    "inside_cert_fraction": 0.98,
    "min_start_eps": 1/255,
    "start_multiplier_over_cert": 1.10,
    "direction_refine_rounds": 8,
    "fmn_steps": 80,
    "fmn_runs": ((0.05, 5.0), (0.30, 5.0)),
    "fmn_alpha_end": 1e-5,
    "fmn_gamma_end": 1e-4,
    "fmn_min_eps": 1e-8,
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ND = statistics.NormalDist()

# =============================================================================
# Environment: notebook detection, storage, module import
# =============================================================================

def in_notebook() -> bool:
    try:
        from IPython import get_ipython  # type: ignore
        ip = get_ipython()
        return ip is not None and "IPKernelApp" in getattr(ip, "config", {})
    except Exception:
        return False


# The scripts are grouped in folders under src/.  Make every folder importable
# when this file is run as a script (not needed inside a notebook cell).
try:
    for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'):
        _dir = Path(__file__).resolve().parent.parent / _n
        if str(_dir) not in sys.path:
            sys.path.insert(0, str(_dir))
except NameError:  # notebook cell
    pass


def in_colab() -> bool:
    try:
        import google.colab  # type: ignore # noqa: F401
        return True
    except Exception:
        return False


def script_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:  # notebook cell
        return Path.cwd()


def mount_drive(mount_point: Path = Path("/content/drive")) -> Path:
    """Mount Google Drive in Colab (no-op if already mounted). Returns MyDrive."""
    mydrive = mount_point / "MyDrive"
    if mydrive.exists():
        return mydrive
    if not in_colab():
        raise RuntimeError(
            "--storage drive requested but this is not a Colab runtime and "
            f"{mydrive} does not exist. Use --storage local or --out-root.")
    from google.colab import drive  # type: ignore
    drive.mount(str(mount_point))
    if not mydrive.exists():
        raise RuntimeError("Google Drive mount failed")
    return mydrive


def import_dlm(extra_dirs: Sequence[Path]) -> None:
    """Locate certifier.py (script dir, cwd, /content, Drive experiment
    folder, MyDrive root, --module-dir) and import it."""
    global dlm
    if dlm is not None:
        return
    cands: List[Path] = []
    for d in list(extra_dirs) + [script_dir(), Path.cwd(), Path("/content"),
                                 Path("/content/drive/MyDrive")]:
        try:
            d = Path(d).expanduser().resolve()
        except Exception:
            continue
        if d not in cands:
            cands.append(d)
    for d in cands:
        if (d / f"{DLM_MODULE}.py").exists():
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
            break
    try:
        import importlib
        dlm = importlib.import_module(DLM_MODULE)
    except Exception as exc:
        raise RuntimeError(
            f"Could not import {DLM_MODULE}.py. Searched: "
            + ", ".join(str(c) for c in cands)
            + ". Put it beside this script / in the Drive experiment folder, "
              "or pass --module-dir.") from exc
    if getattr(dlm, "__version__", None) != "6.3":
        raise RuntimeError(
            f"expected {DLM_MODULE} version 6.3, got {getattr(dlm,'__version__',None)!r}")

# =============================================================================
# Generic helpers / atomic persistence (local disk and Drive FUSE)
# =============================================================================

def finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def fval(x: Any, default: float = float("nan")) -> float:
    try:
        if isinstance(x, torch.Tensor):
            if x.numel() != 1:
                return default
            x = x.detach().cpu().item()
        return float(x)
    except Exception:
        return default


def as_bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x.strip().lower() in ("1", "true", "yes", "y")
    try:
        return bool(int(x))
    except Exception:
        return bool(x)


def mean(vals: Iterable[Any]) -> float:
    a = [float(v) for v in vals if finite(v)]
    return float(np.mean(a)) if a else float("nan")


def std(vals: Iterable[Any]) -> float:
    a = [float(v) for v in vals if finite(v)]
    return float(np.std(a, ddof=1)) if len(a) > 1 else (0.0 if len(a) == 1 else float("nan"))


def median(vals: Iterable[Any]) -> float:
    a = [float(v) for v in vals if finite(v)]
    return float(np.median(a)) if a else float("nan")


def quantile(vals: Iterable[Any], q: float) -> float:
    a = [float(v) for v in vals if finite(v)]
    return float(np.quantile(a, q)) if a else float("nan")


def safe_ratio(a: Any, b: Any) -> float:
    aa, bb = fval(a), fval(b)
    return aa / bb if finite(aa) and finite(bb) and bb > 0 else float("nan")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _replace(tmp: Path, path: Path) -> None:
    """Atomic rename; falls back to copy+remove on filesystems that refuse
    rename (some FUSE mounts)."""
    try:
        os.replace(tmp, path)
    except OSError:
        shutil.copyfile(tmp, path)
        try:
            tmp.unlink()
        except OSError:
            pass


def atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _replace(tmp, path)


def atomic_json(obj: Any, path: Path) -> None:
    atomic_text(json.dumps(obj, indent=2, sort_keys=True, default=str), path)


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    _replace(tmp, path)


def atomic_npy_save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(tmp, arr)
    _replace(tmp, path)


def torch_load_cpu(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_csv(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        atomic_text("", path)
        return
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k); keys.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    _replace(tmp, path)


def read_csv(path: Path) -> List[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(x) for x in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**63 - 1)


def sig_tag(sigma: float) -> str:
    return f"{float(sigma):g}"

# =============================================================================
# Data -- same split construction as for certified DLM-SVDD
# =============================================================================

class TensorDatasetIndexed(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor, indices: np.ndarray):
        self.x, self.y = x, y
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        return self.x[j], self.y[j]


def split_one_class(ytr_cls: np.ndarray, yte_cls: np.ndarray, normal_class: int, seed: int):
    ytr = np.where(ytr_cls == int(normal_class), 1, -1).astype(np.int64)
    yte = np.where(yte_cls == int(normal_class), 1, -1).astype(np.int64)
    all_idx = np.arange(len(ytr))
    train_pool, val_idx = train_test_split(
        all_idx, test_size=float(CFG["val_split"]), stratify=ytr, random_state=int(seed))
    yp = ytr[train_pool]
    pos, neg = train_pool[yp == 1], train_pool[yp == -1]
    nneg = min(len(neg), int(round(len(pos) * float(CFG["neg_to_pos_ratio"]))))
    rng = np.random.default_rng(int(seed))
    neg = rng.choice(neg, size=nneg, replace=False)
    train_idx = np.concatenate([pos, neg]); rng.shuffle(train_idx)
    return ytr, yte, train_idx, val_idx


def load_data(dataset: str, normal_class: int, seed: int, data_root: Path) -> dict:
    dataset = dataset.lower()
    if dataset == "fashionmnist":
        tr = datasets.FashionMNIST(str(data_root), train=True, download=True)
        te = datasets.FashionMNIST(str(data_root), train=False, download=True)
        xtr = F.pad(tr.data.unsqueeze(1).float() / 255.0, (2, 2, 2, 2)).contiguous()
        xte = F.pad(te.data.unsqueeze(1).float() / 255.0, (2, 2, 2, 2)).contiguous()
        ytr_cls = tr.targets.numpy().astype(np.int64); yte_cls = te.targets.numpy().astype(np.int64)
        in_ch = 1
    elif dataset == "cifar10":
        tr = datasets.CIFAR10(str(data_root), train=True, download=True)
        te = datasets.CIFAR10(str(data_root), train=False, download=True)
        xtr = torch.from_numpy(np.asarray(tr.data).copy()).permute(0, 3, 1, 2).float().div_(255).contiguous()
        xte = torch.from_numpy(np.asarray(te.data).copy()).permute(0, 3, 1, 2).float().div_(255).contiguous()
        ytr_cls = np.asarray(tr.targets, dtype=np.int64); yte_cls = np.asarray(te.targets, dtype=np.int64)
        in_ch = 3
    else:
        raise ValueError(dataset)
    ytr, yte, train_idx, val_idx = split_one_class(ytr_cls, yte_cls, normal_class, seed)
    return {"dataset": dataset, "in_ch": in_ch, "xtr": xtr, "ytr": torch.tensor(ytr, dtype=torch.long),
            "train_idx": train_idx, "val_idx": val_idx, "xte": xte, "yte": torch.tensor(yte, dtype=torch.long)}


def make_loaders(data: dict, seed: int) -> dict:
    kwargs = dict(num_workers=0, pin_memory=torch.cuda.is_available())
    g = torch.Generator().manual_seed(int(seed))
    return {
        "train_fixed": DataLoader(TensorDatasetIndexed(data["xtr"], data["ytr"], data["train_idx"]),
                                  batch_size=int(CFG["batch_eval"]), shuffle=False, **kwargs),
        "train_shuffle": DataLoader(TensorDatasetIndexed(data["xtr"], data["ytr"], data["train_idx"]),
                                    batch_size=int(CFG["batch_train"]), shuffle=True, generator=g, **kwargs),
        "val": DataLoader(TensorDatasetIndexed(data["xtr"], data["ytr"], data["val_idx"]),
                          batch_size=int(CFG["batch_eval"]), shuffle=False, **kwargs),
        "test": DataLoader(TensorDatasetIndexed(data["xte"], data["yte"], np.arange(len(data["yte"]))),
                           batch_size=int(CFG["batch_eval"]), shuffle=False, **kwargs),
    }


def balanced_subset_indices(y: torch.Tensor, per_side: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed)); yn = y.cpu().numpy(); chosen = []
    for side in (1, -1):
        idx = np.flatnonzero(yn == side)
        if per_side > 0 and len(idx) > per_side:
            idx = rng.choice(idx, size=per_side, replace=False)
        chosen.append(np.asarray(idx, dtype=np.int64))
    out = np.concatenate(chosen); rng.shuffle(out); return out


def fixed_split_subset(data: dict, split: str, per_side: int, subset_seed: int):
    if split == "val":
        ii = torch.from_numpy(data["val_idx"]); x = data["xtr"][ii]; y = data["ytr"][ii]; orig = np.asarray(data["val_idx"])
    elif split == "test":
        x = data["xte"]; y = data["yte"]; orig = np.arange(len(y), dtype=np.int64)
    else:
        raise ValueError(split)
    loc = balanced_subset_indices(y, int(per_side), int(subset_seed)); jj = torch.from_numpy(loc)
    return x[jj], y[jj], orig[loc]

# =============================================================================
# Gaussian input noise (shared by training and smoothing; same convention)
# =============================================================================

def add_noise(x: torch.Tensor, sigma: float, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """x + sigma*N(0,I) in the raw [0,1] 32x32 input space. Clamped to [0,1]
    only if CFG['clamp_noise'] (default off, the standard convention)."""
    if float(sigma) <= 0.0:
        return x
    noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
    z = x + float(sigma) * noise
    return z.clamp(0, 1) if bool(CFG["clamp_noise"]) else z

# =============================================================================
# ResNet-50 encoder
# =============================================================================

class ResNet50Encoder(nn.Module):
    def __init__(self, in_ch: int, feat_dim: int = 64, tau_sn: float = 0.05,
                 input_size: int = 128, pretrained: bool = True, finetune: str = "all",
                 weights: str = "IMAGENET1K_V2"):
        super().__init__()
        if finetune not in ("all", "layer4", "head"):
            raise ValueError(finetune)
        import torchvision
        if pretrained:
            try:
                enum = torchvision.models.ResNet50_Weights
                net = torchvision.models.resnet50(weights=getattr(enum, weights))
            except Exception:
                net = torchvision.models.resnet50(pretrained=True)
        else:
            try:
                net = torchvision.models.resnet50(weights=None)
            except TypeError:
                net = torchvision.models.resnet50(pretrained=False)
        self.in_ch = int(in_ch); self.feat_dim = int(feat_dim); self.tau_sn = float(tau_sn)
        self.input_size = int(input_size); self.pretrained = bool(pretrained)
        self.finetune = finetune; self.weights_name = weights
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(2048, self.feat_dim)
        nn.init.orthogonal_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.safe_norm = dlm.SafeL2Norm(self.tau_sn)
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        for m in self._frozen_modules():
            for p in m.parameters():
                p.requires_grad_(False)

    def _frozen_modules(self):
        if self.finetune == "all":
            return []
        if self.finetune == "layer4":
            return [self.stem, self.layer1, self.layer2, self.layer3]
        return [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for m in self._frozen_modules():
                m.eval()
        return self

    def pre_features(self, x):
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        elif x.shape[1] != 3:
            raise ValueError("ResNet50 expects 1 or 3 channels")
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std
        h = self.stem(x); h = self.layer1(h); h = self.layer2(h); h = self.layer3(h); h = self.layer4(h)
        return self.head(self.pool(h).flatten(1))

    def forward(self, x):
        return self.safe_norm(self.pre_features(x))

    def trainable_parameter_groups(self):
        frozen = {id(p) for m in self._frozen_modules() for p in m.parameters()}
        head = list(self.head.parameters()); hid = {id(p) for p in head}
        trunk = [p for p in self.parameters() if p.requires_grad and id(p) not in frozen and id(p) not in hid]
        out = [{"params": head, "lr": float(CFG["lr_head"])}]
        if trunk:
            out.append({"params": trunk, "lr": float(CFG["lr_backbone"])})
        return out

    def constructor_kwargs(self):
        return {"in_ch": self.in_ch, "feat_dim": self.feat_dim, "tau_sn": self.tau_sn,
                "input_size": self.input_size, "pretrained": self.pretrained,
                "finetune": self.finetune, "weights": self.weights_name}


def build_model(in_ch: int, device: torch.device):
    return ResNet50Encoder(in_ch, int(CFG["feat_dim"]), float(CFG["tau_sn"]),
                           int(CFG["resnet_input_size"]), bool(CFG["pretrained"]),
                           str(CFG["finetune"]), str(CFG["imagenet_weights"])).to(device)

# =============================================================================
# SVDD / geometry / scores
# =============================================================================

def build_solver(device: torch.device, gamma_spec):
    return dlm.LargeMarginLpSVDD_FW(
        gamma=gamma_spec, p=float(CFG["p"]), nu=float(CFG["nu"]), dc1=float(CFG["dc1"]),
        dc2=float(CFG["dc2"]), max_fw_iter=int(CFG["fw_iters_train"]), tol=None,
        device=str(device), dtype=torch.float64, fenchel_slack_fix=False, step_rule="line_search")


@torch.no_grad()
def extract_features(model, loader, device, sigma: float = 0.0, seed: Optional[int] = None):
    """Unit-ball features. sigma>0 -> ONE fixed noisy draw of every image
    (generator seeded by `seed`), used for the alpha-step in noise mode."""
    model.eval(); out = []
    gen = None
    if float(sigma) > 0.0:
        gen = torch.Generator(device=device); gen.manual_seed(int(seed if seed is not None else 0) % (2**63 - 1))
    for xb, _ in loader:
        xb = add_noise(xb.to(device), sigma, gen)
        out.append(model(xb).double())
    return torch.cat(out)


@torch.no_grad()
def score_loader(model, svdd, loader, device):
    model.eval(); ss = []; yy = []
    for xb, yb in loader:
        ss.append(svdd.decision_function_torch(model(xb.to(device))).double().cpu()); yy.append(yb.cpu())
    return torch.cat(ss), torch.cat(yy)


def clean_auc(y, s):
    yn = y.cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    sn = s.cpu().numpy() if isinstance(s, torch.Tensor) else np.asarray(s)
    return float(roc_auc_score((yn == -1).astype(np.int64), sn))


def strict_auc(y, s):
    yn = y.cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    sn = np.asarray(s.cpu().numpy() if isinstance(s, torch.Tensor) else s, dtype=np.float64)
    n = np.sort(sn[yn == 1]); a = sn[yn == -1]
    if not len(n) or not len(a):
        return .5
    return float(np.searchsorted(n, a, side="left").sum()) / float(len(n) * len(a))


def interval_certified_auc(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> float:
    """Fraction of (anomaly, normal) pairs with lo_A > hi_N (strict)."""
    hiN = np.sort(hi[y == 1]); loA = lo[y == -1]
    if len(hiN) == 0 or len(loA) == 0:
        return 0.5
    return float(np.searchsorted(hiN, loA, side="left").sum()) / (len(hiN) * len(loA))


def clean_margin_loss(f, y, bN, bA):
    terms = []; mp = y == 1; ma = y == -1
    if bool(mp.any()):
        terms.append(F.softplus(f[mp] - float(bN)).mean())
    if bool(ma.any()):
        terms.append(F.softplus(float(bA) - f[ma]).mean())
    if not terms:
        raise RuntimeError("empty batch")
    return sum(terms)


def geometry_diagnostics(svdd) -> dict:
    r2p, rho2p = svdd.recover_r2_rho2_primal(); raw_r2 = fval(svdd.r2_raw_); raw_rho = fval(svdd.rho2_raw_)
    r2 = fval(svdd.r2_); rho = fval(svdd.rho2_); gap = fval(svdd.fw_gap_last_)
    dual_ok = finite(gap) and gap <= float(CFG["final_fw_gap_hard_fail"])
    match = (not bool(svdd.recovery_fallback_) and finite(r2) and finite(rho)
             and abs(r2 - float(r2p)) <= float(CFG["recovery_match_tol"])
             and abs(rho - float(rho2p)) <= float(CFG["recovery_match_tol"]))
    pos = dual_ok and match and raw_r2 > float(CFG["interior_tol"]) and float(r2p) > float(CFG["interior_tol"])
    strict = pos and raw_rho > float(CFG["interior_tol"]) and float(rho2p) > float(CFG["interior_tol"])
    if not dual_ok:
        reason = "dual_gap_not_acceptable"
    elif float(r2p) <= float(CFG["interior_tol"]):
        reason = "active_r2_zero_boundary"
    elif bool(svdd.recovery_fallback_):
        reason = "kkt_recovery_fallback"
    elif not match:
        reason = "kkt_primal_mismatch"
    else:
        reason = "valid_positive_radius"
    return {"fw_gap": gap, "dual_acceptable": dual_ok, "recovery_fallback": bool(svdd.recovery_fallback_),
            "recovery_match": match, "r2": r2, "rho2": rho, "r2_raw": raw_r2, "rho2_raw": raw_rho,
            "primal_r2": float(r2p), "primal_rho2": float(rho2p), "positive_radius_geometry": pos,
            "strict_interior_geometry": strict, "failure_reason": reason,
            "bN_raw": raw_r2 - raw_rho, "bA_raw": raw_r2 + raw_rho,
            "n_sv_pos": int(getattr(svdd, "n_sv_pos_", 0)), "n_sv_neg": int(getattr(svdd, "n_sv_neg_", 0))}


def strict_final_refit(svdd, Z, y):
    total = 0; rounds = []
    while total < int(CFG["final_refit_max_total"]):
        req = min(int(CFG["final_refit_chunk"]), int(CFG["final_refit_max_total"]) - total)
        gap = svdd.refit_converged(Z, y, iters=req, tol=float(CFG["final_fw_gap_target"])); ran = int(svdd.fw_iters_run_)
        total += max(1, ran); r2p, rho2p = svdd.recover_r2_rho2_primal()
        rounds.append({"iters_run": ran, "total": total, "gap": float(gap), "primal_r2": float(r2p), "primal_rho2": float(rho2p)})
        print(f"  final-refit: ran={ran} total~{total} gap={float(gap):.3e} r2raw={fval(svdd.r2_raw_):+.5g}")
        if float(gap) <= float(CFG["final_fw_gap_target"]) or ran <= 0:
            break
    svdd.synchronize_exact_state(); g = geometry_diagnostics(svdd); g["refit_iters_total"] = total; g["rounds"] = rounds
    return g


@torch.no_grad()
def deployment_threshold(svdd, geom):
    if bool(geom["positive_radius_geometry"]):
        return float(geom["r2_raw"]), "dlm_r2"
    ftrain = (1 - 2 * svdd.cached_K_beta_t_ + svdd.const_).detach(); pos = svdd.t_ == 1
    tau = torch.quantile(ftrain[pos], float(CFG["fallback_quantile"]))
    return max(0.0, float(tau)), "normal_q90_fallback"

# =============================================================================
# Checkpoint persistence -- custom ResNet rebuild
# =============================================================================

def save_detector(model, svdd, path: Path, meta: dict):
    m = dict(meta); m["backbone_kwargs"] = model.constructor_kwargs(); m["runner_version"] = RUNNER_VERSION
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp"); dlm.save_detector(model, svdd, tmp, meta=m); _replace(tmp, path)


def load_detector(path: Path, device: torch.device):
    blob = torch_load_cpu(path); meta = dict(blob.get("meta") or {}); kw = dict(meta.get("backbone_kwargs") or {})
    if not kw:
        raise RuntimeError(f"{path}: missing ResNet constructor metadata")
    kw["pretrained"] = False
    model = ResNet50Encoder(**kw)
    return dlm.load_detector(path, device=str(device), backbone=model)


def capture_rng(loaders):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state().cpu(),
            "cuda": [x.cpu() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
            "loader": loaders["train_shuffle"].generator.get_state().cpu()}


def restore_rng(r, loaders):
    random.setstate(r["python"]); np.random.set_state(r["numpy"]); torch.set_rng_state(r["torch"])
    if torch.cuda.is_available() and r.get("cuda") is not None:
        for i, s in enumerate(r["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(s, device=i)
    loaders["train_shuffle"].generator.set_state(r["loader"])


def move_opt(opt, device):
    for st in opt.state.values():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device)

# =============================================================================
# Smoothing mathematics -- simultaneous curve intervals + CP continuous radius
# =============================================================================

def normal_cdf(x):
    if HAVE_SCIPY:
        return np.asarray(ndtr(x), dtype=np.float64)
    return np.asarray(0.5 * (1 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2))), dtype=np.float64)


def normal_ppf(p):
    a = np.asarray(p, dtype=np.float64)
    if HAVE_SCIPY:
        return np.asarray(ndtri(a), dtype=np.float64)

    def one(v):
        if v <= 0:
            return -math.inf
        if v >= 1:
            return math.inf
        return ND.inv_cdf(float(v))
    return np.vectorize(one)(a)


def binom_cdf_all(n: int, p: float) -> np.ndarray:
    p = float(min(max(p, 0.0), 1.0)); n = int(n)
    if p <= 0:
        return np.ones(n + 1)
    if p >= 1:
        x = np.zeros(n + 1); x[n] = 1; return x
    if HAVE_SCIPY:
        return scipy_binom.cdf(np.arange(n + 1), n, p)
    j = np.arange(n + 1, dtype=np.float64)
    logpmf = (np.vectorize(math.lgamma)(n + 1) - np.vectorize(math.lgamma)(j + 1) - np.vectorize(math.lgamma)(n - j + 1)
              + j * math.log(p) + (n - j) * math.log1p(-p))
    pmf = np.exp(logpmf - np.max(logpmf)); c = np.cumsum(pmf); c /= c[-1]; c[-1] = 1; return c


def order_stat_lower(n, p, alpha_side):
    """Largest k with P[s_(k) > q_p] <= alpha_side, i.e. BinCDF(k-1;n,p) <= alpha."""
    c = binom_cdf_all(n, p); ok = c <= float(alpha_side)
    return int(np.flatnonzero(ok).max()) + 1 if ok.any() else 0


def order_stat_upper(n, p, alpha_side):
    """Smallest k with P[s_(k) < q_p] <= alpha_side, i.e. BinCDF(k-1;n,p) >= 1-alpha."""
    c = binom_cdf_all(n, p); ok = c >= 1 - float(alpha_side); j = int(np.flatnonzero(ok).min())
    return j + 1 if j <= n - 1 else n + 1


def score_intervals(sorted_scores: np.ndarray, sigma: float, eps: float, alpha_event: float):
    """Confidence interval (level 1-alpha_event, alpha/2 per side) for the
    median-smoothed score of every point within l2 radius eps of the input,
    from n sorted MC draws (Chiang et al. 2020 percentile bound)."""
    s = np.asarray(sorted_scores, dtype=np.float64); n = s.shape[1]; z = float(eps) / float(sigma)
    plo = float(normal_cdf(-z)); phi = float(normal_cdf(z)); a2 = float(alpha_event) / 2
    kl = order_stat_lower(n, plo, a2); kh = order_stat_upper(n, phi, a2)
    # the exact DLM-SVDD score is nonnegative, so 0 is a sound missing lower side.
    lo = s[:, kl - 1] if kl >= 1 else np.zeros(s.shape[0])
    hi = s[:, kh - 1] if kh <= n else np.full(s.shape[0], np.inf)
    return lo.copy(), hi.copy(), kl, kh


def point_median(s):
    s = np.asarray(s, dtype=np.float64); n = s.shape[1]
    return s[:, n // 2].copy() if n % 2 else .5 * (s[:, n // 2 - 1] + s[:, n // 2])


def _betaincinv_fallback(a, b, y):
    if HAVE_SCIPY:
        return float(betaincinv(a, b, y))
    n = int(round(a + b - 1)); k = int(round(a))

    def I(p):
        c = binom_cdf_all(n, p); return 1 - (c[k - 1] if k >= 1 else 0)
    lo, hi = 0., 1.
    for _ in range(160):
        m = .5 * (lo + hi)
        if I(m) < y:
            lo = m
        else:
            hi = m
    return .5 * (lo + hi)


def cp_radius_from_sorted(sorted_scores: np.ndarray, tau: float, sigma: float, alpha: float) -> dict:
    """Clopper-Pearson decision radius for the median-smoothed detector."""
    s = np.asarray(sorted_scores, dtype=np.float64); B, n = s.shape; med = point_median(s)
    K = (s <= float(tau)).sum(1).astype(int); a2 = float(alpha) / 2
    lo0, hi0, _, _ = score_intervals(s, sigma, 0.0, alpha)
    dec = np.where(med <= tau, 1, -1); abst = ~((hi0 <= tau) | (lo0 > tau))
    radius = np.zeros(B); pbound = np.full(B, np.nan)
    for i, k in enumerate(K):
        if dec[i] == 1:
            q = 0.0 if k <= 0 else _betaincinv_fallback(k, n - k + 1, a2)
            pbound[i] = q
            if q > .5:
                radius[i] = float(sigma) * float(normal_ppf(q))
        else:
            q = 1.0 if k >= n else _betaincinv_fallback(k + 1, n - k, 1 - a2)
            pbound[i] = q
            if q < .5:
                radius[i] = -float(sigma) * float(normal_ppf(q))
    radius = np.where(abst, 0, np.maximum(radius, 0))
    return {"median": med, "decision": dec, "K": K, "lo0": lo0, "hi0": hi0, "abstain": abst,
            "p_bound": pbound, "radius": radius}


def sampling_rmax(n: int, sigma: float, alpha: float) -> float:
    q = (float(alpha) / 2) ** (1 / float(n)); return float(sigma) * float(normal_ppf(q))


def curve_metrics(sorted_scores, y, tau, sigma, alpha_curve, eps_list):
    yn = np.asarray(y); med = point_median(sorted_scores); grid = [0.0] + [float(e) for e in eps_list]
    alpha_each = float(alpha_curve) / len(grid)
    lo0, hi0, kl0, kh0 = score_intervals(sorted_scores, sigma, 0.0, alpha_each)
    cauc0 = float(interval_certified_auc(lo0, hi0, yn))
    out = {"clean_auc_subset": clean_auc(yn, med), "strict_clean_auc_subset": strict_auc(yn, med),
           "cauc_0": cauc0, "rank_lo_0": kl0, "rank_hi_0": kh0,
           "curve_alpha_family": float(alpha_curve), "curve_alpha_each": alpha_each,
           "curve_events": len(grid), "clean_abstain_frac_curve": float(((lo0 < tau) & (hi0 > tau)).mean())}
    normal = yn == 1; anom = yn == -1
    out["cbacc_0"] = .5 * (float((hi0[normal] <= tau).mean()) + float((lo0[anom] > tau).mean()))
    for eps in eps_list:
        lo, hi, kl, kh = score_intervals(sorted_scores, sigma, float(eps), alpha_each); e = int(round(float(eps) * 255))
        out[f"cauc_{e}"] = float(interval_certified_auc(lo, hi, yn))
        nok = hi[normal] <= tau; aok = lo[anom] > tau
        nr = float(nok.mean()); ar = float(aok.mean())
        out[f"normal_cert_recall_{e}"] = nr; out[f"anomaly_cert_recall_{e}"] = ar; out[f"cbacc_{e}"] = .5 * (nr + ar)
        out[f"certfrac_{e}"] = float(((hi <= tau) | (lo > tau)).mean())
        out[f"rank_lo_{e}"] = kl; out[f"rank_hi_{e}"] = kh; out[f"upper_unresolved_{e}"] = bool(kh > sorted_scores.shape[1])
    xs = np.asarray([0.0] + list(map(float, eps_list)))
    ys_cert = np.asarray([cauc0] + [out[f"cauc_{int(round(e*255))}"] for e in eps_list])
    ys_point = np.asarray([out["strict_clean_auc_subset"]] + [out[f"cauc_{int(round(e*255))}"] for e in eps_list])
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    # reported: certified-interval anchor at eps=0 (comparable to the deterministic
    # certificates, whose intervals collapse to points at eps=0 by construction)
    out["cauc_area_0_72"] = float(trap(ys_cert, xs) / xs[-1])
    out["cauc_area_0_72_pointanchor"] = float(trap(ys_point, xs) / xs[-1])
    return out

# =============================================================================
# Monte-Carlo smoother
# =============================================================================

class MedianSmoother:
    def __init__(self, model, svdd, sigma, chunk_images=512, clamp_noise=False):
        self.model = model; self.svdd = svdd; self.sigma = float(sigma)
        self.chunk = max(1, int(chunk_images)); self.clamp = bool(clamp_noise)
        self.device = next(model.parameters()).device

    def _apply_noise(self, x, noise):
        z = x + float(self.sigma) * noise
        return z.clamp(0, 1) if self.clamp else z

    @torch.no_grad()
    def base_scores(self, x):
        self.model.eval(); out = []
        for s in range(0, len(x), self.chunk):
            out.append(self.svdd.decision_function_torch(self.model(x[s:s + self.chunk].to(self.device))).double())
        return torch.cat(out)

    @torch.no_grad()
    def sample_sorted_scores(self, x, n, seed):
        self.model.eval(); x = x.to(self.device); B = len(x)
        gen = torch.Generator(device=self.device); gen.manual_seed(int(seed) % (2**63 - 1)); cols = []
        per = max(1, self.chunk // max(1, B)); done = 0
        while done < int(n):
            k = min(per, int(n) - done)
            noise = torch.randn((B, k) + tuple(x.shape[1:]), generator=gen, device=self.device, dtype=x.dtype)
            xin = self._apply_noise(x.unsqueeze(1), noise).reshape((B * k,) + tuple(x.shape[1:]))
            f = self.svdd.decision_function_torch(self.model(xin)).double().reshape(B, k); cols.append(f); done += k
        return torch.sort(torch.cat(cols, 1), dim=1).values

    def eot_stat(self, x, m: int, statistic="quantile"):
        self.model.eval(); B = len(x); m = max(1, int(m)); vals = []; per = max(1, self.chunk // max(1, B)); done = 0
        while done < m:
            k = min(per, m - done)
            noise = torch.randn((B, k) + tuple(x.shape[1:]), device=x.device, dtype=x.dtype)
            xin = self._apply_noise(x.unsqueeze(1), noise).reshape((B * k,) + tuple(x.shape[1:]))
            f = self.svdd.decision_function_torch(self.model(xin)).float().reshape(B, k); vals.append(f); done += k
        a = torch.cat(vals, 1)
        return torch.quantile(a, .5, dim=1) if statistic == "quantile" else a.mean(1)

    @torch.no_grad()
    def point_median(self, x, n, seed):
        return torch.from_numpy(point_median(self.sample_sorted_scores(x, n, seed).cpu().numpy())).to(x.device, dtype=torch.float64)

# =============================================================================
# Arms / hashes / paths
# =============================================================================

def train_sigma_for(args, sigma: float) -> float:
    """Base model used by smoothing level `sigma`: trained on the same noise in
    noise mode, the single clean model in posthoc mode."""
    return float(sigma) if str(CFG["train_mode"]) == "noise" else 0.0


def base_method_name(train_sigma: float) -> str:
    return "resnet50_clean_dlm" if float(train_sigma) <= 0 else f"resnet50_noise_sigma_{sig_tag(train_sigma)}"


def training_protocol(args, train_sigma: float) -> dict:
    keys = ("val_split", "neg_to_pos_ratio", "batch_train", "batch_eval", "feat_dim", "tau_sn", "resnet_input_size",
            "pretrained", "imagenet_weights", "finetune", "epochs", "eval_every", "lr_backbone", "lr_head",
            "weight_decay", "grad_clip", "p", "nu", "dc1", "dc2", "fw_iters_train", "final_refit_chunk",
            "final_refit_max_total", "final_fw_gap_target", "final_fw_gap_hard_fail", "recovery_match_tol",
            "interior_tol", "fallback_quantile", "clamp_noise", "n_val_median", "val_cert_per_side")
    noise = float(train_sigma) > 0
    return {"runner": RUNNER_VERSION, "kind": "base_training", "solver": dlm.__version__,
            "cfg": {k: CFG[k] for k in keys}, "eta": AUTO_ETA, "train_sigma": float(train_sigma),
            "noise_augmented": noise,
            "alpha_step": "features of one fixed noisy draw per epoch" if noise else "clean features",
            "omega_step": "clean balanced DLM-SVDD softplus on noisy inputs" if noise else "clean balanced DLM-SVDD softplus",
            "selection": ("smoothed validation AUROC (point median, n_val_median draws) on the fixed validation subset; "
                          "geometry tie-break") if noise else "clean validation AUROC; geometry tie-break"}


def smoothing_protocol(args, sigma: float, thash: str) -> dict:
    keys = ("test_cert_per_side", "eval_eps", "tightness_per_side", "tightness_batch", "n_cert", "n_full_median",
            "alpha_curve", "alpha_radius", "n_confirm", "alpha_confirm", "mc_chunk_images", "clamp_noise",
            "n_search_decision", "eot_draws", "pgd_steps", "pgd_restarts", "pgd_step_frac", "max_bracket_rounds",
            "binary_rounds", "bracket_growth", "search_max_eps", "inside_cert_fraction", "min_start_eps",
            "start_multiplier_over_cert", "direction_refine_rounds", "fmn_steps", "fmn_runs", "fmn_alpha_end",
            "fmn_gamma_end", "fmn_min_eps")
    return {"runner": RUNNER_VERSION, "kind": "smoothing", "training_hash": thash, "sigma": float(sigma),
            "train_sigma": train_sigma_for(args, sigma), "train_mode": str(CFG["train_mode"]),
            "cfg": {k: (list(CFG[k]) if isinstance(CFG[k], tuple) else CFG[k]) for k in keys}}


def protocol_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:20]


def base_dir(args, ds, cls, seed, train_sigma):
    return args.out_root / "base_models" / base_method_name(train_sigma) / ds / f"c{cls}_s{seed}"


def sigma_dir(args, sigma):
    return args.out_root / "sigmas" / f"sigma_{sig_tag(sigma)}"


def eval_path(args, sigma, ds, cls, seed):
    return sigma_dir(args, sigma) / "eval" / ds / f"c{cls}_s{seed}.json"


def eval_cache_dir(args, sigma, ds, cls, seed):
    return sigma_dir(args, sigma) / "eval_cache" / ds / f"c{cls}_s{seed}"


def tight_paths(args, sigma, ds, cls, seed):
    root = sigma_dir(args, sigma) / "tightness" / ds / f"c{cls}_s{seed}"
    return root / "samples.csv", root / "state"

# =============================================================================
# Base ResNet+DLM training -- once per (arm, cell); epoch-resumable
# =============================================================================

@torch.no_grad()
def smoothed_val_auroc(model, svdd, xval, yval, device, sigma, seed):
    """Cheap checkpoint-selection statistic: AUROC of the n_val_median-draw
    point median on the fixed validation subset."""
    smth = MedianSmoother(model, svdd, sigma, int(CFG["mc_chunk_images"]), bool(CFG["clamp_noise"]))
    med = smth.point_median(xval.to(device), int(CFG["n_val_median"]), seed).cpu().numpy()
    return clean_auc(yval, med)


def train_one(args, ds, cls, seed, device, train_sigma, thash):
    root = base_dir(args, ds, cls, seed, train_sigma); root.mkdir(parents=True, exist_ok=True)
    summary = root / "summary.json"; det = root / "detector_v63.pt"; prog = root / "progress.pt"
    tag = f"{ds} c{cls} s{seed} train_sigma={sig_tag(train_sigma)}"
    if summary.exists() and det.exists():
        old = read_json(summary) or {}
        if old.get("training_hash") != thash:
            raise RuntimeError(f"training hash mismatch {summary}; use a new --experiment-name")
        print(f"[resume base] {tag}"); return old
    noise_mode = float(train_sigma) > 0
    set_seed(seed); data = load_data(ds, cls, seed, args.data_root); loaders = make_loaders(data, seed)
    ytrain = data["ytr"][torch.from_numpy(data["train_idx"])].to(device)
    xval_sub, yval_sub, _ = fixed_split_subset(data, "val", int(CFG["val_cert_per_side"]), 1_000_000 + int(seed))
    model = build_model(data["in_ch"], device); set_seed(seed)
    opt = torch.optim.Adam(model.trainable_parameter_groups(), weight_decay=float(CFG["weight_decay"]))
    svdd = build_solver(device, "auto_once")
    best_key = (-float("inf"), -1); best_state = None; best_epoch = -1; best_gamma = None; best_metrics = None
    history = []; start = 1
    if prog.exists():
        b = torch_load_cpu(prog)
        if b.get("training_hash") != thash:
            raise RuntimeError(f"training hash mismatch {prog}; use a new --experiment-name")
        model.load_state_dict(b["model_state"]); opt.load_state_dict(b["optimizer_state"]); move_opt(opt, device)
        svdd = dlm.LargeMarginLpSVDD_FW.load_from_state(b["svdd_state"], device=str(device)); restore_rng(b["rng"], loaders)
        best_key = tuple(b["best_key"]); best_state = b["best_state"]; best_epoch = int(b["best_epoch"])
        best_gamma = b["best_gamma"]; best_metrics = b["best_metrics"]; history = b["history"]; start = int(b["epoch"]) + 1
        print(f"[resume training] {tag} epoch {start}")
    for ep in range(start, int(CFG["epochs"]) + 1):
        t0 = time.time()
        # alpha-step: boundary on (noisy) features, one fixed draw per epoch
        Z = extract_features(model, loaders["train_fixed"], device, train_sigma,
                             stable_seed("alpha_noise", ds, cls, seed, sig_tag(train_sigma), ep))
        svdd.update_beta_fw(Z, ytrain, d_factor=AUTO_ETA, reset_beta=(ep == 1))
        if bool(svdd.fenchel_slack_fix):
            raise RuntimeError("fenchel_slack_fix=True is not allowed in this protocol")
        bN = fval(svdd.r2_) - fval(svdd.rho2_); bA = fval(svdd.r2_) + fval(svdd.rho2_)
        # omega-step: CNN update on noisy inputs (global torch RNG, captured for resume)
        model.train(); losses = []
        for xb, yb in loaders["train_shuffle"]:
            xb = add_noise(xb.to(device), train_sigma); yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            f = svdd.decision_function_torch(model(xb)).float(); loss = clean_margin_loss(f, yb, bN, bA); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(CFG["grad_clip"]))
            opt.step(); losses.append(float(loss.detach()))
        va = None; va_clean = None; geom_now = None
        if ep % int(CFG["eval_every"]) == 0 or ep == int(CFG["epochs"]):
            Zs = extract_features(model, loaders["train_fixed"], device, train_sigma,
                                  stable_seed("alpha_noise_sync", ds, cls, seed, sig_tag(train_sigma), ep))
            svdd.update_beta_fw(Zs, ytrain, d_factor=AUTO_ETA, reset_beta=False)
            fv, yv = score_loader(model, svdd, loaders["val"], device); va_clean = clean_auc(yv, fv)
            if noise_mode:
                va = smoothed_val_auroc(model, svdd, xval_sub, yval_sub, device, train_sigma,
                                        stable_seed("val_median", ds, cls, seed, sig_tag(train_sigma), ep))
            else:
                va = va_clean
            geom_now = geometry_diagnostics(svdd)
            key = (float(va), 1 if geom_now["positive_radius_geometry"] else 0)
            if key > best_key:
                best_key = key; best_epoch = ep; best_gamma = float(svdd.gamma_used_)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"val_selection_auroc": va, "val_clean_auroc": va_clean,
                                "geometry_valid": bool(geom_now["positive_radius_geometry"]),
                                "r2_raw": geom_now["r2_raw"], "fw_gap": geom_now["fw_gap"]}
        row = {"epoch": ep, "loss": mean(losses), "gamma": fval(svdd.gamma_used_), "fw_gap": fval(svdd.fw_gap_last_),
               "r2_raw": fval(svdd.r2_raw_), "rho2_raw": fval(svdd.rho2_raw_), "bN": bN, "bA": bA,
               "val_selection_auroc": va, "val_clean_auroc": va_clean, "runtime_sec": time.time() - t0}
        history.append(row)
        print(f"ep {ep:03d}/{CFG['epochs']} {tag} loss={row['loss']:.4f} r2={row['r2_raw']:+.4f} "
              f"val={va if va is not None else float('nan'):.4f} best@{best_epoch} ({row['runtime_sec']:.0f}s)")
        atomic_torch_save({"training_hash": thash, "epoch": ep,
                           "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                           "optimizer_state": opt.state_dict(), "svdd_state": svdd.state_dict_svdd(),
                           "best_key": best_key, "best_state": best_state, "best_epoch": best_epoch,
                           "best_gamma": best_gamma, "best_metrics": best_metrics, "history": history,
                           "rng": capture_rng(loaders)}, prog)
    if best_state is None:
        raise RuntimeError("no checkpoint selected")
    # final converged boundary on a fixed (noisy) draw at the frozen gamma
    model.load_state_dict(best_state); model.eval()
    Z = extract_features(model, loaders["train_fixed"], device, train_sigma,
                         stable_seed("final_alpha", ds, cls, seed, sig_tag(train_sigma)))
    final = build_solver(device, float(best_gamma)); final.update_beta_fw(Z, ytrain, reset_beta=True)
    geom = strict_final_refit(final, Z, ytrain); tau, tsrc = deployment_threshold(final, geom)
    ft, yt = score_loader(model, final, loaders["test"], device); auc = clean_auc(yt, ft)
    bacc = float(balanced_accuracy_score(yt.numpy(), torch.where(ft <= tau, 1, -1).numpy()))
    meta = {"training_hash": thash, "dataset": ds, "normal_class": cls, "seed": seed, "p": 2.0, "nu": 10.0,
            "auto_eta": AUTO_ETA, "train_sigma": float(train_sigma), "train_mode": str(CFG["train_mode"]),
            "gamma_resolved": float(final.gamma_used_), "tau": tau, "tau_source": tsrc, "final_geometry": geom,
            "best_epoch": best_epoch, "best_metrics": best_metrics}
    save_detector(model, final, det, meta)
    out = {"complete": True, "training_hash": thash, "dataset": ds, "class": cls, "seed": seed,
           "method": base_method_name(train_sigma), "backbone": "resnet50", "train_sigma": float(train_sigma),
           "train_mode": str(CFG["train_mode"]), "p": 2.0, "nu": 10.0, "gamma": float(final.gamma_used_),
           "tau": tau, "tau_source": tsrc, "base_test_auroc_clean_input": auc, "base_test_bacc_clean_input": bacc,
           "best_epoch": best_epoch, "best_val_selection_auroc": best_metrics["val_selection_auroc"],
           "best_val_clean_auroc": best_metrics["val_clean_auroc"],
           **{k: v for k, v in geom.items() if k != "rounds"}, "detector_path": str(det.resolve())}
    atomic_json(history, root / "history.json"); atomic_json(out, summary)
    try:
        prog.unlink()
    except OSError:
        pass
    del model, final, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out

# =============================================================================
# Post-hoc sigma evaluation -- batch-resumable MC cache
# =============================================================================

@torch.no_grad()
def sorted_scores_cached(smth, x, n, seed, batch, cache: Path, tag: str):
    """Per-batch sorted MC score matrix; each batch is stored as float64 .npy
    under `cache` so an interrupted cell resumes at batch granularity."""
    parts = []
    for s in range(0, len(x), batch):
        p = cache / f"{tag}_b{s:05d}.npy"
        if p.exists():
            a = np.load(p)
            if a.shape == (min(batch, len(x) - s), int(n)):
                parts.append(a); continue
        a = smth.sample_sorted_scores(x[s:s + batch], n, seed + s).cpu().numpy()
        atomic_npy_save(a, p); parts.append(a)
    return np.concatenate(parts, 0)


@torch.no_grad()
def smoothed_loader_cached(smth, loader, n, seed, cache: Path):
    p = cache / "full_median.npz"
    if p.exists():
        z = np.load(p)
        return z["med"], z["y"]
    med = []; ys = []; off = 0
    for xb, yb in loader:
        s = smth.sample_sorted_scores(xb.to(smth.device), n, seed + off).cpu().numpy()
        med.append(point_median(s)); ys.append(yb.numpy()); off += len(xb)
    med = np.concatenate(med); ys = np.concatenate(ys)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, med=med, y=ys); _replace(tmp, p)
    return med, ys


def evaluate_sigma(args, sigma, ds, cls, seed, device, thash, shash):
    path = eval_path(args, sigma, ds, cls, seed); path.parent.mkdir(parents=True, exist_ok=True)
    tag = f"sigma={sig_tag(sigma)} {ds} c{cls}s{seed}"
    if path.exists():
        r = read_json(path) or {}
        if r.get("smoothing_hash") != shash:
            raise RuntimeError(f"smoothing hash mismatch {path}; use a new --experiment-name")
        print(f"[resume eval] {tag}"); return r
    tsig = train_sigma_for(args, sigma)
    det = base_dir(args, ds, cls, seed, tsig) / "detector_v63.pt"
    if not det.exists():
        raise FileNotFoundError(f"missing base detector for {tag}: {det} (run --phase train first)")
    model, svdd, meta = load_detector(det, device); svdd.synchronize_exact_state()
    geom = geometry_diagnostics(svdd); tau, tsrc = deployment_threshold(svdd, geom)
    data = load_data(ds, cls, seed, args.data_root); loaders = make_loaders(data, seed)
    smth = MedianSmoother(model, svdd, sigma, CFG["mc_chunk_images"], CFG["clamp_noise"]); t0 = time.time()
    cache = eval_cache_dir(args, sigma, ds, cls, seed)
    ft, yt = score_loader(model, svdd, loaders["test"], device); base_auc = clean_auc(yt, ft)
    base_bacc = float(balanced_accuracy_score(yt.numpy(), torch.where(ft <= tau, 1, -1).numpy()))
    med, yfull = smoothed_loader_cached(smth, loaders["test"], int(CFG["n_full_median"]),
                                        stable_seed("full", sigma, ds, cls, seed), cache)
    sauc = clean_auc(yfull, med); sbacc = float(balanced_accuracy_score(yfull, np.where(med <= tau, 1, -1)))
    x, y, _ = fixed_split_subset(data, "test", int(CFG["test_cert_per_side"]), 2_000_000 + 1000 * seed + cls)
    S = sorted_scores_cached(smth, x.to(device), int(CFG["n_cert"]), stable_seed("cert", sigma, ds, cls, seed),
                             int(CFG["batch_eval"]), cache, "cert")
    cm = curve_metrics(S, y.numpy(), tau, sigma, float(CFG["alpha_curve"]), CFG["eval_eps"])
    cr = cp_radius_from_sorted(S, tau, sigma, float(CFG["alpha_radius"]))
    rmax = sampling_rmax(int(CFG["n_cert"]), sigma, float(CFG["alpha_radius"]))
    out = {"complete": True, "training_hash": thash, "smoothing_hash": shash, "runner_version": RUNNER_VERSION,
           "dataset": ds, "class": cls, "seed": seed, "method": METHOD,
           "backbone": f"resnet50_median_sigma_{sig_tag(sigma)}", "sigma": float(sigma), "train_sigma": tsig,
           "train_mode": str(CFG["train_mode"]), "gamma": float(svdd.gamma_used_), "tau": tau, "tau_source": tsrc,
           "deploy_fallback": tsrc != "dlm_r2",
           "test_auroc": sauc, "test_bacc_deployed": sbacc,
           "base_test_auroc": base_auc, "base_test_bacc_deployed": base_bacc,
           "radius_median_pooled": float(np.median(cr["radius"])), "radius_mean_pooled": float(np.mean(cr["radius"])),
           "radius_abstain_frac": float(cr["abstain"].mean()), "r_max_sampling": rmax,
           "frac_at_r_max": float(np.mean(cr["radius"] >= rmax - 1e-9)),
           "n_cert": int(CFG["n_cert"]), "eval_runtime_sec": time.time() - t0,
           **{k: v for k, v in geom.items() if k != "rounds"}, **cm}
    atomic_json(out, path)
    shutil.rmtree(cache, ignore_errors=True)  # transient MC cache no longer needed
    print(f"[eval] {tag} base={base_auc:.4f} sAUC={sauc:.4f} c0={cm['cauc_0']:.4f} c8={cm['cauc_8']:.4f} "
          f"c72={cm['cauc_72']:.4f} area={cm['cauc_area_0_72']:.4f} ({out['eval_runtime_sec']:.0f}s)")
    del model, svdd, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out

# =============================================================================
# Median-targeted attacks for tightness
# =============================================================================

def _bshape(t, x):
    return t.view(-1, *([1] * (x.ndim - 1)))


def project_l2(delta, eps):
    f = delta.flatten(1); n = f.norm(dim=1, keepdim=True).clamp_min(1e-12)
    e = eps.to(delta.device, delta.dtype).view(-1, 1)
    return (f * torch.clamp(e / n, max=1)).view_as(delta)


def cosine_interp(a, b, t, T):
    if T <= 1:
        return b
    c = .5 * (1 + math.cos(math.pi * t / (T - 1))); return b + (a - b) * c


def approx_flip(smth, xadv, clean_normal, tau, seed):
    med = smth.point_median(xadv, int(CFG["n_search_decision"]), seed)
    return (clean_normal & (med > tau)) | ((~clean_normal) & (med <= tau)), med


def final_confirm(smth, xadv, clean_normal, tau, seed, alpha_candidate):
    S = smth.sample_sorted_scores(xadv, int(CFG["n_confirm"]), seed).cpu().numpy()
    lo, hi, _, _ = score_intervals(S, smth.sigma, 0.0, float(alpha_candidate)); cn = clean_normal.cpu().numpy()
    flip = (cn & (lo > tau)) | ((~cn) & (hi <= tau)); med = point_median(S)
    return torch.from_numpy(flip).to(xadv.device), torch.from_numpy(med).to(xadv.device, dtype=torch.float64)


def eot_pgd(smth, x, eps_vec, clean_normal, tau, steps, restarts, seed, warm=None):
    device = x.device; eps_vec = eps_vec.to(device, dtype=x.dtype); ev = _bshape(eps_vec, x)
    sign = torch.where(clean_normal, 1., -1.).to(device); set_seed(seed)
    best_obj = torch.full((len(x),), -float("inf"), device=device); best_adv = x.clone()
    for r in range(restarts):
        if r == 0 and warm is not None:
            delta = project_l2(warm - x, eps_vec); delta = ((x + delta).clamp(0, 1) - x).detach()
        elif r == 0:
            delta = torch.zeros_like(x)
        else:
            d = torch.randn_like(x); f = d.flatten(1); f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
            rad = torch.rand(len(x), 1, device=device).pow(1 / f.shape[1])
            delta = (f * rad * eps_vec.view(-1, 1)).view_as(x); delta = ((x + delta).clamp(0, 1) - x).detach()
        for _ in range(steps):
            delta = delta.detach().requires_grad_(True)
            stat = smth.eot_stat(x + delta, int(CFG["eot_draws"]), "quantile"); obj = (stat * sign).sum()
            (g,) = torch.autograd.grad(obj, delta); gf = g.flatten(1); gf = gf / gf.norm(dim=1, keepdim=True).clamp_min(1e-12)
            with torch.no_grad():
                delta += float(CFG["pgd_step_frac"]) * ev * gf.view_as(delta)
                delta = project_l2(delta, eps_vec); delta = ((x + delta).clamp(0, 1) - x)
        with torch.no_grad():
            cand = (x + delta).clamp(0, 1); obj = smth.eot_stat(cand, int(CFG["eot_draws"]), "quantile") * sign
            better = obj > best_obj; best_obj = torch.where(better, obj, best_obj)
            best_adv = torch.where(_bshape(better, x), cand, best_adv)
    return best_adv


def refine_approx(smth, x, adv, success, clean_normal, tau, seed):
    lo = torch.zeros(len(x), device=x.device, dtype=torch.float64); hi = torch.ones_like(lo); d = adv - x
    for rr in range(int(CFG["direction_refine_rounds"])):
        mid = .5 * (lo + hi); xm = (x + _bshape(mid.to(x.dtype), x) * d).clamp(0, 1)
        fl, _ = approx_flip(smth, xm, clean_normal, tau, seed + rr)
        hi = torch.where(success & fl, mid, hi); lo = torch.where(success & (~fl), mid, lo)
    return (x + _bshape(hi.to(x.dtype), x) * d).clamp(0, 1)


def pgd_min_search(smth, x, rcert, clean_normal, tau, seed):
    n = len(x); device = x.device
    found = torch.zeros(n, dtype=torch.bool, device=device)
    best = torch.full((n,), float("inf"), dtype=torch.float64, device=device); badv = x.clone()
    low = rcert.clone(); finite_r = torch.isfinite(rcert)
    # soundness stress candidate at 0.98 R_cert; statistical confirmation happens later
    inside = torch.where(finite_r, float(CFG["inside_cert_fraction"]) * rcert, torch.zeros_like(rcert))
    adv = eot_pgd(smth, x, inside, clean_normal, tau, int(CFG["pgd_steps"]), int(CFG["pgd_restarts"]), seed + 1)
    fl, _ = approx_flip(smth, adv, clean_normal, tau, seed + 2); norm = (adv - x).flatten(1).norm(dim=1).double()
    better = fl & (norm < best); found |= fl; best = torch.where(better, norm, best)
    badv = torch.where(_bshape(better, x), adv, badv)
    probe = torch.maximum(torch.full_like(rcert, float(CFG["min_start_eps"])),
                          float(CFG["start_multiplier_over_cert"]) * torch.where(finite_r, rcert, torch.zeros_like(rcert)))
    probe = probe.clamp_max(float(CFG["search_max_eps"]))
    for rr in range(int(CFG["max_bracket_rounds"])):
        idx = torch.nonzero(~found, as_tuple=False).flatten()
        if not len(idx):
            break
        adv = eot_pgd(smth, x[idx], probe[idx], clean_normal[idx], tau, int(CFG["pgd_steps"]), int(CFG["pgd_restarts"]), seed + 100 + rr)
        fl, _ = approx_flip(smth, adv, clean_normal[idx], tau, seed + 200 + rr); norm = (adv - x[idx]).flatten(1).norm(dim=1).double()
        full = torch.zeros_like(found); full[idx] = fl; bn = torch.full_like(best, float("inf")); bn[idx] = norm
        ba = x.clone(); ba[idx] = adv; better = full & (bn < best); found |= full
        best = torch.where(better, bn, best); badv = torch.where(_bshape(better, x), ba, badv); failed = ~fl
        if bool(failed.any()):
            fi = idx[failed]; low[fi] = torch.maximum(low[fi], probe[fi])
            probe[fi] = torch.minimum(probe[fi] * float(CFG["bracket_growth"]), torch.full_like(probe[fi], float(CFG["search_max_eps"])))
    for rr in range(int(CFG["binary_rounds"])):
        idx = torch.nonzero(found, as_tuple=False).flatten()
        if not len(idx):
            break
        hi = best[idx]; lo = low[idx]; lo = torch.minimum(lo, .999 * hi); mid = .5 * (lo + hi)
        adv = eot_pgd(smth, x[idx], mid, clean_normal[idx], tau, int(CFG["pgd_steps"]), int(CFG["pgd_restarts"]), seed + 500 + rr, warm=badv[idx])
        fl, _ = approx_flip(smth, adv, clean_normal[idx], tau, seed + 600 + rr); norm = (adv - x[idx]).flatten(1).norm(dim=1).double()
        for j, ii in enumerate(idx.tolist()):
            if bool(fl[j]):
                if norm[j] < best[ii]:
                    best[ii] = norm[j]; badv[ii] = adv[j]
            else:
                low[ii] = mid[j]
    badv = refine_approx(smth, x, badv, found, clean_normal, tau, seed + 800)
    approx_norm = (badv - x).flatten(1).norm(dim=1).double()
    return {"approx_found": found, "candidate": badv, "approx_norm": approx_norm, "inside_eps": inside}


def fmn_min_search(smth, x, clean_normal, tau, seed):
    n = len(x); device = x.device; sign = torch.where(clean_normal, 1., -1.).float().to(device)
    bestf = torch.zeros(n, dtype=torch.bool, device=device)
    bestn = torch.full((n,), float("inf"), dtype=torch.float64, device=device); badv = x.clone()
    for ri, (g0, a0) in enumerate(CFG["fmn_runs"]):
        set_seed(seed + 10000 * ri); delta = torch.zeros_like(x); eps = torch.zeros(n, dtype=torch.float64, device=device)
        found = torch.zeros_like(bestf); bn = torch.full_like(bestn, float("inf")); ba = x.clone(); K = int(CFG["fmn_steps"])
        for t in range(K):
            delta = delta.detach().requires_grad_(True)
            score = smth.eot_stat(x + delta, int(CFG["eot_draws"]), "quantile"); margin = sign * (score - float(tau))
            (gm,) = torch.autograd.grad(margin.sum(), delta); gf = gm.flatten(1)
            gn = gf.norm(dim=1).clamp_min(1e-12).double(); gu = gf / gf.norm(dim=1, keepdim=True).clamp_min(1e-12)
            with torch.no_grad():
                flip = (clean_normal & (score.double() > tau)) | ((~clean_normal) & (score.double() <= tau))
                nn_ = delta.flatten(1).norm(dim=1).double(); better = flip & ((~found) | (nn_ < bn)); found |= flip
                bn = torch.where(better, nn_, bn); ba = torch.where(_bshape(better, x), (x + delta).clamp(0, 1), ba)
                gamma = cosine_interp(g0, float(CFG["fmn_gamma_end"]), t, K); alpha = cosine_interp(a0, float(CFG["fmn_alpha_end"]), t, K)
                Lpos = (-margin).detach().double().clamp_min(0); elinear = nn_ + Lpos / gn; eexp = eps * (1 + gamma)
                enon = torch.where(~found, elinear, eexp); eadv = torch.minimum(eps * (1 - gamma), bn)
                eps = torch.where(~flip, enon, eadv).clamp(min=float(CFG["fmn_min_eps"]), max=float(CFG["search_max_eps"]))
                delta = delta.detach() + float(alpha) * gu.view_as(delta); delta = project_l2(delta, eps.float())
                delta = ((x + delta).clamp(0, 1) - x).detach()
        fl, _ = approx_flip(smth, ba, clean_normal, tau, seed + 20000 + ri)
        ba = refine_approx(smth, x, ba, fl, clean_normal, tau, seed + 21000 + ri)
        nn_ = (ba - x).flatten(1).norm(dim=1).double(); better = fl & ((~bestf) | (nn_ < bestn)); bestf |= fl
        bestn = torch.where(better, nn_, bestn); badv = torch.where(_bshape(better, x), ba, badv)
    return {"approx_found": bestf, "candidate": badv, "approx_norm": bestn}


def _load_state(p: Path, device):
    d = torch_load_cpu(p)
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


def _save_state(p: Path, d: dict):
    atomic_torch_save({k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}, p)


def run_tightness(args, sigma, ds, cls, seed, device, thash, shash):
    samples, state = tight_paths(args, sigma, ds, cls, seed)
    samples.parent.mkdir(parents=True, exist_ok=True); state.mkdir(parents=True, exist_ok=True)
    tag = f"sigma={sig_tag(sigma)} {ds} c{cls}s{seed}"
    existing = read_csv(samples)
    if existing and any(r.get("smoothing_hash") != shash for r in existing):
        raise RuntimeError(f"smoothing hash mismatch in {samples}; use a new --experiment-name")
    done = {int(r["test_index"]) for r in existing}
    tsig = train_sigma_for(args, sigma)
    det = base_dir(args, ds, cls, seed, tsig) / "detector_v63.pt"
    if not det.exists():
        raise FileNotFoundError(f"missing base detector for {tag}: {det}")
    model, svdd, _ = load_detector(det, device); svdd.synchronize_exact_state()
    geom = geometry_diagnostics(svdd); tau, tsrc = deployment_threshold(svdd, geom)
    if not geom["positive_radius_geometry"] and not args.include_fallback_tightness:
        atomic_json({"reason": "invalid primary geometry", "geometry": geom}, samples.parent / "skipped.json"); return existing
    data = load_data(ds, cls, seed, args.data_root)
    xall, yall, indices = fixed_split_subset(
        data, "test", int(CFG["tightness_per_side"]),
        2_700_000 + 10_000 * (1 if ds == "fashionmnist" else 2) + 1000 * seed + cls)
    smth = MedianSmoother(model, svdd, sigma, CFG["mc_chunk_images"], CFG["clamp_noise"])
    bs = int(CFG["tightness_batch"]); alpha_cand = float(CFG["alpha_confirm"]) / 2
    rmax = sampling_rmax(int(CFG["n_cert"]), sigma, float(CFG["alpha_radius"]))
    for b0 in range(0, len(xall), bs):
        b1 = min(len(xall), b0 + bs); idx_np = indices[b0:b1]
        if all(int(i) in done for i in idx_np):
            print(f"[tight resume] {tag} b{b0}"); continue
        xb = xall[b0:b1].to(device); yb = yall[b0:b1].to(device)
        S = smth.sample_sorted_scores(xb, int(CFG["n_cert"]), stable_seed("radius", sigma, ds, cls, seed, b0)).cpu().numpy()
        cert = cp_radius_from_sorted(S, tau, sigma, float(CFG["alpha_radius"]))
        rcert = torch.from_numpy(cert["radius"]).to(device, dtype=torch.float64)
        clean_normal = torch.from_numpy(cert["decision"] == 1).to(device)
        pp = state / f"pgd_b{b0:04d}.pt"
        if pp.exists():
            pgd = _load_state(pp, device)
        else:
            pgd = pgd_min_search(smth, xb, rcert, clean_normal, tau, stable_seed("pgd", sigma, ds, cls, seed, b0)); _save_state(pp, pgd)
        fp = state / f"fmn_b{b0:04d}.pt"
        if fp.exists():
            fmn = _load_state(fp, device)
        else:
            fmn = fmn_min_search(smth, xb, clean_normal, tau, stable_seed("fmn", sigma, ds, cls, seed, b0)); _save_state(fp, fmn)
        # exactly one independent statistical confirmation per final candidate
        pgd_conf, pgd_med = final_confirm(smth, pgd["candidate"], clean_normal, tau, stable_seed("confirm_pgd", sigma, ds, cls, seed, b0), alpha_cand)
        fmn_conf, fmn_med = final_confirm(smth, fmn["candidate"], clean_normal, tau, stable_seed("confirm_fmn", sigma, ds, cls, seed, b0), alpha_cand)
        pgdn = (pgd["candidate"] - xb).flatten(1).norm(dim=1).double(); fmnn = (fmn["candidate"] - xb).flatten(1).norm(dim=1).double()
        pgd_conf &= pgd["approx_found"]; fmn_conf &= fmn["approx_found"]
        found = pgd_conf | fmn_conf; choose_fmn = fmn_conf & ((~pgd_conf) | (fmnn < pgdn))
        rflip = torch.where(choose_fmn, fmnn, pgdn); rflip = torch.where(found, rflip, torch.full_like(rflip, float("nan")))
        med_adv = torch.where(choose_fmn, fmn_med, pgd_med); med_clean = torch.from_numpy(cert["median"]).to(device, dtype=torch.float64)
        new = []
        for i, ti in enumerate(idx_np):
            if int(ti) in done:
                continue
            fc = bool(found[i]); rf = float(rflip[i]) if fc else float("nan"); rc = float(rcert[i]); viol = fc and rf < rc - 1e-8
            allowance = shift = qsm = float("nan")
            if fc:
                lo, hi, _, _ = score_intervals(S[i:i + 1], sigma, rf, float(CFG["alpha_radius"]))
                shift = abs(float(med_adv[i]) - float(med_clean[i]))
                allowance = float(hi[0] - med_clean[i]) if bool(clean_normal[i]) else float(med_clean[i] - lo[0])
                qsm = shift / allowance if finite(allowance) and allowance > 0 else float("nan")
            row = {"smoothing_hash": shash, "training_hash": thash, "dataset": ds, "class": cls, "seed": seed,
                   "sigma": sigma, "train_sigma": tsig, "train_mode": str(CFG["train_mode"]),
                   "backbone": f"resnet50_median_sigma_{sig_tag(sigma)}", "test_index": int(ti), "y_pm1": int(yb[i]),
                   "tau": tau, "tau_source": tsrc, "clean_median": float(med_clean[i]),
                   "clean_decision": "normal" if bool(clean_normal[i]) else "anomalous",
                   "clean_correct": bool((1 if bool(clean_normal[i].item()) else -1) == int(yb[i].item())),
                   "radius_abstain": bool(cert["abstain"][i]), "R_cert_final": rc, "R_max_sampling": rmax,
                   "at_R_max": rc >= rmax - 1e-9,
                   "flip_found_pgd": bool(pgd_conf[i]), "R_flip_PGD": float(pgdn[i]) if pgd_conf[i] else float("nan"),
                   "flip_found_fmn": bool(fmn_conf[i]), "R_flip_FMN": float(fmnn[i]) if fmn_conf[i] else float("nan"),
                   "flip_found_combined": fc, "R_flip_combined": rf,
                   "combined_attack_winner": ("fmn" if fc and choose_fmn[i] else ("pgd" if fc else "none")),
                   "R_cert_over_R_flip_combined": safe_ratio(rc, rf), "certificate_violation": viol,
                   "alpha_radius": float(CFG["alpha_radius"]), "alpha_confirm_family": float(CFG["alpha_confirm"]),
                   "prob_failure_union_bound": float(CFG["alpha_radius"]) + float(CFG["alpha_confirm"]),
                   "median_at_flip": float(med_adv[i]) if fc else float("nan"), "median_shift_at_flip": shift,
                   "cert_half_allowance_at_Rflip": allowance, "q_smooth_at_flip": qsm}
            new.append(row); done.add(int(ti))
        existing.extend(new); existing.sort(key=lambda r: int(r["test_index"])); write_csv(existing, samples)
        print(f"[tight saved] {tag} b{b0}:{b1} rows={len(existing)}")
    del model, svdd, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return existing

# =============================================================================
# Reporting / comparisons
# =============================================================================

EVAL_KEYS = ("test_auroc", "base_test_auroc", "test_bacc_deployed", "cauc_0", "cauc_8", "cauc_16", "cauc_36", "cauc_72",
             "cauc_area_0_72", "cauc_area_0_72_pointanchor", "cbacc_8", "cbacc_16", "cbacc_36", "cbacc_72",
             "certfrac_8", "certfrac_16", "certfrac_36", "certfrac_72", "radius_median_pooled", "radius_abstain_frac",
             "frac_at_r_max", "eval_runtime_sec")


def collect_eval(args, sigmas):
    out = []
    for s in sigmas:
        for ds in args.datasets:
            for c in args.classes:
                for seed in args.seeds:
                    r = read_json(eval_path(args, s, ds, c, seed))
                    if r:
                        out.append(r)
    return out


def collect_tight(args, sigmas):
    out = []
    for s in sigmas:
        for ds in args.datasets:
            for c in args.classes:
                for seed in args.seeds:
                    p, _ = tight_paths(args, s, ds, c, seed); out.extend(read_csv(p))
    return out


def collect_base(args, sigmas):
    out = []
    for ts in sorted({train_sigma_for(args, s) for s in sigmas}):
        for ds in args.datasets:
            for c in args.classes:
                for seed in args.seeds:
                    r = read_json(base_dir(args, ds, c, seed, ts) / "summary.json")
                    if r:
                        out.append(r)
    return out


def summarize_eval(rows):
    b = defaultdict(list)
    for r in rows:
        b[(r["dataset"], float(r["sigma"]))].append(r)
    out = []
    for (ds, s), rr in sorted(b.items()):
        d = {"dataset": ds, "sigma": s, "train_sigma": fval(rr[0].get("train_sigma")), "train_mode": rr[0].get("train_mode"),
             "backbone": f"resnet50+median(sigma={s:g})", "n_runs": len(rr),
             "geometry_valid": sum(as_bool(r.get("positive_radius_geometry")) for r in rr),
             "fallback": sum(as_bool(r.get("deploy_fallback")) for r in rr),
             "upper_unresolved_72": sum(as_bool(r.get("upper_unresolved_72")) for r in rr)}
        for k in EVAL_KEYS:
            v = [fval(r.get(k)) for r in rr if finite(r.get(k))]
            d[k + "_mean"] = mean(v); d[k + "_std"] = std(v); d[k + "_median"] = median(v)
        out.append(d)
    return out


def summarize_tight(rows):
    b = defaultdict(list)
    for r in rows:
        b[(r["dataset"], float(r["sigma"]))].append(r)
    out = []
    for (ds, s), rr in sorted(b.items()):
        found = [r for r in rr if as_bool(r.get("flip_found_combined"))]; n = len(rr)
        v = sum(as_bool(r.get("certificate_violation")) for r in rr)
        p0 = min(1., float(CFG["alpha_radius"]) + float(CFG["alpha_confirm"]))
        pexc = float(scipy_binom.sf(v - 1, n, p0)) if HAVE_SCIPY and n else float("nan")
        tr = [fval(r.get("R_cert_over_R_flip_combined")) for r in found]
        out.append({"dataset": ds, "sigma": s, "n_samples": n, "n_models": len({(r["class"], r["seed"]) for r in rr}),
                    "flip_found": len(found), "R_cert_median": median(fval(r.get("R_cert_final")) for r in rr),
                    "R_flip_median": median(fval(r.get("R_flip_combined")) for r in found),
                    "T_R_median": median(tr), "T_R_q10": quantile(tr, .1), "T_R_q25": quantile(tr, .25),
                    "T_R_q75": quantile(tr, .75), "T_R_q90": quantile(tr, .9),
                    "q_smooth_median": median(fval(r.get("q_smooth_at_flip")) for r in found),
                    "at_R_max": sum(as_bool(r.get("at_R_max")) for r in rr),
                    "violations": v, "nominal_violation_prob_upper": p0, "expected_violations_upper": n * p0,
                    "violation_excess_binomial_p": pexc,
                    "pgd_confirmed": sum(as_bool(r.get("flip_found_pgd")) for r in rr),
                    "fmn_confirmed": sum(as_bool(r.get("flip_found_fmn")) for r in rr)})
    return out


def safe_wilcoxon(d):
    d = np.asarray(d, dtype=float); d = d[np.isfinite(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return float("nan"), 1.0
    if HAVE_SCIPY:
        q = wilcoxon(d, zero_method="wilcox", alternative="two-sided"); return float(q.statistic), float(q.pvalue)
    return float("nan"), float("nan")


def pair_sigma(rows, metrics):
    by = {(r["dataset"], int(r["class"]), int(r["seed"]), float(r["sigma"])): r for r in rows}; out = []
    sigs = sorted({float(r["sigma"]) for r in rows})
    for ds in sorted({r["dataset"] for r in rows}):
        for i in range(len(sigs)):
            for j in range(i + 1, len(sigs)):
                a, b = sigs[i], sigs[j]
                for m in metrics:
                    dif = []
                    for c in range(10):
                        for se in (0, 1, 2):
                            ra = by.get((ds, c, se, a)); rb = by.get((ds, c, se, b))
                            if ra and rb and finite(ra.get(m)) and finite(rb.get(m)):
                                dif.append(fval(rb[m]) - fval(ra[m]))
                    st, p = safe_wilcoxon(dif)
                    out.append({"dataset": ds, "sigma_a": a, "sigma_b": b, "metric": m, "n": len(dif),
                                "mean_diff_b_minus_a": mean(dif), "median_diff": median(dif),
                                "wins_b": sum(x > 0 for x in dif), "losses_b": sum(x < 0 for x in dif),
                                "wilcoxon_stat": st, "p_raw": p})
    return out


def load_external(path, backbones):
    if path is None:
        return []
    rr = read_csv(path)
    if rr and "backbone" in rr[0] and backbones:
        rr = [r for r in rr if str(r.get("backbone")) in backbones]
    return rr


def compare_external(ev, tg, ext_ev, ext_tg):
    oe = []; ot = []
    if ext_ev:
        idx = {(r["dataset"], int(r["class"]), int(r["seed"]), str(r.get("backbone"))): r for r in ext_ev}
        for s in sorted({float(r["sigma"]) for r in ev}):
            for ds in sorted({r["dataset"] for r in ev}):
                for bb in sorted({str(r.get("backbone")) for r in ext_ev}):
                    for m in ("test_auroc", "cauc_8", "cauc_16", "cauc_36", "cauc_72", "cauc_area_0_72"):
                        dif = []
                        for r in ev:
                            if r["dataset"] != ds or float(r["sigma"]) != s:
                                continue
                            e = idx.get((ds, int(r["class"]), int(r["seed"]), bb))
                            if e and finite(r.get(m)) and finite(e.get(m)):
                                dif.append(fval(r[m]) - fval(e[m]))
                        st, p = safe_wilcoxon(dif)
                        oe.append({"dataset": ds, "sigma": s, "comparator": bb, "metric": m, "n": len(dif),
                                   "mean_diff_smoothing_minus_comparator": mean(dif), "median_diff": median(dif),
                                   "wins_smoothing": sum(x > 0 for x in dif), "losses_smoothing": sum(x < 0 for x in dif), "p_raw": p})
    if ext_tg:
        idx = {(r["dataset"], int(r["class"]), int(r["seed"]), int(r["test_index"]), str(r.get("backbone"))): r for r in ext_tg}
        for s in sorted({float(r["sigma"]) for r in tg}):
            for ds in sorted({r["dataset"] for r in tg}):
                for bb in sorted({str(r.get("backbone")) for r in ext_tg}):
                    for m in ("R_cert_final", "R_flip_combined", "R_cert_over_R_flip_combined"):
                        dif = []
                        for r in tg:
                            if r["dataset"] != ds or float(r["sigma"]) != s:
                                continue
                            e = idx.get((ds, int(r["class"]), int(r["seed"]), int(r["test_index"]), bb))
                            if e and finite(r.get(m)) and finite(e.get(m)):
                                dif.append(fval(r[m]) - fval(e[m]))
                        st, p = safe_wilcoxon(dif)
                        ot.append({"dataset": ds, "sigma": s, "comparator": bb, "metric": m, "n": len(dif),
                                   "median_diff": median(dif), "wins_smoothing": sum(x > 0 for x in dif),
                                   "losses_smoothing": sum(x < 0 for x in dif), "p_raw": p})
    return oe, ot


def generate_reports(args, sigmas):
    rdir = args.out_root / "reports"; rdir.mkdir(parents=True, exist_ok=True)
    ev = collect_eval(args, sigmas); tg = collect_tight(args, sigmas); bs = collect_base(args, sigmas)
    es = summarize_eval(ev); ts = summarize_tight(tg)
    write_csv(bs, rdir / "base_models_per_run.csv")
    write_csv(ev, rdir / "smoothing_per_run.csv"); write_csv(es, rdir / "smoothing_summary.csv")
    write_csv(tg, rdir / "tightness_per_sample.csv"); write_csv(ts, rdir / "tightness_summary.csv")
    write_csv(pair_sigma(ev, ("test_auroc", "cauc_8", "cauc_16", "cauc_36", "cauc_72", "cauc_area_0_72")), rdir / "paired_sigma_tests.csv")
    ext_ev = load_external(args.compare_eval_csv, args.compare_backbones)
    ext_tg = load_external(args.compare_tightness_csv, args.compare_backbones)
    ce, ct = compare_external(ev, tg, ext_ev, ext_tg)
    write_csv(ce, rdir / "comparison_backbones_eval.csv"); write_csv(ct, rdir / "comparison_backbones_tightness.csv")
    L = []; add = L.append
    add("=" * 120); add(f"RESNET-50 + DLM-SVDD MEDIAN SMOOTHING  (train_mode={CFG['train_mode']})"); add("=" * 120)
    add(f"p=2 nu=10 eta=.25 | sigmas={list(sigmas)} | "
        + ("one noise-augmented base model PER SIGMA" if CFG['train_mode'] == 'noise' else "clean base model, post-hoc smoothing"))
    add(f"curve: n={CFG['n_cert']} alpha_family/input={CFG['alpha_curve']} across 0/8/16/36/72 | radius alpha={CFG['alpha_radius']} "
        f"| final-attack confirmation family alpha={CFG['alpha_confirm']}")
    add(f"noise convention: {'clamp[0,1]' if CFG['clamp_noise'] else 'unclipped Gaussian'} | attack surrogate: sample median/quantile EOT")
    add(""); add("DETECTION / CERTIFIED RANKING  (area anchored at certified cAUC@0; point-anchored value in CSV)")
    add(f"{'dataset':<14}{'sigma':>7}{'n':>5}{'geom':>8}{'baseAUC':>10}{'sAUC':>9}{'c0':>9}{'c8':>9}{'c16':>9}{'c36':>9}{'c72':>9}{'area':>9}{'medR':>9}{'@Rmax':>9}{'unres72':>9}")
    for r in es:
        add(f"{r['dataset']:<14}{r['sigma']:>7.3f}{r['n_runs']:>5}{str(r['geometry_valid'])+'/'+str(r['n_runs']):>8}"
            f"{r['base_test_auroc_mean']:>10.4f}{r['test_auroc_mean']:>9.4f}{r['cauc_0_mean']:>9.4f}{r['cauc_8_mean']:>9.4f}"
            f"{r['cauc_16_mean']:>9.4f}{r['cauc_36_mean']:>9.4f}{r['cauc_72_mean']:>9.4f}{r['cauc_area_0_72_mean']:>9.4f}"
            f"{r['radius_median_pooled_mean']:>9.4f}{r['frac_at_r_max_mean']:>9.3f}{r['upper_unresolved_72']:>9}")
    add(""); add("TIGHTNESS (probabilistic R_cert, min of independently confirmed PGD/FMN candidates)")
    add(f"{'dataset':<14}{'sigma':>7}{'n':>6}{'flips':>7}{'Rcert':>9}{'Rflip':>9}{'T_R':>9}{'q_sm':>9}{'@Rmax':>7}{'viol':>7}{'exp<=':>9}{'p_exc':>9}")
    for r in ts:
        add(f"{r['dataset']:<14}{r['sigma']:>7.3f}{r['n_samples']:>6}{r['flip_found']:>7}{r['R_cert_median']:>9.4f}{r['R_flip_median']:>9.4f}"
            f"{r['T_R_median']:>9.4f}{r['q_smooth_median']:>9.4f}{r['at_R_max']:>7}{r['violations']:>7}{r['expected_violations_upper']:>9.2f}{r['violation_excess_binomial_p']:>9.3g}")
    add(""); add("INTERPRETATION")
    if CFG["train_mode"] == "noise":
        add("- Each sigma arm has its own base ResNet50+DLM-SVDD trained with Gaussian input noise at that sigma (standard smoothing protocol).")
    else:
        add("- All sigma values share the SAME clean-trained detector (post-hoc smoothing).")
    add("- cAUC/cBAcc intervals are probabilistic: alpha_curve family-wise within each input across the complete predeclared curve.")
    add("- cauc_0 < clean AUROC by construction (finite-sample interval at eps=0); area is anchored at cauc_0 for comparability.")
    add("- Continuous R_cert is a separate pointwise probabilistic claim; R_max_sampling exposes MC saturation ('@Rmax', 'unres72').")
    add("- Search uses median-targeted EOT. Only the two final candidates are statistically confirmed; alpha_confirm is split between them.")
    add("- A confirmed flip inside R_cert is not automatically a bug: nominal per-sample failure probability is alpha_radius+alpha_confirm; investigate only excess violations.")
    add("- ResNet50 has no deterministic Lipschitz bound, so it cannot use the radius-integral loss; this baseline compares certification approaches, not encoders.")
    atomic_text("\n".join(L) + "\n", rdir / "REPORT.txt"); print("\n".join(L))

# =============================================================================
# Self-test
# =============================================================================

def self_test(device="cpu"):
    fails = []

    def ck(name, ok, detail=""):
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails.append(name)
    n = 1000; alpha = 1e-3; sigma = .25
    lo, hi, kl, kh = score_intervals(np.sort(np.random.default_rng(0).normal(size=(3, n)), axis=1), sigma, 8/255, alpha/5)
    ck("finite order ranks", kl >= 0 and kh <= n + 1, f"{kl},{kh}")
    S = np.sort(np.random.default_rng(1).normal(1, .2, size=(4, n)), axis=1)
    l1, h1, _, _ = score_intervals(S, sigma, 8/255, alpha); l2, h2, _, _ = score_intervals(S, sigma, 36/255, alpha)
    ck("intervals widen", bool(np.all(l2 <= l1) & np.all(h2 >= h1)))
    # order-statistic coverage check by simulation (median of N(0,1) is 0)
    rng = np.random.default_rng(2); miss = 0; T = 400
    for _ in range(T):
        s = np.sort(rng.normal(size=(1, 400)), axis=1); l, h, _, _ = score_intervals(s, sigma, 0.0, 0.05)
        miss += int(not (l[0] <= 0.0 <= h[0]))
    ck("eps=0 coverage ~>=95%", miss / T <= 0.08, f"miss={miss}/{T}")
    c = cp_radius_from_sorted(S, 1.0, sigma, alpha); ck("radius nonnegative", bool(np.all(c["radius"] >= 0)))
    ck("sampling rmax positive", sampling_rmax(n, sigma, alpha) > 0)
    y = np.array([1, 1, -1, -1]); cm = curve_metrics(S, y, 1.0, sigma, alpha, CFG["eval_eps"])
    ck("cauc_0 <= point AUROC", cm["cauc_0"] <= cm["strict_clean_auc_subset"] + 1e-12)
    ck("area anchored <= point-anchored", cm["cauc_area_0_72"] <= cm["cauc_area_0_72_pointanchor"] + 1e-12)
    x0 = torch.rand(4, 1, 8, 8); ck("add_noise sigma=0 identity", bool(torch.equal(add_noise(x0, 0.0), x0)))
    g = torch.Generator().manual_seed(1); x1 = add_noise(x0, 0.1, g)
    ck("add_noise perturbs", float((x1 - x0).abs().mean()) > 0.01)

    class ToyM(nn.Module):
        def __init__(self):
            super().__init__(); self.w = nn.Parameter(torch.ones(4))

        def forward(self, x):
            return x.flatten(1) * self.w

    class ToyS:
        def decision_function_torch(self, z):
            return (z.sum(1) ** 2).double()
    tm = ToyM().to(device); smth = MedianSmoother(tm, ToyS(), .1, 128, False)
    x = torch.rand(2, 1, 2, 2, device=device, requires_grad=True); q = smth.eot_stat(x, 9, "quantile").sum()
    (g,) = torch.autograd.grad(q, x); ck("quantile EOT differentiable", bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0)
    print("ALL PASS" if not fails else f"FAILURES {fails}"); return fails

# =============================================================================
# CLI
# =============================================================================

def apply_args(a):
    for key, attr in (("epochs", "epochs"), ("n_cert", "n_cert"), ("n_confirm", "n_confirm"), ("alpha_curve", "alpha_curve"),
                      ("alpha_radius", "alpha_radius"), ("alpha_confirm", "alpha_confirm"), ("eot_draws", "eot_draws"),
                      ("resnet_input_size", "resnet_input_size"), ("finetune", "finetune"),
                      ("tightness_per_side", "tightness_per_side"), ("tightness_batch", "tightness_batch"),
                      ("batch_train", "batch_train"), ("train_mode", "train_mode"), ("n_val_median", "n_val_median"),
                      ("n_full_median", "n_full_median"), ("mc_chunk_images", "mc_chunk_images")):
        v = getattr(a, attr, None)
        if v is not None:
            CFG[key] = v
    if a.no_pretrained:
        CFG["pretrained"] = False
    if a.clamp_noise:
        CFG["clamp_noise"] = True
    if a.smoke:
        CFG.update({"epochs": 2, "eval_every": 1, "n_cert": 50, "n_full_median": 12, "n_confirm": 50, "n_val_median": 4,
                    "test_cert_per_side": 20, "tightness_per_side": 3, "tightness_batch": 3, "n_search_decision": 12,
                    "eot_draws": 3, "pgd_steps": 4, "pgd_restarts": 1, "max_bracket_rounds": 3, "binary_rounds": 2,
                    "direction_refine_rounds": 2, "fmn_steps": 8, "fmn_runs": ((.05, 5.),), "final_refit_max_total": 8000,
                    "final_refit_chunk": 2000, "fw_iters_train": 60, "resnet_input_size": 64, "batch_train": 16,
                    "batch_eval": 64, "mc_chunk_images": 64, "val_cert_per_side": 20})


def build_parser():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--phase", choices=("all", "train", "eval", "tightness", "report"), default="all")
    p.add_argument("--sigmas", nargs="+", type=float, default=list(DEFAULT_SIGMAS))
    p.add_argument("--train-mode", choices=("noise", "posthoc"), default=None,
                   help="posthoc (default, reported in the paper): clean base model + post-hoc smoothing; noise: one noise-augmented base model per sigma")
    p.add_argument("--datasets", nargs="+", choices=("fashionmnist", "cifar10"), default=["fashionmnist", "cifar10"])
    p.add_argument("--classes", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # storage
    p.add_argument("--storage", choices=("local", "drive"), default="local",
                   help="drive: mount Google Drive (Colab) and write everything under MyDrive/<experiment-name>")
    p.add_argument("--experiment-name", default="smoothing", help="folder name of this experiment")
    p.add_argument("--out-root", type=Path, default=None, help="override the experiment folder location entirely")
    p.add_argument("--data-root", type=Path, default=None, help="dataset folder (default: /content/data in Colab, ./data otherwise)")
    p.add_argument("--module-dir", type=Path, default=None, help=f"folder containing {DLM_MODULE}.py")
    # knobs
    p.add_argument("--epochs", type=int); p.add_argument("--n-cert", type=int); p.add_argument("--n-confirm", type=int)
    p.add_argument("--n-val-median", type=int); p.add_argument("--n-full-median", type=int); p.add_argument("--mc-chunk-images", type=int)
    p.add_argument("--alpha-curve", type=float); p.add_argument("--alpha-radius", type=float); p.add_argument("--alpha-confirm", type=float)
    p.add_argument("--eot-draws", type=int); p.add_argument("--resnet-input-size", type=int)
    p.add_argument("--finetune", choices=("all", "layer4", "head")); p.add_argument("--batch-train", type=int)
    p.add_argument("--tightness-per-side", type=int); p.add_argument("--tightness-batch", type=int)
    p.add_argument("--no-pretrained", action="store_true"); p.add_argument("--clamp-noise", action="store_true")
    p.add_argument("--include-fallback-tightness", action="store_true")
    p.add_argument("--compare-eval-csv", type=Path); p.add_argument("--compare-tightness-csv", type=Path)
    p.add_argument("--compare-backbones", nargs="+", default=["bro", "lot"])
    p.add_argument("--self-test", action="store_true"); p.add_argument("--self-test-only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p


def parse_args(argv: Optional[Sequence[str]] = None):
    p = build_parser()
    if argv is None:
        argv = shlex.split(NOTEBOOK_ARGS) if in_notebook() else sys.argv[1:]
    a, unknown = p.parse_known_args(list(argv))
    if unknown:
        print(f"[warn] ignoring unknown arguments: {unknown}")
    # storage resolution
    if a.out_root is not None:
        a.out_root = a.out_root.expanduser().resolve()
    elif a.storage == "drive":
        a.out_root = mount_drive() / a.experiment_name
    else:
        a.out_root = (Path("runs") / a.experiment_name).resolve()
    if a.data_root is None:
        env = os.environ.get("DLM_DATA_ROOT")
        a.data_root = Path(env) if env else (Path("/content/data") if in_colab() else Path("./data"))
    a.data_root = a.data_root.expanduser().resolve()
    a.datasets = list(dict.fromkeys(a.datasets)); a.classes = sorted(set(a.classes)); a.seeds = sorted(set(a.seeds))
    a.sigmas = list(dict.fromkeys(float(s) for s in a.sigmas))
    if any(s <= 0 for s in a.sigmas):
        p.error("sigmas must be positive")
    if any(c < 0 or c > 9 for c in a.classes):
        p.error("classes 0..9")
    if a.smoke:
        a.out_root = a.out_root / "smoke"; a.datasets = a.datasets[:1]; a.classes = a.classes[:1]
        a.seeds = a.seeds[:1]; a.sigmas = a.sigmas[:1]
    return a


def main(argv: Optional[Sequence[str]] = None):
    a = parse_args(argv); apply_args(a); device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda requested but unavailable; using cpu"); device = torch.device("cpu")
    import_dlm([d for d in (a.module_dir, a.out_root) if d is not None])
    if a.self_test or a.self_test_only:
        if self_test(str(device)):
            raise SystemExit(1)
        if a.self_test_only:
            return
    a.out_root.mkdir(parents=True, exist_ok=True); a.data_root.mkdir(parents=True, exist_ok=True)
    arms = sorted({train_sigma_for(a, s) for s in a.sigmas})  # base-model arms
    th = {ts: protocol_hash(training_protocol(a, ts)) for ts in arms}
    sh = {s: protocol_hash(smoothing_protocol(a, s, th[train_sigma_for(a, s)])) for s in a.sigmas}
    man = {"runner_version": RUNNER_VERSION, "experiment_name": a.experiment_name, "storage": a.storage,
           "out_root": str(a.out_root), "train_mode": str(CFG["train_mode"]),
           "training_hashes": {base_method_name(ts): th[ts] for ts in arms},
           "training_protocols": {base_method_name(ts): training_protocol(a, ts) for ts in arms},
           "sigmas": a.sigmas, "smoothing_hashes": {sig_tag(s): sh[s] for s in a.sigmas}}
    mp = a.out_root / "campaign_manifest.json"
    old = read_json(mp) if mp.exists() else None
    if old:
        for k, v in man["training_hashes"].items():
            if k in old.get("training_hashes", {}) and old["training_hashes"][k] != v:
                raise RuntimeError(f"Training protocol changed for arm {k}. Use a new --experiment-name.")
        for k, v in man["smoothing_hashes"].items():
            if k in old.get("smoothing_hashes", {}) and old["smoothing_hashes"][k] != v:
                raise RuntimeError(f"Smoothing protocol changed for sigma {k}. Use a new --experiment-name.")
        old.setdefault("training_hashes", {}).update(man["training_hashes"])
        old.setdefault("training_protocols", {}).update(man["training_protocols"])
        old.setdefault("smoothing_hashes", {}).update(man["smoothing_hashes"])
        old["sigmas"] = sorted(set(float(x) for x in old.get("sigmas", [])) | set(a.sigmas)); atomic_json(old, mp)
    else:
        atomic_json(man, mp)
    print("=" * 100); print(f"MEDIAN SMOOTHING -- train_mode={CFG['train_mode']} | storage={a.storage}"); print("=" * 100)
    print("out", a.out_root); print("data", a.data_root, "| device", device, "| sigmas", a.sigmas)
    print("datasets", a.datasets, "classes", a.classes, "seeds", a.seeds)
    print("n_cert", CFG["n_cert"], "| curve alpha", CFG["alpha_curve"], "| radius alpha", CFG["alpha_radius"],
          "| confirm family alpha", CFG["alpha_confirm"])
    cells = [(ds, c, s) for ds in a.datasets for c in a.classes for s in a.seeds]
    if a.phase in ("all", "train"):
        total = len(cells) * len(arms); i = 0
        for ts in arms:
            for ds, c, se in cells:
                i += 1; print(f"\n[train {i}/{total}] arm={base_method_name(ts)}"); train_one(a, ds, c, se, device, ts, th[ts])
    if a.phase in ("all", "eval"):
        total = len(cells) * len(a.sigmas); i = 0
        for sig in a.sigmas:
            for ds, c, se in cells:
                i += 1; print(f"[eval {i}/{total}] sigma={sig:g} {ds} c{c}s{se}")
                evaluate_sigma(a, sig, ds, c, se, device, th[train_sigma_for(a, sig)], sh[sig])
    if a.phase in ("all", "tightness"):
        total = len(cells) * len(a.sigmas); i = 0
        for sig in a.sigmas:
            for ds, c, se in cells:
                i += 1; print(f"\n[tightness {i}/{total}] sigma={sig:g} {ds} c{c}s{se}")
                run_tightness(a, sig, ds, c, se, device, th[train_sigma_for(a, sig)], sh[sig])
    if a.phase in ("all", "report"):
        generate_reports(a, a.sigmas)


if __name__ == "__main__":
    main()
