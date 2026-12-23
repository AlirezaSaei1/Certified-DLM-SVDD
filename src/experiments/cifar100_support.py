#!/usr/bin/env python3
"""
cifar100_support.py: adds CIFAR-100 to the shared pipeline without editing
runner.py or exp_ocsdf.py.

Why a patch module
------------------
runner.py (`base`) restricts datasets in two places:

  1. `base.load_data` raises ValueError for anything but fashionmnist/cifar10;
  2. `base.parse_args` pins `choices=("fashionmnist","cifar10")` and rejects
     `--classes` outside 0..9.  `exp_ocsdf.parse_args` repeats both guards.

Only (1) is real logic.  (2) is command-line validation, and every phase
driver (`run_training_phase`, `run_eval_phase`, `run_tightness_phase`,
`generate_reports`) reads just eleven attributes from the namespace:

    classes  data_root  datasets  device  include_fallback_tightness
    out_root  phase  run_module_self_test  seeds  tightness_batch
    tightness_per_side

This module therefore replaces `load_data` and builds the namespace itself
via `make_args()`, bypassing `parse_args`.  Nothing in the solver, encoder,
certificate, or attack code is touched, and the Fashion-MNIST and CIFAR-10
results are unaffected.

Label granularity
-----------------
`label_mode="fine"`   100 fine classes   (500 train / 100 test per class)
`label_mode="coarse"` 20 superclasses   (2500 train / 500 test per class)

torchvision's CIFAR100 exposes only fine labels, so coarse mode reads
`coarse_labels` from the original pickles under `<data_root>/cifar-100-python/`.
The paper uses the 100 fine classes.

Preprocessing is identical to the CIFAR-10 branch: uint8 HWC ->
permute(0,3,1,2) -> float -> /255, in_ch=3, no normalisation.

Usage
-----
    import runner as base
    import exp_ocsdf as ocsdf
    import cifar100_support as c100

    c100.install(base, ocsdf_mod=ocsdf, label_mode="fine")

    args = c100.make_args(
        datasets=["cifar100"], classes=list(range(100)), seeds=[0, 1, 2],
        data_root=Path("./data"), out_root=Path("runs/cifar100"),
        device="cuda", phase="train",
    )
    base.run_training_phase(args, base.protocol_hash(args), torch.device("cuda"))

exp_cifar100.py does all of this for the CIFAR-100 experiments.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torchvision import datasets

__version__ = "1.0-cifar100-support"

# Dataset name -> number of one-class tasks.  Used by validation helpers and by
# the shard planner so it never has to hardcode 10.
DATASET_CLASS_COUNT: Dict[str, int] = {
    "fashionmnist": 10,
    "cifar10": 10,
    "cifar100": 100,     # rebound to 20 by install(label_mode="coarse")
}

_INSTALLED = False
_LABEL_MODE = "fine"
_ORIG_LOAD_DATA = None


# ---------------------------------------------------------------------------
# CIFAR-100 loading
# ---------------------------------------------------------------------------

def _coarse_targets(data_root: Path, train: bool) -> np.ndarray:
    """Read coarse_labels from the raw CIFAR-100 pickle.

    torchvision's CIFAR100 wrapper keeps only fine_labels, so superclass mode
    has to go to the archive directly.  We rely on torchvision having already
    downloaded and extracted it, so this is read-only and never a second
    download.
    """
    fname = "train" if train else "test"
    path = Path(data_root) / "cifar-100-python" / fname
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Coarse labels are read from the original "
            f"CIFAR-100 pickle; let torchvision download CIFAR-100 into "
            f"{data_root} first (label_mode='fine' does this automatically)."
        )
    with path.open("rb") as fh:
        entry = pickle.load(fh, encoding="latin1")
    if "coarse_labels" not in entry:
        raise KeyError(f"no coarse_labels in {path}")
    return np.asarray(entry["coarse_labels"], dtype=np.int64)


def _load_cifar100(data_root: Path, label_mode: str):
    """Return (xtr, xte, ytr_cls, yte_cls) matching the cifar10 branch exactly."""
    tr = datasets.CIFAR100(root=str(data_root), train=True, download=True)
    te = datasets.CIFAR100(root=str(data_root), train=False, download=True)

    def _to_x(raw) -> torch.Tensor:
        return (
            torch.from_numpy(np.asarray(raw).copy())
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
            .contiguous()
        )

    xtr = _to_x(tr.data)
    xte = _to_x(te.data)

    if label_mode == "fine":
        ytr_cls = np.asarray(tr.targets, dtype=np.int64)
        yte_cls = np.asarray(te.targets, dtype=np.int64)
    elif label_mode == "coarse":
        ytr_cls = _coarse_targets(Path(data_root), train=True)
        yte_cls = _coarse_targets(Path(data_root), train=False)
        if len(ytr_cls) != len(xtr) or len(yte_cls) != len(xte):
            raise RuntimeError("coarse label count does not match image count")
    else:
        raise ValueError(f"label_mode must be 'fine' or 'coarse', got {label_mode!r}")

    return xtr, xte, ytr_cls, yte_cls


def _make_patched_load_data(base_mod, label_mode: str):
    """Build a load_data that adds cifar100 and delegates everything else."""
    orig = base_mod.load_data

    def load_data(dataset: str, normal_class: int, seed: int, data_root) -> dict:
        name = str(dataset).lower()
        if name != "cifar100":
            return orig(dataset, normal_class, seed, data_root)

        n_cls = DATASET_CLASS_COUNT["cifar100"]
        if not (0 <= int(normal_class) < n_cls):
            raise ValueError(
                f"cifar100 ({label_mode}) normal_class must be in "
                f"0..{n_cls - 1}, got {normal_class}"
            )

        xtr, xte, ytr_cls, yte_cls = _load_cifar100(Path(data_root), label_mode)

        # Reuse the shared split logic: stratified val split, then the
        # neg_to_pos_ratio anomaly subsample, seeded identically.
        ytr, yte, train_idx, val_idx = base_mod._split_one_class(
            ytr_cls, yte_cls, int(normal_class), int(seed)
        )
        return {
            "dataset": "cifar100",
            "in_ch": 3,
            "xtr": xtr,
            "ytr": torch.tensor(ytr, dtype=torch.long),
            "train_idx": train_idx,
            "val_idx": val_idx,
            "xte": xte,
            "yte": torch.tensor(yte, dtype=torch.long),
        }

    load_data.__doc__ = (
        f"{orig.__doc__ or ''}\n\nPatched by cifar100_support "
        f"(label_mode={label_mode!r})."
    )
    return load_data


# ---------------------------------------------------------------------------
# OCSDF hyperparameters
# ---------------------------------------------------------------------------

def _install_ocsdf_cfg(ocsdf_mod) -> None:
    """Give CIFAR-100 the CIFAR-10 OCSDF settings unchanged.

    The OCSDF margin rule is m = c * sqrt(d * pixel_range).  CIFAR-100 is the
    same 3x32x32 tensor in the same [0,1] box as CIFAR-10, so d and the range
    are identical and the rule gives the same margin.  Copying the settings
    keeps the OCSDF configuration identical across the two RGB datasets.
    """
    per = ocsdf_mod.OCSDF_CFG["per_dataset"]
    if "cifar100" in per:
        return
    cfg = dict(per["cifar10"])
    cfg["_derived_from"] = "cifar10 (identical 3x32x32 [0,1] input geometry)"
    per["cifar100"] = cfg


# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------

def install(base_mod, ocsdf_mod=None, label_mode: str = "fine") -> None:
    """Patch `base` (and optionally exp_ocsdf.py) for CIFAR-100.

    Idempotent. Safe to call from every shard process.
    """
    global _INSTALLED, _LABEL_MODE, _ORIG_LOAD_DATA

    if label_mode not in ("fine", "coarse"):
        raise ValueError(f"label_mode must be 'fine' or 'coarse', got {label_mode!r}")

    if _INSTALLED:
        if label_mode != _LABEL_MODE:
            raise RuntimeError(
                f"cifar100_support already installed with label_mode="
                f"{_LABEL_MODE!r}; refusing to switch to {label_mode!r} in the "
                f"same process (it would change every cached split)."
            )
        if ocsdf_mod is not None:
            _install_ocsdf_cfg(ocsdf_mod)
        return

    DATASET_CLASS_COUNT["cifar100"] = 100 if label_mode == "fine" else 20

    _ORIG_LOAD_DATA = base_mod.load_data
    base_mod.load_data = _make_patched_load_data(base_mod, label_mode)

    if ocsdf_mod is not None:
        _install_ocsdf_cfg(ocsdf_mod)

    _LABEL_MODE = label_mode
    _INSTALLED = True


def label_mode() -> str:
    return _LABEL_MODE


def n_classes(dataset: str) -> int:
    try:
        return DATASET_CLASS_COUNT[str(dataset).lower()]
    except KeyError:
        raise ValueError(f"unknown dataset {dataset!r}") from None


# ---------------------------------------------------------------------------
# Namespace construction (replaces parse_args)
# ---------------------------------------------------------------------------

def make_args(
    *,
    datasets: Sequence[str],
    classes: Sequence[int],
    seeds: Sequence[int],
    data_root: Path,
    out_root: Path,
    device: str = "cuda",
    phase: str = "all",
    tightness_per_side: int = 50,
    tightness_batch: int = 16,
    include_fallback_tightness: bool = False,
    run_module_self_test: bool = False,
    **extra: Any,
) -> argparse.Namespace:
    """Build the namespace the phase drivers expect, with the same
    normalisation `base.parse_args` applies, but without its 0..9 class guard
    and dataset `choices` tuple.

    `extra` carries runner-specific attributes (e.g. `arms`, `work_dtype`,
    `use_labeled_anomalies`, `epochs_override`) straight through.
    """
    datasets = list(dict.fromkeys(str(d).lower() for d in datasets))
    classes = sorted({int(c) for c in classes})
    seeds = sorted({int(s) for s in seeds})

    for d in datasets:
        limit = n_classes(d)
        bad = [c for c in classes if c < 0 or c >= limit]
        if bad:
            raise ValueError(
                f"classes {bad} out of range for {d} (0..{limit - 1})"
            )
    if any(s < 0 for s in seeds):
        raise ValueError("seeds must be nonnegative")
    if tightness_per_side <= 0 or tightness_batch <= 0:
        raise ValueError("tightness sizes must be positive")

    ns = argparse.Namespace(
        datasets=datasets,
        classes=classes,
        seeds=seeds,
        data_root=Path(data_root).expanduser().resolve(),
        out_root=Path(out_root).expanduser().resolve(),
        device=str(device),
        phase=str(phase),
        tightness_per_side=int(tightness_per_side),
        tightness_batch=int(tightness_batch),
        include_fallback_tightness=bool(include_fallback_tightness),
        run_module_self_test=bool(run_module_self_test),
    )
    for k, v in extra.items():
        setattr(ns, k, v)
    return ns


# ---------------------------------------------------------------------------
# Protocol sanity report
# ---------------------------------------------------------------------------

def split_sizes(base_mod, dataset: str, normal_class: int, seed: int,
                data_root: Path) -> Dict[str, int]:
    """Actual per-cell sample counts, logged before a long run.

    On CIFAR-100 fine classes these are much smaller than on CIFAR-10, for
    which the protocol constants were chosen, so they are printed once.
    """
    d = base_mod.load_data(dataset, normal_class, seed, data_root)
    ytr = d["ytr"].numpy()
    yte = d["yte"].numpy()
    tr = ytr[d["train_idx"]]
    va = ytr[d["val_idx"]]
    return {
        "train_normal": int((tr == 1).sum()),
        "train_anomaly": int((tr == -1).sum()),
        "val_normal": int((va == 1).sum()),
        "val_anomaly": int((va == -1).sum()),
        "test_normal": int((yte == 1).sum()),
        "test_anomaly": int((yte == -1).sum()),
    }


def audit_protocol(base_mod, dataset: str, data_root: Path,
                   normal_class: int = 0, seed: int = 0) -> List[str]:
    """Warn where base.CFG constants exceed what this dataset can supply."""
    s = split_sizes(base_mod, dataset, normal_class, seed, data_root)
    cfg = base_mod.CFG
    out = [
        f"[{dataset}] per-cell sizes (class {normal_class}, seed {seed}): "
        f"train {s['train_normal']}+{s['train_anomaly']}, "
        f"val {s['val_normal']}+{s['val_anomaly']}, "
        f"test {s['test_normal']}+{s['test_anomaly']}"
    ]
    steps = max(1, -(-(s["train_normal"] + s["train_anomaly"]) // int(cfg["batch_train"])))
    out.append(
        f"  {steps} optimizer steps/epoch at batch_train={cfg['batch_train']}; "
        f"{steps * int(cfg['epochs'])} updates over {cfg['epochs']} epochs"
    )
    if s["val_normal"] < int(cfg["val_cert_per_side"]):
        out.append(
            f"  NOTE val_cert_per_side={cfg['val_cert_per_side']} but only "
            f"{s['val_normal']} normal val samples exist; selection uses all of them"
        )
    if s["test_normal"] < int(cfg["test_cert_per_side"]):
        out.append(
            f"  NOTE test_cert_per_side={cfg['test_cert_per_side']} but only "
            f"{s['test_normal']} normal test samples exist; the 'balanced' test "
            f"subset is {s['test_normal']} normal vs "
            f"{min(s['test_anomaly'], int(cfg['test_cert_per_side']))} anomalous"
        )
    if s["test_normal"] < int(cfg["tightness_per_side"]):
        out.append(
            f"  WARNING tightness_per_side={cfg['tightness_per_side']} exceeds "
            f"{s['test_normal']} available normal test samples"
        )
    return out
