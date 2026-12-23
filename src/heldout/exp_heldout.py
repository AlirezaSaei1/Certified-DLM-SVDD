#!/usr/bin/env python3
"""
exp_heldout.py: held-out anomaly classes (Table 8; DLM-SVDD and OCSDF with
labels, BRO encoder).

In the main experiments the labeled anomalies are drawn from the same classes
as the test anomalies.  Here every run uses labeled anomalies from one class
only, and the test set keeps every class.

Design (Deep SAD scenario (i), Ruff et al. ICLR 2020: k_l = 1, full grid)
-------------------------------------------------------------------------
  Fashion-MNIST, CIFAR-10   labeled anomalies from ONE anomaly class k != c;
                            every (normal c, labeled k) pair, 3 seeds:
                            90 x 3 = 270 runs per method and dataset
  CIFAR-100 (fine classes)  labeled anomalies from ONE superclass g that is not
                            the normal class's superclass (5 fine classes);
                            every (c, g) pair, 3 seeds: 100 x 19 x 3 = 5700 runs
  methods                   DLM-SVDD (radius-integral loss) and OCSDF with
                            labels, both with the BRO encoder

Everything else is the protocol of the main experiments, enforced by calling
their code (exp_encoders.py, exp_ocsdf.py, exp_cifar100.py): data, splits of
the normal class, pool size (10 % of the training normals), epochs, checkpoint
rule (validation cAUC at 8/255, then AUROC), deployment rule, certificates,
attacks, test subset and tightness subset.  `verify` checks it: with the
held-out rule switched off, the protocol hash of every unit equals the hash
stored with the main runs, and the split with "seen = every anomaly class" is
identical to the main split on every (dataset, class, seed).

Exactly three things change, all at run time:
  1. labeled pool: drawn from the seen class(es) only (same count, same sampler);
  2. validation anomalies: restricted to the seen class(es), so model selection
     never sees an unseen anomaly class (normals and their split are unchanged);
  3. the labeled-class rule of the round is bound into every protocol hash, so
     these runs can never be mixed with each other or with the main runs.

Added evaluation (per run, on top of test_metrics.json):
  per-input score and certified intervals at 8/16/36/72 for EVERY test image,
  stored in unseen_eval.npz, with the groups all / seen / unseen (CIFAR-100 also
  unseen_near = the normal class's own superclass, unseen_far) and the
  500-per-side test subset.  The stored subset metrics are checked against
  test_metrics.json on every run.
Attacks: the attack protocol on EVERY run (CIFAR-100: all 100 classes).
References (no training): the models of the main experiments (DLM-SVDD, OCSDF
with labels, OCSDF) are re-scored on the full test set, so the same per-input
files exist for them (used by operating_point_metrics.py).

Rounds and scheduling
---------------------
Each (unit, round) is one task with the shape of the main experiments (all
classes x 3 seeds).  Round r gives run (c, s) the labeled class with offset
((r-1+s) mod K)+1 (see heldout_common.py), so the union of all rounds is the
full grid and every finished round is a balanced design on its own.  Tasks are
claimed from a queue by any number of jobs; each job runs one task at a time
with several worker processes and stops before its time limit.  Running the
same command again continues.

Phases
------
  verify        CPU only.  Hash equality with the main runs for every unit and
                reference, split equivalence, labeled-class checks on every
                (dataset, class, seed, round).  Writes <out>/verified.json.
  plan          tasks and run counts
  status        progress per task, claims, failures
  job           claim a task -> run it with --workers processes -> next task
  work          one worker on one task (train -> eval -> attacks, or reference)
  next-task / claim-transfer / release-stale / retry-failed   queue maintenance

Usage (from src/)
-----------------
    # needs the main runs: exp_encoders.py, exp_ocsdf.py (with and without
    # --use-labeled-anomalies) and exp_cifar100.py; their folders are given with
    # --paper-dlm-fashionmnist, --paper-dlm-cifar10, --paper-ocsdf-fc,
    # --paper-ocsdfpure-fc and --paper-c100 (defaults: the folders of the README)
    python3 heldout/exp_heldout.py --phase verify --out-root runs/heldout
    python3 heldout/exp_heldout.py --phase plan   --out-root runs/heldout
    python3 heldout/exp_heldout.py --phase job    --out-root runs/heldout --workers 3 --max-hours 24
    python3 heldout/exp_heldout.py --phase status --out-root runs/heldout

The table with the certified binary classifier is written by
`python3 heldout/exp_heldout_binary.py --phase table`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import numpy as np  # noqa: E402

if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
    np.trapz = np.trapezoid  # type: ignore[attr-defined]

import heldout_common as uc  # noqa: E402

STUDY_VERSION = uc.STUDY_VERSION
SEEDS = uc.SEEDS
FC_DATASETS = uc.FC_DATASETS
DEFAULT_OUT = Path("runs") / "heldout"
# Folders of the main runs (the --out-root values used in the README).
DEFAULT_PAPER = {
    "dlm_fashionmnist": Path("runs") / "encoders",
    "dlm_cifar10": Path("runs") / "encoders",
    "ocsdf_fc": Path("runs") / "ocsdf_labeled",
    "ocsdfpure_fc": Path("runs") / "ocsdf",
    "c100": Path("runs") / "c100",
}
C100_STUDY_ARMS = {"dlm_cifar100": "dlm_bro_radius", "ocsdf_cifar100": "ocsdf_bro_labels"}
C100_REF_ARMS = {"ref_dlm_cifar100": "dlm_bro_radius",
                 "ref_ocsdflab_cifar100": "ocsdf_bro_labels",
                 "ref_ocsdfpure_cifar100": "ocsdf_bro_pure"}
DEFAULT_EST = {"train": 900.0, "eval": 120.0, "tightness": 900.0, "ref": 90.0}
STUDY_PHASES = ("train", "eval", "tightness")


# =============================================================================
# Labels (fine, coarse) -- read once per process
# =============================================================================

_LABELS: Dict[Tuple[str, str], np.ndarray] = {}
_COARSE_MAP: Dict[str, np.ndarray] = {}


def fine_labels(dataset: str, split: str, data_root: Path) -> np.ndarray:
    key = (dataset, split)
    if key not in _LABELS:
        from torchvision import datasets as tvd
        cls = {"fashionmnist": tvd.FashionMNIST, "cifar10": tvd.CIFAR10,
               "cifar100": tvd.CIFAR100}[dataset]
        d = cls(root=str(data_root), train=(split == "train"), download=True)
        t = d.targets
        _LABELS[key] = np.asarray(t.numpy() if hasattr(t, "numpy") else t, dtype=np.int64)
    return _LABELS[key]


def coarse_labels(split: str, data_root: Path) -> np.ndarray:
    import cifar100_support as c100
    return np.asarray(c100._coarse_targets(Path(data_root), train=(split == "train")),
                      dtype=np.int64)


def coarse_of_fine(data_root: Path) -> np.ndarray:
    key = str(data_root)
    if key not in _COARSE_MAP:
        fine = fine_labels("cifar100", "train", data_root)
        coarse = coarse_labels("train", data_root)
        if len(fine) != len(coarse):
            raise RuntimeError("CIFAR-100 fine/coarse label counts differ")
        cm = np.full(100, -1, dtype=np.int64)
        for f in range(100):
            vals = np.unique(coarse[fine == f])
            if len(vals) != 1:
                raise RuntimeError(f"fine class {f} maps to superclasses {vals}")
            cm[f] = int(vals[0])
        counts = np.bincount(cm, minlength=20)
        if cm.min() < 0 or len(counts) != 20 or not np.all(counts == 5):
            raise RuntimeError(f"unexpected CIFAR-100 superclass structure {counts}")
        te_f, te_c = fine_labels("cifar100", "test", data_root), coarse_labels("test", data_root)
        if not np.array_equal(cm[te_f], te_c):
            raise RuntimeError("CIFAR-100 test coarse labels disagree with the train map")
        _COARSE_MAP[key] = cm
    return _COARSE_MAP[key]


# =============================================================================
# Runtime patches (study mode only)
# =============================================================================

_CTX: Dict[str, Any] = {"active": False, "kind": None, "round": None, "coarse": None,
                        "base": None}
_PATCHED: Dict[str, Any] = {}


def study_split(ytr_cls, yte_cls, normal_class, seed, *, base=None, kind=None, rnd=None,
                coarse=None, mode: str = "study"):
    """base._split_one_class with the labelled pool and the
    validation anomalies restricted to the seen class(es).  mode='all' keeps
    every anomaly class eligible and must reproduce the main split bit for bit
    (checked by verify)."""
    base = base if base is not None else _CTX["base"]
    kind = kind if kind is not None else _CTX["kind"]
    rnd = rnd if rnd is not None else _CTX["round"]
    coarse = coarse if coarse is not None else _CTX["coarse"]
    CFG = base.CFG
    ytr_cls = np.asarray(ytr_cls)
    yte_cls = np.asarray(yte_cls)
    n_lab = len(np.unique(ytr_cls))
    if n_lab != (10 if kind == "fc" else 100):
        raise RuntimeError(f"study split: {n_lab} labels but kind={kind!r}")

    ytr = np.where(ytr_cls == int(normal_class), 1, -1).astype(np.int64)
    yte = np.where(yte_cls == int(normal_class), 1, -1).astype(np.int64)
    all_idx = np.arange(len(ytr))
    train_pool, val_idx = base.train_test_split(
        all_idx, test_size=float(CFG["val_split"]), stratify=ytr, random_state=int(seed))
    yp = ytr[train_pool]
    pos = train_pool[yp == 1]
    neg = train_pool[yp == -1]
    want = int(round(len(pos) * float(CFG["neg_to_pos_ratio"])))
    sf = None
    if mode == "study":
        seen = uc.seen_set("cifar10" if kind == "fc" else "cifar100", int(normal_class),
                           int(seed), int(rnd), coarse)
        sf = np.asarray(seen["seen_fine"], dtype=np.int64)
        neg = neg[np.isin(ytr_cls[neg], sf)]
        if len(neg) < want:
            raise RuntimeError(f"only {len(neg)} seen-class anomalies for a pool of {want}")
    elif mode != "all":
        raise ValueError(mode)
    nneg = min(len(neg), want)
    rng = np.random.default_rng(int(seed))
    neg = rng.choice(neg, size=nneg, replace=False)
    train_idx = np.concatenate([pos, neg])
    rng.shuffle(train_idx)
    if sf is not None:
        val_idx = val_idx[(ytr[val_idx] == 1) | np.isin(ytr_cls[val_idx], sf)]
    return ytr, yte, train_idx, val_idx


def _split_patched(ytr_cls, yte_cls, normal_class, seed):
    return study_split(ytr_cls, yte_cls, normal_class, seed)


def _science_protocol_patched(args):
    d = _PATCHED["sp"](args)
    if _CTX["active"]:
        d = dict(d)
        d["labeled_anomaly_protocol"] = uc.round_spec(_CTX["kind"], _CTX["round"])
    return d


def _science_protocol_ocsdf_patched(args, arm):
    d = _PATCHED["sp65"](args, arm)
    if _CTX["active"]:
        d = dict(d)
        d["labeled_anomaly_protocol"] = uc.round_spec(_CTX["kind"], _CTX["round"])
    return d


def install_study(base, kind: str, rnd: int, coarse, v65=None) -> None:
    if "split" not in _PATCHED:
        _PATCHED["split"] = base._split_one_class
        base._split_one_class = _split_patched
    if "sp" not in _PATCHED:
        _PATCHED["sp"] = base.science_protocol
        base.science_protocol = _science_protocol_patched
    if v65 is not None and "sp65" not in _PATCHED:
        _PATCHED["sp65"] = v65.science_protocol_ocsdf
        v65.science_protocol_ocsdf = _science_protocol_ocsdf_patched
    _CTX.update(active=True, kind=kind, round=int(rnd), coarse=coarse, base=base)


def apply_smoke(base) -> None:
    """Reductions for the --smoke rehearsal."""
    base.CFG.update({
        "val_cert_per_side": 25, "test_cert_per_side": 25, "fw_iters_train": 60,
        "final_refit_chunk": 2000, "final_refit_max_total": 8000,
        "final_fw_gap_target": 1e-6, "final_fw_gap_hard_fail": 1e-2,
        "pgd_steps": 12, "pgd_restarts": 1, "max_bracket_rounds": 6,
        "binary_rounds": 3, "unresolved_steps": 16, "unresolved_restarts": 1,
        "direction_refine_rounds": 6, "fmn_steps": 30, "fmn_runs": ((0.05, 5.0),),
    })


def _rule(kind: str, rnd: Optional[int]) -> Optional[dict]:
    """Labeled-class rule of a round, for the manifests (None for runs of the main protocol)."""
    return uc.round_spec(kind, rnd) if rnd is not None else None


def _atomic_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


# =============================================================================
# Environments: one per (unit, round) or per reference, built from the paper's
# own runners exactly as their CLIs would build them
# =============================================================================

class Env:
    # Label of the experiment script that produced the runs; it is stored in
    # verified.json:  "v64" = exp_encoders.py,  "v65" = exp_ocsdf.py,
    # "c100" = exp_cifar100.py.
    kind: str
    arm: Optional[str]
    family: str        # dlm | ocsdf
    datasets: List[str]
    root: Path
    phash: str
    base: Any
    v65: Any = None

    def cells(self) -> List[Tuple[str, int, int]]:
        raise NotImplementedError

    def run_dir(self, cell) -> Path:
        d, c, s = cell
        return uc.run_dir(self.kind, self.root, self.arm, d, c, s)

    def tight_dir(self, cell) -> Path:
        d, c, s = cell
        return uc.tight_dir(self.kind, self.root, self.arm, d, c, s)

    def detector(self, cell) -> Path:
        return self.run_dir(cell) / uc.detector_name(self.kind, self.arm)

    def trained(self, cell) -> bool:
        r = self.run_dir(cell)
        return (r / "summary.json").exists() and self.detector(cell).exists()

    def tight_done(self, cell) -> bool:
        t = self.tight_dir(cell)
        return (t / "samples.csv").exists() or (t / "skipped.json").exists()

    def check_summary(self, cell) -> dict:
        sp = self.run_dir(cell) / "summary.json"
        s = json.loads(sp.read_text(encoding="utf-8"))
        self.base.require_hash(s, self.phash, sp)
        return s

    def load_detector(self, cell):
        """('dlm', model, svdd, tau, tau_source) or ('ocsdf', model, tau, L)."""
        import torch
        self.check_summary(cell)
        dev = self.device
        if self.family == "dlm":
            model, svdd, _ = self.base.dlm.load_detector(self.detector(cell), device=str(dev))
            if bool(svdd.fenchel_slack_fix):
                raise RuntimeError("loaded detector is legacy formulation")
            svdd.synchronize_exact_state()
            geom = self.base.geometry_diagnostics(svdd)
            tau, tau_source = self.base.deployment_threshold(svdd, geom)
            return ("dlm", model, svdd, float(tau), str(tau_source))
        model, meta = self.v65.load_ocsdf_detector(self.detector(cell), dev)
        del torch
        return ("ocsdf", model, float(meta["tau"]), float(model.score_lipschitz()))


class V64Env(Env):
    """DLM-SVDD + BRO on Fashion-MNIST / CIFAR-10 via exp_encoders (kind "v64")."""

    def __init__(self, datasets, root, work_dtype, device, data_root, *, rnd=None,
                 smoke=False, write=True):
        import torch
        import exp_encoders as v64
        self.v64, self.base, self.bk = v64, v64.base, v64.bk
        self.kind, self.arm, self.family = "v64", None, "dlm"
        self.datasets, self.root, self.rnd, self.smoke = list(datasets), Path(root), rnd, smoke
        self.data_root = Path(data_root)
        if rnd is not None:
            install_study(self.base, "fc", rnd, None)
        sys.argv = ["exp_encoders.py", "--backbones", "bro",
                    "--datasets", *self.datasets, "--work-dtype", work_dtype,
                    "--device", device, "--data-root", str(data_root),
                    "--out-root", str(self.root)]
        self.args = v64.parse_args()
        v64.install_protocol(self.args.work_dtype)
        if smoke:
            apply_smoke(self.base)
            self.base.CFG["epochs"], self.base.CFG["eval_every"] = 2, 1
            self.args.tightness_per_side, self.args.tightness_batch = 2, 2
        self.phash = v64.arm_hash(self.args, "bro")
        self.a = v64.arm_args(self.args, "bro")
        self.device = torch.device(device)
        d0 = self.datasets[0]
        if v64.METHOD != uc.DLM_METHOD:
            raise RuntimeError(f"v64 method {v64.METHOD} != {uc.DLM_METHOD}")
        if self.base.cell_dir(self.a.out_root, d0, v64.METHOD, 0, 0) != self.run_dir((d0, 0, 0)):
            raise RuntimeError("v64 run-dir layout differs from heldout_common")
        if self.base.tightness_paths(self.a, d0, v64.METHOD, 0, 0)[0].parent != self.tight_dir((d0, 0, 0)):
            raise RuntimeError("v64 tightness layout differs from heldout_common")
        if write:
            self._write_manifests()

    def _write_manifests(self) -> None:
        v64, base = self.v64, self.base
        out = self.args.out_root
        out.mkdir(parents=True, exist_ok=True)
        mpath = out / "campaign_manifest.json"
        if mpath.exists():
            old = json.loads(mpath.read_text(encoding="utf-8"))
            o = (old.get("arm_hashes") or {}).get("bro")
            if o is not None and o != self.phash:
                raise RuntimeError(f"{mpath}: stored hash {o} != {self.phash}; use a new root")
        else:
            man = v64.campaign_manifest(self.args, ["bro"], {})
            man["heldout_rule"] = _rule("fc", self.rnd)
            _atomic_json({**man, "created_unix": time.time()}, mpath)
        self.a.out_root.mkdir(parents=True, exist_ok=True)
        apath = self.a.out_root / "arm_manifest.json"
        if apath.exists():
            base.require_hash(json.loads(apath.read_text(encoding="utf-8")), self.phash, apath)
        else:
            _atomic_json({"protocol_hash": self.phash, "backbone": "bro",
                          "spec": self.bk.BACKBONE_SPECS["bro"],
                          "runner_version": v64.RUNNER_VERSION,
                          "heldout_rule": _rule("fc", self.rnd),
                          "created_unix": time.time()}, apath)

    def cells(self):
        cls = [0, 1] if self.smoke else list(range(10))
        seeds = [0] if self.smoke else list(SEEDS)
        return [(d, c, s) for d in self.datasets for c in cls for s in seeds]

    def train(self, cell):
        d, c, s = cell
        self.v64.train_one_backbone(args=self.args, backbone="bro", phash=self.phash,
                                    dataset=d, normal_class=c, seed=s, device=self.device)

    def eval_orig(self, cell):
        d, c, s = cell
        self.base.evaluate_one(args=self.a, phash=self.phash, dataset=d,
                               method=self.v64.METHOD, cls=c, seed=s, device=self.device)

    def tightness(self, cell):
        d, c, s = cell
        self.base.run_tightness_one(args=self.a, phash=self.phash, dataset=d,
                                    method=self.v64.METHOD, cls=c, seed=s, device=self.device)


class V65Env(Env):
    """OCSDF (+ BRO) on Fashion-MNIST / CIFAR-10 via exp_ocsdf (kind "v65")."""

    def __init__(self, datasets, root, work_dtype, device, data_root, *, labels=True,
                 rnd=None, smoke=False, write=True):
        import torch
        import exp_ocsdf as v65
        self.v65, self.base, self.bk = v65, v65.base, v65.bk
        self.kind, self.arm, self.family = "v65", None, "ocsdf"
        self.datasets, self.root, self.rnd, self.smoke = list(datasets), Path(root), rnd, smoke
        self.data_root, self.labels = Path(data_root), bool(labels)
        if rnd is not None:
            if not labels:
                raise RuntimeError("study rounds run OCSDF with labels only")
            install_study(self.base, "fc", rnd, None, v65=v65)
        argv = ["exp_ocsdf.py", "--arms", "bro", "--datasets", *self.datasets,
                "--work-dtype", work_dtype]
        if labels:
            argv.append("--use-labeled-anomalies")
        argv += ["--device", device, "--data-root", str(data_root), "--out-root", str(self.root)]
        sys.argv = argv
        self.args = v65.parse_args()
        v65._numpy2_compat()
        self.bk.set_work_dtype(self.args.work_dtype)
        if smoke:
            apply_smoke(self.base)
            self.args.epochs_override = 2
            for k in v65.OCSDF_CFG["per_dataset"]:
                v65.OCSDF_CFG["per_dataset"][k]["warm_epochs"] = 1
            self.args.tightness_per_side, self.args.tightness_batch = 2, 2
        self.phash = v65.arm_hash(self.args, "bro")
        self.device = torch.device(device)
        d0 = self.datasets[0]
        if v65.METHOD != uc.OCSDF_METHOD:
            raise RuntimeError(f"v65 method {v65.METHOD} != {uc.OCSDF_METHOD}")
        if v65.cell_dir(self.args, "bro", d0, 0, 0) != self.run_dir((d0, 0, 0)):
            raise RuntimeError("v65 run-dir layout differs from heldout_common")
        if v65.tightness_dir(self.args, "bro", d0, 0, 0) != self.tight_dir((d0, 0, 0)):
            raise RuntimeError("v65 tightness layout differs from heldout_common")
        if write:
            self._write_manifests()

    def _write_manifests(self) -> None:
        v65, base, args = self.v65, self.base, self.args
        args.out_root.mkdir(parents=True, exist_ok=True)
        mpath = args.out_root / "campaign_manifest.json"
        if mpath.exists():
            old = json.loads(mpath.read_text(encoding="utf-8"))
            o = (old.get("arm_hashes") or {}).get("bro")
            if o is not None and o != self.phash:
                raise RuntimeError(f"{mpath}: stored hash {o} != {self.phash}; use a new root")
        else:
            _atomic_json({
                "runner_version": v65.RUNNER_VERSION, "method": v65.METHOD,
                "arms": ["bro"], "arm_hashes": {"bro": self.phash},
                "datasets": list(args.datasets), "classes": list(args.classes),
                "seeds": list(args.seeds), "use_labeled_anomalies": self.labels,
                "ocsdf_cfg": v65.OCSDF_CFG,
                "work_dtype": str(self.bk.work_dtype()).replace("torch.", ""),
                "heldout_rule": _rule("fc", self.rnd),
                "created_unix": time.time()}, mpath)
        aroot = v65.arm_root(args, "bro")
        aroot.mkdir(parents=True, exist_ok=True)
        apath = aroot / "arm_manifest.json"
        if apath.exists():
            base.require_hash(json.loads(apath.read_text(encoding="utf-8")), self.phash, apath)
        else:
            _atomic_json({"protocol_hash": self.phash, "arm": "bro",
                          "protocol": v65.science_protocol_ocsdf(args, "bro"),
                          "created_unix": time.time()}, apath)

    def cells(self):
        cls = [0, 1] if self.smoke else list(range(10))
        seeds = [0] if self.smoke else list(SEEDS)
        return [(d, c, s) for d in self.datasets for c in cls for s in seeds]

    def _kw(self, cell):
        d, c, s = cell
        return dict(args=self.args, arm="bro", phash=self.phash, dataset=d, seed=s,
                    device=self.device), c

    def train(self, cell):
        kw, c = self._kw(cell)
        self.v65.train_one(normal_class=c, **kw)

    def eval_orig(self, cell):
        kw, c = self._kw(cell)
        self.v65.evaluate_one(cls=c, **kw)

    def tightness(self, cell):
        kw, c = self._kw(cell)
        self.v65.run_tightness_one(cls=c, **kw)


class C100Env(Env):
    """One CIFAR-100 arm through exp_cifar100 (single arm per process)."""

    def __init__(self, arm_name, root, work_dtype, device, data_root, *, rnd=None,
                 smoke=False, write=True):
        import torch
        import runner as base
        import exp_cifar100 as cc
        self.cc, self.base = cc, base
        self.kind, self.arm = "c100", arm_name
        self.datasets, self.root, self.rnd, self.smoke = ["cifar100"], Path(root), rnd, smoke
        self.data_root = Path(data_root)
        argv = ["exp_cifar100.py", "--only-arm", arm_name, "--num-shards", "1",
                "--work-dtype", work_dtype, "--device", device,
                "--data-root", str(data_root), "--out-root", str(self.root)]
        if smoke:
            argv += ["--epochs", "2", "--eval-every", "1",
                     "--tightness-per-side", "2", "--tightness-batch", "2"]
        sys.argv = argv
        self.args = cc.parse_args()
        self.arm_obj = cc.ARMS_BY_NAME[arm_name]
        self.family = "dlm" if self.arm_obj.kind == "dlm" else "ocsdf"
        _, self.v65, c100mod, spec = cc.import_modules(self.arm_obj, self.args)
        if smoke:
            apply_smoke(base)
            if self.v65 is not None:
                for k in self.v65.OCSDF_CFG["per_dataset"]:
                    self.v65.OCSDF_CFG["per_dataset"][k]["warm_epochs"] = 1
                    self.v65.OCSDF_CFG["per_dataset"][k]["epochs"] = 2
        # Tightness on EVERY fine class (the paper used every fifth).
        cc.TIGHTNESS_CLASSES = tuple(range(cc.N_CLASSES))
        if rnd is not None:
            install_study(base, "c100", rnd, coarse_of_fine(self.data_root), v65=self.v65)
        self.ns = cc.make_namespace(self.args, self.arm_obj, c100mod)
        self.phash = (base.protocol_hash(self.ns) if self.family == "dlm"
                      else self.v65.arm_hash(self.ns, self.arm_obj.backbone))
        self.device = torch.device(device)
        p = cc.cell_paths(self.args, self.arm_obj, cc.Cell(arm_name, 0, 0), base, self.v65)
        if p["run"] != self.run_dir(("cifar100", 0, 0)) or p["tight"] != self.tight_dir(("cifar100", 0, 0)):
            raise RuntimeError("c100 layout differs from heldout_common")
        if write:
            cc._write_manifest(self.args, self.arm_obj, self.ns, self.phash,
                               dict(spec, heldout_rule=_rule("c100", rnd)), base)

    def cells(self):
        cls = [0, 1] if self.smoke else list(range(100))
        seeds = [0] if self.smoke else list(SEEDS)
        return [("cifar100", c, s) for c in cls for s in seeds]

    def _run(self, phase, cell):
        _, c, s = cell
        self.cc.run_cell(phase, self.arm_obj, self.cc.Cell(self.arm, c, s), self.ns,
                         self.phash, self.base, self.v65, self.device)

    def train(self, cell):
        self._run("train", cell)

    def eval_orig(self, cell):
        self._run("eval", cell)

    def tightness(self, cell):
        self._run("tightness", cell)


def make_env(cfg: dict, root: Path, device: str, data_root: Path, *, rnd=None, smoke=False,
             write=True, labels=True) -> Env:
    kind = cfg["kind"]
    if kind == "v64":
        return V64Env(cfg["datasets"], root, cfg["work_dtype"], device, data_root,
                      rnd=rnd, smoke=smoke, write=write)
    if kind == "v65":
        return V65Env(cfg["datasets"], root, cfg["work_dtype"], device, data_root,
                      labels=cfg.get("use_labeled_anomalies", labels), rnd=rnd,
                      smoke=smoke, write=write)
    return C100Env(cfg["arm"], root, cfg["work_dtype"], device, data_root,
                   rnd=rnd, smoke=smoke, write=write)


# =============================================================================
# Full-test evaluation (per-input scores and certified intervals)
# =============================================================================

def dlm_arrays(base, model, svdd, x, device, eps):
    """Same computation as base.cert_interval_metrics_tensors, on every input:
    features in batch_eval batches (as score_loader), the same certifier
    construction, intervals per eps.  Returns float64 numpy arrays."""
    import torch
    with torch.no_grad():
        svdd.synchronize_exact_state()
        Z, R = base._extract_x_features_pre(model, x, device)
        cert = base.dlm.RBFCertifier(svdd, L_pre=float(model.lipschitz_pre()),
                                     tau_sn=float(model.tau_sn),
                                     eps_max=max(2.0, 4.0 * max(float(e) for e in eps)))
        F, LO, HI = [], [[] for _ in eps], [[] for _ in eps]
        for a in range(0, Z.shape[0], 2048):
            f, dists = cert.scores_and_dists(Z[a:a + 2048])
            Rb = R[a:a + 2048]
            for j, e in enumerate(eps):
                lo, hi = cert.score_intervals(f, dists, Rb, float(e))
                LO[j].append(lo.detach().cpu().numpy().astype(np.float64))
                HI[j].append(hi.detach().cpu().numpy().astype(np.float64))
            F.append(f.detach().cpu().numpy().astype(np.float64))
            del dists
        L_pre, tau_sn = float(model.lipschitz_pre()), float(model.tau_sn)
    return (np.concatenate(F), np.stack([np.concatenate(v) for v in LO]),
            np.stack([np.concatenate(v) for v in HI]), L_pre, tau_sn)


def write_unseen_eval(env: Env, cell, out_dir: Path, seen: Optional[dict], expected_hash: str,
                      rnd: Optional[int]) -> dict:
    import torch
    base = env.base
    d, c, s = cell
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath, npath = out_dir / uc.EVAL_JSON, out_dir / uc.EVAL_NPZ
    data = base.load_data(d, c, s, env.data_root)       # study split in study mode
    xte = data["xte"]
    yte = data["yte"].numpy().astype(np.int64)
    fine_te = fine_labels(d, "test", env.data_root)
    if not np.array_equal(yte, np.where(fine_te == c, 1, -1)):
        raise RuntimeError("test labels disagree with the dataset's class labels")
    eps = [float(e) for e in base.CFG["eval_eps"]]

    det = env.load_detector(cell)
    blob: Dict[str, Any] = {"eps": np.asarray(eps, dtype=np.float64),
                            "y": yte.astype(np.int8), "fine": fine_te.astype(np.int16),
                            "test_cert_per_side": np.int64(base.CFG["test_cert_per_side"])}
    info: Dict[str, Any] = {}
    if det[0] == "dlm":
        _, model, svdd, tau, tau_source = det
        f, lo, hi, L_pre, tau_sn = dlm_arrays(base, model, svdd, xte, env.device, eps)
        blob.update(family=np.str_("dlm"), f=f, lo=lo, hi=hi)
        info.update(tau=tau, tau_source=tau_source, L_pre=L_pre, tau_sn=tau_sn)
        del model, svdd
    else:
        _, model, tau, L = det
        f = env.v65.scores_from_tensor(model, xte, env.device).numpy().astype(np.float64)
        blob.update(family=np.str_("ocsdf"), f=f, L_score=np.float64(L))
        info.update(tau=tau, L_score=L)
        del model
    cm = None
    if d == "cifar100":
        cm = coarse_of_fine(env.data_root)
        blob["coarse_of_fine"] = cm.astype(np.int8)
    tmp = out_dir / f"unseen_eval.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **blob)
    os.replace(tmp, npath)

    metrics = uc.cell_group_metrics(blob, d, c, s, seen)

    # Consistency with the paper's own evaluation of the same detector.
    checks: Dict[str, Any] = {}
    tmp_path = env.run_dir(cell) / "test_metrics.json"
    if tmp_path.exists():
        tm = json.loads(tmp_path.read_text(encoding="utf-8"))
        ps = metrics["paper_subset"]
        checks["full_test_auroc_absdiff"] = abs(metrics["all"]["auroc"] - float(tm["test_auroc"]))
        checks["subset_absdiff"] = {
            k: abs(ps[k] - float(tm[t])) for k, t in
            (("strict_auc", "strict_clean_auc_subset"), ("cauc_8", "cauc_8"),
             ("cauc_16", "cauc_16"), ("cauc_36", "cauc_36"), ("cauc_72", "cauc_72"),
             ("area", "cauc_area_0_72")) if t in tm}
        checks["max_subset_absdiff"] = max(checks["subset_absdiff"].values() or [0.0])
    # Metric re-implementations vs the originals on the paper subset.
    f_all, lo_all, hi_all, _ = uc.intervals(blob)
    sub = uc.balanced_subset_indices(yte, int(base.CFG["test_cert_per_side"]),
                                     uc.paper_subset_seed(c, s))
    checks["impl"] = {
        "clean_auc": abs(base.clean_auc(yte[sub], f_all[sub]) - uc.clean_auc(yte[sub], f_all[sub])),
        "strict_auc": abs(base.strict_auc(yte[sub], f_all[sub]) - uc.strict_auc(yte[sub], f_all[sub])),
        "cauc_72": abs(base.dlm.RBFCertifier.interval_certified_auc(lo_all[-1][sub], hi_all[-1][sub], yte[sub])
                       - uc.interval_cauc(lo_all[-1][sub], hi_all[-1][sub], yte[sub])),
    }
    if max(checks["impl"].values()) > 0.0:
        raise RuntimeError(f"metric re-implementation differs from the original: {checks['impl']}")

    # Labelled-pool and validation composition (hard check in study mode).
    fine_tr = fine_labels(d, "train", env.data_root)
    ytr = data["ytr"].numpy()
    lab = data["train_idx"][ytr[data["train_idx"]] == -1]
    van = data["val_idx"][ytr[data["val_idx"]] == -1]
    comp = {"n_train_normal": int((ytr[data["train_idx"]] == 1).sum()),
            "n_labelled": int(len(lab)),
            "labelled_classes": {int(k): int(v) for k, v in zip(*np.unique(fine_tr[lab], return_counts=True))},
            "n_val_normal": int((ytr[data["val_idx"]] == 1).sum()),
            "n_val_anomaly": int(len(van)),
            "val_anomaly_classes": sorted(int(k) for k in np.unique(fine_tr[van]))}
    if seen is not None:
        sf = set(seen["seen_fine"])
        if not set(comp["labelled_classes"]) <= sf or not set(comp["val_anomaly_classes"]) <= sf:
            raise RuntimeError(f"labelled/validation anomalies outside the seen set {sf}: {comp}")
        want = int(round(comp["n_train_normal"] * float(base.CFG["neg_to_pos_ratio"])))
        if comp["n_labelled"] != want:
            raise RuntimeError(f"labelled pool {comp['n_labelled']} != paper size {want}")

    row = {"complete": True, "study": STUDY_VERSION, "protocol_hash": expected_hash,
           "dataset": d, "class": int(c), "seed": int(s), "round": rnd, "family": det[0],
           "seen": seen, "composition": comp, "metrics": metrics, "checks": checks, **info}
    _atomic_json(row, jpath)
    del data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


# =============================================================================
# Task units (what a worker runs)
# =============================================================================

class StudyTask:
    def __init__(self, unit: str, cfg: dict, out: Path, rnd: int, device: str,
                 data_root: Path, smoke: bool):
        self.unit, self.rnd, self.cfg = unit, int(rnd), cfg
        self.kind_rule = "c100" if cfg["kind"] == "c100" else "fc"
        self.root = uc.round_root(out, unit, rnd)
        self.env = make_env(cfg, self.root, device, data_root, rnd=rnd, smoke=smoke, write=True)
        self.phases = STUDY_PHASES
        self.data_root = Path(data_root)

    def cells(self):
        return self.env.cells()

    def seen(self, cell) -> dict:
        d, c, s = cell
        cm = coarse_of_fine(self.data_root) if d == "cifar100" else None
        return uc.seen_set(d, c, s, self.rnd, cm)

    def is_done(self, phase, cell) -> bool:
        if phase == "train":
            return self.env.trained(cell)
        if phase == "eval":
            r = self.env.run_dir(cell)
            return (r / "test_metrics.json").exists() and (r / uc.EVAL_JSON).exists()
        return self.env.tight_done(cell)

    def run(self, phase, cell):
        if phase == "train":
            self.env.train(cell)
        elif phase == "eval":
            self.env.eval_orig(cell)
            write_unseen_eval(self.env, cell, self.env.run_dir(cell), self.seen(cell),
                              self.env.phash, self.rnd)
        else:
            self.env.tightness(cell)


class RefTask:
    def __init__(self, name: str, cfg: dict, out: Path, device: str, data_root: Path,
                 smoke: bool):
        self.unit, self.cfg, self.out = name, cfg, Path(out)
        self.env = make_env(cfg, Path(cfg["paper_root"]), device, data_root, rnd=None,
                            smoke=smoke, write=False)
        if not smoke and self.env.phash != cfg["paper_hash"]:
            raise RuntimeError(f"{name}: computed {self.env.phash} != paper {cfg['paper_hash']}")
        self.phases = ("ref",)

    def cells(self):
        return self.env.cells()

    def is_done(self, phase, cell) -> bool:
        d, c, s = cell
        return (uc.ref_dir(self.out, self.unit, d, c, s) / uc.EVAL_JSON).exists()

    def run(self, phase, cell):
        d, c, s = cell
        if not self.env.trained(cell):
            raise FileNotFoundError(f"paper cell missing: {self.env.run_dir(cell)}")
        write_unseen_eval(self.env, cell, uc.ref_dir(self.out, self.unit, d, c, s), None,
                          self.env.phash, None)


# =============================================================================
# verify
# =============================================================================

def _stored_hash(path: Optional[Path]) -> Optional[str]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("protocol_hash")
    except Exception:
        return None


def _first_summary(cell_base: Path, dataset: str, method: str) -> Optional[Path]:
    hits = sorted((cell_base / "runs" / dataset / method).glob("c*_s*/summary.json"))
    return hits[0] if hits else None


def _discover_pure_fc(explicit: Optional[Path]) -> Optional[Path]:
    return Path(explicit).expanduser() if explicit else None


def verify_fc(args) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """Main FC units and their references.  Tries the dataset groupings and
    dtypes the paper could have used; the one whose hash equals the stored
    per-cell hash wins."""
    dummy = Path("/nonexistent/unseen_verify")
    units: Dict[str, dict] = {}
    refs: Dict[str, dict] = {}

    for ds in FC_DATASETS:
        unit = f"dlm_{ds}"
        proot = Path(getattr(args, f"paper_{unit}")).expanduser()
        sp = _first_summary(proot / "backbones" / "bro", ds, uc.DLM_METHOD)
        want = _stored_hash(sp) if sp else None
        print(f"[verify] {unit}: paper cell {sp} hash {want}", flush=True)
        hit = None
        for dtype in ("float32", "float64"):
            for group in ([ds], list(FC_DATASETS)):
                e = V64Env(group, dummy, dtype, "cpu", dummy, write=False)
                if want and e.phash == want:
                    hit = {"kind": "v64", "datasets": [ds], "env_datasets": group,
                           "work_dtype": dtype, "paper_root": str(proot), "paper_hash": want}
                    break
            if hit:
                break
        units[unit] = hit or {"kind": "v64", "error": f"no grouping/dtype reproduces {want}"}
        if hit:
            refs[f"ref_{unit}"] = dict(hit)
        print(f"[verify] {unit}: {'OK' if hit else 'FAILED'}", flush=True)

    def ocsdf_fc(proot: Optional[Path], labels: bool, unit_prefix: str, into: dict):
        if proot is None or not proot.exists():
            into[unit_prefix + "_fc"] = {"kind": "v65", "error": f"paper root not found ({proot})"}
            return
        try:
            man = json.loads((proot / "campaign_manifest.json").read_text(encoding="utf-8"))
            dtype = man.get("work_dtype", "float64")
            if bool(man.get("use_labeled_anomalies", False)) != labels:
                print(f"[verify] WARNING {proot}: use_labeled_anomalies != {labels}")
        except Exception:
            dtype = "float64"
        per_ds = {}
        for ds in FC_DATASETS:
            sp = _first_summary(proot / "arms" / "bro", ds, uc.OCSDF_METHOD)
            per_ds[ds] = _stored_hash(sp) if sp else None
            print(f"[verify] {unit_prefix} {ds}: paper cell {sp} hash {per_ds[ds]}", flush=True)
        groups = []
        for group in (list(FC_DATASETS), ["fashionmnist"], ["cifar10"]):
            e = V65Env(group, dummy, dtype, "cpu", dummy, labels=labels, write=False)
            groups.append((group, e.phash))
        both = groups[0][1]
        base_cfg = {"kind": "v65", "work_dtype": dtype, "paper_root": str(proot),
                    "use_labeled_anomalies": labels}
        if all(per_ds[d] == both for d in FC_DATASETS):
            into[unit_prefix + "_fc"] = {**base_cfg, "datasets": list(FC_DATASETS),
                                         "env_datasets": list(FC_DATASETS), "paper_hash": both}
        else:
            for group, h in groups[1:]:
                ds = group[0]
                into[f"{unit_prefix}_{ds}"] = (
                    {**base_cfg, "datasets": group, "env_datasets": group, "paper_hash": h}
                    if per_ds[ds] == h else
                    {"kind": "v65", "error": f"no grouping reproduces {per_ds[ds]}"})

    lab: Dict[str, dict] = {}
    ocsdf_fc(Path(args.paper_ocsdf_fc).expanduser(), True, "ocsdf", lab)
    for k, cfg in lab.items():
        units[k] = cfg
        if "error" not in cfg:
            refs["ref_" + k.replace("ocsdf", "ocsdflab", 1)] = dict(cfg)
    pure: Dict[str, dict] = {}
    ocsdf_fc(_discover_pure_fc(args.paper_ocsdfpure_fc), False, "ocsdfpure", pure)
    for k, cfg in pure.items():
        refs["ref_" + k] = cfg
    for k, cfg in {**units, **refs}.items():
        if k.startswith(("ocsdf", "ref_ocsdf")):
            print(f"[verify] {k}: {'OK' if 'error' not in cfg else 'FAILED ' + cfg['error']}")
    return units, refs


def verify_c100_child(args) -> None:
    """Child process (cifar100_protocol.install is single-shot): one paper arm."""
    arm = args.arm
    proot = Path(args.paper_c100).expanduser()
    mp = proot / arm / "c100_manifest.json"
    try:
        man = json.loads(mp.read_text(encoding="utf-8"))
        want = man.get("protocol_hash")
        dtype = (man.get("protocol") or {}).get("work_dtype", "float32")
    except Exception:
        want, dtype = None, "float32"
    dummy = Path("/nonexistent/unseen_verify")
    e = C100Env(arm, dummy, dtype, "cpu", dummy, write=False)
    res = ({"kind": "c100", "arm": arm, "datasets": ["cifar100"], "work_dtype": dtype,
            "paper_root": str(proot), "paper_hash": want}
           if want and e.phash == want else
           {"kind": "c100", "arm": arm, "error": f"computed {e.phash}, stored {want} ({mp})"})
    print("VERIFY_RESULT " + json.dumps(res))


def _run_c100_child(args, arm: str) -> dict:
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--phase", "verify-c100",
           "--arm", arm, "--paper-c100", str(args.paper_c100)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    line = [l for l in out.stdout.splitlines() if l.startswith("VERIFY_RESULT ")]
    if not line:
        print(out.stdout[-2000:], out.stderr[-4000:])
        return {"kind": "c100", "arm": arm, "error": "verify subprocess failed"}
    return json.loads(line[-1][len("VERIFY_RESULT "):])


def verify_splits(args, datasets=uc.DATASETS) -> Dict[str, dict]:
    """(a) study split with every anomaly class eligible == paper split, bit for
    bit; (b) for every round: same normals (train and validation), same pool
    size, pool and validation anomalies only from the seen class(es)."""
    import runner as base
    if "split" in _PATCHED:
        raise RuntimeError("verify_splits must run without the study patch installed")
    orig = base._split_one_class
    res: Dict[str, dict] = {}
    for ds in datasets:
        t0 = time.time()
        ytr = fine_labels(ds, "train", args.data_root)
        yte = fine_labels(ds, "test", args.data_root)
        kind = uc.KIND_OF[ds]
        cm = coarse_of_fine(args.data_root) if kind == "c100" else None
        classes = range(uc.N_CLASSES[ds]) if not args.smoke else range(min(4, uc.N_CLASSES[ds]))
        n_all = n_round = 0
        for c in classes:
            for s in SEEDS:
                o = orig(ytr, yte, c, s)
                a = study_split(ytr, yte, c, s, base=base, kind=kind, rnd=1, coarse=cm, mode="all")
                if not all(np.array_equal(x, y) for x, y in zip(o, a)):
                    raise RuntimeError(f"{ds} c{c} s{s}: mode='all' split differs from the paper")
                n_all += 1
                y_o = o[0]
                pos_o = np.sort(o[2][y_o[o[2]] == 1])
                nlab_o = int((y_o[o[2]] == -1).sum())
                vn_o = o[3][y_o[o[3]] == 1]
                va_o = o[3][y_o[o[3]] == -1]
                for r in uc.task_rounds(kind):
                    st = study_split(ytr, yte, c, s, base=base, kind=kind, rnd=r, coarse=cm)
                    seen = np.asarray(uc.seen_set(ds, c, s, r, cm)["seen_fine"])
                    yy = st[0]
                    lab = st[2][yy[st[2]] == -1]
                    ok = (np.array_equal(np.sort(st[2][yy[st[2]] == 1]), pos_o)
                          and len(lab) == nlab_o
                          and bool(np.isin(ytr[lab], seen).all())
                          and np.array_equal(st[3][yy[st[3]] == 1], vn_o)
                          and np.array_equal(st[3][yy[st[3]] == -1],
                                             va_o[np.isin(ytr[va_o], seen)])
                          and np.array_equal(st[1], o[1]))
                    if not ok:
                        raise RuntimeError(f"{ds} c{c} s{s} r{r}: study split check failed")
                    n_round += 1
        res[ds] = {"ok": True, "paper_identical_checks": n_all, "round_checks": n_round,
                   "seconds": round(time.time() - t0, 1)}
        print(f"[verify] splits {ds}: {n_all} paper-identical, {n_round} round checks OK "
              f"({res[ds]['seconds']} s)", flush=True)
    return res


def do_verify(args) -> None:
    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        return _verify_smoke(args)
    units, refs = verify_fc(args)
    for unit, arm in C100_STUDY_ARMS.items():
        units[unit] = _run_c100_child(args, arm)
        print(f"[verify] {unit}: {'OK' if 'error' not in units[unit] else 'FAILED'} "
              f"{json.dumps(units[unit])}", flush=True)
    for ref, arm in C100_REF_ARMS.items():
        refs[ref] = _run_c100_child(args, arm)
        print(f"[verify] {ref}: {'OK' if 'error' not in refs[ref] else 'FAILED'}", flush=True)
    splits = verify_splits(args)
    ok = all("error" not in v for v in units.values()) and all(v["ok"] for v in splits.values())
    blob = {"version": STUDY_VERSION, "ok": ok, "created_unix": time.time(),
            "units": units, "references": refs, "splits": splits}
    _atomic_json(blob, args.out_root / "verified.json")
    bad_refs = [k for k, v in refs.items() if "error" in v]
    print(f"\nverified.json written to {args.out_root} | main units match the paper: {ok}")
    if bad_refs:
        print(f"references NOT available (their re-scoring is skipped): {', '.join(bad_refs)}\n"
              f"  pass the right paper root (--paper-ocsdfpure-fc / --paper-c100 ...) and "
              f"re-run verify to add them")
    if not ok:
        sys.exit(1)


def _verify_smoke(args) -> None:
    """Rehearsal on fake data: paper roots are produced by --phase smoke-paper."""
    sp = args.out_root / "_smoke_paper"
    units = {
        "dlm_fashionmnist": {"kind": "v64", "datasets": ["fashionmnist"], "work_dtype": "float32"},
        "dlm_cifar10": {"kind": "v64", "datasets": ["cifar10"], "work_dtype": "float32"},
        "ocsdf_fc": {"kind": "v65", "datasets": list(FC_DATASETS), "work_dtype": "float32",
                     "use_labeled_anomalies": True},
        "dlm_cifar100": {"kind": "c100", "arm": "dlm_bro_radius", "datasets": ["cifar100"],
                         "work_dtype": "float32"},
        "ocsdf_cifar100": {"kind": "c100", "arm": "ocsdf_bro_labels", "datasets": ["cifar100"],
                           "work_dtype": "float32"},
    }
    refs = {}
    for name, cfg in units.items():
        refs["ref_" + name.replace("ocsdf", "ocsdflab", 1)] = dict(cfg, paper_root=str(sp / name))
    refs["ref_ocsdfpure_fc"] = dict(units["ocsdf_fc"], use_labeled_anomalies=False,
                                    paper_root=str(sp / "ocsdfpure_fc"))
    refs["ref_ocsdfpure_cifar100"] = {"kind": "c100", "arm": "ocsdf_bro_pure",
                                      "datasets": ["cifar100"], "work_dtype": "float32",
                                      "paper_root": str(sp / "c100")}
    for k in ("ref_dlm_cifar100", "ref_ocsdflab_cifar100"):
        refs[k]["paper_root"] = str(sp / "c100")
    splits = verify_splits(args)
    _atomic_json({"version": STUDY_VERSION, "ok": True, "smoke": True, "units": units,
                  "references": refs, "splits": splits, "created_unix": time.time()},
                 args.out_root / "verified.json")
    print("smoke verified.json written")


def load_verified(out: Path) -> dict:
    p = out / "verified.json"
    if not p.exists():
        sys.exit(f"{p} missing: run  python3 heldout/exp_heldout.py --phase verify  first")
    v = json.loads(p.read_text(encoding="utf-8"))
    if not v.get("ok"):
        sys.exit(f"{p}: verify did not pass; fix that before running")
    return v


# =============================================================================
# Tasks, queue and status
# =============================================================================

def all_tasks(v: dict, smoke: bool = False) -> List[str]:
    refs = [r for r, cfg in v["references"].items() if "error" not in cfg]
    main: List[str] = []
    rmax = 1 if smoke else max(uc.N_ROUNDS.values())
    for r in range(1, rmax + 1):
        for unit, cfg in v["units"].items():
            kind = "c100" if cfg["kind"] == "c100" else "fc"
            if r <= uc.N_ROUNDS[kind]:
                main.append(f"{unit}:r{r:02d}")
    return refs + main


def task_cells_static(v: dict, task: str, smoke: bool = False) -> List[Tuple[str, int, int]]:
    unit = task.split(":")[0]
    cfg = v["references"][unit] if task.startswith("ref_") else v["units"][unit]
    seeds = [0] if smoke else list(SEEDS)
    if cfg["kind"] == "c100":
        cls = [0, 1] if smoke else list(range(100))
        return [("cifar100", c, s) for c in cls for s in seeds]
    cls = [0, 1] if smoke else list(range(10))
    return [(d, c, s) for d in cfg["datasets"] for c in cls for s in seeds]


def task_progress(v: dict, out: Path, task: str, smoke: bool = False) -> Dict[str, Tuple[int, int]]:
    """(done, total) per phase, from the artefacts on disk."""
    cells = task_cells_static(v, task, smoke)
    if task.startswith("ref_"):
        n = sum((uc.ref_dir(out, task, d, c, s) / uc.EVAL_JSON).exists() for d, c, s in cells)
        return {"ref": (n, len(cells))}
    unit, rr = task.split(":")
    cfg = v["units"][unit]
    root = uc.round_root(out, unit, int(rr[1:]))
    arm = cfg.get("arm")
    det = uc.detector_name(cfg["kind"], arm)
    tr = ev = ti = 0
    for d, c, s in cells:
        r = uc.run_dir(cfg["kind"], root, arm, d, c, s)
        t = uc.tight_dir(cfg["kind"], root, arm, d, c, s)
        tr += (r / "summary.json").exists() and (r / det).exists()
        ev += (r / "test_metrics.json").exists() and (r / uc.EVAL_JSON).exists()
        ti += (t / "samples.csv").exists() or (t / "skipped.json").exists()
    n = len(cells)
    return {"train": (tr, n), "eval": (ev, n), "tightness": (ti, n)}


def _qfile(out: Path, sub: str, task: str) -> Path:
    return out / "queue" / sub / (task.replace(":", "__") + ".json")


def claim_next(out: Path, tasks: List[str], job_id: str) -> Optional[str]:
    for t in tasks:
        if _qfile(out, "done", t).exists() or _qfile(out, "failed", t).exists():
            continue
        p = _qfile(out, "claims", t)
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps({"task": t, "job": str(job_id), "host": os.uname().nodename,
                                 "t": time.time()}))
        return t
    return None


def claim_set(out: Path, task: str, job_id: str) -> None:
    _atomic_json({"task": task, "job": str(job_id), "host": os.uname().nodename,
                  "t": time.time()}, _qfile(out, "claims", task))


def release(out: Path, task: str) -> None:
    try:
        _qfile(out, "claims", task).unlink()
    except FileNotFoundError:
        pass


def mark(out: Path, sub: str, task: str, info: dict) -> None:
    _atomic_json({"task": task, "t": time.time(), **info}, _qfile(out, sub, task))


def live_job_ids() -> Optional[set]:
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    try:
        r = subprocess.run(["squeue", "-h", "-u", user, "-o", "%i"], capture_output=True,
                           text=True, timeout=60)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return {x.strip().split("_")[0] for x in r.stdout.split() if x.strip()}


def release_stale(out: Path) -> int:
    live = live_job_ids()
    if live is None:
        print("[queue] squeue unavailable; stale claims not checked")
        return 0
    n = 0
    for p in sorted((out / "queue" / "claims").glob("*.json")):
        try:
            job = str(json.loads(p.read_text(encoding="utf-8")).get("job"))
        except Exception:
            job = ""
        if job not in live:
            p.unlink(missing_ok=True)
            n += 1
            print(f"[queue] released stale claim {p.stem} (job {job} not in squeue)")
    return n


class CostLog:
    def __init__(self, out: Path, unit: str, worker: int, job: str):
        self.dir = out / "costs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.unit = unit
        self.path = self.dir / f"{unit}__w{worker}__job{job}.jsonl"
        self.own: Dict[str, List[float]] = {}
        self.pooled: Dict[str, List[float]] = {}
        for p in self.dir.glob(f"{unit}__*.jsonl"):
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    d = json.loads(line)
                    self.pooled.setdefault(d["phase"], []).append(float(d["s"]))
            except Exception:
                continue

    def record(self, phase: str, seconds: float) -> None:
        self.own.setdefault(phase, []).append(seconds)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"phase": phase, "s": round(seconds, 2)}) + "\n")

    def estimate(self, phase: str) -> float:
        if self.own.get(phase):
            return statistics.median(self.own[phase][-10:])
        if self.pooled.get(phase):
            return statistics.median(self.pooled[phase][-200:])
        return DEFAULT_EST[phase]


def unit_of(task: str) -> str:
    return task.split(":")[0]


def do_plan(args) -> None:
    v = load_verified(args.out_root)
    tasks = all_tasks(v, args.smoke)
    print(f"study {STUDY_VERSION} | out {args.out_root}")
    print("\nmain units (paper hash verified):")
    for u, cfg in v["units"].items():
        kind = "c100" if cfg["kind"] == "c100" else "fc"
        n = len(task_cells_static(v, f"{u}:r01", args.smoke))
        print(f"  {u:18s} {cfg['kind']:4s} {','.join(cfg['datasets']):22s} dtype {cfg['work_dtype']:8s} "
              f"{uc.N_ROUNDS[kind]:2d} rounds x {n:3d} cells = {uc.N_ROUNDS[kind] * n:5d} runs "
              f"(train + eval + tightness each)")
    print("\nreferences (paper models re-scored on the full test set, no training):")
    for r, cfg in v["references"].items():
        st = "OK " + str(cfg.get("paper_root")) if "error" not in cfg else "MISSING: " + cfg["error"]
        print(f"  {r:24s} {st}")
    tot = sum(len(task_cells_static(v, t, args.smoke)) for t in tasks if not t.startswith("ref_"))
    print(f"\n{len(tasks)} tasks, {tot} training runs (each also evaluated and attacked), "
          f"claimed in this order:\n  " + " ".join(tasks))


def do_status(args) -> None:
    v = load_verified(args.out_root)
    out = args.out_root
    tasks = all_tasks(v, args.smoke)
    pooled: Dict[Tuple[str, str], List[float]] = {}
    for p in (out / "costs").glob("*.jsonl"):
        unit = p.name.split("__")[0]
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
                pooled.setdefault((unit, d["phase"]), []).append(float(d["s"]))
            except Exception:
                pass
    remaining_s = 0.0
    totals: Dict[str, List[int]] = {}
    print(f"{'task':28s} {'train':>11s} {'eval':>11s} {'tight/ref':>11s}  state")
    for t in tasks:
        prog = task_progress(v, out, t, args.smoke)
        state = ("done" if _qfile(out, "done", t).exists() else
                 "FAILED" if _qfile(out, "failed", t).exists() else "")
        cp = _qfile(out, "claims", t)
        if cp.exists():
            try:
                state = (state + " claimed by job " + json.loads(cp.read_text())["job"]).strip()
            except Exception:
                state = (state + " claimed").strip()
        cols = []
        for ph in ("train", "eval", "tightness") if not t.startswith("ref_") else ("ref",):
            dn, n = prog[ph]
            totals.setdefault(ph, [0, 0])
            totals[ph][0] += dn
            totals[ph][1] += n
            cols.append(f"{dn:5d}/{n:<5d}")
            est = pooled.get((unit_of(t), ph))
            remaining_s += (n - dn) * (statistics.median(est) if est else DEFAULT_EST[ph])
        if t.startswith("ref_"):
            cols = ["", "", cols[0]]
        print(f"{t:28s} {cols[0]:>11s} {cols[1]:>11s} {cols[2]:>11s}  {state}")
    print("\ntotals: " + "  ".join(f"{ph} {a}/{b}" for ph, (a, b) in totals.items()))
    par = max(1, args.chains * args.workers)
    print(f"remaining work ~{remaining_s / 3600:.0f} process-hours; with {args.chains} jobs x "
          f"{args.workers} workers ~{remaining_s / 3600 / par:.0f} h wall-clock "
          f"(rough: GPU sharing slows each worker; measured times replace the defaults "
          f"as cells finish)")
    nfail = len(list((out / "queue" / "failed").glob("*.json")))
    if nfail:
        print(f"{nfail} failed task(s): see <task root>/errors_w*.jsonl, fix, then "
              f"--phase retry-failed and --phase job")


# =============================================================================
# Worker and job
# =============================================================================

class Budget:
    def __init__(self, hours: float):
        self.t0, self.limit = time.time(), max(0.0, hours * 3600.0)

    @property
    def remaining(self) -> float:
        return self.limit - (time.time() - self.t0)


def build_task(task: str, v: dict, args):
    if task.startswith("ref_"):
        cfg = v["references"][task]
        if "error" in cfg:
            raise RuntimeError(f"{task} not verified: {cfg['error']}")
        return RefTask(task, cfg, args.out_root, args.device, args.data_root, args.smoke)
    unit, rr = task.split(":")
    return StudyTask(unit, v["units"][unit], args.out_root, int(rr[1:]), args.device,
                     args.data_root, args.smoke)


def do_work(args) -> None:
    v = load_verified(args.out_root)
    budget = Budget(args.max_hours - args.reserve_min / 60.0)
    t = build_task(args.task, v, args)
    root = uc.round_root(args.out_root, *args.task.split(":r")) if ":" in args.task else \
        args.out_root / "reference" / args.task
    root.mkdir(parents=True, exist_ok=True)
    cells = t.cells()
    mine = cells[args.worker::args.num_workers]
    costs = CostLog(args.out_root, unit_of(args.task), args.worker, args.job_id)
    errs = root / f"errors_w{args.worker}.jsonl"
    print(f"[{STUDY_VERSION}] task {args.task} worker {args.worker}/{args.num_workers}: "
          f"{len(mine)} of {len(cells)} cells | hash {t.env.phash} | root {root}", flush=True)
    parked, nerr = False, 0
    for phase in t.phases:
        todo = [c for c in mine if not t.is_done(phase, c)]
        print(f"\n=== {phase}: {len(todo)} of {len(mine)} cells to do ===", flush=True)
        for i, cell in enumerate(todo, 1):
            est = costs.estimate(phase)
            if budget.remaining < 1.25 * est:
                print(f"  [BUDGET] parking before {phase} {cell}; "
                      f"{max(0.0, budget.remaining) / 3600:.2f} h left, estimate {est:.0f} s",
                      flush=True)
                parked = True
                break
            print(f"  [{i}/{len(todo)}] {phase} {cell}  {budget.remaining / 3600:.2f} h left",
                  flush=True)
            t0 = time.time()
            try:
                t.run(phase, cell)
                costs.record(phase, time.time() - t0)
            except KeyboardInterrupt:
                print("[INTERRUPT]")
                raise
            except Exception as exc:
                nerr += 1
                with errs.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"phase": phase, "cell": list(cell), "error": repr(exc),
                                         "job": args.job_id, "ts": time.time()}) + "\n")
                print(f"  [ERROR] {phase} {cell}: {exc!r}", flush=True)
                traceback.print_exc()
        if parked:
            break
    left = sum(1 for ph in t.phases for c in mine if not t.is_done(ph, c))
    print("WORKER_RESULT " + json.dumps({"task": args.task, "worker": args.worker,
                                         "remaining": left, "parked": parked,
                                         "errors": nerr}), flush=True)


def _worker_result(log: Path) -> Optional[dict]:
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        if line.startswith("WORKER_RESULT "):
            return json.loads(line[len("WORKER_RESULT "):])
    return None


def run_task_workers(args, task: str, hours: float) -> dict:
    K = max(1, int(args.workers))
    logdir = args.out_root / "logs" / task.replace(":", "__")
    logdir.mkdir(parents=True, exist_ok=True)
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, cpus // K)),
               MKL_NUM_THREADS=str(max(1, cpus // K)), PYTHONUNBUFFERED="1")
    procs = []
    for i in range(K):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        log = logdir / f"w{i}_job{args.job_id}_{stamp}.log"
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--phase", "work",
               "--task", task, "--worker", str(i), "--num-workers", str(K),
               "--max-hours", f"{hours:.4f}", "--reserve-min", str(args.worker_reserve_min),
               "--out-root", str(args.out_root), "--data-root", str(args.data_root),
               "--device", args.device, "--job-id", str(args.job_id)]
        if args.smoke:
            cmd.append("--smoke")
        fh = log.open("w", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env), fh, log))
        print(f"  worker {i}: pid {procs[-1][0].pid} log {log}", flush=True)
        time.sleep(3)

    def _term(signum, frame):                     # forward SIGTERM to the workers
        for p, _, _ in procs:
            if p.poll() is None:
                p.terminate()
        raise SystemExit(143)

    old = signal.signal(signal.SIGTERM, _term)
    agg = {"remaining": 0, "parked": False, "errors": 0, "crashed": []}
    try:
        for i, (p, fh, log) in enumerate(procs):
            rc = p.wait()
            fh.close()
            r = _worker_result(log)
            if rc != 0 or r is None:
                agg["crashed"].append({"worker": i, "rc": rc, "log": str(log)})
                continue
            agg["remaining"] += int(r["remaining"])
            agg["parked"] |= bool(r["parked"])
            agg["errors"] += int(r["errors"])
    finally:
        signal.signal(signal.SIGTERM, old)
    return agg


def do_job(args) -> None:
    """Job body.  Prints exactly one 'JOB_NEXT:' line (for a calling shell script)."""
    v = load_verified(args.out_root)
    out = args.out_root
    tasks = all_tasks(v, args.smoke)
    budget = Budget(args.max_hours - args.reserve_min / 60.0)
    task = args.task or None
    if task:
        claim_set(out, task, args.job_id)
    while True:
        if task is None:
            if budget.remaining < args.min_task_hours * 3600:
                print("JOB_NEXT: RESUBMIT -")
                return
            task = claim_next(out, tasks, args.job_id)
            if task is None:
                alldone = all(_qfile(out, "done", t).exists() for t in tasks)
                print("JOB_NEXT: DONE_ALL" if alldone else "JOB_NEXT: IDLE")
                return
        print(f"\n##### job {args.job_id}: task {task} | {budget.remaining / 3600:.2f} h left "
              f"| {args.workers} workers", flush=True)
        res = run_task_workers(args, task, budget.remaining / 3600.0)
        print(f"##### task {task}: {json.dumps(res)}", flush=True)
        if res["crashed"]:
            mark(out, "failed", task, {"reason": "worker crashed", **res})
            release(out, task)
            print(f"[FAILED] {task}: worker crashed, see {res['crashed']}", flush=True)
            task = None
            continue
        if res["remaining"] == 0:
            mark(out, "done", task, {"job": args.job_id})
            release(out, task)
            print(f"[DONE] {task}", flush=True)
            task = None
            continue
        if res["parked"]:
            print(f"JOB_NEXT: RESUBMIT {task}")
            return
        mark(out, "failed", task, {"reason": "cells raised errors", **res})
        release(out, task)
        print(f"[FAILED] {task}: {res['errors']} cell errors (see errors_w*.jsonl)", flush=True)
        task = None


def do_smoke_paper(args) -> None:
    """Rehearsal only: train/eval the 'paper' cells the smoke references read."""
    v = load_verified(args.out_root)
    if not v.get("smoke"):
        sys.exit("smoke-paper is only for --smoke rehearsals")
    cfg = v["references"][args.task]
    env = make_env(cfg, Path(cfg["paper_root"]), args.device, args.data_root, rnd=None,
                   smoke=True, write=True)
    for cell in env.cells():
        if not env.trained(cell):
            env.train(cell)
        if not (env.run_dir(cell) / "test_metrics.json").exists():
            env.eval_orig(cell)
    print(f"smoke paper cells ready for {args.task}")


def do_retry_failed(args) -> None:
    n = 0
    for p in (args.out_root / "queue" / "failed").glob("*.json"):
        p.unlink()
        n += 1
    print(f"cleared {n} failed marker(s); run --phase job again to retry them")


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", default="plan",
                   choices=("verify", "verify-c100", "plan", "status", "job", "work",
                            "next-task", "claim-transfer", "release-stale", "retry-failed",
                            "list-tasks", "smoke-paper"))
    p.add_argument("--task", default=None)
    p.add_argument("--arm", default=None, help="verify-c100 only")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "3")),
                   help="job: worker processes per task (share the job's GPU)")
    p.add_argument("--chains", type=int, default=int(os.environ.get("CHAINS", "5")),
                   help="status: number of parallel jobs used for the time estimate")
    p.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    p.add_argument("--out-root", type=Path,
                   default=Path(os.environ.get("UNSEEN_OUT", str(DEFAULT_OUT))))
    p.add_argument("--data-root", type=Path,
                   default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-hours", type=float, default=11.5)
    p.add_argument("--reserve-min", type=float, default=15.0)
    p.add_argument("--worker-reserve-min", type=float, default=10.0)
    p.add_argument("--min-task-hours", type=float, default=0.5,
                   help="job: do not claim a new task with less time than this left")
    p.add_argument("--smoke", action="store_true",
                   help="rehearsal on fake data: classes 0-1, seed 0, round 1, tiny attacks")
    for unit in ("dlm_fashionmnist", "dlm_cifar10", "ocsdf_fc", "ocsdfpure_fc", "c100"):
        p.add_argument(f"--paper-{unit.replace('_', '-')}", dest=f"paper_{unit}",
                       type=Path, default=DEFAULT_PAPER[unit])
    a = p.parse_args()
    a.out_root = a.out_root.expanduser().resolve()
    a.data_root = a.data_root.expanduser().resolve()
    return a


def main() -> None:
    args = parse_args()
    ph = args.phase
    if ph == "verify":
        return do_verify(args)
    if ph == "verify-c100":
        return verify_c100_child(args)
    if ph == "plan":
        return do_plan(args)
    if ph == "status":
        return do_status(args)
    if ph == "list-tasks":
        print(" ".join(all_tasks(load_verified(args.out_root), args.smoke)))
        return
    if ph == "next-task":
        t = claim_next(args.out_root, all_tasks(load_verified(args.out_root), args.smoke),
                       args.job_id)
        print(t or "NONE")
        return
    if ph == "claim-transfer":
        if args.task and args.task != "-":
            claim_set(args.out_root, args.task, args.job_id)
        return
    if ph == "release-stale":
        release_stale(args.out_root)
        return
    if ph == "retry-failed":
        return do_retry_failed(args)
    if ph == "smoke-paper":
        return do_smoke_paper(args)
    if args.task is None and ph == "work":
        sys.exit("--task is required for --phase work")
    if ph == "work":
        return do_work(args)
    return do_job(args)


if __name__ == "__main__":
    main()
