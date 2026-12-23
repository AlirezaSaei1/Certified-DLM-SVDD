#!/usr/bin/env python3
"""
exp_unconstrained.py: unconstrained encoders, and AUROC under attack (Table 7).

What does the Lipschitz constraint cost, and how does an unconstrained detector
behave under attack?  Four detector families, all DLM-SVDD (p=2, nu=10), on
Fashion-MNIST, CIFAR-10 and CIFAR-100:

  plain     Trained here.  The architecture of the certifiable encoders
            (PixelUnshuffle, six circular 3x3 convolutions, MaxMin, linear
            head, safe normalization with floor 0.05) with PLAIN, unconstrained
            convolutions and head, trained with the clean DLM-SVDD loss (the
            certified-area loss needs a Lipschitz bound).  Everything else is
            the protocol of the main experiments, run through the same code
            path as CIFAR-100 (cifar100_protocol.py), so data, splits, epochs,
            schedule, selection rule and evaluation are shared.  Each plain
            layer reports its EXACT operator norm, so the certificate still
            runs: it is valid, only loose (global bound = product of the seven
            layer norms).
  bro, lot  the certified detectors, loaded from the main runs
            (exp_encoders.py, exp_cifar100.py).
  resnet50  the unconstrained ResNet-50 + DLM-SVDD base detectors of the
            median-smoothing baseline (unsmoothed), loaded from those runs
            (exp_median_smoothing.py, exp_median_smoothing_cifar100.py).

For every detector the same attack is run on the same test inputs (the test
subset of the certified AUROC: 500 per side, seed 2e6+1000*seed+cls; on
CIFAR-100 all 100 test normals plus 500 anomalies):

  AUROC under attack at eps in {8,16,36,72}/255 (l2, inputs kept in [0,1]):
  each normal input is pushed to look anomalous (score up), each anomaly to look
  normal (score down), by l2 PGD with normalized gradient steps, a cosine step
  schedule (0.5*eps -> 0.02*eps), 100 steps and 3 starts (zero, warm start from
  the previous budget, random), keeping the worst score found per input.
  Independent per-input attacks realize the pairwise worst case, so the result
  upper-bounds the true robust AUROC, while the certified AUROC lower-bounds it.

For the certified families (bro, lot, plain) the run also checks soundness on
every attacked input: the attacked score must lie inside the certified score
interval at that budget.  A violation would be a certificate failure.

Units and phases
----------------
  plain_<ds>            train -> eval (incl. certificate) -> attack
  attack_<fam>_<ds>     attack only, fam in {bro, lot, resnet50}
  ds in {fashionmnist, cifar10, cifar100}

Usage (from src/)
-----------------
    python3 ablations/exp_unconstrained.py --phase verify            # no GPU; checks settings and inputs
    python3 ablations/exp_unconstrained.py --phase plan
    python3 ablations/exp_unconstrained.py --phase all --unit plain_cifar10
    python3 ablations/exp_unconstrained.py --phase all --unit attack_resnet50_cifar10
    python3 ablations/unconstrained_table.py --root runs/unconstrained

The folders of the main runs are given with --encoders-fmnist-root,
--encoders-cifar10-root, --c100-root, --ms-root and --ms-c100-root (defaults:
the folders of the README).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import numpy as np  # noqa: E402

if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
    np.trapz = np.trapezoid  # type: ignore[attr-defined]

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import runner as base  # noqa: E402
import backbones as bk  # noqa: E402
import cifar100_support as c100  # noqa: E402
import cifar100_protocol as proto  # noqa: E402

dlm = base.dlm
VERSION = "1.0-unconstrained"
DATASETS = ("fashionmnist", "cifar10", "cifar100")
N_CLASSES = {"fashionmnist": 10, "cifar10": 10, "cifar100": 100}
SEEDS = (0, 1, 2)
FAMILIES = ("plain", "bro", "lot", "resnet50")
PLAIN_TAU_SN = 0.05      # floor of the safe normalization of the plain encoder (as in the paper)

ATTACK_CFG = {
    "eps": [8 / 255, 16 / 255, 36 / 255, 72 / 255],
    "steps": 100,
    "starts": ["zero", "warm", "random"],
    "step_start_frac": 0.5,
    "step_end_frac": 0.02,
    "schedule": "cosine",
    "norm": "l2",
    "domain": "[0,1]",
    "objective": "normal: maximise score; anomaly: minimise score; keep worst per input",
    "test_subset": "per_side=500, seed=2_000_000+1000*seed+cls",
}
ATTACK_HASH = hashlib.sha256(json.dumps(ATTACK_CFG, sort_keys=True).encode()).hexdigest()[:16]


# =============================================================================
# The plain (unconstrained) arm
# =============================================================================

class PlainCircularConv2d(dlm.SNCircularConv2d):
    """Circular 3x3 conv with its raw weight (no normalisation).  Reports the
    EXACT operator norm of that weight (Sedghi et al., dlm's validated FFT
    routine), so lipschitz_pre() is an honest global bound."""

    KIND = "plain"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.k // 2
        return F.conv2d(F.pad(x, (p, p, p, p), mode="circular"), self.weight, self.bias)

    @torch.no_grad()
    def exact_lipschitz(self) -> float:
        return float(dlm.circular_conv_spectral_norm(self.weight.double(), self.spatial, self.spatial))


class PlainLinear(dlm.SNLinear):
    """Linear head with its raw weight; exact spectral norm as its bound."""

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)

    @torch.no_grad()
    def exact_lipschitz(self) -> float:
        return float(torch.linalg.svdvals(self.weight.double())[0])


class PlainBackbone(bk.OrthoLipschitzBackbone):
    """The architecture of the certifiable encoders with plain convolutions and head."""

    def __init__(self, layer_kind: str = "plain", in_ch: int = 1, width: int = 32,
                 feat_dim: int = 128, tau_sn: float = PLAIN_TAU_SN, bjorck_head: bool = False,
                 layer_kwargs=None):
        super().__init__("plain", in_ch=in_ch, width=width, feat_dim=feat_dim, tau_sn=tau_sn,
                         bjorck_head=False, layer_kwargs=layer_kwargs)
        self.stack[16] = PlainLinear(4 * width * 16, feat_dim)


bk.LAYER_KINDS["plain"] = PlainCircularConv2d
bk.BACKBONE_SPECS["plain"] = {
    "kind": "plain", "family": "unconstrained (plain convolutions and head)",
    "layer_kwargs": {}, "requires": None, "cite": "this work (unconstrained control)",
    "note": "No Lipschitz constraint; exact layer norms give an honest global bound. "
            f"Safe-normalization floor {PLAIN_TAU_SN:g}.",
}
_ORIG_BUILD = bk.build_backbone


def _build_backbone(name, in_ch, width, feat_dim, tau_sn, bjorck_head=False, layer_overrides=None):
    if name == "plain":
        # The plain encoder keeps the floor 0.05 whatever base.CFG["tau_sn"] is.
        return PlainBackbone("plain", in_ch=in_ch, width=width, feat_dim=feat_dim, tau_sn=PLAIN_TAU_SN)
    return _ORIG_BUILD(name, in_ch, width, feat_dim, tau_sn, bjorck_head, layer_overrides)


bk.build_backbone = _build_backbone   # rebuild_backbone and cifar100_protocol look it up at call time


# =============================================================================
# Paths
# =============================================================================

def unit_list() -> List[str]:
    return [f"plain_{d}" for d in DATASETS] + [f"attack_{f}_{d}" for f in ("bro", "lot", "resnet50")
                                              for d in DATASETS]


def parse_unit(unit: str) -> Tuple[str, str]:
    if unit.startswith("plain_"):
        return "plain", unit[len("plain_"):]
    _, fam, ds = unit.split("_", 2)
    return fam, ds


def plain_root(o, ds: str) -> Path:
    return o.out_root / "plain" / ds


def detector_path(o, fam: str, ds: str, cls: int, seed: int) -> Path:
    cell = f"c{cls}_s{seed}"
    if fam == "plain":
        return base.cell_dir(plain_root(o, ds), ds, "clean", cls, seed) / "detector_v63.pt"
    if fam in ("bro", "lot"):
        if ds == "cifar100":
            return o.c100_root / f"dlm_{fam}_radius" / "runs" / ds / "radius_integral_b0.5" / cell / "detector_v63.pt"
        root = o.encoders_fmnist_root if ds == "fashionmnist" else o.encoders_cifar10_root
        return root / "backbones" / fam / "runs" / ds / "radius_integral_b0.5" / cell / "detector_v63.pt"
    root = o.ms_c100_root if ds == "cifar100" else o.ms_root
    return root / "base_models" / "resnet50_clean_dlm" / ds / cell / "detector_v63.pt"


def attack_path(o, fam: str, ds: str, cls: int, seed: int) -> Path:
    return o.out_root / "attack" / fam / ds / f"c{cls}_s{seed}.json"


def attack_cells(o, fam: str, ds: str) -> List[Tuple[int, int]]:
    if fam == "resnet50" and ds == "cifar100":
        # only the classes the smoothing baseline trained (every fifth by default)
        d = detector_path(o, fam, ds, 0, 0).parent.parent
        cells = []
        for p in sorted(d.glob("c*_s*/detector_v63.pt")):
            c, s = p.parent.name.split("_")
            cells.append((int(c[1:]), int(s[1:])))
        return sorted(cells)
    return [(c, s) for c in range(N_CLASSES[ds]) for s in SEEDS]


# =============================================================================
# Plain training/evaluation through runner.py
# =============================================================================

def plain_setup(o, ds: str, write: bool = True):
    c100.install(base, ocsdf_mod=None, label_mode="fine")
    policy = proto.epoch_policy_for(ds)                     # {} for FMNIST/CIFAR-10
    spec = proto.install(base, dlm, bk, arm="plain", loss="clean", work_dtype="float32",
                         epochs=policy.get("epochs"), eval_every=policy.get("eval_every"))
    ns = c100.make_args(datasets=[ds], classes=list(range(N_CLASSES[ds])), seeds=list(SEEDS),
                        data_root=o.data_root, out_root=plain_root(o, ds), device=o.device,
                        phase="all", tightness_per_side=50, tightness_batch=16,
                        include_fallback_tightness=False, run_module_self_test=False)
    phash = base.protocol_hash(ns)
    if write:
        root = plain_root(o, ds)
        root.mkdir(parents=True, exist_ok=True)
        mp = root / "unconstrained_manifest.json"
        if mp.exists():
            old = json.loads(mp.read_text())
            if old.get("protocol_hash") != phash:
                raise RuntimeError(f"{mp}: stored hash {old.get('protocol_hash')} != {phash}")
        else:
            base.atomic_json({"protocol_hash": phash, "protocol": spec, "version": VERSION,
                              "cfg": {k: (list(v) if isinstance(v, tuple) else v)
                                      for k, v in base.CFG.items()},
                              "plain_tau_sn": PLAIN_TAU_SN,
                              "created_unix": time.time()}, mp)
    return ns, phash, spec


# =============================================================================
# Attack
# =============================================================================

def load_any(fam: str, path: Path, device):
    if fam == "resnet50":
        import exp_median_smoothing as ms
        ms.import_dlm([HERE])
        model, svdd, meta = ms.load_detector(path, device)
    else:
        model, svdd, meta = dlm.load_detector(path, device=str(device))
    svdd.synchronize_exact_state()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, svdd, meta


def make_score_fn(model, svdd):
    def score(x):
        return svdd.decision_function_torch(model(x)).double().view(-1)
    return score


def pgd_attack(score_fn, x, y, eps, steps, batch, seed, warm=None):
    """Worst score per input within the l2 ball of radius eps (inputs in [0,1])."""
    dev = x.device
    sign = torch.where(y.to(dev) == 1, 1.0, -1.0).double()     # normal: up, anomaly: down
    n = len(x)
    best_obj = torch.empty(n, dtype=torch.float64, device=dev)
    best_delta = torch.zeros_like(x)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    starts = list(ATTACK_CFG["starts"])
    if warm is None:
        starts = ["zero", "random", "random"]
    for b0 in range(0, n, batch):
        b1 = min(n, b0 + batch)
        xb, sg = x[b0:b1], sign[b0:b1]
        with torch.no_grad():
            bo = sg * score_fn(xb)
        bd = torch.zeros_like(xb)
        for st in starts:
            if st == "zero":
                d = torch.zeros_like(xb)
            elif st == "warm":
                d = warm[b0:b1].clone()
                nr = d.flatten(1).norm(dim=1).clamp_min(1e-20)
                d = d * torch.clamp(eps / nr, max=1.0).view(-1, *([1] * (d.ndim - 1)))
            else:
                r = torch.randn(xb.shape, generator=gen).to(dev)
                r = r / r.flatten(1).norm(dim=1).clamp_min(1e-20).view(-1, *([1] * (r.ndim - 1)))
                d = r * eps * torch.rand(len(xb), generator=gen).to(dev).view(-1, *([1] * (r.ndim - 1)))
            d = torch.clamp(xb + d, 0, 1) - xb
            for t in range(steps):
                frac = ATTACK_CFG["step_end_frac"] + 0.5 * (ATTACK_CFG["step_start_frac"] - ATTACK_CFG["step_end_frac"]) \
                    * (1 + math.cos(math.pi * t / steps))
                d.requires_grad_(True)
                with torch.enable_grad():
                    s = score_fn(xb + d)
                    obj = sg * s
                    (g,) = torch.autograd.grad(obj.sum(), d)
                with torch.no_grad():
                    better = obj.detach() > bo
                    bo = torch.where(better, obj.detach(), bo)
                    bd[better] = d.detach()[better]
                    gn = g.flatten(1).norm(dim=1).clamp_min(1e-30).view(-1, *([1] * (g.ndim - 1)))
                    d = d.detach() + frac * eps * g / gn
                    nr = d.flatten(1).norm(dim=1).clamp_min(1e-20).view(-1, *([1] * (d.ndim - 1)))
                    d = d * torch.clamp(eps / nr, max=1.0)
                    d = torch.clamp(xb + d, 0, 1) - xb
            with torch.no_grad():
                obj = sg * score_fn(xb + d)
                better = obj > bo
                bo = torch.where(better, obj, bo)
                bd[better] = d[better]
        best_obj[b0:b1] = bo
        best_delta[b0:b1] = bd
    # independent re-check of every returned perturbation
    with torch.no_grad():
        s_chk = torch.cat([score_fn(x[i:i + batch] + best_delta[i:i + batch]) for i in range(0, n, batch)])
    norms = best_delta.flatten(1).norm(dim=1)
    xa = x + best_delta
    valid = {"max_norm_over_eps": float((norms / eps).max()),
             "domain_ok": bool((xa.min() >= -1e-6) and (xa.max() <= 1 + 1e-6)),
             "recheck_max_abs_diff": float((s_chk - sign * best_obj).abs().max())}
    return (sign * best_obj).detach(), best_delta.detach(), valid


def auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    yn = y.cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    sn = s.cpu().numpy() if isinstance(s, torch.Tensor) else np.asarray(s)
    return float(roc_auc_score((yn == -1).astype(np.int64), sn))


def attack_one(o, fam: str, ds: str, cls: int, seed: int, device) -> dict:
    out_p = attack_path(o, fam, ds, cls, seed)
    if out_p.exists():
        r = json.loads(out_p.read_text())
        if r.get("attack_hash") != ATTACK_HASH:
            raise RuntimeError(f"{out_p}: attack settings changed; use a new --out-root")
        return r
    det = detector_path(o, fam, ds, cls, seed)
    if not det.exists():
        raise FileNotFoundError(f"missing detector {det}")
    model, svdd, meta = load_any(fam, det, device)
    data = base.load_data(ds, cls, seed, o.data_root)
    x, y, _ = base.fixed_split_subset(data, "test", int(base.CFG["test_cert_per_side"]),
                                      subset_seed=2_000_000 + 1000 * int(seed) + int(cls))
    x = x.to(device)
    score = make_score_fn(model, svdd)
    batch = o.batch_resnet if fam == "resnet50" else o.batch_small
    with torch.no_grad():
        s0 = torch.cat([score(x[i:i + batch]) for i in range(0, len(x), batch)])
    row = {"complete": True, "attack_hash": ATTACK_HASH, "attack_cfg": ATTACK_CFG, "version": VERSION,
           "family": fam, "dataset": ds, "class": int(cls), "seed": int(seed), "detector": str(det),
           "n_inputs": int(len(x)), "n_normal": int((y == 1).sum()), "n_anomaly": int((y == -1).sum()),
           "n_params": int(sum(p.numel() for p in model.parameters())),
           "clean_auc_subset": auroc(y, s0)}

    cert = None
    if fam != "resnet50":
        Z, R = base._extract_x_features_pre(model, x.cpu(), device)
        L = float(model.lipschitz_pre())
        cert = dlm.RBFCertifier(svdd, L_pre=L, tau_sn=float(model.tau_sn),
                                eps_max=max(2.0, 4.0 * max(ATTACK_CFG["eps"])))
        f_c, dists = cert.scores_and_dists(Z)
        row["L_pre"] = L

    warm = None
    t0 = time.time()
    for eps in ATTACK_CFG["eps"]:
        e = int(round(eps * 255))
        s_adv, delta, valid = pgd_attack(score, x, y, eps, int(ATTACK_CFG["steps"]), batch,
                                         seed=hash((fam, ds, cls, seed, e)) & 0x7FFFFFFF, warm=warm)
        warm = delta
        row[f"attacked_auc_{e}"] = auroc(y, s_adv)
        row[f"attack_valid_{e}"] = valid
        if cert is not None:
            lo, hi = cert.score_intervals(f_c, dists, R, float(eps))
            lo, hi = lo.detach().cpu().double(), hi.detach().cpu().double()
            sa = s_adv.cpu()
            tol = 1e-6 * (1.0 + sa.abs())
            out_lo, out_hi = sa < lo - tol, sa > hi + tol
            row[f"cauc_{e}"] = float(dlm.RBFCertifier.interval_certified_auc(
                lo.numpy(), hi.numpy(), y.cpu().numpy()))
            row[f"interval_violations_{e}"] = int((out_lo | out_hi).sum())
            row[f"interval_max_excess_{e}"] = float(torch.cat([(lo - sa)[out_lo], (sa - hi)[out_hi],
                                                               torch.zeros(1, dtype=torch.float64)]).max())
    row["attack_runtime_sec"] = time.time() - t0
    out_p.parent.mkdir(parents=True, exist_ok=True)
    base.atomic_json(row, out_p)
    del model, svdd, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


# =============================================================================
# verify / plan / run
# =============================================================================

def _norm_cfg(d: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


def verify_child(o) -> None:
    """One dataset per process (proto.install is single-shot)."""
    ds = o.dataset
    ns, phash, spec = plain_setup(o, ds, write=False)
    res = {"dataset": ds, "plain_hash": phash, "epochs": base.CFG["epochs"], "eval_every": base.CFG["eval_every"]}
    if ds == "cifar100":
        mp = o.c100_root / "dlm_bro_clean" / "c100_manifest.json"
        want = json.loads(mp.read_text()).get("protocol_hash") if mp.exists() else None
        res.update(reference=str(mp), reference_hash=want, ok=bool(want) and want == phash,
                   check="protocol hash equals that of the CIFAR-100 BRO clean-loss runs "
                         "(the hash covers all settings except the encoder)")
    else:
        root = o.encoders_fmnist_root if ds == "fashionmnist" else o.encoders_cifar10_root
        mp = root / "campaign_manifest.json"
        ref = (json.loads(mp.read_text()).get("cfg") or {}) if mp.exists() else {}
        cur = _norm_cfg(base.CFG)
        diff = sorted(k for k in set(ref) | set(cur) if ref.get(k) != cur.get(k))
        res.update(reference=str(mp), cfg_differences=diff, ok=bool(ref) and not diff,
                   check="every runner.CFG value equals that of the exp_encoders.py run")
    print("VERIFY_RESULT " + json.dumps(res))


def do_verify(o) -> None:
    import subprocess
    results, ok = {}, True
    for ds in DATASETS:
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--phase", "verify-child",
               "--dataset", ds] + o.passthrough
        out = subprocess.run(cmd, capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("VERIFY_RESULT ")]
        if not line:
            print(out.stdout[-1500:], out.stderr[-3000:])
            results[f"plain_{ds}"] = {"ok": False, "error": "verify child failed"}
            ok = False
            continue
        r = json.loads(line[-1][len("VERIFY_RESULT "):])
        results[f"plain_{ds}"] = r
        ok &= r["ok"]
        print(f"[verify] plain_{ds}: {'OK' if r['ok'] else 'FAILED'} | epochs {r['epochs']} eval_every "
              f"{r['eval_every']} | {r['check']}" + ("" if r["ok"] else f" | {r.get('cfg_differences') or r}"))
    for fam in ("bro", "lot", "resnet50"):
        for ds in DATASETS:
            cells = attack_cells(o, fam, ds)
            have = sum(detector_path(o, fam, ds, c, s).exists() for c, s in cells)
            good = have == len(cells) and have > 0
            ok &= good
            results[f"attack_{fam}_{ds}"] = {"ok": good, "detectors": have, "cells": len(cells)}
            print(f"[verify] attack_{fam}_{ds}: {have}/{len(cells)} detectors "
                  f"({detector_path(o, fam, ds, *cells[0]).parent.parent if cells else '?'})"
                  f"{'' if good else '  <-- MISSING'}")
    o.out_root.mkdir(parents=True, exist_ok=True)
    (o.out_root / "verified.json").write_text(json.dumps(
        {"ok": bool(ok), "version": VERSION, "attack_hash": ATTACK_HASH, "units": results,
         "created_unix": time.time()}, indent=2))
    print(f"\nverified.json: {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def run_unit(o) -> None:
    if not o.smoke:
        v = o.out_root / "verified.json"
        if not v.exists() or not json.loads(v.read_text()).get("ok"):
            sys.exit(f"{v} missing or failed: run --phase verify first")
    fam, ds = parse_unit(o.unit)
    device = torch.device(o.device)
    bk.set_work_dtype(torch.float32)
    c100.install(base, ocsdf_mod=None, label_mode="fine")
    proto._install_checkpoint_io(dlm, bk)          # generic loader for every registered encoder
    jobs = []
    if fam == "plain":
        ns, phash, _ = plain_setup(o, ds, write=True)
        cells = [(c, s) for c in range(N_CLASSES[ds]) for s in SEEDS]
        if o.smoke:
            cells = cells[:1]
        jobs += [("train", c, s) for c, s in cells] + [("eval", c, s) for c, s in cells]
    else:
        cells = attack_cells(o, fam, ds)
        if o.smoke:
            cells = cells[:1]
    jobs += [("attack", c, s) for c, s in cells]

    def done(ph, c, s):
        if ph == "attack":
            return attack_path(o, fam, ds, c, s).exists()
        r = base.cell_dir(plain_root(o, ds), ds, "clean", c, s)
        if ph == "train":
            return (r / "summary.json").exists() and (r / "detector_v63.pt").exists()
        return (r / "test_metrics.json").exists()

    t0, limit = time.time(), max(0.0, (o.max_hours - o.reserve_min / 60) * 3600)
    errors = o.out_root / "errors" / f"{o.unit}.jsonl"
    times: Dict[str, List[float]] = {}
    default_est = {"train": 300.0, "eval": 120.0, "attack": 1200.0 if fam == "resnet50" else 240.0}
    print(f"[{VERSION}] unit {o.unit}: {sum(not done(*j) for j in jobs)} of {len(jobs)} jobs to do", flush=True)
    for i, (ph, c, s) in enumerate(jobs, 1):
        if done(ph, c, s):
            continue
        est = statistics.median(times[ph][-8:]) if times.get(ph) else default_est[ph]
        if limit - (time.time() - t0) < est:
            left = sum(not done(*j) for j in jobs)
            print(f"  [BUDGET] parking before {ph} c{c}_s{s}")
            print(f"UNIT_REMAINING: {left}")
            return
        print(f"\n[{i}/{len(jobs)}] {o.unit} {ph} c{c}_s{s} | "
              f"{max(0, limit - (time.time() - t0)) / 3600:.2f} h left", flush=True)
        t1 = time.time()
        try:
            if ph == "train":
                base.train_one(args=ns, phash=phash, dataset=ds, method="clean",
                               normal_class=c, seed=s, device=device)
            elif ph == "eval":
                base.evaluate_one(args=ns, phash=phash, dataset=ds, method="clean",
                                  cls=c, seed=s, device=device)
            else:
                r = attack_one(o, fam, ds, c, s, device)
                print(f"  clean {r['clean_auc_subset']:.4f} | attacked " + " ".join(
                    f"{e}:{r[f'attacked_auc_{e}']:.4f}" for e in (8, 16, 36, 72))
                    + ("" if fam == "resnet50" else " | cAUC72 {:.4f} viol {}".format(
                        r["cauc_72"], sum(r[f"interval_violations_{e}"] for e in (8, 16, 36, 72)))))
            times.setdefault(ph, []).append(time.time() - t1)
        except KeyboardInterrupt:
            print("[INTERRUPT]")
            raise
        except Exception as exc:
            errors.parent.mkdir(parents=True, exist_ok=True)
            with errors.open("a") as fh:
                fh.write(json.dumps({"phase": ph, "cell": [c, s], "error": repr(exc), "ts": time.time()}) + "\n")
            print(f"  [ERROR] {ph} c{c}_s{s}: {exc!r}")
            traceback.print_exc()
    print(f"UNIT_REMAINING: {sum(not done(*j) for j in jobs)}")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", default="plan", choices=("verify", "verify-child", "plan", "all", "list-units"))
    p.add_argument("--unit", default=None, choices=unit_list() + [None])
    p.add_argument("--dataset", default=None, choices=DATASETS + (None,))
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-root", type=Path, default=Path(os.environ.get("UNCONSTRAINED_OUT", str(Path("runs") / "unconstrained"))))
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    p.add_argument("--encoders-fmnist-root", type=Path, default=Path("runs") / "encoders",
                   help="--out-root of exp_encoders.py (Fashion-MNIST)")
    p.add_argument("--encoders-cifar10-root", type=Path, default=Path("runs") / "encoders",
                   help="--out-root of exp_encoders.py (CIFAR-10)")
    p.add_argument("--c100-root", type=Path, default=Path("runs") / "c100",
                   help="--out-root of exp_cifar100.py")
    p.add_argument("--ms-root", type=Path, default=Path("runs") / "smoothing",
                   help="--out-root of exp_median_smoothing.py")
    p.add_argument("--ms-c100-root", type=Path, default=Path("runs") / "smoothing_cifar100",
                   help="--out-root of exp_median_smoothing_cifar100.py")
    p.add_argument("--batch-small", type=int, default=500)
    p.add_argument("--batch-resnet", type=int, default=100)
    p.add_argument("--max-hours", type=float, default=11.5)
    p.add_argument("--reserve-min", type=float, default=20.0)
    p.add_argument("--smoke", action="store_true")
    o = p.parse_args()
    for k in ("out_root", "data_root", "encoders_fmnist_root", "encoders_cifar10_root", "c100_root", "ms_root",
              "ms_c100_root"):
        setattr(o, k, getattr(o, k).expanduser().resolve())
    o.passthrough = ["--out-root", str(o.out_root), "--data-root", str(o.data_root),
                     "--encoders-fmnist-root", str(o.encoders_fmnist_root), "--encoders-cifar10-root", str(o.encoders_cifar10_root),
                     "--c100-root", str(o.c100_root), "--ms-root", str(o.ms_root),
                     "--ms-c100-root", str(o.ms_c100_root), "--device", "cpu"]
    return o


def main():
    o = parse()
    if o.phase == "verify":
        return do_verify(o)
    if o.phase == "verify-child":
        return verify_child(o)
    if o.phase == "list-units":
        print(" ".join(unit_list()))
        return
    if o.phase == "plan":
        for u in unit_list():
            fam, ds = parse_unit(u)
            n = len(attack_cells(o, fam, ds)) if fam != "plain" else N_CLASSES[ds] * 3
            print(f"  {u:26s} {'train+eval+attack' if fam == 'plain' else 'attack':18s} {n:4d} runs")
        return
    if not o.unit:
        sys.exit("--unit is required")
    run_unit(o)


if __name__ == "__main__":
    main()
