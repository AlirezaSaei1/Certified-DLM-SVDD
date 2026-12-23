#!/usr/bin/env python3
"""
exp_encoders.py: comparison of certifiable encoders for certified DLM-SVDD
(Table 1, Table 2, and the soundness and tightness results).

    python3 experiments/exp_encoders.py --out-root runs/encoders

This command runs the whole experiment and is resumable: re-running it after
an interruption continues where it stopped, at epoch granularity during
training and at batch granularity inside the attacks.

FIXED ACROSS ENCODERS
    p = 2, nu = 10, dc1 = dc2 = 1, Eq. (4) formulation
    gamma = auto_once, eta = 0.25, resolved at the first boundary fit, frozen
    radius-integral (certified-area) representation loss
    macro-architecture: PixelUnshuffle downsampling, MaxMin activations,
        six stride-1 circular 3x3 convs, SNLinear head, SafeL2Norm(tau=0.05),
        width = 16, feat_dim = 64
    data splits, batch order, seeds, schedule, checkpoint-selection rule,
        deployment-threshold rule, certification routes, attack protocol

VARIED
    the parameterisation of the six convolutions, and only that.

ENCODERS (default)
    cayley     Cayley transform (Trockman & Kolter, ICLR 2021)
    bro        Block Reflector Orthogonal (Lai et al., ICML 2025), layer only;
               the BRONet logit-annealing loss is not used
    lot        Layer-wise Orthogonal Training (Xu et al., NeurIPS 2022)
    soc        Skew Orthogonal Convolution (Singla & Feizi, ICML 2021)
    aol        Almost-Orthogonal Lipschitz (Prach & Lampert, ECCV 2022),
               1-Lipschitz but not orthogonal (control)
    spectral   exact spectral normalisation, an optional negative control
               (--include-spectral; off by default)

PHASES (all run by default, each independently resumable)
    train        alternating training, per-epoch atomic progress
    eval         clean AUROC/BAcc and certified interval metrics (cAUC/cBAcc)
    diagnostics  per-model encoder report: capacity, per-layer sigma_min,
                 empirical/declared encoder gain, R_pre and Dunkl-Williams
                 statistics, training and inference cost
    tightness    R_cert <= R_true <= R_flip via the combined variable-radius
                 PGD and FMN minimum-norm searches, plus the certificate route
                 decomposition and q_enc/q_RBF/q_full utilisation
    report       cross-encoder CSVs and a plain-text summary

SHARED PIPELINE
---------------
Training is implemented here because the encoder is what changes.
Evaluation, the tightness searches, and the certificate decomposition are
called from runner.py, so the measurement protocol is the same for every
experiment.  Each encoder gets its own output subtree, so per-cell protocol
hashes never collide across encoders.

OUTPUT
------
    <out-root>/
      campaign_manifest.json
      backbones/<name>/                    per encoder, protocol-hash protected
        runs/<dataset>/<method>/c<c>_s<s>/  summary.json, detector, history
        tightness/...
        diagnostics/...
      reports/
        backbone_per_run.csv               one row per (encoder, dataset, class, seed)
        backbone_summary.csv               aggregated per (encoder, dataset)
        backbone_diagnostics.csv           encoder/capacity/cost per model
        backbone_layer_diagnostics.csv     per-convolution sigma_min/sigma_max
        tightness_per_sample.csv
        tightness_summary.csv
        tightness_routes.csv
        paired_vs_reference.csv            Wilcoxon vs cayley, Holm-corrected
        geometry_failures.csv
        REPORT.txt

USAGE (from src/)
    python3 experiments/exp_encoders.py                      # everything
    python3 experiments/exp_encoders.py --backbones bro lot  # a subset
    python3 experiments/exp_encoders.py --phase report       # re-render reports only
    python3 experiments/exp_encoders.py --smoke              # tiny end-to-end check
    python3 experiments/exp_encoders.py --work-dtype float64 # see --help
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
        "Could not import runner.py, which provides the shared evaluation and "
        "tightness pipeline. Run this script from the src/ directory."
    ) from exc

if getattr(dlm, "__version__", None) != "6.3":
    raise RuntimeError(f"expected certifier.py version 6.3, got {dlm.__version__!r}")
if not str(getattr(bk, "__version__", "")).startswith("6.4"):
    raise RuntimeError(f"expected backbones.py version 6.4, got {bk.__version__!r}")

RUNNER_VERSION = "6.4.1-backbone-ablation"


# =============================================================================
# Configuration
# =============================================================================

# Representation loss used for every encoder: the certified-area
# (radius-integral) loss.
METHOD = "radius_integral_b0.5"

REFERENCE_BACKBONE = "cayley"

# Diagnostic settings added to runner.CFG.  Everything else is inherited.
ABLATION_CFG: Dict[str, Any] = {
    "diag_samples": 256,        # test images used for the backbone report
    "diag_audit_points": 4,     # power-iteration starting points
    "diag_audit_iters": 15,
    "diag_timing_batch": 128,
}


def resolve_backbones(names: Sequence[str]
                      ) -> Tuple[List[str], Dict[str, str]]:
    """Validate the requested encoders and skip any whose optional dependency
    is missing (recorded in the manifest and the report)."""
    out: List[str] = []
    notes: Dict[str, str] = {}
    for n in names:
        if n not in bk.BACKBONE_SPECS:
            raise ValueError(f"unknown backbone {n!r}; known: {bk.available_backbones()}")
        ok, msg = bk.backbone_requirement_ok(n)
        if ok:
            out.append(n)
            continue
        notes[n] = f"skipped: {msg}"
        print(f"[backbone] SKIPPING {n}: {msg}")
    seen, uniq = set(), []
    for n in out:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq, notes


# =============================================================================
# Wiring into the shared pipeline of runner.py
# =============================================================================

_ORIG_LOAD_DETECTOR = dlm.load_detector


def _load_detector_any_backbone(path, device=None, backbone=None):
    """Drop-in replacement for dlm.load_detector that also rebuilds the
    encoders of backbones.py.  certifier.load_detector only knows LipschitzBackbone and
    CayleyLipschitzBackbone by name and raises for anything else; base.evaluate_one
    and base.run_tightness_one both call it, so it is patched once here rather
    than forking those functions."""
    if backbone is not None:
        return _ORIG_LOAD_DETECTOR(path, device=device, backbone=backbone)
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    cls_name = blob.get("backbone_class")
    if cls_name in ("LipschitzBackbone", "CayleyLipschitzBackbone") and blob.get("backbone_kwargs"):
        return _ORIG_LOAD_DETECTOR(path, device=device)
    kw = (blob.get("meta") or {}).get("backbone_kwargs")
    if kw is None:
        raise RuntimeError(
            f"{path}: checkpoint of class {cls_name!r} carries no backbone_kwargs meta"
        )
    return _ORIG_LOAD_DETECTOR(path, device=device, backbone=bk.rebuild_backbone(kw))


def _numpy2_compat() -> None:
    """NumPy 2 removed np.trapz, which runner.py uses to integrate the cAUC
    curve.  Restoring the alias keeps the shared code unchanged; np.trapezoid
    is the same function."""
    if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
        np.trapz = np.trapezoid  # type: ignore[attr-defined]


def install_protocol(work_dtype: str) -> None:
    """Configure runner.py for the single-loss encoder comparison."""
    _numpy2_compat()
    base.METHODS = (METHOD,)
    dlm.load_detector = _load_detector_any_backbone
    bk.set_work_dtype(work_dtype)


def arm_args(args: argparse.Namespace, backbone: str) -> argparse.Namespace:
    """A private view of `args` for one arm.

    Giving each arm its own out_root is what keeps the shared runner.py functions
    (cell_dir, tightness_paths, collect_*) correctly separated without touching
    them, and it means a per-cell protocol hash can never be matched against a
    cell trained with a different backbone."""
    a = copy.copy(args)
    a.out_root = args.out_root / "backbones" / backbone
    a.backbone = backbone
    return a


def arm_hash(args: argparse.Namespace, backbone: str) -> str:
    """Per-cell protocol hash: the runner.py protocol hash, bound to this backbone.

    base.require_hash compares only the stored string, so extending it here is
    enough to make a cross-backbone mix-up impossible even if the directory
    layout were ever flattened."""
    core = base.protocol_hash(arm_args(args, backbone))
    blob = json.dumps(
        {
            "v63_protocol": core,
            "runner": RUNNER_VERSION,
            "backbone": backbone,
            "backbone_spec": bk.BACKBONE_SPECS[backbone],
            "backbones_module": bk.__version__,
            "method": METHOD,
            "work_dtype": str(bk.work_dtype()).replace("torch.", ""),
            "ablation_cfg": ABLATION_CFG,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


def campaign_manifest(args: argparse.Namespace, backbones: Sequence[str],
                      notes: Dict[str, str]) -> dict:
    return {
        "runner_version": RUNNER_VERSION,
        "solver_module": dlm.__version__,
        "backbones_module": bk.__version__,
        "work_dtype": str(bk.work_dtype()).replace("torch.", ""),
        "method": METHOD,
        "reference_backbone": REFERENCE_BACKBONE,
        "backbones": list(backbones),
        "backbone_notes": notes,
        "backbone_specs": {b: bk.BACKBONE_SPECS[b] for b in backbones},
        "datasets": list(args.datasets),
        "classes": list(args.classes),
        "seeds": list(args.seeds),
        "arm_hashes": {b: arm_hash(args, b) for b in backbones},
        "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in base.CFG.items()},
        "ablation_cfg": dict(ABLATION_CFG),
        "frozen": (
            "p=2, nu=10, dc1=dc2=1, Eq. (4) formulation; gamma auto_once "
            "eta=0.25 frozen after the first boundary fit; radius-integral objective; "
            "identical macro-architecture, splits, batch order, schedule, selection "
            "rule, deployment rule, certification routes and attack protocol. "
            "Only the convolution parameterisation varies."
        ),
    }


# =============================================================================
# Training (the only stage that depends on which backbone is being trained)
# =============================================================================

def train_one_backbone(
    *,
    args: argparse.Namespace,
    backbone: str,
    phash: str,
    dataset: str,
    normal_class: int,
    seed: int,
    device: torch.device,
) -> dict:
    """One alternating-training cell.

    Mirrors base.train_one exactly -- same boundary/representation alternation,
    same annealing, same threshold-free checkpoint selection, same fresh-solver
    endgame and deployment rule -- and differs only in constructing the chosen
    backbone, re-seeding after construction, and recording backbone diagnostics.
    """
    a = arm_args(args, backbone)
    rdir = base.cell_dir(a.out_root, dataset, METHOD, normal_class, seed)
    summary_path = rdir / "summary.json"
    detector_path = rdir / "detector_v63.pt"
    progress_path = rdir / "progress.pt"
    cname = f"{backbone}__{base.cell_name(dataset, METHOD, normal_class, seed)}"

    if summary_path.exists() and detector_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        base.require_hash(s, phash, summary_path)
        if s.get("backbone") != backbone:
            raise RuntimeError(
                f"{summary_path}: stored backbone {s.get('backbone')!r} != {backbone!r}"
            )
        print(f"[resume completed training] {cname}")
        return s

    rdir.mkdir(parents=True, exist_ok=True)
    base.set_seed(seed)
    data = base.load_data(dataset, normal_class, seed, a.data_root)
    loaders = base.make_loaders(data, seed)
    y_train = data["ytr"][torch.from_numpy(data["train_idx"])].to(device)

    model = bk.build_backbone(
        backbone,
        in_ch=int(data["in_ch"]),
        width=int(base.CFG["width"]),
        feat_dim=int(base.CFG["feat_dim"]),
        tau_sn=float(base.CFG["tau_sn"]),
        bjorck_head=bool(base.CFG["bjorck_head"]),
    ).to(device)

    # Different parameterisations draw different amounts of RNG at construction.
    # Splits and batch order already have their own generators, but PGD restarts
    # read the global stream, so re-seed here to make the training stream itself
    # identical across arms.
    base.set_seed(seed)

    L_pre_declared = float(model.lipschitz_pre())
    if not (abs(L_pre_declared - 1.0) < 1e-3):
        raise RuntimeError(
            f"{cname}: declared L_pre={L_pre_declared:.8f} is not ~1; the "
            "backbone is not 1-Lipschitz-by-construction and the certificates "
            "downstream would be reported against the wrong constant."
        )

    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(base.CFG["lr"]),
        weight_decay=float(base.CFG["weight_decay"]),
    )
    svdd = base.build_solver(device, "auto_once")

    best_key = (-float("inf"), -float("inf"))
    best_state = None
    best_epoch = -1
    best_gamma = None
    best_metrics = None
    history: List[dict] = []
    start_epoch = 1

    if progress_path.exists():
        svdd, prog = base.load_training_progress(
            progress_path, phash=phash, model=model, opt=opt,
            device=device, loaders=loaders,
        )
        best_key = tuple(prog["best_key"])
        best_state = prog["best_state"]
        best_epoch = int(prog["best_epoch"])
        best_gamma = prog["best_gamma"]
        best_metrics = prog["best_metrics"]
        history = list(prog["history"])
        start_epoch = int(prog["epoch"]) + 1
        print(f"\n=== RESUME {cname} from epoch {start_epoch} ===")
    else:
        print(f"\n=== TRAIN {cname} ===")

    spec = base.method_spec(METHOD)
    if spec["kind"] != "radius_integral":
        raise RuntimeError("the backbone ablation is fixed to the radius-integral loss")

    for epoch in range(start_epoch, int(base.CFG["epochs"]) + 1):
        t0 = time.time()
        with torch.no_grad():
            Z = base.extract_features(model, loaders["train_fixed"], device)
        svdd.update_beta_fw(Z, y_train, d_factor=base.AUTO_ETA, reset_beta=(epoch == 1))
        if bool(svdd.fenchel_slack_fix):
            raise RuntimeError("invariant broken: fenchel_slack_fix=True is active")

        bN = base.fval(svdd.r2_) - base.fval(svdd.rho2_)
        bA = base.fval(svdd.r2_) + base.fval(svdd.rho2_)
        Lpre_epoch = float(model.lipschitz_pre())
        radius_scale = min(1.0, epoch / max(1, int(base.CFG["eps_anneal_epochs"])))

        model.train()
        losses, clean_losses, robust_losses = [], [], []

        for xb, yb in loaders["train_shuffle"]:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad(set_to_none=True)
            pre = model.pre_features(xb)
            z = model.safe_norm(pre)
            f = svdd.decision_function_torch(z).float()
            clean_l = base.clean_margin_loss(f, yb, bN, bA)
            robust_l = base.soft_pair_radius_loss(
                model, pre, f, yb, svdd, radius_scale, Lpre_epoch
            )
            loss = clean_l + float(spec["beta"]) * robust_l
            loss.backward()
            if float(base.CFG["grad_clip"]) > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    float(base.CFG["grad_clip"]),
                )
            opt.step()

            losses.append(float(loss.detach()))
            clean_losses.append(float(clean_l.detach()))
            robust_losses.append(float(robust_l.detach()))

        val_auc = val_cauc8 = val_cauc16 = None
        if epoch % int(base.CFG["eval_every"]) == 0 or epoch == int(base.CFG["epochs"]):
            with torch.no_grad():
                Zsync = base.extract_features(model, loaders["train_fixed"], device)
            svdd.update_beta_fw(Zsync, y_train, d_factor=base.AUTO_ETA, reset_beta=False)
            fv, yv = base.score_loader(model, svdd, loaders["val"], device)
            val_auc = base.clean_auc(yv, fv)
            _, val_cauc8, val_cauc16 = base.quick_validation(
                model, svdd, data, device, seed
            )
            key = (float(val_cauc8), float(val_auc))
            if key > best_key:
                best_key = key
                best_epoch = int(epoch)
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_gamma = float(svdd.gamma_used_)
                best_metrics = {
                    "val_auroc": float(val_auc),
                    "val_cauc8": float(val_cauc8),
                    "val_cauc16": float(val_cauc16),
                }

        row = {
            "epoch": int(epoch),
            "loss": base.mean(losses),
            "clean_loss": base.mean(clean_losses),
            "robust_loss": base.mean(robust_losses),
            "radius_scale": float(radius_scale),
            "gamma": base.fval(svdd.gamma_used_),
            "fw_gap": base.fval(svdd.fw_gap_last_),
            "r2": base.fval(svdd.r2_),
            "rho2": base.fval(svdd.rho2_),
            "r2_raw": base.fval(svdd.r2_raw_),
            "rho2_raw": base.fval(svdd.rho2_raw_),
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
            f"ep {epoch:03d}/{base.CFG['epochs']} loss={row['loss']:.5f} "
            f"rob={row['robust_loss']:.5f} gamma={row['gamma']:.5g} "
            f"fw={row['fw_gap']:.2e} r2raw={row['r2_raw']:+.5f} "
            f"rho2raw={row['rho2_raw']:+.5f} bN={row['bN']:+.5f} "
            f"fallback={row['recovery_fallback']}"
        )
        if val_auc is not None:
            msg += (
                f" val_auc={val_auc:.5f} cAUC8={val_cauc8:.5f} cAUC16={val_cauc16:.5f}"
            )
        msg += f" best@{best_epoch} {row['runtime_sec']:.1f}s"
        print(msg)

        base.save_training_progress(
            progress_path, phash=phash, epoch=epoch, model=model, opt=opt,
            svdd=svdd, best_key=best_key, best_state=best_state,
            best_epoch=best_epoch, best_gamma=best_gamma,
            best_metrics=best_metrics, history=history, loaders=loaders,
        )

    if best_state is None or best_gamma is None or best_metrics is None:
        raise RuntimeError("no validation checkpoint selected")

    model.load_state_dict(best_state, strict=True)
    model = model.to(device).eval()
    with torch.no_grad():
        Zfinal = base.extract_features(model, loaders["train_fixed"], device)

    final_svdd = base.build_solver(device, float(best_gamma))
    final_svdd.update_beta_fw(Zfinal, y_train, reset_beta=True)
    refit = base.strict_final_refit(final_svdd, Zfinal, y_train)
    tau, tau_source = base.deployment_threshold(final_svdd, refit)

    ft, yt = base.score_loader(model, final_svdd, loaders["test"], device)
    pred = torch.where(ft <= float(tau), 1, -1)
    from sklearn.metrics import balanced_accuracy_score
    test_auc = base.clean_auc(yt, ft)
    test_bacc = float(balanced_accuracy_score(yt.numpy(), pred.numpy()))

    meta = {
        "protocol_hash": phash,
        "runner_version": RUNNER_VERSION,
        "backbone": backbone,
        "dataset": dataset,
        "method": METHOD,
        "normal_class": int(normal_class),
        "seed": int(seed),
        "p": 2.0,
        "nu": 10.0,
        "auto_eta": base.AUTO_ETA,
        "gamma_resolved": float(final_svdd.gamma_used_),
        "best_epoch": int(best_epoch),
        "best_metrics": best_metrics,
        "final_geometry": refit,
        "tau": float(tau),
        "tau_source": tau_source,
    }
    tmp_det = detector_path.with_suffix(detector_path.suffix + ".tmp")
    bk.save_detector(model, final_svdd, tmp_det, meta=meta)
    os.replace(tmp_det, detector_path)

    epoch_times = [
        base.fval(r.get("runtime_sec")) for r in history
        if base.finite(r.get("runtime_sec"))
    ]
    summary = {
        "complete": True,
        "protocol_hash": phash,
        "runner_version": RUNNER_VERSION,
        "backbone": backbone,
        "backbone_family": bk.BACKBONE_SPECS[backbone]["family"],
        "backbone_cite": bk.BACKBONE_SPECS[backbone]["cite"],
        "dataset": dataset,
        "method": METHOD,
        "normal_class": int(normal_class),
        "seed": int(seed),
        "p": 2.0,
        "nu": 10.0,
        "auto_eta": base.AUTO_ETA,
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
        "n_params": bk.count_params(model),
        "epoch_sec_mean": base.mean(epoch_times),
        "epoch_sec_median": base.median(epoch_times),
        "epochs_run": len(history),
        "final_geometry": refit,
        "detector_path": str(detector_path.resolve()),
        "history_path": str((rdir / "history.json").resolve()),
    }
    base.atomic_json(history, rdir / "history.json")
    base.atomic_json(summary, summary_path)
    if progress_path.exists():
        progress_path.unlink()

    print(
        f"FINAL {cname}: AUROC={test_auc:.5f} BAcc={test_bacc:.5f} "
        f"gap={refit['fw_gap']:.3e} "
        f"positive_radius={refit['positive_radius_geometry']} tau={tau_source}"
    )
    del model, final_svdd, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# =============================================================================
# Backbone diagnostics (the measurement that explains the ablation)
# =============================================================================

def diagnose_one(
    *,
    args: argparse.Namespace,
    backbone: str,
    phash: str,
    dataset: str,
    cls: int,
    seed: int,
    device: torch.device,
) -> dict:
    a = arm_args(args, backbone)
    rdir = base.cell_dir(a.out_root, dataset, METHOD, cls, seed)
    dp = rdir / "detector_v63.pt"
    out_dir = a.out_root / "diagnostics" / dataset / f"c{cls}_s{seed}"
    out_path = out_dir / "backbone_report.json"
    cname = f"{backbone}__{base.cell_name(dataset, METHOD, cls, seed)}"

    if out_path.exists():
        r = json.loads(out_path.read_text(encoding="utf-8"))
        base.require_hash(r, phash, out_path)
        print(f"[resume completed diagnostics] {cname}")
        return r
    if not dp.exists():
        raise FileNotFoundError(f"missing detector for {cname}")

    model, _svdd, _meta = dlm.load_detector(dp, device=str(device))
    data = base.load_data(dataset, cls, seed, args.data_root)
    x, _y, _ = base.fixed_split_subset(
        data, "test", int(ABLATION_CFG["diag_samples"]) // 2,
        subset_seed=3_000_000 + 1000 * int(seed) + int(cls),
    )
    row, layers = bk.backbone_report(
        model, x.to(device),
        audit_points=int(ABLATION_CFG["diag_audit_points"]),
        audit_iters=int(ABLATION_CFG["diag_audit_iters"]),
        timing=True,
        timing_batch=int(ABLATION_CFG["diag_timing_batch"]),
        norm_batch=int(base.CFG["batch_eval"]),
        eps_list=tuple(base.CFG["eval_eps"]),
    )
    row.update({
        "protocol_hash": phash,
        "backbone": backbone,
        "dataset": dataset,
        "class": int(cls),
        "seed": int(seed),
        "method": METHOD,
    })
    blob = {**row, "layer_diagnostics": layers}
    out_dir.mkdir(parents=True, exist_ok=True)
    base.atomic_json(blob, out_path)
    print(
        f"[diagnostics] {cname}: sigma_min>={row['sigma_min_deployed_min']:.4f} "
        f"emp/dec={row['utilisation']:.4f} R_pre_med={row['R_pre_median']:.3f} "
        f"train={row['train_ms_per_step_probe']:.0f}ms/step"
    )
    del model, _svdd, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return blob


# =============================================================================
# Phases
# =============================================================================

def _cells(args: argparse.Namespace) -> Iterable[Tuple[str, int, int]]:
    for dataset in args.datasets:
        for cls in args.classes:
            for seed in args.seeds:
                yield dataset, cls, seed


def run_phase(args: argparse.Namespace, backbones: Sequence[str],
              device: torch.device, phase: str) -> None:
    per_arm = len(args.datasets) * len(args.classes) * len(args.seeds)
    total = per_arm * len(backbones)
    n = 0
    for backbone in backbones:
        phash = arm_hash(args, backbone)
        a = arm_args(args, backbone)
        a.out_root.mkdir(parents=True, exist_ok=True)
        mpath = a.out_root / "arm_manifest.json"
        if mpath.exists():
            old = json.loads(mpath.read_text(encoding="utf-8"))
            base.require_hash(old, phash, mpath)
            if old.get("backbone") != backbone:
                raise RuntimeError(f"{mpath}: arm directory belongs to {old.get('backbone')!r}")
        else:
            base.atomic_json(
                {
                    "protocol_hash": phash,
                    "backbone": backbone,
                    "spec": bk.BACKBONE_SPECS[backbone],
                    "runner_version": RUNNER_VERSION,
                    "created_unix": time.time(),
                },
                mpath,
            )

        for dataset, cls, seed in _cells(args):
            n += 1
            tag = (f"[{phase} {n}/{total}] backbone={backbone} dataset={dataset} "
                   f"c={cls} s={seed}")
            if phase in ("train", "tightness"):
                print("\n" + "=" * 96)
                print(tag)
                print("=" * 96)
            else:
                print(tag)

            if phase == "train":
                train_one_backbone(
                    args=args, backbone=backbone, phash=phash, dataset=dataset,
                    normal_class=cls, seed=seed, device=device,
                )
            elif phase == "eval":
                base.evaluate_one(
                    args=a, phash=phash, dataset=dataset, method=METHOD,
                    cls=cls, seed=seed, device=device,
                )
            elif phase == "diagnostics":
                diagnose_one(
                    args=args, backbone=backbone, phash=phash, dataset=dataset,
                    cls=cls, seed=seed, device=device,
                )
            elif phase == "tightness":
                base.run_tightness_one(
                    args=a, phash=phash, dataset=dataset, method=METHOD,
                    cls=cls, seed=seed, device=device,
                )
            else:
                raise ValueError(phase)


# =============================================================================
# Aggregation and reporting
# =============================================================================

# Exactly the column names emitted by base.cert_interval_metrics_tensors /
# base.evaluate_one. Kept as literals (rather than guessed) so a silent rename
# upstream shows up as a hard failure in _require_keys() instead of a NaN
# column in a report table.
EVAL_KEYS = (
    "test_auroc", "test_bacc_deployed",
    "cauc_8", "cauc_16", "cauc_36", "cauc_72", "cauc_area_0_72",
    "cbacc_8", "cbacc_16", "cbacc_36", "cbacc_72",
    "certfrac_8", "certfrac_16", "certfrac_36", "certfrac_72",
    "normal_cert_recall_8", "anomaly_cert_recall_8",
)

# Certificate routes, ratios and proof-utilisation columns of the
# tightness protocol.
TIGHT_CERT_KEY = "R_cert_final"
TIGHT_FLIP_KEY = "R_flip_combined"
TIGHT_RATIO_KEY = "R_cert_final_over_R_flip_combined"
TIGHT_ROUTE_KEYS = (
    "R_metric_global", "R_final_global",
    "R_metric_DW", "R_cap_DW", "R_grad_DW", "R_cert_final",
)
TIGHT_UTIL_KEYS = ("q_enc_at_flip", "q_RBF_at_flip", "q_full_at_flip")
TIGHT_EXTRA_KEYS = ("R_flip_PGD", "R_flip_FMN", "DW_gain_over_global_metric",
                    "cap_gain_over_metric_DW")


def _require_keys(rows: List[dict], keys: Sequence[str], what: str) -> None:
    """Fail loudly if the shared pipeline stopped emitting a reported column.

    A missing key would otherwise silently become a NaN column."""
    if not rows:
        return
    missing = [k for k in keys if k not in rows[0]]
    if missing:
        raise RuntimeError(
            f"{what}: expected column(s) {missing} are absent from the results "
            f"produced by runner.py. Available: "
            f"{sorted(rows[0])}"
        )

DIAG_KEYS = (
    "n_params", "sigma_min_deployed_min", "sigma_min_deployed_median",
    "sigma_min_deployed_prod", "ortho_defect_raw_max",
    "emp_lipschitz_pre", "declared_L_pre", "utilisation",
    "R_pre_min", "R_pre_q10", "R_pre_median", "R_pre_frac_le_tau",
    "kappa_median", "train_ms_per_step_probe", "infer_us_per_image",
)


def collect_all(args: argparse.Namespace, backbones: Sequence[str]) -> Dict[str, List[dict]]:
    evals: List[dict] = []
    diags: List[dict] = []
    layers: List[dict] = []
    tights: List[dict] = []

    for backbone in backbones:
        phash = arm_hash(args, backbone)
        a = arm_args(args, backbone)

        for r in base.collect_eval_rows(a, phash):
            r = dict(r)
            r["backbone"] = backbone
            r["backbone_family"] = bk.BACKBONE_SPECS[backbone]["family"]
            evals.append(r)

        for r in base.collect_tightness_rows(a, phash):
            r = dict(r)
            r["backbone"] = backbone
            tights.append(r)

        droot = a.out_root / "diagnostics"
        for p in sorted(droot.rglob("backbone_report.json")):
            blob = json.loads(p.read_text(encoding="utf-8"))
            base.require_hash(blob, phash, p)
            lay = blob.pop("layer_diagnostics", [])
            blob["backbone"] = backbone
            diags.append(blob)
            for L in lay:
                layers.append({
                    "backbone": backbone,
                    "dataset": blob.get("dataset"),
                    "class": blob.get("class"),
                    "seed": blob.get("seed"),
                    **L,
                })
    return {"eval": evals, "diag": diags, "layer": layers, "tight": tights}


def summarize(rows: List[dict], group: Tuple[str, ...], keys: Sequence[str],
              extra: Optional[Dict[str, Any]] = None) -> List[dict]:
    buckets: Dict[Tuple, List[dict]] = defaultdict(list)
    for r in rows:
        buckets[tuple(r.get(g) for g in group)].append(r)
    out = []
    for gk, rr in sorted(buckets.items(), key=lambda kv: [str(x) for x in kv[0]]):
        d = {g: v for g, v in zip(group, gk)}
        d["n_runs"] = len(rr)
        for k in keys:
            vals = [base.fval(r.get(k)) for r in rr if base.finite(r.get(k))]
            d[f"{k}_mean"] = base.mean(vals)
            d[f"{k}_std"] = base.std(vals)
            d[f"{k}_median"] = base.median(vals)
        if extra:
            for k, fn in extra.items():
                d[k] = fn(rr)
        out.append(d)
    return out


def holm(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values (NaN-safe)."""
    idx = [i for i, p in enumerate(pvals) if base.finite(p)]
    adj = [float("nan")] * len(pvals)
    if not idx:
        return adj
    order = sorted(idx, key=lambda i: pvals[i])
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * float(pvals[i]))
        running = max(running, v)
        adj[i] = running
    return adj


def paired_vs_reference(eval_rows: List[dict], tight_summ: List[dict],
                        backbones: Sequence[str]) -> List[dict]:
    """Wilcoxon signed-rank of each arm against the reference backbone, paired
    within (dataset, class, seed), Holm-corrected across the arms tested."""
    if REFERENCE_BACKBONE not in backbones:
        return []
    by: Dict[Tuple, dict] = {}
    for r in eval_rows:
        by[(r["backbone"], r["dataset"], int(r["class"]), int(r["seed"]))] = r

    out: List[dict] = []
    for dataset in sorted({r["dataset"] for r in eval_rows}):
        for metric in ("test_auroc", "cauc_8", "cauc_16", "cauc_36", "cauc_72",
                       "cauc_area_0_72"):
            block: List[dict] = []
            for b in backbones:
                if b == REFERENCE_BACKBONE:
                    continue
                diffs, wins = [], 0
                for key, ref in by.items():
                    bb, ds, c, s = key
                    if bb != REFERENCE_BACKBONE or ds != dataset:
                        continue
                    cand = by.get((b, ds, c, s))
                    if cand is None:
                        continue
                    a_, r_ = base.fval(cand.get(metric)), base.fval(ref.get(metric))
                    if not (base.finite(a_) and base.finite(r_)):
                        continue
                    diffs.append(a_ - r_)
                    wins += int(a_ > r_)
                d = np.asarray(diffs, dtype=float)
                stat, p = base.safe_wilcoxon(d) if d.size else (float("nan"), float("nan"))
                block.append({
                    "dataset": dataset,
                    "metric": metric,
                    "backbone": b,
                    "reference": REFERENCE_BACKBONE,
                    "n_pairs": int(d.size),
                    "mean_diff": base.mean(d.tolist()),
                    "median_diff": base.median(d.tolist()),
                    "wins": wins,
                    "losses": int(d.size) - wins,
                    "wilcoxon_stat": stat,
                    "p_raw": p,
                    "rank_biserial": base.rank_biserial_from_diffs(d) if d.size else float("nan"),
                })
            for row, padj in zip(block, holm([b_["p_raw"] for b_ in block])):
                row["p_holm"] = padj
                row["significant_holm_0.05"] = bool(base.finite(padj) and padj < 0.05)
            out.extend(block)
    return out


def generate_reports(args: argparse.Namespace, backbones: Sequence[str],
                     notes: Dict[str, str]) -> None:
    rdir = args.out_root / "reports"
    rdir.mkdir(parents=True, exist_ok=True)
    coll = collect_all(args, backbones)
    ev, dg, ly, tg = coll["eval"], coll["diag"], coll["layer"], coll["tight"]

    _require_keys(ev, EVAL_KEYS, "evaluation rows")
    _require_keys(dg, DIAG_KEYS, "diagnostics rows")
    base.write_csv(ev, rdir / "backbone_per_run.csv")
    base.write_csv(dg, rdir / "backbone_diagnostics.csv")
    base.write_csv(ly, rdir / "backbone_layer_diagnostics.csv")
    base.write_csv(tg, rdir / "tightness_per_sample.csv")
    base.write_csv(
        [r for r in ev if not base.as_bool(r.get("positive_radius_geometry"))],
        rdir / "geometry_failures.csv",
    )

    eval_summ = summarize(
        ev, ("dataset", "backbone"), EVAL_KEYS,
        extra={
            "geometry_valid": lambda rr: sum(
                base.as_bool(r.get("positive_radius_geometry")) for r in rr
            ),
            "deploy_fallback": lambda rr: sum(base.as_bool(r.get("deploy_fallback")) for r in rr),
        },
    )
    diag_summ = summarize(dg, ("dataset", "backbone"), DIAG_KEYS)
    dmap = {(d["dataset"], d["backbone"]): d for d in diag_summ}
    for row in eval_summ:
        d = dmap.get((row["dataset"], row["backbone"]), {})
        for k in DIAG_KEYS:
            row[f"{k}_mean"] = d.get(f"{k}_mean", float("nan"))
        row["backbone_family"] = bk.BACKBONE_SPECS.get(row["backbone"], {}).get("family", "")
        row["backbone_cite"] = bk.BACKBONE_SPECS.get(row["backbone"], {}).get("cite", "")
    base.write_csv(eval_summ, rdir / "backbone_summary.csv")

    # ---- tightness -------------------------------------------------------
    tsumm: List[dict] = []
    routes: List[dict] = []
    if tg:
        _require_keys(
            tg,
            (TIGHT_CERT_KEY, TIGHT_FLIP_KEY, TIGHT_RATIO_KEY,
             *TIGHT_ROUTE_KEYS, *TIGHT_UTIL_KEYS, "certificate_violation"),
            "tightness rows",
        )
        buckets: Dict[Tuple, List[dict]] = defaultdict(list)
        for r in tg:
            buckets[(r.get("dataset"), r.get("backbone"))].append(r)

        for (ds, b), rr in sorted(buckets.items(), key=lambda kv: [str(x) for x in kv[0]]):
            row: Dict[str, Any] = {"dataset": ds, "backbone": b, "n_samples": len(rr)}
            row["R_cert_median"] = base.median(
                [base.fval(r.get(TIGHT_CERT_KEY)) for r in rr
                 if base.finite(r.get(TIGHT_CERT_KEY))]
            )
            ok = [base.fval(r.get(TIGHT_FLIP_KEY)) for r in rr
                  if base.finite(r.get(TIGHT_FLIP_KEY))]
            row["flip_found"] = len(ok)
            row["R_flip_median"] = base.median(ok)

            # T_R is only defined where an attack actually flipped the decision;
            # unflipped samples carry no upper bound on R_true and must not be
            # allowed to bias the ratio.
            v = [base.fval(r.get(TIGHT_RATIO_KEY)) for r in rr
                 if base.finite(r.get(TIGHT_RATIO_KEY))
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
            row["violations"] = sum(base.as_bool(r.get("certificate_violation")) for r in rr)
            tsumm.append(row)

            for k in TIGHT_ROUTE_KEYS:
                ratios = [
                    base.fval(r.get(f"{k}_over_{TIGHT_FLIP_KEY}")) for r in rr
                    if base.finite(r.get(f"{k}_over_{TIGHT_FLIP_KEY}"))
                    and base.as_bool(r.get("flip_found_combined"))
                ]
                routes.append({
                    "dataset": ds, "backbone": b, "route": k, "n": len(ratios),
                    "median_ratio_to_flip": base.median(ratios),
                })
    base.write_csv(tsumm, rdir / "tightness_summary.csv")
    base.write_csv(routes, rdir / "tightness_routes.csv")

    paired = paired_vs_reference(ev, tsumm, backbones)
    base.write_csv(paired, rdir / "paired_vs_reference.csv")

    # ---- text report -----------------------------------------------------
    L: List[str] = []
    add = L.append
    add("=" * 110)
    add("CERTIFIED DLM-SVDD: COMPARISON OF CERTIFIABLE ENCODERS")
    add("=" * 110)
    add(f"runner {RUNNER_VERSION} | solver v{dlm.__version__} | backbones v{bk.__version__}")
    add(f"work dtype (construction path): {str(bk.work_dtype()).replace('torch.', '')}")
    add(f"arms: {', '.join(backbones)}   reference: {REFERENCE_BACKBONE}")
    add(f"datasets: {', '.join(args.datasets)} | classes: {args.classes} | seeds: {args.seeds}")
    add(f"objective: {METHOD} | p=2, nu=10, eta=0.25 auto-once")
    add("Everything except the convolution parameterisation is fixed.")
    for k, v in notes.items():
        add(f"NOTE: backbone {k}: {v}")
    add("")

    add("DETECTION AND CERTIFIED RANKING (mean over classes x seeds)")
    add("-" * 110)
    hdr = (f"{'dataset':<14}{'backbone':<11}{'n':>4}{'geom':>6}"
           f"{'AUROC':>9}{'cAUC@8':>9}{'cAUC@16':>9}{'cAUC@36':>9}{'cAUC@72':>9}{'cAUCarea':>10}")
    add(hdr)
    for r in eval_summ:
        add(f"{str(r['dataset']):<14}{str(r['backbone']):<11}{r['n_runs']:>4}"
            f"{r.get('geometry_valid', 0):>4}/{r['n_runs']:<1}"
            f"{r.get('test_auroc_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_8_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_16_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_36_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_72_mean', float('nan')):>9.4f}"
            f"{r.get('cauc_area_0_72_mean', float('nan')):>10.4f}")
    add("")

    add("ENCODER DIAGNOSTICS  (why an arm wins or loses)")
    add("-" * 110)
    add("sigma_min = smallest singular value over the six deployed convolutions;")
    add("emp/dec   = empirical pre-normalisation gain / declared L_pre, i.e. how much")
    add("            of the certified encoder allowance the representation actually uses.")
    add(f"{'dataset':<14}{'backbone':<11}{'params':>9}{'sig_min':>9}{'sig_min_med':>12}"
        f"{'emp/dec':>9}{'R_pre_med':>10}{'kappa_med':>10}{'ms/step':>9}{'us/img':>8}")
    for r in eval_summ:
        add(f"{str(r['dataset']):<14}{str(r['backbone']):<11}"
            f"{r.get('n_params_mean', float('nan')):>9.0f}"
            f"{r.get('sigma_min_deployed_min_mean', float('nan')):>9.4f}"
            f"{r.get('sigma_min_deployed_median_mean', float('nan')):>12.4f}"
            f"{r.get('utilisation_mean', float('nan')):>9.4f}"
            f"{r.get('R_pre_median_mean', float('nan')):>10.3f}"
            f"{r.get('kappa_median_mean', float('nan')):>10.3f}"
            f"{r.get('train_ms_per_step_probe_mean', float('nan')):>9.1f}"
            f"{r.get('infer_us_per_image_mean', float('nan')):>8.1f}")
    add("")

    if tsumm:
        add("CERTIFICATE TIGHTNESS   R_cert <= R_true <= R_flip")
        add("-" * 110)
        add(f"{'dataset':<14}{'backbone':<11}{'n':>6}{'flips':>7}{'R_cert':>10}"
            f"{'R_flip':>10}{'T_R med':>10}{'q_enc':>8}{'q_RBF':>8}{'viol':>6}")
        for r in tsumm:
            add(f"{str(r['dataset']):<14}{str(r['backbone']):<11}{r['n_samples']:>6}"
                f"{r.get('flip_found', 0):>7}"
                f"{r.get('R_cert_median', float('nan')):>10.4f}"
                f"{r.get('R_flip_median', float('nan')):>10.4f}"
                f"{r.get('T_R_median', float('nan')):>10.4f}"
                f"{r.get('q_enc_at_flip_median', float('nan')):>8.4f}"
                f"{r.get('q_RBF_at_flip_median', float('nan')):>8.4f}"
                f"{r.get('violations', 0):>6}")
        tot_v = sum(int(r.get("violations", 0)) for r in tsumm)
        add("")
        add(f"TOTAL CERTIFICATE VIOLATIONS: {tot_v}"
            + ("  <-- INVESTIGATE BEFORE REPORTING" if tot_v else "  (none)"))
        add("")

    if paired:
        add(f"PAIRED TESTS vs {REFERENCE_BACKBONE} (Wilcoxon, paired within class x seed, Holm)")
        add("-" * 110)
        add(f"{'dataset':<14}{'metric':<16}{'backbone':<11}{'n':>4}{'med diff':>11}"
            f"{'W/L':>9}{'p_raw':>10}{'p_holm':>10}  sig")
        for r in paired:
            add(f"{str(r['dataset']):<14}{str(r['metric']):<16}{str(r['backbone']):<11}"
                f"{r['n_pairs']:>4}{r['median_diff']:>11.4f}"
                f"{r['wins']:>5}/{r['losses']:<3}"
                f"{r['p_raw']:>10.4f}{r['p_holm']:>10.4f}"
                f"  {'*' if r['significant_holm_0.05'] else '.'}")
        add("")

    add("READING THIS FOR THE PAPER")
    add("-" * 110)
    add("1. cAUC (not clean AUROC) is the ablation's primary metric: it is the")
    add("   fraction of anomaly-normal pairs whose ordering provably survives the")
    add("   full perturbation budget, and it is what a better encoder should move.")
    add("2. T_R is a conservative diagnostic, not exact tightness: a stronger attack")
    add("   could still find a smaller decision-changing perturbation, so report it")
    add("   as an upper bound on the empirical flip radius.")
    add("3. Any nonzero violation count invalidates the corresponding arm's")
    add("   certificate and must be resolved before the numbers are used.")
    add("4. aol and spectral are 1-Lipschitz controls, not competitors. Quote them")
    add("   alongside sigma_min to show that certified performance tracks encoder")
    add("   conditioning rather than the Lipschitz bound alone.")
    add("5. Paired differences that do not survive Holm correction should be")
    add("   reported as inconclusive, not as a ranking.")
    add("")
    add("Files: " + ", ".join(sorted(p.name for p in rdir.glob("*.csv"))))

    text = "\n".join(L)
    base.atomic_text(text, rdir / "REPORT.txt")
    print("\n" + text)


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Comparison of certifiable encoders for certified DLM-SVDD "
                    "(p=2, nu=10, radius-integral; only the convolution "
                    "parameterisation varies).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--phase", default="all",
                   choices=("all", "train", "eval", "diagnostics", "tightness", "report"))
    p.add_argument("--backbones", nargs="+", default=list(bk.DEFAULT_CAMPAIGN),
                   help=f"arms to run; known: {bk.available_backbones()}")
    p.add_argument("--include-spectral", action="store_true",
                   help="add the spectral-normalisation negative control")
    p.add_argument("--datasets", nargs="+", default=["fashionmnist", "cifar10"],
                   choices=("fashionmnist", "cifar10"))
    p.add_argument("--classes", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--work-dtype", default="float32", choices=("float32", "float64"),
                   help="precision of the backbone CONSTRUCTION path (default float32, the "
                        "precision of the reported runs). Soundness is "
                        "unaffected (the deployed operator norm is always measured "
                        "in float64 after rounding), but float64 can be much slower "
                        "on some GPUs and dominate the LOT/SOC run time.")
    p.add_argument("--data-root", type=Path,
                   default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    p.add_argument("--out-root", type=Path,
                   default=Path(os.environ.get(
                       "DLM_BACKBONE_OUT",
                       str(Path("runs") / "encoders"))))
    p.add_argument("--tightness-per-side", type=int,
                   default=int(base.CFG["tightness_per_side"]))
    p.add_argument("--tightness-batch", type=int, default=int(base.CFG["tightness_batch"]))
    p.add_argument("--include-fallback-tightness", action="store_true",
                   help="also run tightness on geometry-invalid cells (q90 threshold)")
    p.add_argument("--epochs", type=int, default=None,
                   help="override the epoch budget (changes the protocol hash)")
    p.add_argument("--run-self-tests", action="store_true",
                   help="run the certifier.py and backbones.py self-tests first")
    p.add_argument("--smoke", action="store_true",
                   help="tiny end-to-end check: 1 dataset, 1 class, 1 seed, "
                        "2 epochs, small subsets. Writes to <out-root>/smoke.")
    a = p.parse_args()

    a.data_root = a.data_root.expanduser().resolve()
    a.out_root = a.out_root.expanduser().resolve()
    a.classes = sorted(set(int(c) for c in a.classes))
    a.seeds = sorted(set(int(s) for s in a.seeds))
    a.datasets = list(dict.fromkeys(a.datasets))
    if any(c < 0 or c > 9 for c in a.classes):
        p.error("--classes must be between 0 and 9")
    if any(s < 0 for s in a.seeds):
        p.error("--seeds must be nonnegative")
    if a.tightness_per_side <= 0 or a.tightness_batch <= 0:
        p.error("tightness sizes must be positive")
    if a.include_spectral and "spectral" not in a.backbones:
        a.backbones = list(a.backbones) + ["spectral"]
    if a.smoke:
        a.out_root = a.out_root / "smoke"
        a.datasets = a.datasets[:1]
        a.classes = a.classes[:1]
        a.seeds = a.seeds[:1]
        a.epochs = a.epochs or 2
        a.tightness_per_side = min(a.tightness_per_side, 3)
        a.tightness_batch = min(a.tightness_batch, 3)
    return a


def main() -> None:
    args = parse_args()
    install_protocol(args.work_dtype)

    if args.epochs is not None:
        base.CFG["epochs"] = int(args.epochs)
        base.CFG["eval_every"] = max(1, min(int(base.CFG["eval_every"]), int(args.epochs)))
    if args.smoke:
        base.CFG["val_cert_per_side"] = 25
        base.CFG["test_cert_per_side"] = 25
        base.CFG["fw_iters_train"] = 60
        base.CFG["final_refit_chunk"] = 2000
        base.CFG["final_refit_max_total"] = 8000
        base.CFG["final_fw_gap_target"] = 1e-6
        base.CFG["final_fw_gap_hard_fail"] = 1e-2
        base.CFG["pgd_steps"] = 12
        base.CFG["pgd_restarts"] = 1
        base.CFG["max_bracket_rounds"] = 6
        base.CFG["binary_rounds"] = 3
        base.CFG["unresolved_steps"] = 16
        base.CFG["unresolved_restarts"] = 1
        base.CFG["direction_refine_rounds"] = 6
        base.CFG["fmn_steps"] = 30
        base.CFG["fmn_runs"] = ((0.05, 5.0),)
        ABLATION_CFG["diag_samples"] = 32
        ABLATION_CFG["diag_audit_points"] = 1
        ABLATION_CFG["diag_audit_iters"] = 4
        ABLATION_CFG["diag_timing_batch"] = 8

    backbones, notes = resolve_backbones(args.backbones)
    if not backbones:
        raise SystemExit("no runnable backbones")
    if REFERENCE_BACKBONE not in backbones:
        print(f"[warning] the reference backbone {REFERENCE_BACKBONE!r} is not in this "
              f"run; paired comparisons will be skipped.")

    device = torch.device(args.device)
    args.out_root.mkdir(parents=True, exist_ok=True)
    man = campaign_manifest(args, backbones, notes)
    mpath = args.out_root / "campaign_manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        for b in backbones:
            o = (old.get("arm_hashes") or {}).get(b)
            if o is not None and o != man["arm_hashes"][b]:
                raise RuntimeError(
                    f"Refusing to reuse {args.out_root}: the scientific configuration "
                    f"for backbone {b!r} changed (stored {o!r}, current "
                    f"{man['arm_hashes'][b]!r}). Use a new --out-root."
                )
        merged = dict(old)
        merged["arm_hashes"] = {**(old.get("arm_hashes") or {}), **man["arm_hashes"]}
        merged["backbones"] = sorted(set(old.get("backbones", [])) | set(backbones))
        merged["backbone_specs"] = {**old.get("backbone_specs", {}), **man["backbone_specs"]}
        merged["last_run_unix"] = time.time()
        base.atomic_json(merged, mpath)
    else:
        base.atomic_json({**man, "created_unix": time.time()}, mpath)

    print("=" * 96)
    print("CERTIFIED DLM-SVDD: COMPARISON OF CERTIFIABLE ENCODERS")
    print("=" * 96)
    print("device:      ", device)
    print("output:      ", args.out_root)
    print("arms:        ", ", ".join(backbones), f"(reference: {REFERENCE_BACKBONE})")
    print("datasets:    ", args.datasets)
    print("classes:     ", args.classes)
    print("seeds:       ", args.seeds)
    print("objective:   ", METHOD, "| p=2, nu=10, eta=0.25 auto-once")
    print("work dtype:  ", str(bk.work_dtype()).replace("torch.", ""))
    print("cells/arm:   ", len(args.datasets) * len(args.classes) * len(args.seeds),
          f"| total {len(backbones) * len(args.datasets) * len(args.classes) * len(args.seeds)}")
    if args.smoke:
        print("MODE:         SMOKE CHECK -- results are not scientific output")

    if args.run_self_tests:
        print("\n[self-test] certifier")
        fn = getattr(dlm, "self_test", None) or getattr(dlm, "_self_test", None)
        if fn is not None:
            r = fn(device=str(device))
            if isinstance(r, list) and r:
                raise RuntimeError(f"certifier self-test failures: {r[:5]}")
        print("\n[self-test] backbones")
        r = bk.self_test(device=str(device))
        if r:
            raise RuntimeError(f"backbones self-test failures: {r[:5]}")

    t0 = time.time()
    for phase in ("train", "eval", "diagnostics", "tightness"):
        if args.phase in ("all", phase):
            print("\n" + "#" * 96)
            print(f"# PHASE: {phase.upper()}")
            print("#" * 96)
            run_phase(args, backbones, device, phase)
    if args.phase in ("all", "report"):
        print("\n" + "#" * 96)
        print("# PHASE: REPORT")
        print("#" * 96)
        generate_reports(args, backbones, notes)

    print(f"\nDONE in {(time.time() - t0) / 3600:.2f} h. Reports: {args.out_root / 'reports'}")


if __name__ == "__main__":
    main()
