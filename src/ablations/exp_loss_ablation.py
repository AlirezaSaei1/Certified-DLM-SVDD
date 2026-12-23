#!/usr/bin/env python3
"""
exp_loss_ablation.py: architecture versus robust training (Table 3,
Fashion-MNIST and CIFAR-10 rows).

How much of the certified performance of the BRO encoder comes from the
certifiable architecture and the certificate, and how much from the
certified-area (radius-integral) representation loss?

This script trains

    BRO + the original clean DLM-SVDD representation loss only

and evaluates it with exactly the same deterministic certificate and PGD+FMN
tightness procedure as exp_encoders.py.  The only change relative to the BRO
run of exp_encoders.py is the training loss:

    exp_encoders.py (BRO):
        L = L_clean + 0.5 * L_radius_integral

    this script:
        L = L_clean

Attacks are still used at evaluation time for R_flip and tightness.  The
report compares against the BRO results of exp_encoders.py, read from
--reference-root.  The CIFAR-100 rows of Table 3 are produced by
exp_cifar100.py.

Usage (from src/)
-----------------
    # tiny end-to-end check
    python3 ablations/exp_loss_ablation.py --smoke

    # full training, evaluation, diagnostics, tightness, and report
    python3 ablations/exp_loss_ablation.py --out-root runs/loss --reference-root runs/encoders

    # staged
    python3 ablations/exp_loss_ablation.py --phase train
    python3 ablations/exp_loss_ablation.py --phase eval
    python3 ablations/exp_loss_ablation.py --phase tightness
    python3 ablations/exp_loss_ablation.py --phase report

The run is resumable, with the same epoch-level training and batch-level
tightness checkpoints as exp_encoders.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

# "v64" is the short name of exp_encoders.py in this file; the same label
# identifies its runs in the result files.
try:
    import exp_encoders as v64
except Exception as exc:
    raise RuntimeError(
        "Could not import exp_encoders.py. Run this script from the src/ directory."
    ) from exc

dlm = v64.dlm
bk = v64.bk
base = v64.base

if getattr(dlm, "__version__", None) != "6.3":
    raise RuntimeError(f"expected certifier.py version 6.3, got {getattr(dlm,'__version__',None)!r}")
if not str(getattr(bk, "__version__", "")).startswith("6.4"):
    raise RuntimeError(f"expected backbones.py version 6.4, got {getattr(bk,'__version__',None)!r}")

RUNNER_VERSION = "6.4.3-bro-clean-ablation"
METHOD = "clean"
BACKBONE = "bro"

# Preserve the original functions before installing the clean-objective shim.
_ORIG_METHOD_SPEC = base.method_spec
_ORIG_SOFT_PAIR_RADIUS_LOSS = base.soft_pair_radius_loss


def _clean_method_spec(name: str):
    """
    v64.train_one_backbone expects spec['kind'] == 'radius_integral'.  For
    METHOD='clean', a zero-weight spec of that shape is returned so that the
    same training loop is reused.  The robust loss is also replaced by an
    exact zero below, so the optimized objective is exactly L_clean.
    """
    if name == METHOD:
        return {
            "kind": "radius_integral",
            "beta": 0.0,
            "objective": "clean_only",
            "scientific_note": "compatibility shim; optimized loss is exactly L_clean",
        }
    return _ORIG_METHOD_SPEC(name)


def _zero_radius_loss(model, pre, f, y, svdd, radius_scale, Lpre):
    """Exact differentiable zero. No radius-integral computation is performed."""
    return f.sum() * 0.0


def install_clean_protocol(work_dtype: str) -> None:
    # Configure exp_encoders.py for this run.
    v64.RUNNER_VERSION = RUNNER_VERSION
    v64.METHOD = METHOD
    v64.REFERENCE_BACKBONE = BACKBONE

    # Bind the objective identity into the hash.
    v64.ABLATION_CFG.update({
        "objective_ablation": "BRO clean DLM-SVDD only",
        "training_objective": "L_clean",
        "radius_integral_weight": 0.0,
    })

    # The shared training loop now optimizes exactly L_clean.
    base.method_spec = _clean_method_spec
    base.soft_pair_radius_loss = _zero_radius_loss

    # Installs NumPy compatibility, generic-backbone checkpoint loader,
    # work dtype, and base.METHODS=(METHOD,).
    v64.install_protocol(work_dtype)

    if tuple(base.METHODS) != (METHOD,):
        raise RuntimeError(f"failed to lock base.METHODS to {METHOD!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Loss ablation for certified DLM-SVDD: BRO trained with the clean "
            "DLM-SVDD loss only, with the same p=2, nu=10, eta=.25, "
            "architecture, selection, certificate and PGD+FMN evaluation as "
            "the BRO run of exp_encoders.py."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--phase",
        choices=("all", "train", "eval", "diagnostics", "tightness", "report"),
        default="all",
    )
    p.add_argument(
        "--datasets", nargs="+",
        choices=("fashionmnist", "cifar10"),
        default=["fashionmnist", "cifar10"],
    )
    p.add_argument("--classes", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument(
        "--work-dtype", choices=("float32", "float64"), default="float32",
        help="construction precision of the encoder (float32 matches the reported runs)",
    )
    p.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("DLM_DATA_ROOT", "./data")),
    )
    p.add_argument(
        "--out-root", type=Path,
        default=Path(os.environ.get(
            "DLM_BRO_CLEAN_OUT",
            str(Path("runs") / "loss"),
        )),
    )
    p.add_argument(
        "--reference-root", type=Path,
        default=Path("runs") / "encoders",
        help="output folder of exp_encoders.py; used only for the comparison report",
    )
    p.add_argument(
        "--tightness-per-side", type=int,
        default=int(base.CFG["tightness_per_side"]),
    )
    p.add_argument(
        "--tightness-batch", type=int,
        default=int(base.CFG["tightness_batch"]),
    )
    p.add_argument("--include-fallback-tightness", action="store_true")
    p.add_argument(
        "--epochs", type=int, default=None,
        help="override the epoch budget (changes the protocol hash); leave unset for the reported runs",
    )
    p.add_argument("--run-self-tests", action="store_true")
    p.add_argument(
        "--smoke", action="store_true",
        help="tiny end-to-end check; writes below <out-root>/smoke",
    )
    a = p.parse_args()

    a.data_root = a.data_root.expanduser().resolve()
    a.out_root = a.out_root.expanduser().resolve()
    a.reference_root = a.reference_root.expanduser().resolve()
    a.datasets = list(dict.fromkeys(a.datasets))
    a.classes = sorted(set(int(c) for c in a.classes))
    a.seeds = sorted(set(int(s) for s in a.seeds))

    if any(c < 0 or c > 9 for c in a.classes):
        p.error("--classes must be in 0..9")
    if any(s < 0 for s in a.seeds):
        p.error("--seeds must be nonnegative")
    if a.tightness_per_side <= 0 or a.tightness_batch <= 0:
        p.error("tightness sizes must be positive")

    # Attributes read by the code shared with exp_encoders.py.
    a.backbones = [BACKBONE]
    a.include_spectral = False

    if a.smoke:
        a.out_root = a.out_root / "smoke"
        a.datasets = a.datasets[:1]
        a.classes = a.classes[:1]
        a.seeds = a.seeds[:1]
        a.epochs = a.epochs or 2
        a.tightness_per_side = min(a.tightness_per_side, 3)
        a.tightness_batch = min(a.tightness_batch, 3)

    return a


def apply_runtime_overrides(args: argparse.Namespace) -> None:
    if args.epochs is not None:
        base.CFG["epochs"] = int(args.epochs)
        base.CFG["eval_every"] = max(
            1, min(int(base.CFG["eval_every"]), int(args.epochs))
        )

    if args.smoke:
        # Same smoke-check reductions as exp_encoders.py.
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

        v64.ABLATION_CFG["diag_samples"] = 32
        v64.ABLATION_CFG["diag_audit_points"] = 1
        v64.ABLATION_CFG["diag_audit_iters"] = 4
        v64.ABLATION_CFG["diag_timing_batch"] = 8


def campaign_manifest(args: argparse.Namespace, phash: str) -> dict:
    return {
        "runner_version": RUNNER_VERSION,
        "solver_module": dlm.__version__,
        "backbones_module": bk.__version__,
        "backbone": BACKBONE,
        "method": METHOD,
        "objective": "clean DLM-SVDD representation loss only",
        "loss_equation": "L_total = L_clean",
        "radius_integral_weight": 0.0,
        "comparison_target": "BRO + radius_integral_b0.5 from exp_encoders.py",
        "work_dtype": str(bk.work_dtype()).replace("torch.", ""),
        "datasets": list(args.datasets),
        "classes": list(args.classes),
        "seeds": list(args.seeds),
        "protocol_hash": phash,
        "cfg": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in base.CFG.items()
        },
        "frozen_statement": (
            "Same BRO architecture, data splits, labelled-anomaly pool, p=2, nu=10, "
            "dc1=dc2=1, gamma auto_once eta=.25, optimizer/schedule, checkpoint "
            "selection (val cAUC@8 then AUROC), deployment rule, deterministic "
            "certificate, cAUC evaluation and PGD+FMN tightness protocol as the "
            "BRO radius-integral run of exp_encoders.py. Only the radius-integral "
            "representation term is removed."
        ),
    }


def _f(x, default=float("nan")):
    try:
        return float(x)
    except Exception:
        return default


def _mean(rows: List[dict], key: str) -> float:
    vals = [_f(r.get(key)) for r in rows]
    vals = [x for x in vals if np.isfinite(x)]
    return float(np.mean(vals)) if vals else float("nan")


def _median(rows: List[dict], key: str, *, flips_only=False) -> float:
    vals = []
    for r in rows:
        if flips_only and not base.as_bool(r.get("flip_found_combined")):
            continue
        x = _f(r.get(key))
        if np.isfinite(x):
            vals.append(x)
    return float(np.median(vals)) if vals else float("nan")


def write_clean_vs_radius_report(args: argparse.Namespace) -> None:
    """
    Side-by-side comparison with the BRO radius-integral results of
    exp_encoders.py.  This never merges checkpoints or hashes; it only reads
    finished CSVs.
    """
    clean_eval_p = args.out_root / "reports" / "backbone_per_run.csv"
    clean_tight_p = args.out_root / "reports" / "tightness_per_sample.csv"

    ref_eval_p = args.reference_root / "reports" / "backbone_per_run.csv"
    ref_tight_p = args.reference_root / "reports" / "tightness_per_sample.csv"

    if not clean_eval_p.exists():
        return

    clean_ev = [
        r for r in base.read_csv(clean_eval_p)
        if str(r.get("backbone")) == BACKBONE
    ]
    ref_ev = []
    if ref_eval_p.exists():
        ref_ev = [
            r for r in base.read_csv(ref_eval_p)
            if str(r.get("backbone")) == BACKBONE
            and str(r.get("method", "radius_integral_b0.5")) == "radius_integral_b0.5"
        ]
        # Report CSVs may not carry the method column explicitly.
        if not ref_ev:
            ref_ev = [
                r for r in base.read_csv(ref_eval_p)
                if str(r.get("backbone")) == BACKBONE
            ]

    clean_tg = base.read_csv(clean_tight_p) if clean_tight_p.exists() else []
    clean_tg = [r for r in clean_tg if str(r.get("backbone", BACKBONE)) == BACKBONE]

    ref_tg = base.read_csv(ref_tight_p) if ref_tight_p.exists() else []
    ref_tg = [r for r in ref_tg if str(r.get("backbone")) == BACKBONE]

    metrics = [
        "test_auroc", "test_bacc_deployed",
        "cauc_8", "cauc_16", "cauc_36", "cauc_72", "cauc_area_0_72",
        "cbacc_8", "cbacc_16", "cbacc_36", "cbacc_72",
        "certfrac_8", "certfrac_16", "certfrac_36", "certfrac_72",
    ]

    rows = []
    paired = []
    for ds in args.datasets:
        ce = [r for r in clean_ev if r.get("dataset") == ds]
        re = [r for r in ref_ev if r.get("dataset") == ds]

        row = {"dataset": ds, "clean_n": len(ce), "radius_n": len(re)}
        for m in metrics:
            row[f"clean_{m}"] = _mean(ce, m)
            row[f"radius_{m}"] = _mean(re, m)
            a, b = row[f"clean_{m}"], row[f"radius_{m}"]
            row[f"delta_clean_minus_radius_{m}"] = (
                a - b if np.isfinite(a) and np.isfinite(b) else float("nan")
            )

            # Exact class-seed paired test when both runs are complete.
            ci = {(int(r["class"]), int(r["seed"])): r for r in ce}
            ri = {(int(r["class"]), int(r["seed"])): r for r in re}
            dif = []
            for k in sorted(set(ci) & set(ri)):
                x = _f(ci[k].get(m)); y = _f(ri[k].get(m))
                if np.isfinite(x) and np.isfinite(y):
                    dif.append(x - y)
            if dif:
                stat, p = base.safe_wilcoxon(np.asarray(dif, dtype=float))
                paired.append({
                    "dataset": ds,
                    "metric": m,
                    "n_pairs": len(dif),
                    "mean_diff_clean_minus_radius": float(np.mean(dif)),
                    "median_diff_clean_minus_radius": float(np.median(dif)),
                    "clean_wins": int(sum(x > 0 for x in dif)),
                    "clean_losses": int(sum(x < 0 for x in dif)),
                    "wilcoxon_stat": stat,
                    "p_raw": p,
                })

        ct = [r for r in clean_tg if r.get("dataset") == ds]
        rt = [r for r in ref_tg if r.get("dataset") == ds]
        ratio_key = getattr(
            v64, "TIGHT_RATIO_KEY", "R_cert_final_over_R_flip_combined"
        )

        row.update({
            "clean_tight_n": len(ct),
            "radius_tight_n": len(rt),
            "clean_flip_found": sum(base.as_bool(r.get("flip_found_combined")) for r in ct),
            "radius_flip_found": sum(base.as_bool(r.get("flip_found_combined")) for r in rt),
            "clean_Rcert_median": _median(ct, "R_cert_final"),
            "radius_Rcert_median": _median(rt, "R_cert_final"),
            "clean_Rflip_median": _median(ct, "R_flip_combined", flips_only=True),
            "radius_Rflip_median": _median(rt, "R_flip_combined", flips_only=True),
            "clean_TR_median": _median(ct, ratio_key, flips_only=True),
            "radius_TR_median": _median(rt, ratio_key, flips_only=True),
            "clean_violations": sum(base.as_bool(r.get("certificate_violation")) for r in ct),
            "radius_violations": sum(base.as_bool(r.get("certificate_violation")) for r in rt),
        })
        rows.append(row)

    rdir = args.out_root / "reports"
    base.write_csv(rows, rdir / "clean_vs_radius_summary.csv")
    base.write_csv(paired, rdir / "clean_vs_radius_paired.csv")

    L = []
    add = L.append
    add("=" * 112)
    add("BRO CLEAN DLM-SVDD vs BRO RADIUS-INTEGRAL")
    add("=" * 112)
    add("Only training objective changes: clean uses L_clean; reference uses L_clean + 0.5 L_radius-integral.")
    add("Same BRO, p=2, nu=10, eta=.25, splits, seeds, selection, certificate and attack protocol.")
    add("")
    add(f"{'dataset':<14}{'objective':<18}{'AUROC':>9}{'c8':>9}{'c16':>9}{'c36':>9}{'c72':>9}{'area':>9}{'Rcert':>10}{'Rflip':>10}{'T_R':>9}")
    for r in rows:
        for tag, pref in (("clean", "clean"), ("radius-int", "radius")):
            add(
                f"{r['dataset']:<14}{tag:<18}"
                f"{r.get(pref+'_test_auroc', float('nan')):>9.4f}"
                f"{r.get(pref+'_cauc_8', float('nan')):>9.4f}"
                f"{r.get(pref+'_cauc_16', float('nan')):>9.4f}"
                f"{r.get(pref+'_cauc_36', float('nan')):>9.4f}"
                f"{r.get(pref+'_cauc_72', float('nan')):>9.4f}"
                f"{r.get(pref+'_cauc_area_0_72', float('nan')):>9.4f}"
                f"{r.get(pref+'_Rcert_median', float('nan')):>10.4f}"
                f"{r.get(pref+'_Rflip_median', float('nan')):>10.4f}"
                f"{r.get(pref+'_TR_median', float('nan')):>9.4f}"
            )
    add("")
    add("Interpretation rule:")
    add("- If radius-integral raises R_cert/cAUC while R_flip is unchanged or larger, it adds useful certified robustness.")
    add("- A larger T_R alone is not enough if R_cert and R_flip both shrink.")
    add("- R_flip and T_R are empirical attack diagnostics; R_cert <= R_true <= R_flip^emp remains the interpretation.")
    add("")
    if not ref_eval_p.exists():
        add(f"WARNING: reference eval CSV not found: {ref_eval_p}")
    if not ref_tight_p.exists():
        add(f"WARNING: reference tightness CSV not found: {ref_tight_p}")

    base.atomic_text("\n".join(L) + "\n", rdir / "CLEAN_VS_RADIUS_REPORT.txt")
    print("\n".join(L))


def main() -> None:
    args = parse_args()
    install_clean_protocol(args.work_dtype)
    apply_runtime_overrides(args)

    ok, msg = bk.backbone_requirement_ok(BACKBONE)
    if not ok:
        raise RuntimeError(f"BRO backbone unavailable: {msg}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    args.out_root.mkdir(parents=True, exist_ok=True)

    phash = v64.arm_hash(args, BACKBONE)
    manifest = campaign_manifest(args, phash)
    mpath = args.out_root / "campaign_manifest.json"

    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        old_hash = old.get("protocol_hash")
        if old_hash is not None and old_hash != phash:
            raise RuntimeError(
                f"Refusing to mix protocols in {args.out_root}: stored hash "
                f"{old_hash!r}, current {phash!r}. Use a new --out-root."
            )
    else:
        base.atomic_json({**manifest, "created_unix": time.time()}, mpath)

    print("=" * 104)
    print("CERTIFIED DLM-SVDD: LOSS ABLATION (BRO, CLEAN LOSS ONLY)")
    print("=" * 104)
    print("device:       ", device)
    print("output:       ", args.out_root)
    print("reference:    ", args.reference_root)
    print("datasets:     ", args.datasets)
    print("classes:      ", args.classes)
    print("seeds:        ", args.seeds)
    print("backbone:     ", BACKBONE)
    print("objective:    L_clean ONLY")
    print("radius loss:  DISABLED (weight exactly 0)")
    print("adv training: DISABLED")
    print("p/nu/eta:     2 / 10 / 0.25 auto-once")
    print("work dtype:   ", str(bk.work_dtype()).replace("torch.", ""))
    if args.smoke:
        print("MODE:          SMOKE CHECK -- not scientific output")

    if args.run_self_tests:
        print("\n[self-test] certifier")
        fn = getattr(dlm, "self_test", None) or getattr(dlm, "_self_test", None)
        if fn is not None:
            r = fn(device="cpu")
            if isinstance(r, list) and r:
                raise RuntimeError(f"certifier self-test failures: {r[:5]}")
        print("\n[self-test] backbones")
        r = bk.self_test(device="cpu")
        if r:
            raise RuntimeError(f"backbones self-test failures: {r[:5]}")

    phases = ("train", "eval", "diagnostics", "tightness")
    for phase in phases:
        if args.phase in ("all", phase):
            print("\n" + "#" * 104)
            print(f"# PHASE: {phase.upper()}")
            print("#" * 104)
            v64.run_phase(args, [BACKBONE], device, phase)

    if args.phase in ("all", "report"):
        print("\n" + "#" * 104)
        print("# PHASE: REPORT")
        print("#" * 104)
        # Standard aggregation of exp_encoders.py for the clean BRO run.
        v64.generate_reports(args, [BACKBONE], notes={})
        # Comparison with the BRO radius-integral run.
        write_clean_vs_radius_report(args)

    print(f"\nDONE. Reports: {args.out_root / 'reports'}")


if __name__ == "__main__":
    main()
