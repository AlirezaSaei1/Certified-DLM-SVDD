#!/usr/bin/env python3
"""
exp_cifar100.py: the main CIFAR-100 experiments (the CIFAR-100 rows of Tables
1 to 4 and the CIFAR-100 soundness and tightness results), shardable over
several concurrent jobs.

Configurations
--------------
    dlm/bro/radius      DLM-SVDD, BRO encoder,  L_clean + 0.5*L_radius_integral
    dlm/lot/radius      DLM-SVDD, LOT encoder,  same
    dlm/soc/radius      DLM-SVDD, SOC encoder,  same
    dlm/cayley/radius   DLM-SVDD, Cayley encoder, same
    dlm/aol/radius      DLM-SVDD, AOL encoder,  same
    dlm/bro/clean       DLM-SVDD, BRO encoder,  L_clean only
    dlm/lot/clean       DLM-SVDD, LOT encoder,  L_clean only
    ocsdf/bro/pure      one-class OCSDF, BRO encoder, synthetic negatives only
    ocsdf/lot/pure      one-class OCSDF, LOT encoder, synthetic negatives only
    ocsdf/bro/labels    OCSDF, BRO encoder, + the same labeled anomalies as DLM-SVDD
    ocsdf/lot/labels    OCSDF, LOT encoder, + the same labeled anomalies

Grid: 100 fine classes x 3 seeds x 11 configurations = 3300 train/eval cells.
Tightness runs on every fifth fine class (20 classes), i.e. 660 cells.
These are the defaults and the settings of the paper.

Other class settings (not used in the paper)
--------------------------------------------
    --label-mode coarse       the 20 superclasses are the classes; training,
                              evaluation and attacks cover all 20
    --attack-class-step K     attack every K-th class (1 = every class)
Use a separate --out-root for each setting.

Sharding at cell level
----------------------
`base.science_protocol` folds `args.classes` into `protocol_hash`, and
`require_hash` refuses to reuse any cell whose stored hash differs.  If two
shards ran with different --classes lists, they would write cells under
mutually incompatible hashes and the report phase (which must see all 100
classes) would reject them.  So every shard carries the FULL class list in its
namespace, which is what the hash sees, and only the iteration order is
sharded.

Output isolation
----------------
One directory per configuration.  This is required: `base.METHODS` and the
patched objective differ per configuration, and for OCSDF
`use_labeled_anomalies` enters `arm_hash` while `arm_root` ignores it, so the
one-class and labeled variants would otherwise share a path under different
hashes.

Resuming
--------
Every per-cell entry point returns early when its outputs exist; training
additionally checkpoints per epoch and tightness per batch.  This driver adds
a per-shard progress log and a measured cost model, so each session reports
what is left and projects completion.

Usage (from src/)
-----------------
    # plan only: prints the grid, shard balance and projected cost
    python3 experiments/exp_cifar100.py --phase plan --num-shards 1

    # single machine
    python3 experiments/exp_cifar100.py --phase train     --num-shards 1 --out-root runs/c100
    python3 experiments/exp_cifar100.py --phase eval      --num-shards 1 --out-root runs/c100
    python3 experiments/exp_cifar100.py --phase tightness --num-shards 1 --out-root runs/c100
    python3 experiments/exp_cifar100.py --phase report                   --out-root runs/c100

    # N concurrent jobs: run each phase with --shard 0..N-1 --num-shards N,
    # then --phase report once all shards are done.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

CAMPAIGN_VERSION = "1.0-c100-campaign"

DATASET = "cifar100"
N_CLASSES = 100
SEEDS = (0, 1, 2)
# Stratified tightness subset: every fifth fine label.
TIGHTNESS_CLASSES = tuple(range(0, N_CLASSES, 5))
PAPER_TIGHTNESS_CLASSES = TIGHTNESS_CLASSES


def apply_class_options(args) -> None:
    """Class lists for the chosen options.

    The defaults (fine labels, attacks on every fifth class) are the settings
    of the paper and leave the two constants above unchanged.  With
    --label-mode coarse the classes are the 20 superclasses and all of them
    are attacked.  --attack-class-step K attacks every K-th class.
    """
    global N_CLASSES, TIGHTNESS_CLASSES
    if args.label_mode == "coarse":
        N_CLASSES = 20
        TIGHTNESS_CLASSES = tuple(range(N_CLASSES))
    if args.attack_class_step is not None:
        if int(args.attack_class_step) < 1:
            raise SystemExit("--attack-class-step must be at least 1")
        TIGHTNESS_CLASSES = tuple(range(0, N_CLASSES, int(args.attack_class_step)))


# ---------------------------------------------------------------------------
# Arm table
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    kind: str          # "dlm" | "ocsdf"
    backbone: str      # "bro" | "lot" | "soc" | "cayley" | "aol"
    variant: str       # dlm: "radius"|"clean";  ocsdf: "pure"|"labels"
    # Relative per-cell cost, used only to balance shards.  Anchored on the
    # reported CIFAR-10 training-step probe (BRO 24.7 ms, LOT 110.0 ms).
    weight: float

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.backbone}_{self.variant}"

    @property
    def uses_labels(self) -> bool:
        return self.variant == "labels"


ARMS: Tuple[Arm, ...] = (
    Arm("dlm", "bro", "radius", 1.0),
    Arm("dlm", "lot", "radius", 3.5),
    Arm("dlm", "bro", "clean", 0.8),
    Arm("dlm", "lot", "clean", 3.0),
    Arm("ocsdf", "bro", "pure", 1.2),
    Arm("ocsdf", "lot", "pure", 3.8),
    Arm("ocsdf", "bro", "labels", 1.2),
    Arm("ocsdf", "lot", "labels", 3.8),
    # The other three encoders of Table 1.  The weights are the CIFAR-10
    # training-step times relative to BRO (SOC 134.5 ms, Cayley 77.5 ms,
    # AOL 19.5 ms).
    Arm("dlm", "soc", "radius", 5.4),
    Arm("dlm", "cayley", "radius", 3.1),
    Arm("dlm", "aol", "radius", 0.8),
)

ARMS_BY_NAME = {a.name: a for a in ARMS}


@dataclass(frozen=True)
class Cell:
    arm: str
    cls: int
    seed: int

    @property
    def key(self) -> str:
        return f"{self.arm}|c{self.cls}|s{self.seed}"


def build_cells(phase: str, arms: Sequence[Arm]) -> List[Cell]:
    """Deterministic cell list.

    Ordered class-major then seed then arm so that consecutive indices cycle
    through arms.  Round-robin sharding over this order therefore hands every
    shard the same arm mix, which matters because LOT is ~3.5x BRO per step --
    an arm-wise split would leave one job running long after the others idle.
    """
    classes = (
        list(TIGHTNESS_CLASSES) if phase == "tightness" else list(range(N_CLASSES))
    )
    cells: List[Cell] = []
    for cls in classes:
        for seed in SEEDS:
            for arm in arms:
                cells.append(Cell(arm.name, cls, seed))
    return cells


def shard_of(cells: Sequence[Cell], shard: int, num_shards: int) -> List[Cell]:
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if not (0 <= shard < num_shards):
        raise ValueError(f"shard must be in 0..{num_shards - 1}")
    return [c for i, c in enumerate(cells) if i % num_shards == shard]


def shard_weight(cells: Sequence[Cell]) -> float:
    return sum(ARMS_BY_NAME[c.arm].weight for c in cells)


# ---------------------------------------------------------------------------
# Lazy module import
# ---------------------------------------------------------------------------

def import_modules(arm: Arm, args: argparse.Namespace):
    """Import the runners and install the CIFAR-100 + arm protocol.

    One configuration per process: `cifar100_protocol.install` refuses a
    second call, so the patched objective and the protocol hash cannot drift
    during a session.
    """
    import runner as base
    import cifar100_support as c100
    import cifar100_protocol as proto

    ocsdf = None
    if arm.kind == "ocsdf":
        import exp_ocsdf as ocsdf

    c100.install(base, ocsdf_mod=ocsdf, label_mode=args.label_mode)

    policy = proto.epoch_policy_for(DATASET)
    if args.epochs is not None:
        policy["epochs"] = int(args.epochs)
    if args.eval_every is not None:
        policy["eval_every"] = int(args.eval_every)

    spec = proto.install(
        base, base.dlm, base.bk if hasattr(base, "bk") else _import_bk(),
        arm=arm.backbone,
        loss=("radius" if arm.variant in ("radius", "pure", "labels") else "clean"),
        work_dtype=args.work_dtype,
        epochs=policy.get("epochs"),
        eval_every=policy.get("eval_every"),
    )
    return base, ocsdf, c100, spec


def _import_bk():
    import backbones as bk
    return bk


# ---------------------------------------------------------------------------
# Namespace construction
# ---------------------------------------------------------------------------

def arm_out_root(args: argparse.Namespace, arm: Arm) -> Path:
    return args.out_root / arm.name


def make_namespace(args: argparse.Namespace, arm: Arm, c100) -> argparse.Namespace:
    """Full-class namespace; the class list is what the protocol hash sees."""
    extra: Dict[str, Any] = {}
    if arm.kind == "ocsdf":
        extra.update(
            arms=[arm.backbone],
            work_dtype=args.work_dtype,
            use_labeled_anomalies=arm.uses_labels,
            dlm_campaign_root=None,
            epochs_override=None,
            smoke=False,
        )
    return c100.make_args(
        datasets=[DATASET],
        classes=list(range(N_CLASSES)),
        seeds=list(SEEDS),
        data_root=args.data_root,
        out_root=arm_out_root(args, arm),
        device=args.device,
        phase="all",
        tightness_per_side=args.tightness_per_side,
        tightness_batch=args.tightness_batch,
        include_fallback_tightness=False,
        run_module_self_test=False,
        **extra,
    )


# ---------------------------------------------------------------------------
# Session budget and cost model
# ---------------------------------------------------------------------------

class Budget:
    def __init__(self, max_hours: float, reserve_min: float):
        self.t0 = time.time()
        self.limit = max(0.0, max_hours * 3600.0 - reserve_min * 60.0)

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

    @property
    def remaining(self) -> float:
        return self.limit - self.elapsed

    def can_fit(self, seconds: float) -> bool:
        return self.remaining > seconds

    def report(self) -> str:
        return (
            f"elapsed {self.elapsed / 3600:.2f} h, "
            f"remaining {max(0.0, self.remaining) / 3600:.2f} h"
        )


class CostModel:
    """Measured per-(arm, phase) cell cost, persisted across sessions."""

    def __init__(self, path: Path):
        self.path = path
        self.data: Dict[str, List[float]] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}

    def record(self, arm: str, phase: str, seconds: float) -> None:
        self.data.setdefault(f"{arm}|{phase}", []).append(float(seconds))
        self.flush()

    def estimate(self, arm: str, phase: str, default: float = 240.0) -> float:
        vals = self.data.get(f"{arm}|{phase}", [])
        if not vals:
            # Fall back to the arm weight scaled against any measured arm.
            others = [v for k, v in self.data.items() if k.endswith(f"|{phase}") and v]
            if others:
                pooled = statistics.median([statistics.median(v) for v in others])
                return pooled * ARMS_BY_NAME[arm].weight
            return default
        return statistics.median(vals[-12:])

    def flush(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Completion tests (source of truth is the artefact on disk)
# ---------------------------------------------------------------------------

def cell_paths(args: argparse.Namespace, arm: Arm, cell: Cell, base, ocsdf) -> Dict[str, Path]:
    root = arm_out_root(args, arm)
    if arm.kind == "dlm":
        method = base.METHODS[0]
        rdir = root / "runs" / DATASET / method / f"c{cell.cls}_s{cell.seed}"
        tdir = root / "tightness" / DATASET / method / f"c{cell.cls}_s{cell.seed}"
        det = rdir / "detector_v63.pt"
    else:
        method = ocsdf.METHOD
        rdir = root / "arms" / arm.backbone / "runs" / DATASET / method / f"c{cell.cls}_s{cell.seed}"
        tdir = root / "arms" / arm.backbone / "tightness" / DATASET / method / f"c{cell.cls}_s{cell.seed}"
        det = rdir / "detector_ocsdf.pt"
    return {
        "run": rdir,
        "tight": tdir,
        "summary": rdir / "summary.json",
        "detector": det,
        # base.evaluate_one and ocsdf.evaluate_one both write
        # rdir / "test_metrics.json".
        "eval": rdir / "test_metrics.json",
        # Per-cell tightness writes samples.csv, or skipped.json when the cell
        # is skipped (never a summary.json in the tightness directory).
        "tight_samples": tdir / "samples.csv",
        "tight_skipped": tdir / "skipped.json",
    }


def is_done(paths: Dict[str, Path], phase: str) -> bool:
    if phase == "train":
        return paths["summary"].exists() and paths["detector"].exists()
    if phase == "eval":
        return paths["eval"].exists()
    if phase == "tightness":
        # A skipped cell is finished work, not pending work.
        return paths["tight_samples"].exists() or paths["tight_skipped"].exists()
    return False


# ---------------------------------------------------------------------------
# Phase execution
# ---------------------------------------------------------------------------

def run_cell(phase: str, arm: Arm, cell: Cell, ns, phash: str, base, ocsdf, device):
    if arm.kind == "dlm":
        method = base.METHODS[0]
        if phase == "train":
            return base.train_one(
                args=ns, phash=phash, dataset=DATASET, method=method,
                normal_class=cell.cls, seed=cell.seed, device=device,
            )
        if phase == "eval":
            return base.evaluate_one(
                args=ns, phash=phash, dataset=DATASET, method=method,
                cls=cell.cls, seed=cell.seed, device=device,
            )
        return base.run_tightness_one(
            args=ns, phash=phash, dataset=DATASET, method=method,
            cls=cell.cls, seed=cell.seed, device=device,
        )

    if phase == "train":
        return ocsdf.train_one(
            args=ns, arm=arm.backbone, phash=phash, dataset=DATASET,
            normal_class=cell.cls, seed=cell.seed, device=device,
        )
    if phase == "eval":
        return ocsdf.evaluate_one(
            args=ns, arm=arm.backbone, phash=phash, dataset=DATASET,
            cls=cell.cls, seed=cell.seed, device=device,
        )
    return ocsdf.run_tightness_one(
        args=ns, arm=arm.backbone, phash=phash, dataset=DATASET,
        cls=cell.cls, seed=cell.seed, device=device,
    )


def run_phase(args: argparse.Namespace, phase: str) -> int:
    """Execute one phase for this shard. Returns the number of cells left."""
    cells = shard_of(build_cells(phase, ARMS), args.shard, args.num_shards)
    by_arm: Dict[str, List[Cell]] = {}
    for c in cells:
        by_arm.setdefault(c.arm, []).append(c)

    budget = Budget(args.max_hours, args.reserve_min)
    costs = CostModel(args.out_root / f"cost_model_shard{args.shard}.json")
    errors = args.out_root / f"errors_shard{args.shard}.jsonl"
    device = torch.device(args.device)

    done_total = 0
    remaining_total = 0
    parked = False

    # One arm at a time: each needs its own patched process state, so arms are
    # dispatched as subprocesses unless this process was already pinned.
    for arm_name in sorted(by_arm):
        arm = ARMS_BY_NAME[arm_name]
        if args.only_arm and arm_name != args.only_arm:
            continue
        if args.only_arm is None:
            # Re-enter as a subprocess, one per configuration, so
            # cifar100_protocol.install binds exactly once per process.
            rc, left = _dispatch_arm(args, phase, arm, budget)
            remaining_total += left
            if rc == "parked":
                parked = True
                break
            continue

        base, ocsdf, c100, spec = import_modules(arm, args)
        ns = make_namespace(args, arm, c100)
        phash = (
            base.protocol_hash(ns) if arm.kind == "dlm"
            else ocsdf.arm_hash(ns, arm.backbone)
        )
        _write_manifest(args, arm, ns, phash, spec, base)

        todo = [c for c in by_arm[arm_name]
                if not is_done(cell_paths(args, arm, c, base, ocsdf), phase)]
        print(f"\n[{arm_name}] {phase}: {len(todo)} of {len(by_arm[arm_name])} cells to do")

        for i, cell in enumerate(todo, 1):
            est = costs.estimate(arm_name, phase)
            if not budget.can_fit(est):
                print(f"  [BUDGET] parking before {cell.key}; {budget.report()}")
                remaining_total += len(todo) - i + 1
                parked = True
                break
            print(f"  [{i}/{len(todo)}] {cell.key}  est {est / 60:.1f} min  "
                  f"{budget.report()}")
            t0 = time.time()
            try:
                run_cell(phase, arm, cell, ns, phash, base, ocsdf, device)
                costs.record(arm_name, phase, time.time() - t0)
                done_total += 1
            except KeyboardInterrupt:
                print("\n[INTERRUPT] state saved; re-run to resume.")
                return -1
            except Exception as exc:
                _append_jsonl(errors, {
                    "shard": args.shard, "phase": phase, "cell": cell.key,
                    "error": repr(exc), "ts": time.time(),
                })
                print(f"  [ERROR] {cell.key}: {exc!r}")
                import traceback
                traceback.print_exc()
        if parked:
            break

    print(f"\nshard {args.shard} {phase}: completed {done_total} cells this session, "
          f"{remaining_total} left. {budget.report()}")
    return remaining_total


def _dispatch_arm(args: argparse.Namespace, phase: str, arm: Arm, budget: Budget):
    """Run one arm in a clean subprocess and return (status, cells_left)."""
    import subprocess

    hours_left = max(0.0, budget.remaining) / 3600.0
    if hours_left <= 0.05:
        return "parked", _count_todo(args, phase, arm)

    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--phase", phase,
        "--shard", str(args.shard),
        "--num-shards", str(args.num_shards),
        "--only-arm", arm.name,
        "--data-root", str(args.data_root),
        "--out-root", str(args.out_root),
        "--device", args.device,
        "--work-dtype", args.work_dtype,
        "--label-mode", args.label_mode,
        "--tightness-per-side", str(args.tightness_per_side),
        "--tightness-batch", str(args.tightness_batch),
        "--max-hours", f"{hours_left:.4f}",
        "--reserve-min", "2",
    ]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    if args.eval_every is not None:
        cmd += ["--eval-every", str(args.eval_every)]
    if args.attack_class_step is not None:
        cmd += ["--attack-class-step", str(args.attack_class_step)]

    print("\n" + "=" * 78)
    print(f"dispatch arm {arm.name} ({phase})  budget {hours_left:.2f} h")
    print("=" * 78, flush=True)
    proc = subprocess.run(cmd)
    left = _count_todo(args, phase, arm)
    if proc.returncode != 0:
        print(f"[warning] arm {arm.name} exited {proc.returncode}")
    status = "parked" if budget.remaining <= 0 else "ok"
    return status, left


def _count_todo(args: argparse.Namespace, phase: str, arm: Arm) -> int:
    """Count unfinished cells for an arm without importing the heavy runners."""
    cells = [c for c in shard_of(build_cells(phase, ARMS), args.shard, args.num_shards)
             if c.arm == arm.name]
    root = arm_out_root(args, arm)
    n = 0
    for c in cells:
        if arm.kind == "dlm":
            method = "clean" if arm.variant == "clean" else "radius_integral_b0.5"
            rdir = root / "runs" / DATASET / method / f"c{c.cls}_s{c.seed}"
            det = rdir / "detector_v63.pt"
            tdir = root / "tightness" / DATASET / method / f"c{c.cls}_s{c.seed}"
        else:
            rdir = root / "arms" / arm.backbone / "runs" / DATASET / "ocsdf_hkr" / f"c{c.cls}_s{c.seed}"
            det = rdir / "detector_ocsdf.pt"
            tdir = root / "arms" / arm.backbone / "tightness" / DATASET / "ocsdf_hkr" / f"c{c.cls}_s{c.seed}"
        if phase == "train":
            ok = (rdir / "summary.json").exists() and det.exists()
        elif phase == "eval":
            # must match is_done(): the runners write test_metrics.json
            ok = (rdir / "test_metrics.json").exists()
        else:
            ok = (tdir / "samples.csv").exists() or (tdir / "skipped.json").exists()
        n += 0 if ok else 1
    return n


def _write_manifest(args, arm: Arm, ns, phash: str, spec: dict, base) -> None:
    path = arm_out_root(args, arm) / "c100_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("protocol_hash") != phash:
            raise RuntimeError(
                f"{path}: stored protocol_hash={old.get('protocol_hash')!r} but "
                f"this session computes {phash!r}. Use a fresh --out-root."
            )
        return
    blob = {
        "campaign_version": CAMPAIGN_VERSION,
        "protocol_hash": phash,
        "arm": asdict(arm),
        "protocol": spec,
        "dataset": DATASET,
        "classes": N_CLASSES,
        "seeds": list(SEEDS),
        "tightness_classes": list(TIGHTNESS_CLASSES),
        "created_unix": time.time(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(blob, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, default=str) + "\n"
    for attempt in (0, 1):
        try:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            return
        except OSError:
            if attempt == 0:
                import gc
                gc.collect()
                continue
            print(f"WARNING: could not log to {path}: {line}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def do_plan(args: argparse.Namespace) -> None:
    print("=" * 78)
    print(f"CIFAR-100 campaign plan   ({CAMPAIGN_VERSION})")
    print("=" * 78)
    costs = CostModel(args.out_root / f"cost_model_shard{args.shard}.json")

    grand_hours = 0.0
    for phase in ("train", "eval", "tightness"):
        cells = build_cells(phase, ARMS)
        print(f"\n{phase}: {len(cells)} cells total")
        for s in range(args.num_shards):
            sh = shard_of(cells, s, args.num_shards)
            w = shard_weight(sh)
            est = sum(costs.estimate(c.arm, phase) for c in sh) / 3600.0
            if s == args.shard:
                grand_hours += est
            print(f"  shard {s}: {len(sh):5d} cells   weight {w:8.1f}   "
                  f"projected {est:7.2f} h")
    print(f"\nthis shard ({args.shard}) projected total: {grand_hours:.1f} h")
    if not costs.data:
        print("NOTE: no measured timings yet -- projections use the placeholder "
              "default. Run a few cells, then re-run --phase plan for a real "
              "estimate before committing the week.")
    print("\narms:")
    for a in ARMS:
        print(f"  {a.name:22s} weight {a.weight:4.1f}  out-root {arm_out_root(args, a).name}")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _iter_summaries(args: argparse.Namespace) -> Iterable[Tuple[Arm, Path, dict]]:
    for arm in ARMS:
        root = arm_out_root(args, arm)
        if not root.exists():
            continue
        for p in sorted(root.rglob("test_metrics.json")):
            try:
                yield arm, p, json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue


def _flatten(arm: Arm, path: Path, blob: dict) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "arm": arm.name, "kind": arm.kind, "backbone": arm.backbone,
        "variant": arm.variant, "dataset": DATASET,
    }
    parts = path.parent.name  # cX_sY
    try:
        c, s = parts.split("_")
        row["cls"] = int(c[1:])
        row["seed"] = int(s[1:])
    except Exception:
        row["cls"] = row["seed"] = -1

    def dig(d: Any, *keys: str) -> Any:
        for k in keys:
            if isinstance(d, dict) and k in d:
                d = d[k]
            else:
                return None
        return d

    row["auroc"] = (dig(blob, "test", "auroc") or dig(blob, "ovr_test", "auroc")
                    or blob.get("auroc") or blob.get("test_auroc"))
    for label, key in (("8", 8), ("16", 16), ("36", 36), ("72", 72)):
        v = (dig(blob, "cauc", f"{key}/255") or dig(blob, "test", "cauc", f"{key}/255")
             or blob.get(f"cauc_{key}"))
        row[f"cauc@{label}"] = v
    # Normalized area under the certified AUROC curve from 0 to 72/255 (the "Area" of the paper).
    row["area"] = blob.get("cauc_area_0_72")
    row["geometry_valid"] = blob.get("geometry_valid", blob.get("valid"))
    row["violations"] = blob.get("violations", 0)
    return row


# Certificate routes stored with every attacked input of a DLM-SVDD run
# (the same columns as in the report of exp_encoders.py).
ROUTE_KEYS = ("R_metric_global", "R_final_global", "R_metric_DW", "R_cap_DW", "R_grad_DW", "R_cert_final")
ROUTE_LABEL = {"R_metric_global": "global, RBF metric", "R_final_global": "global, final",
               "R_metric_DW": "per-input, RBF metric", "R_cap_DW": "per-input, spherical cap",
               "R_grad_DW": "per-input, local gradient", "R_cert_final": "final certificate"}


def _tightness_summary(args: argparse.Namespace, arm: Arm) -> Optional[Dict[str, Any]]:
    """Attack results of one configuration, pooled over its attacked inputs.
    Same definitions as the tightness report of exp_encoders.py."""
    def num(v: Any) -> Optional[float]:
        try:
            x = float(v)
        except (TypeError, ValueError):
            return None
        return x if np.isfinite(x) else None

    def true(v: Any) -> bool:
        return str(v).strip().lower() in ("true", "1", "1.0", "yes")

    root = arm_out_root(args, arm)
    files = [p for p in sorted(root.rglob("samples.csv")) if "tightness" in p.parts] if root.exists() else []
    r_cert: List[float] = []
    r_flip: List[float] = []
    ratio: List[float] = []
    routes: Dict[str, List[float]] = {k: [] for k in ROUTE_KEYS}
    n = found = viol = 0
    for p in files:
        with p.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                n += 1
                c = num(r.get("R_cert_final"))
                if c is not None:
                    r_cert.append(c)
                viol += true(r.get("certificate_violation"))
                if not true(r.get("flip_found_combined")):
                    continue
                found += 1
                fl = num(r.get("R_flip_combined"))
                if fl is not None:
                    r_flip.append(fl)
                t = num(r.get("R_cert_final_over_R_flip_combined"))
                if t is None and c is not None and fl:
                    t = c / fl
                if t is not None:
                    ratio.append(t)
                for k in ROUTE_KEYS:
                    v = num(r.get(f"{k}_over_R_flip_combined"))
                    if v is not None:
                        routes[k].append(v)
    if not n:
        return None
    med = lambda v: round(statistics.median(v), 4) if v else None   # noqa: E731
    return {"arm": arm.name, "runs_attacked": len(files), "inputs": n,
            "R_cert_median": med(r_cert), "R_flip_median": med(r_flip), "T_R_median": med(ratio),
            "asr_radius2": round(found / n, 4), "violations": viol,
            "routes": {k: (med(v), len(v)) for k, v in routes.items() if v}}


def do_report(args: argparse.Namespace) -> None:
    rows = [_flatten(arm, p, b) for arm, p, b in _iter_summaries(args)]
    if not rows:
        print("No test_metrics.json found yet. Run --phase eval first.")
        return

    outdir = args.out_root / "reports"
    outdir.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    per_run = outdir / "c100_per_run.csv"
    with per_run.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    metrics = ["auroc", "cauc@8", "cauc@16", "cauc@36", "cauc@72"]
    summary: List[Dict[str, Any]] = []
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm.name]
        if not sub:
            continue
        entry: Dict[str, Any] = {"arm": arm.name, "n_runs": len(sub)}
        for m in metrics:
            vals = [float(r[m]) for r in sub
                    if r.get(m) is not None and np.isfinite(float(r[m]))]
            entry[m] = round(statistics.mean(vals), 4) if vals else None
        areas = [float(r["area"]) for r in sub
                 if r.get("area") is not None and np.isfinite(float(r["area"]))]
        entry["cauc_area"] = round(statistics.mean(areas), 4) if areas else None
        entry["violations"] = sum(int(r.get("violations") or 0) for r in sub)
        summary.append(entry)

    summary_csv = outdir / "c100_summary.csv"
    sfields = sorted({k for e in summary for k in e})
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sfields)
        w.writeheader()
        for e in summary:
            w.writerow(e)

    lines = ["=" * 78, "CIFAR-100 campaign summary", "=" * 78, ""]
    hdr = f"{'arm':22s} {'n':>4s} " + " ".join(f"{m:>9s}" for m in metrics) + f" {'area':>9s}"
    lines += [hdr, "-" * len(hdr)]
    for e in summary:
        cells = " ".join(
            f"{e[m]:9.4f}" if e.get(m) is not None else f"{'--':>9s}" for m in metrics
        )
        area = f"{e['cauc_area']:9.4f}" if e.get("cauc_area") is not None else f"{'--':>9s}"
        lines.append(f"{e['arm']:22s} {e['n_runs']:4d} {cells} {area}")
    lines += ["", "area: mean over runs of the normalized area under the certified AUROC curve",
              "      from 0 to 72/255 (cauc_area_0_72 in test_metrics.json)"]

    tight = [t for t in (_tightness_summary(args, arm) for arm in ARMS) if t]
    if tight:
        tight_csv = outdir / "c100_tightness_summary.csv"
        with tight_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=[k for k in tight[0] if k != "routes"])
            w.writeheader()
            w.writerows([{k: v for k, v in t.items() if k != "routes"} for t in tight])
        route_rows = [{"arm": t["arm"], "route": k, "n": t["routes"][k][1],
                       "median_ratio_to_flip": t["routes"][k][0]}
                      for t in tight for k in ROUTE_KEYS if k in t["routes"]]
        routes_csv = outdir / "c100_tightness_routes.csv"
        if route_rows:
            with routes_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(route_rows[0].keys()))
                w.writeheader()
                w.writerows(route_rows)
        f4 = lambda v: f"{v:9.4f}" if v is not None else f"{'--':>9s}"   # noqa: E731
        thdr = (f"{'arm':22s} {'runs':>5s} {'inputs':>7s} {'R~cert':>9s} {'R~flip':>9s} "
                f"{'T_R':>9s} {'ASR':>9s} {'viol':>5s}")
        which = ("every fifth class" if TIGHTNESS_CLASSES == PAPER_TIGHTNESS_CLASSES
                 else f"{len(TIGHTNESS_CLASSES)} of {N_CLASSES} classes")
        lines += ["", f"Attacks ({which}): medians over the attacked inputs", thdr, "-" * len(thdr)]
        for t in tight:
            lines.append(f"{t['arm']:22s} {t['runs_attacked']:5d} {t['inputs']:7d} {f4(t['R_cert_median'])} "
                         f"{f4(t['R_flip_median'])} {f4(t['T_R_median'])} {f4(t['asr_radius2'])} "
                         f"{t['violations']:5d}")
        lines += ["R~cert: median certified radius (finite radii); R~flip: median attack-found radius over",
                  "the inputs on which an attack succeeds; T_R: median R_cert / R_flip over those inputs;",
                  "ASR: share of decisions changed within l2 radius 2",
                  f"attack summary: {tight_csv}"]
        if route_rows:
            lines += ["", "Certificate routes: median R_route / R_flip over the inputs on which an attack succeeds",
                      f"{'arm':22s} " + " ".join(f"{k:>16s}" for k in ROUTE_KEYS)]
            for t in tight:
                if t["routes"]:
                    lines.append(f"{t['arm']:22s} " + " ".join(
                        f"{t['routes'][k][0]:16.4f}" if k in t["routes"] else f"{'--':>16s}"
                        for k in ROUTE_KEYS))
            lines += ["; ".join(f"{k} = {ROUTE_LABEL[k]}" for k in ROUTE_KEYS[:3]),
                      "; ".join(f"{k} = {ROUTE_LABEL[k]}" for k in ROUTE_KEYS[3:]),
                      f"routes: {routes_csv}"]
    lines += ["", f"per-run rows : {per_run}", f"summary      : {summary_csv}"]
    total_viol = sum(int(e.get("violations") or 0) for e in summary) + sum(int(t["violations"]) for t in tight)
    lines.append(f"certificate violations across all arms: {total_viol}")
    if total_viol:
        lines.append("WARNING: a nonzero count invalidates the affected arm's "
                     "certificate until audited.")
    text = "\n".join(lines)
    (outdir / "REPORT.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CIFAR-100 experiments over 11 configurations, shardable across jobs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--phase", default="plan",
                   choices=("plan", "train", "eval", "tightness", "report"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=3)
    p.add_argument("--only-arm", default=None, choices=sorted(ARMS_BY_NAME) + [None])
    p.add_argument("--label-mode", default="fine", choices=("fine", "coarse"),
                   help="fine: the 100 classes (the paper); coarse: the 20 superclasses")
    p.add_argument("--attack-class-step", type=int, default=None,
                   help="attack every K-th class; default: every fifth fine class (the paper), "
                        "or every superclass with --label-mode coarse")
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--work-dtype", default="float32", choices=("float32", "float64"))
    p.add_argument("--data-root", type=Path,
                   default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    p.add_argument("--out-root", type=Path,
                   default=Path(os.environ.get("C100_OUT",
                                               str(Path("runs") / "c100"))))
    p.add_argument("--tightness-per-side", type=int, default=50)
    p.add_argument("--tightness-batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=None,
                   help="override the CIFAR-100 epoch policy (50 epochs)")
    p.add_argument("--eval-every", type=int, default=None,
                   help="override the CIFAR-100 evaluation interval (every 2 epochs)")
    p.add_argument("--max-hours", type=float, default=11.5)
    p.add_argument("--reserve-min", type=float, default=20.0)
    a = p.parse_args()
    a.data_root = a.data_root.expanduser().resolve()
    a.out_root = a.out_root.expanduser().resolve()
    return a


def main() -> None:
    args = parse_args()
    apply_class_options(args)
    args.out_root.mkdir(parents=True, exist_ok=True)

    if args.phase == "plan":
        do_plan(args)
        return
    if args.phase == "report":
        do_report(args)
        return

    left = run_phase(args, args.phase)
    # For batch-job wrappers: 0 means this phase is finished.
    print(f"CELLS_REMAINING: {max(0, left)}")


if __name__ == "__main__":
    main()
