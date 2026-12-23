#!/usr/bin/env python3
"""
exp_median_smoothing_cifar100.py: the median-smoothing baseline
(exp_median_smoothing.py, post-hoc mode) on CIFAR-100 (Table 4), with the
protocol of its Fashion-MNIST and CIFAR-10 runs unchanged.

This script imports exp_median_smoothing.py and adds only:

  * a CIFAR-100 branch for its load_data, identical to its CIFAR-10 branch
    (raw [0,1] pixels, fine labels) and to the loader of cifar100_support.py
    used for DLM-SVDD.  The one-class split is its own split_one_class (80/20
    stratified validation, 10 % labeled anomalies, same seeding), so normals,
    anomalies, validation and the 500-per-side test subset
    (seed 2e6 + 1000*seed + cls) are the same as for DLM-SVDD;
  * a loop over the runs with a time budget, per-run error logging and
    sharding, so a time limit and several parallel jobs are handled;
  * a verify phase: the training and smoothing protocol hashes do not include
    the dataset, so equality with the hashes stored by the Fashion-MNIST /
    CIFAR-10 run shows that the CIFAR-100 run uses exactly the same ResNet-50,
    DLM-SVDD and smoothing settings (posthoc, n_cert=10000, alphas, epochs, ...).

Setup: --train-mode posthoc, n_cert 10000, one clean ResNet-50 + DLM-SVDD per
(class, seed), smoothing evaluated per sigma.  The default sigma is 0.12, the
value selected on validation; pass --sigmas 0.12 0.25 0.50 to evaluate all
three.  The default classes are every fifth class (0, 5, ..., 95).

Phases
------
  verify   compare protocol hashes with <paper-root>/campaign_manifest.json,
           where <paper-root> is the --out-root of the exp_median_smoothing.py
           run (no GPU); writes <out-root>/verified.json; other phases need it
  train    base ResNet-50 + DLM-SVDD per run of this shard (epoch-resumable)
  eval     median smoothing per sigma per run (batch-resumable)
  all      train then eval
  tightness  optional and expensive attacks; not part of "all"
Last line: SHARD_REMAINING: <runs left>.  "[BUDGET] parking" when out of time.

Usage (from src/)
-----------------
    python3 baselines/exp_median_smoothing_cifar100.py --phase verify --paper-root runs/smoothing --out-root runs/smoothing_cifar100
    python3 baselines/exp_median_smoothing_cifar100.py --phase all    --paper-root runs/smoothing --out-root runs/smoothing_cifar100
    python3 baselines/median_smoothing_table.py --root runs/smoothing_cifar100 --dataset cifar100
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import exp_median_smoothing as ms  # noqa: E402

WRAPPER_VERSION = "1.0-ms-c100"
FIFTH = list(range(0, 100, 5))


# ---------------------------------------------------------------------------
# CIFAR-100 data branch (mirror of ms.load_data's cifar10 branch)
# ---------------------------------------------------------------------------

_ORIG_LOAD = ms.load_data


def load_data(dataset, normal_class, seed, data_root):
    if str(dataset).lower() != "cifar100":
        return _ORIG_LOAD(dataset, normal_class, seed, data_root)
    tr = ms.datasets.CIFAR100(str(data_root), train=True, download=True)
    te = ms.datasets.CIFAR100(str(data_root), train=False, download=True)
    xtr = torch.from_numpy(np.asarray(tr.data).copy()).permute(0, 3, 1, 2).float().div_(255).contiguous()
    xte = torch.from_numpy(np.asarray(te.data).copy()).permute(0, 3, 1, 2).float().div_(255).contiguous()
    ytr_cls = np.asarray(tr.targets, dtype=np.int64)
    yte_cls = np.asarray(te.targets, dtype=np.int64)
    ytr, yte, train_idx, val_idx = ms.split_one_class(ytr_cls, yte_cls, normal_class, seed)
    return {"dataset": "cifar100", "in_ch": 3, "xtr": xtr, "ytr": torch.tensor(ytr, dtype=torch.long),
            "train_idx": train_idx, "val_idx": val_idx, "xte": xte,
            "yte": torch.tensor(yte, dtype=torch.long)}


ms.load_data = load_data   # ms.train_one / evaluate_sigma look it up at call time


# ---------------------------------------------------------------------------
# Args: build the namespace of exp_median_smoothing.py as its command line does
# ---------------------------------------------------------------------------

def build_ms_args(o):
    argv = ["--train-mode", "posthoc", "--device", o.device,
            "--data-root", str(o.data_root), "--out-root", str(o.out_root),
            "--module-dir", str(o.module_dir), "--sigmas", *[str(s) for s in o.sigmas],
            "--n-cert", "10000",
            # placeholders that pass ms's 0..9 / dataset guards; replaced below
            "--datasets", "cifar10", "--classes", "0", "--seeds", *[str(s) for s in o.seeds]]
    if o.smoke:
        argv += ["--smoke", "--no-pretrained"]
    a = ms.parse_args(argv)
    ms.apply_args(a)
    a.datasets = ["cifar100"]
    a.classes = [0] if o.smoke else list(o.classes)
    a.seeds = [o.seeds[0]] if o.smoke else list(o.seeds)
    return a


def hashes(a):
    arms = sorted({ms.train_sigma_for(a, s) for s in a.sigmas})
    th = {ts: ms.protocol_hash(ms.training_protocol(a, ts)) for ts in arms}
    sh = {s: ms.protocol_hash(ms.smoothing_protocol(a, s, th[ms.train_sigma_for(a, s)])) for s in a.sigmas}
    return arms, th, sh


def write_manifest(a, arms, th, sh):
    """Same manifest logic as ms.main, plus the dataset and the version of this script."""
    man = {"runner_version": ms.RUNNER_VERSION, "wrapper": WRAPPER_VERSION, "datasets": ["cifar100"],
           "out_root": str(a.out_root), "train_mode": str(ms.CFG["train_mode"]),
           "training_hashes": {ms.base_method_name(ts): th[ts] for ts in arms},
           "training_protocols": {ms.base_method_name(ts): ms.training_protocol(a, ts) for ts in arms},
           "sigmas": a.sigmas, "smoothing_hashes": {ms.sig_tag(s): sh[s] for s in a.sigmas}}
    mp = a.out_root / "campaign_manifest.json"
    old = ms.read_json(mp) if mp.exists() else None
    if old:
        for k, v in man["training_hashes"].items():
            if k in old.get("training_hashes", {}) and old["training_hashes"][k] != v:
                raise RuntimeError(f"training protocol changed for {k}; use a new --out-root")
        for k, v in man["smoothing_hashes"].items():
            if k in old.get("smoothing_hashes", {}) and old["smoothing_hashes"][k] != v:
                raise RuntimeError(f"smoothing protocol changed for sigma {k}; use a new --out-root")
        old.setdefault("training_hashes", {}).update(man["training_hashes"])
        old.setdefault("smoothing_hashes", {}).update(man["smoothing_hashes"])
        old["sigmas"] = sorted(set(float(x) for x in old.get("sigmas", [])) | set(a.sigmas))
        ms.atomic_json(old, mp)
    else:
        ms.atomic_json(man, mp)


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

def do_verify(o, a, th, sh) -> None:
    mp = Path(o.paper_root).expanduser() / "campaign_manifest.json"
    if not mp.exists():
        sys.exit(f"{mp} not found; pass --paper-root <--out-root of the exp_median_smoothing.py run>")
    old = json.loads(mp.read_text(encoding="utf-8"))
    ok = True
    print(f"[verify] manifest {mp} | train_mode {old.get('train_mode')}")
    for ts, h in th.items():
        k = ms.base_method_name(ts)
        want = (old.get("training_hashes") or {}).get(k)
        print(f"[verify] training {k}: computed {h} stored {want} -> {'OK' if h == want else 'MISMATCH'}")
        ok &= (h == want)
    for s, h in sh.items():
        k = ms.sig_tag(s)
        want = (old.get("smoothing_hashes") or {}).get(k)
        print(f"[verify] smoothing sigma={k}: computed {h} stored {want} -> {'OK' if h == want else 'MISMATCH'}")
        ok &= (h == want)
    o.out_root.mkdir(parents=True, exist_ok=True)
    (o.out_root / "verified.json").write_text(json.dumps({
        "ok": bool(ok), "paper_root": str(mp.parent), "training_hashes": {str(k): v for k, v in th.items()},
        "smoothing_hashes": {str(k): v for k, v in sh.items()}, "created_unix": time.time()}, indent=2))
    print(f"[verify] {'PASSED' if ok else 'FAILED'}: CIFAR-100 run uses "
          f"{'exactly' if ok else 'NOT'} the protocol of the Fashion-MNIST / CIFAR-10 smoothing run")
    if not ok:
        sys.exit(1)


def run(o, a, arms, th, sh) -> None:
    if not o.smoke:
        v = o.out_root / "verified.json"
        if not v.exists() or not json.loads(v.read_text()).get("ok"):
            sys.exit(f"{v} missing or failed: run --phase verify first")
    a.out_root.mkdir(parents=True, exist_ok=True)
    a.data_root.mkdir(parents=True, exist_ok=True)
    write_manifest(a, arms, th, sh)
    device = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    cells_all = [("cifar100", c, s) for c in a.classes for s in a.seeds]
    cells = cells_all[o.shard::o.num_shards]
    print(f"[{WRAPPER_VERSION}] shard {o.shard}/{o.num_shards}: {len(cells)} of {len(cells_all)} cells | "
          f"sigmas {a.sigmas} | out {a.out_root}", flush=True)

    t0, limit = time.time(), max(0.0, (o.max_hours - o.reserve_min / 60.0) * 3600)
    errors = a.out_root / f"errors_shard{o.shard}.jsonl"
    times = {}

    def remaining():
        return limit - (time.time() - t0)

    def is_done(phase, cell, sig=None):
        ds, c, s = cell
        if phase == "train":
            d = ms.base_dir(a, ds, c, s, 0.0)
            return (d / "summary.json").exists() and (d / "detector_v63.pt").exists()
        if phase == "eval":
            return ms.eval_path(a, sig, ds, c, s).exists()
        p, _ = ms.tight_paths(a, sig, ds, c, s)
        return p.exists() and len(ms.read_csv(p)) >= 2 * int(ms.CFG["tightness_per_side"]) or \
            (p.parent / "skipped.json").exists()

    phases = {"all": ("train", "eval"), "train": ("train",), "eval": ("eval",),
              "tightness": ("tightness",)}[o.phase]
    jobs = []
    for ph in phases:
        if ph == "train":
            jobs += [(ph, cell, None) for cell in cells]
        else:
            jobs += [(ph, cell, sig) for sig in a.sigmas for cell in cells]

    default_est = {"train": 900.0, "eval": 3600.0, "tightness": 7200.0}
    for i, (ph, cell, sig) in enumerate(jobs, 1):
        if is_done(ph, cell, sig):
            continue
        est = statistics.median(times[ph][-8:]) if times.get(ph) else default_est[ph]
        if remaining() < est:
            left = sum(1 for (p2, c2, s2) in jobs if not is_done(p2, c2, s2))
            print(f"  [BUDGET] parking before {ph} {cell} sigma={sig}; "
                  f"{max(0, remaining()) / 3600:.2f} h left, est {est / 60:.0f} min")
            print(f"SHARD_REMAINING: {left}")
            return
        ds, c, s = cell
        print(f"\n[{i}/{len(jobs)}] {ph} {ds} c{c} s{s}" + (f" sigma={sig}" if sig else "")
              + f" | {max(0, remaining()) / 3600:.2f} h left", flush=True)
        t1 = time.time()
        try:
            if ph == "train":
                ms.train_one(a, ds, c, s, device, 0.0, th[0.0])
            elif ph == "eval":
                ms.evaluate_sigma(a, sig, ds, c, s, device, th[ms.train_sigma_for(a, sig)], sh[sig])
            else:
                ms.run_tightness(a, sig, ds, c, s, device, th[ms.train_sigma_for(a, sig)], sh[sig])
            times.setdefault(ph, []).append(time.time() - t1)
        except KeyboardInterrupt:
            print("[INTERRUPT]")
            raise
        except Exception as exc:
            with errors.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"phase": ph, "cell": list(cell), "sigma": sig,
                                     "error": repr(exc), "ts": time.time()}) + "\n")
            print(f"  [ERROR] {ph} {cell}: {exc!r}")
            traceback.print_exc()
    left = sum(1 for (p2, c2, s2) in jobs if not is_done(p2, c2, s2))
    print(f"SHARD_REMAINING: {left}")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", default="all", choices=("verify", "train", "eval", "all", "tightness"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--classes", default="fifth",
                   help="'fifth' (0,5,...,95: the CIFAR-100 attack subset), 'all', or a list like 0,1,2")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.12])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-root", type=Path,
                   default=Path(os.environ.get("MS_C100_OUT", str(Path("runs") / "smoothing_cifar100"))))
    p.add_argument("--paper-root", type=Path,
                   default=Path(os.environ.get("MS_PAPER_ROOT", str(Path("runs") / "smoothing"))),
                   help="--out-root of the exp_median_smoothing.py run (for --phase verify)")
    p.add_argument("--data-root", type=Path,
                   default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    p.add_argument("--module-dir", type=Path, default=HERE)
    p.add_argument("--max-hours", type=float, default=11.5)
    p.add_argument("--reserve-min", type=float, default=20.0)
    p.add_argument("--smoke", action="store_true", help="CPU rehearsal: 1 cell, tiny MC, no verify")
    o = p.parse_args()
    o.classes = (FIFTH if o.classes == "fifth" else list(range(100)) if o.classes == "all"
                 else [int(x) for x in o.classes.split(",")])
    if any(c < 0 or c > 99 for c in o.classes):
        p.error("classes must be in 0..99")
    if not (0 <= o.shard < o.num_shards):
        p.error("shard must be in 0..num_shards-1")
    for k in ("out_root", "paper_root", "data_root", "module_dir"):
        setattr(o, k, getattr(o, k).expanduser().resolve())
    return o


def main():
    o = parse()
    a = build_ms_args(o)
    ms.import_dlm([o.module_dir])
    arms, th, sh = hashes(a)
    if o.phase == "verify":
        return do_verify(o, a, th, sh)
    run(o, a, arms, th, sh)


if __name__ == "__main__":
    main()
