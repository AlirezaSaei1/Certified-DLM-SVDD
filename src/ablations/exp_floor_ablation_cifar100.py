#!/usr/bin/env python3
"""
exp_floor_ablation_cifar100.py: CIFAR-100 part of the ablation of the floor
tau_sn of the safe normalization (Table 6; BRO encoder).

This script runs the configuration dlm/bro/radius of exp_cifar100.py with a
different floor.  Nothing else is changed: loss, epochs (50, evaluation every
2), model selection (validation cAUC at 8/255, then validation AUROC), 100
classes x seeds 0, 1, 2, attacks on every fifth class, float32.

At run time the script
  * sets runner.CFG["tau_sn"] (the entry the floor is read from),
  * restricts the configuration table of exp_cifar100.py to dlm/bro/radius, so
    the cells are numbered 0..299 (train, eval) and 0..59 (attacks) and any
    number of shards splits them evenly,
  * replaces the manifest writer by one that is safe when many shards start at
    the same time.

Results go to <out-root>/cifar100/tau_<value>/dlm_bro_radius/... with the
guard file tau_sn.json next to it, the same layout as exp_floor_ablation.py;
`python3 ablations/exp_floor_ablation.py --table --out-root <out-root>` reads both.

Usage (from src/)
-----------------
    # N concurrent jobs: run each phase with --shard 0..N-1 --num-shards N
    python3 ablations/exp_floor_ablation_cifar100.py --tau 2 --work-dtype float32 --phase train     --shard 0 --num-shards 1
    python3 ablations/exp_floor_ablation_cifar100.py --tau 2 --work-dtype float32 --phase eval      --shard 0 --num-shards 1
    python3 ablations/exp_floor_ablation_cifar100.py --tau 2 --work-dtype float32 --phase tightness --shard 0 --num-shards 1

    # one tiny cell through all phases (not a result)
    python3 ablations/exp_floor_ablation_cifar100.py --tau 2 --work-dtype float32 --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import numpy as np  # noqa: E402

if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):      # NumPy 2
    np.trapz = np.trapezoid  # type: ignore[attr-defined]

VERSION = "1.0-floor-ablation-cifar100"
ARM = "dlm_bro_radius"
PHASES = ("train", "eval", "tightness")


def tau_root(out_root: Path, tau: float, smoke: bool) -> Path:
    return out_root / "cifar100" / (f"tau_{tau:g}" + ("_smoke" if smoke else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--work-dtype", choices=("float32", "float64"), default="float32",
                    help="working precision of the encoder; the paper uses float32 (default)")
    ap.add_argument("--out-root", type=Path, default=Path("runs/floor"))
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    ap.add_argument("--phase", choices=PHASES, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-hours", type=float, default=23.0)
    ap.add_argument("--smoke", action="store_true",
                    help="one cell (class 0, seed 0), 2 epochs, 2+2 attacked inputs, in tau_<v>_smoke; not a result")
    a = ap.parse_args()
    tau = float(a.tau)
    if not tau > 0.0:
        ap.error("--tau must be positive")
    if not a.smoke and a.phase is None:
        ap.error("--phase is required (or --smoke)")
    a.out_root = a.out_root.expanduser()
    root = tau_root(a.out_root, tau, a.smoke)
    root.mkdir(parents=True, exist_ok=True)

    if a.smoke and a.phase is None:
        # One process per phase (cifar100_protocol.install binds once per process).
        for ph in PHASES:
            rc = subprocess.run([sys.executable, "-u", str(HERE / "exp_floor_ablation_cifar100.py"), "--tau", repr(tau),
                                 "--work-dtype", a.work_dtype, "--out-root", str(a.out_root),
                                 "--data-root", str(a.data_root), "--device", a.device,
                                 "--smoke", "--phase", ph]).returncode
            if rc != 0:
                sys.exit(f"[tau_sn] REHEARSAL FAILED in phase {ph} (exit code {rc})")
        found = sorted((root / ARM).glob("runs/cifar100/*/c0_s0")) if (root / ARM).is_dir() else []
        cell = found[0] if found else root / ARM / "runs" / "cifar100" / "missing" / "c0_s0"
        tight = root / ARM / "tightness" / cell.relative_to(root / ARM / "runs")
        missing = [q.name for q in (cell / "summary.json", cell / "detector_v63.pt",
                                    cell / "test_metrics.json", tight / "samples.csv") if not q.exists()]
        if missing:
            sys.exit(f"[tau_sn] REHEARSAL FAILED: missing {missing}")
        tm = json.loads((cell / "test_metrics.json").read_text(encoding="utf-8"))
        print(f"[tau_sn] rehearsal cell: AUROC={tm.get('test_auroc')} cAUC72={tm.get('cauc_72')}", flush=True)
        print(f"[tau_sn] REHEARSAL PASSED for CIFAR-100, tau_sn = {tau:g}", flush=True)
        return

    import runner as base
    if "tau_sn" not in base.CFG:
        sys.exit('the runner configuration has no entry "tau_sn"; this script does not apply')
    default_tau = float(base.CFG["tau_sn"])

    guard = root / "tau_sn.json"
    want = {"tau_sn": tau, "work_dtype": a.work_dtype, "smoke": bool(a.smoke),
            "default_tau_sn": default_tau, "script": VERSION, "dataset": "cifar100", "arm": ARM}
    try:
        fd = os.open(str(guard), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)   # first shard creates it
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps({**want, "created_unix": time.time()}, indent=1))
    except FileExistsError:
        old = None
        for _ in range(20):                         # another shard may still be writing it
            try:
                old = json.loads(guard.read_text(encoding="utf-8"))
                break
            except (json.JSONDecodeError, OSError):
                time.sleep(0.5)
        if old is None:
            sys.exit(f"{guard} cannot be read")
        for k in ("tau_sn", "work_dtype", "smoke"):
            if old.get(k) != want[k]:
                sys.exit(f"{str(guard).replace(str(Path.home()), '~')}: folder was created with "
                         f"{k}={old.get(k)!r}, now {want[k]!r}. Use another --out-root.")

    base.CFG["tau_sn"] = tau                        # the only change to the configuration
    print(f"[tau_sn] CIFAR-100, {ARM} | default value {default_tau:g} -> {tau:g} | "
          f"folder {str(root).replace(str(Path.home()), '~')}", flush=True)

    import exp_cifar100 as cc
    arm = cc.ARMS_BY_NAME[ARM]
    cc.ARMS = (arm,)                                # cells 0..299 / 0..59 belong to this arm only

    def write_manifest(args, arm_, ns, phash, spec, base_) -> None:
        """exp_cifar100._write_manifest with a temporary file name of its own per process."""
        path = cc.arm_out_root(args, arm_) / "c100_manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = {"campaign_version": cc.CAMPAIGN_VERSION, "protocol_hash": phash, "arm": asdict(arm_),
                "protocol": spec, "dataset": cc.DATASET, "classes": cc.N_CLASSES, "seeds": list(cc.SEEDS),
                "tightness_classes": list(cc.TIGHTNESS_CLASSES), "created_unix": time.time(),
                "tau_sn": float(base_.CFG["tau_sn"]), "tau_sn_script": VERSION}
        if not path.exists():
            tmp = path.with_name(f"c100_manifest.{os.getpid()}.{os.uname().nodename}.tmp")
            tmp.write_text(json.dumps(blob, indent=2, default=str), encoding="utf-8")
            try:
                os.link(tmp, path)                  # only the first shard succeeds; never overwrites
            except FileExistsError:
                pass
            except OSError:                         # a file system without hard links
                if not path.exists():
                    os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("protocol_hash") != phash:
            raise RuntimeError(f"{path}: stored protocol_hash={old.get('protocol_hash')!r} but this session "
                               f"computes {phash!r}. Use a fresh --out-root.")

    cc._write_manifest = write_manifest

    def call(phase: str, shard: int, nshards: int) -> None:
        argv = ["exp_cifar100.py", "--phase", phase, "--only-arm", ARM,
                "--shard", str(shard), "--num-shards", str(nshards),
                "--device", a.device, "--work-dtype", a.work_dtype,
                "--data-root", str(a.data_root), "--out-root", str(root),
                "--max-hours", str(a.max_hours), "--reserve-min", "20"]
        if a.smoke:
            argv += ["--epochs", "2", "--eval-every", "1", "--tightness-per-side", "2", "--tightness-batch", "2"]
        sys.argv = argv
        cc.main()
        if float(base.CFG["tau_sn"]) != tau:
            sys.exit("the runner changed tau_sn during the run; results are not usable")

    def my_cells(phase: str, shard: int, nshards: int):
        return cc.shard_of(cc.build_cells(phase, cc.ARMS), shard, nshards)

    def check_detectors(shard: int, nshards: int) -> None:
        """Every detector this shard trained must carry the requested floor."""
        method = base.METHODS[0]
        n = 0
        for c in my_cells("train", shard, nshards):
            dp = root / ARM / "runs" / cc.DATASET / method / f"c{c.cls}_s{c.seed}" / "detector_v63.pt"
            if not dp.exists():
                continue
            model = base.dlm.load_detector(dp, device="cpu")[0]
            t = float(model.tau_sn)
            del model
            if abs(t - tau) > 1e-12:
                sys.exit(f"{dp}: detector has tau_sn = {t:g}, expected {tau:g}")
            n += 1
        print(f"[tau_sn] checked {n} detector(s) of this shard: all have tau_sn = {tau:g}", flush=True)

    if a.smoke:
        # shard 0 of 300 (train, eval) and of 60 (attacks) is the single cell class 0, seed 0
        a.shard, a.num_shards = 0, (60 if a.phase == "tightness" else 300)
    call(a.phase, a.shard, a.num_shards)
    if a.phase == "train":
        check_detectors(a.shard, a.num_shards)
    print(f"[tau_sn] finished phase {a.phase} for CIFAR-100, tau_sn = {tau:g}, shard {a.shard}/{a.num_shards}",
          flush=True)


if __name__ == "__main__":
    main()
