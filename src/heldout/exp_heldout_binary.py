#!/usr/bin/env python3
"""
exp_heldout_binary.py: the certified binary classifier baseline
(binary_classifier.py, BRO encoder) with held-out anomaly classes, and the
table of the held-out experiment for all three methods (Table 8).

In every run the labeled anomalies come from ONE anomaly class (CIFAR-100: one
superclass), the validation anomalies are restricted to the same class, and the
test set keeps every class.  The class rule, the sampler of the labeled pool
and the group metrics are those of exp_heldout.py (exp_heldout.install_study,
heldout_common.seen_set / cell_group_metrics); nothing is re-implemented here.

    datasets  fashionmnist, cifar10   rounds 1..9    10 classes x 3 seeds ->   270 runs each
              cifar100                rounds 1..19  100 classes x 3 seeds -> 5,700 runs
                                                                     total   6,240 runs

Each run has two units of work:
    te      training, evaluation, per-input intervals on the full test set,
            group metrics (all / seen / unseen / unseen_near / unseen_far)
    tight   the attack protocol (50 normal + 50 anomalous test inputs), each
            attacked input tagged normal / seen / unseen

All "te" units of a job come before its "tight" units, so the certified values
are complete first.  Sharding, resuming and failure handling are those of
exp_binary_classifier.py: job i of K owns the runs with (number mod K) == i; a
complete unit is skipped; an interrupted training resumes at the last epoch and
an interrupted attack at the last batch; a unit whose process fails twice is
set aside and reported.

Usage (from src/)
-----------------
    python3 heldout/exp_heldout_binary.py --phase plan
    # one job; for K parallel jobs use --shard 0..K-1 --nshards K
    python3 heldout/exp_heldout_binary.py --phase work --out-root runs/heldout_binary
    python3 heldout/exp_heldout_binary.py --phase status
    python3 heldout/exp_heldout_binary.py --phase retry-failed

    # table of the three methods: binary classifier (this script), DLM-SVDD and
    # OCSDF with labels (read from the folder of exp_heldout.py)
    python3 heldout/exp_heldout_binary.py --phase table --heldout-root runs/heldout

    # one unit, or a tiny rehearsal (not a result)
    python3 heldout/exp_heldout_binary.py --phase cell --stage te --dataset cifar10 --round 1 --cls 0 --seed 0
    python3 heldout/exp_heldout_binary.py --phase work --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import numpy as np  # noqa: E402

import heldout_common as uc  # noqa: E402      (numpy only)
import exp_binary_classifier as lc  # noqa: E402  (no torch at import)

VERSION = "1.0-binary-classifier-heldout"
DEFAULT_OUT = Path("runs") / "heldout_binary"
DEFAULT_STUDY = Path("runs") / "heldout"      # --out-root of exp_heldout.py
ARM = "bro"                                   # the encoder of exp_heldout.py
DATASETS = uc.DATASETS                        # fashionmnist, cifar10, cifar100
N_CLASSES = uc.N_CLASSES
SEEDS = uc.SEEDS
STAGES: Tuple[str, ...] = (("te", "tight") if os.environ.get("LIPMH_ATTACKS", "1") != "0" else ("te",))
METHOD = lc.METHOD
DETECTOR = lc.DETECTOR
HELDOUT_JSON = "heldout_eval.json"            # written last by a "te" unit
GROUPS_JSON = "groups.json"                   # written last by a "tight" unit
WORK_DTYPE = lc.WORK_DTYPE
MAX_FAIL, MAX_ATTEMPTS = lc.MAX_FAIL, lc.MAX_ATTEMPTS
DS_LABEL = lc.DS_LABEL
GROUPS = ("unseen", "unseen_near", "unseen_far", "seen", "all", "paper_subset")
METRICS = ("auroc", "cauc_8", "cauc_16", "cauc_36", "cauc_72", "area")

Unit = Tuple[str, str, int, int, int]         # stage, dataset, round, class, seed

short, atomic_json, read_json, csv_rows = lc.short, lc.atomic_json, lc.read_json, lc.csv_rows
fnum, is_true = lc.fnum, lc.is_true


# ---------------------------------------------------------------------------
# Units, paths, state
# ---------------------------------------------------------------------------

def rounds_of(ds: str, smoke: bool = False) -> List[int]:
    kind = uc.KIND_OF[ds]
    return [1, uc.N_ROUNDS[kind]] if smoke else uc.task_rounds(kind)


def all_units(smoke: bool = False) -> List[Unit]:
    units: List[Unit] = []
    for stage in STAGES:
        for ds in DATASETS:
            for r in rounds_of(ds, smoke):
                for c in ([0] if smoke else range(N_CLASSES[ds])):
                    for s in ([0] if smoke else SEEDS):
                        units.append((stage, ds, int(r), int(c), int(s)))
    return units


def root_of(out: Path, smoke: bool) -> Path:
    return Path(out) / ("smoke" if smoke else "paper")


def round_root(root: Path, ds: str, rnd: int) -> Path:
    return Path(root) / ds / f"r{int(rnd):02d}"


def unit_name(u: Unit) -> str:
    stage, ds, r, c, s = u
    return f"{stage}__{ds}__r{r:02d}__c{c}__s{s}"


def cell_dir(root: Path, u: Unit) -> Path:
    _, ds, r, c, s = u
    return round_root(root, ds, r) / "arms" / ARM / "runs" / ds / METHOD / f"c{c}_s{s}"


def tight_dir(root: Path, u: Unit) -> Path:
    _, ds, r, c, s = u
    return round_root(root, ds, r) / "arms" / ARM / "tightness" / ds / METHOD / f"c{c}_s{s}"


def te_done(root: Path, u: Unit) -> bool:
    r = cell_dir(root, u)
    return all((r / f).exists() for f in ("summary.json", DETECTOR, "test_metrics.json",
                                          "unseen_eval.npz", HELDOUT_JSON))


def tight_rows_needed(root: Path) -> int:
    return int((read_json(root / "tightness_rows.json") or {}).get("rows", 100))


def is_done(root: Path, u: Unit) -> bool:
    if u[0] == "te":
        return te_done(root, u)
    t = tight_dir(root, u)
    return (t / GROUPS_JSON).exists() and csv_rows(t / "samples.csv") >= tight_rows_needed(root)


def state_path(root: Path, u: Unit) -> Path:
    return root / "queue" / f"{unit_name(u)}.json"


def unit_state(root: Path, u: Unit) -> dict:
    return read_json(state_path(root, u)) or {"attempts": 0, "fails": 0}


def set_aside(root: Path, u: Unit) -> bool:
    st = unit_state(root, u)
    return st["fails"] >= MAX_FAIL or st["attempts"] >= MAX_ATTEMPTS


def runnable(root: Path, u: Unit) -> bool:
    """Not done, not set aside, and (for attacks) its model exists."""
    if is_done(root, u) or set_aside(root, u):
        return False
    return u[0] == "te" or te_done(root, ("te",) + u[1:])


def waiting(root: Path, u: Unit) -> bool:
    """An attack unit whose model is still to be made by the same job."""
    if u[0] != "tight" or is_done(root, u) or set_aside(root, u):
        return False
    te = ("te",) + u[1:]
    return not te_done(root, te) and not set_aside(root, te)


def my_units(args) -> List[Unit]:
    """Units of the runs this shard owns: all its "te" units, then all its "tight" units."""
    units = all_units(args.smoke)
    if args.nshards <= 1:
        return units
    cells = list(dict.fromkeys(u[1:] for u in units))
    owner = {c: i % args.nshards for i, c in enumerate(cells)}
    return [u for u in units if owner[u[1:]] == args.shard]


# ---------------------------------------------------------------------------
# One unit, in this process
# ---------------------------------------------------------------------------

def write_heldout_eval(*, base, lm, us, rroot: Path, ds: str, rnd: int, c: int, s: int, phash: str,
                       data_root: Path, coarse, seen: dict) -> dict:
    """Adds the class labels to unseen_eval.npz and writes heldout_eval.json: group
    metrics, consistency checks against test_metrics.json and the labelled-pool
    composition.  Same checks as exp_heldout.write_unseen_eval."""
    out_dir = lm.cell_dir(rroot, ARM, ds, c, s)
    data = base.load_data(ds, c, s, data_root)             # the study split (install_study)
    yte = data["yte"].numpy().astype(np.int64)
    fine_te = us.fine_labels(ds, "test", data_root)
    if not np.array_equal(yte, np.where(fine_te == c, 1, -1)):
        raise RuntimeError("test labels disagree with the dataset's class labels")
    with np.load(out_dir / lm.EVAL_NPZ) as z:
        blob: Dict[str, Any] = {k: z[k] for k in z.files}
    if not np.array_equal(np.asarray(blob["y"]).astype(np.int64), yte):
        raise RuntimeError("stored test labels disagree with the data")
    tm = json.loads((out_dir / "test_metrics.json").read_text(encoding="utf-8"))
    base.require_hash(tm, phash, out_dir / "test_metrics.json")
    blob["fine"] = fine_te.astype(np.int16)
    blob["L_score"] = np.float64(tm["L_score"])
    if ds == "cifar100":
        blob["coarse_of_fine"] = np.asarray(coarse).astype(np.int8)
    tmp = out_dir / f"unseen_eval.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **blob)
    os.replace(tmp, out_dir / lm.EVAL_NPZ)

    metrics = uc.cell_group_metrics(blob, ds, c, s, seen)
    ps = metrics["paper_subset"]
    checks: Dict[str, Any] = {
        "full_test_auroc_absdiff": abs(metrics["all"]["auroc"] - float(tm["test_auroc"])),
        "subset_absdiff": {k: abs(ps[k] - float(tm[m])) for k, m in
                           (("strict_auc", "strict_clean_auc_subset"), ("cauc_8", "cauc_8"),
                            ("cauc_16", "cauc_16"), ("cauc_36", "cauc_36"),
                            ("cauc_72", "cauc_72"), ("area", "cauc_area_0_72"))}}
    checks["max_subset_absdiff"] = max(checks["subset_absdiff"].values())
    if checks["full_test_auroc_absdiff"] > 1e-4 or checks["max_subset_absdiff"] > 5e-3:
        raise RuntimeError(f"full-test arrays disagree with test_metrics.json: {checks}")
    f = np.asarray(blob["f"], dtype=np.float64)
    lo, hi = np.asarray(blob["lo"], dtype=np.float64), np.asarray(blob["hi"], dtype=np.float64)
    sub = uc.balanced_subset_indices(yte, int(base.CFG["test_cert_per_side"]), uc.paper_subset_seed(c, s))
    checks["impl"] = {
        "clean_auc": abs(float(base.clean_auc(yte[sub], f[sub])) - uc.clean_auc(yte[sub], f[sub])),
        "strict_auc": abs(float(base.strict_auc(yte[sub], f[sub])) - uc.strict_auc(yte[sub], f[sub])),
        "cauc_72": abs(float(lm.dlm.RBFCertifier.interval_certified_auc(lo[-1][sub], hi[-1][sub], yte[sub]))
                       - uc.interval_cauc(lo[-1][sub], hi[-1][sub], yte[sub]))}
    if max(checks["impl"].values()) > 1e-12:
        raise RuntimeError(f"metric re-implementation differs from the original: {checks['impl']}")

    fine_tr = us.fine_labels(ds, "train", data_root)
    ytr = data["ytr"].numpy()
    tr_idx, va_idx = np.asarray(data["train_idx"]), np.asarray(data["val_idx"])
    lab = tr_idx[ytr[tr_idx] == -1]
    van = va_idx[ytr[va_idx] == -1]
    comp = {"n_train_normal": int((ytr[tr_idx] == 1).sum()), "n_labelled": int(len(lab)),
            "labelled_classes": {int(k): int(v) for k, v in
                                 zip(*np.unique(fine_tr[lab], return_counts=True))},
            "n_val_normal": int((ytr[va_idx] == 1).sum()), "n_val_anomaly": int(len(van)),
            "val_anomaly_classes": sorted(int(k) for k in np.unique(fine_tr[van]))}
    sf = set(int(k) for k in seen["seen_fine"])
    if not set(comp["labelled_classes"]) <= sf or not set(comp["val_anomaly_classes"]) <= sf:
        raise RuntimeError(f"labelled/validation anomalies outside the seen set {sorted(sf)}: {comp}")
    want = int(round(comp["n_train_normal"] * float(base.CFG["neg_to_pos_ratio"])))
    if comp["n_labelled"] != want:
        raise RuntimeError(f"labelled pool {comp['n_labelled']} != paper size {want}")
    row = {"complete": True, "driver": VERSION, "protocol_hash": phash, "dataset": ds,
           "class": int(c), "seed": int(s), "round": int(rnd), "family": METHOD, "arm": ARM,
           "seen": seen, "composition": comp, "metrics": metrics, "checks": checks,
           "tau": float(tm["tau"]), "L_score": float(tm["L_score"])}
    atomic_json(row, out_dir / HELDOUT_JSON)
    u = metrics["unseen"]
    print(f"[held-out] {ds} r{rnd:02d} c{c} s{s}: seen {sorted(sf)} | unseen AUROC={u['auroc']:.4f} "
          f"c72={u['cauc_72']:.4f} area={u['area']:.4f} | seen AUROC={metrics['seen']['auroc']:.4f}",
          flush=True)
    return row


def write_tight_groups(*, us, rroot: Path, lm, ds: str, c: int, s: int, data_root: Path,
                       seen: dict, need: int) -> None:
    """groups.json: every attacked input tagged normal / seen / unseen."""
    tdir = lm.tightness_dir(rroot, ARM, ds, c, s)
    fine_te = us.fine_labels(ds, "test", data_root)
    sf = set(int(k) for k in seen["seen_fine"])
    rows = []
    with (tdir / "samples.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ti, y = int(r["test_index"]), int(float(r["y_pm1"]))
            k = int(fine_te[ti])
            if (y == 1) != (k == c):
                raise RuntimeError(f"attacked input {ti}: label {y} disagrees with class {k}")
            rows.append({"test_index": ti, "group": "normal" if y == 1 else ("seen" if k in sf else "unseen"),
                         "fine": k, "correct": is_true(r.get("clean_correct")),
                         "R_cert": fnum(r.get("R_cert_final")),
                         "found": is_true(r.get("flip_found_combined")),
                         "R_flip": fnum(r.get("R_flip_combined")),
                         "violation": is_true(r.get("certificate_violation"))})
    if len(rows) < need:
        raise RuntimeError(f"{tdir}: {len(rows)} attacked inputs, expected {need}")
    atomic_json({"complete": True, "driver": VERSION, "rows": rows}, tdir / GROUPS_JSON)


def run_cell(args) -> None:
    import torch
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    import runner as base
    import backbones as bk
    import cifar100_support as c100
    import binary_classifier as lm
    import exp_heldout as us

    lm.numpy2_compat()
    c100.install(base)                              # adds the CIFAR-100 branch (fine labels)
    bk.set_work_dtype(WORK_DTYPE)
    ds, rnd, c, s = args.dataset, int(args.round), int(args.cls), int(args.seed)
    kind = uc.KIND_OF[ds]
    if rnd not in uc.task_rounds(kind):
        raise SystemExit(f"round {rnd} does not exist for {ds}")
    if ds == "cifar100":
        base.CFG["epochs"] = lc.C100_EPOCHS
        base.CFG["eval_every"] = lc.C100_EVAL_EVERY
    data_root = Path(args.data_root)
    coarse = us.coarse_of_fine(data_root) if kind == "c100" else None
    us.install_study(base, kind, rnd, coarse)       # labelled pool and validation anomalies: seen class only
    lm.PROTOCOL_EXTRA["labeled_anomaly_protocol"] = uc.round_spec(kind, rnd)
    if args.smoke:
        us.apply_smoke(base)
        base.CFG["eval_every"] = 1
    root = root_of(args.out_root, args.smoke)
    rroot = round_root(root, ds, rnd)
    ns = argparse.Namespace(
        classes=list(range(N_CLASSES[ds])), seeds=list(SEEDS), data_root=data_root,
        margin=float(args.margin),
        tightness_per_side=2 if args.smoke else int(base.CFG["tightness_per_side"]),
        tightness_batch=2 if args.smoke else int(base.CFG["tightness_batch"]),
        epochs_override=2 if args.smoke else None)
    phash = lm.arm_hash(ns, ARM, ds)                # includes the round (PROTOCOL_EXTRA)

    # One protocol file per dataset and round; identical for every cell of the round.
    pp = rroot / "protocol.json"
    old = read_json(pp)
    if old is None:
        atomic_json({"driver": VERSION, "protocol_hash": phash,
                     "protocol": lm.science_protocol(ns, ARM, ds), "created_unix": time.time()}, pp)
    elif old.get("protocol_hash") != phash:
        raise RuntimeError(f"{pp}: stored protocol hash {old.get('protocol_hash')} != {phash}. "
                           f"The settings changed; use another --out-root.")
    rows = root / "tightness_rows.json"
    if not rows.exists():
        atomic_json({"rows": 2 * int(ns.tightness_per_side)}, rows)

    seen = uc.seen_set(ds, c, s, rnd, coarse)
    device = torch.device(args.device)
    kw = dict(args=ns, arm=ARM, root=rroot, phash=phash, dataset=ds, seed=s, device=device)
    t0 = time.time()
    if args.stage == "te":
        lm.train_one(normal_class=c, **kw)
        lm.evaluate_one(cls=c, **kw)
        write_heldout_eval(base=base, lm=lm, us=us, rroot=rroot, ds=ds, rnd=rnd, c=c, s=s,
                           phash=phash, data_root=data_root, coarse=coarse, seen=seen)
    else:
        lm.run_tightness_one(cls=c, **kw)
        write_tight_groups(us=us, rroot=rroot, lm=lm, ds=ds, c=c, s=s, data_root=data_root,
                           seen=seen, need=2 * int(ns.tightness_per_side))
    u: Unit = (args.stage, ds, rnd, c, s)
    tp = root / "timing" / f"{unit_name(u)}.json"
    prev = read_json(tp) or {"seconds": 0.0, "starts": 0}
    atomic_json({"seconds": float(prev["seconds"]) + time.time() - t0, "starts": int(prev["starts"]) + 1,
                 "threads": int(torch.get_num_threads())}, tp)


# ---------------------------------------------------------------------------
# Worker: the units of this shard, one process each
# ---------------------------------------------------------------------------

def spawn_cell(args, u: Unit) -> int:
    stage, ds, r, c, s = u
    cmd = [sys.executable, "-u", str(HERE / "exp_heldout_binary.py"), "--phase", "cell",
           "--stage", stage, "--dataset", ds, "--round", str(r), "--cls", str(c), "--seed", str(s),
           "--out-root", str(args.out_root), "--data-root", str(args.data_root),
           "--device", args.device, "--margin", repr(float(args.margin)),
           "--threads", str(args.threads)]
    if args.smoke:
        cmd.append("--smoke")
    return subprocess.run(cmd).returncode


def work(args) -> None:
    root = root_of(args.out_root, args.smoke)
    t0 = time.time()
    budget = float(args.max_hours) * 3600.0
    ran = 0
    mine = my_units(args)
    left = list(mine)
    while True:
        left = [u for u in left if not is_done(root, u)]
        todo = [u for u in left if runnable(root, u)]
        if not todo:
            break
        if time.time() - t0 > budget:
            print(f"[work] time budget of {args.max_hours} h used; {len(todo)} unit(s) left in this shard",
                  flush=True)
            print("JOB_NEXT: MORE", flush=True)
            return
        u = todo[0]
        st = unit_state(root, u)
        st["attempts"] += 1
        st["last_job"] = os.environ.get("SLURM_JOB_ID", "local")
        atomic_json(st, state_path(root, u))
        print(f"\n[work] shard {args.shard}/{args.nshards}: {unit_name(u)} "
              f"(start {st['attempts']}, {(time.time() - t0) / 3600:.2f} h into the job)", flush=True)
        t1 = time.time()
        rc = spawn_cell(args, u)
        ran += 1
        st = unit_state(root, u)
        if rc == 0 and is_done(root, u):
            st["seconds"] = float(st.get("seconds", 0.0)) + time.time() - t1
            atomic_json(st, state_path(root, u))
            print(f"[work] done {unit_name(u)} in {(time.time() - t1) / 60:.1f} min", flush=True)
        else:
            st["fails"] += 1
            st["last_rc"] = rc
            atomic_json(st, state_path(root, u))
            print(f"[work] FAILED {unit_name(u)} (exit code {rc}, failure {st['fails']} of {MAX_FAIL})",
                  flush=True)
    aside = [u for u in mine if not is_done(root, u)]
    print(f"[work] shard {args.shard}/{args.nshards}: nothing left to run "
          f"({ran} unit(s) run in this job, {len(aside)} not completed: set aside after failures "
          f"or without a model)", flush=True)
    print("JOB_NEXT: DONE", flush=True)


def pending(args) -> int:
    """Units of this shard that can still be run, now or once their model exists."""
    root = root_of(args.out_root, args.smoke)
    return sum(1 for u in my_units(args) if runnable(root, u) or waiting(root, u))


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def status(args) -> None:
    root = root_of(args.out_root, args.smoke)
    units = all_units(args.smoke)
    done = {u: is_done(root, u) for u in units}
    print(f"Binary classifier, held-out anomaly classes ({VERSION}) | {short(root)}")
    print(f"{'dataset':13s} {'trained+evaluated':>18s} {'attacked':>12s} {'set aside':>10s}")
    failed: List[Unit] = []
    tot = {st: [0, 0] for st in ("te", "tight")}
    for ds in DATASETS:
        row = {"te": (0, 0), "tight": (0, 0)}
        nf = 0
        for stage in STAGES:
            us_ = [u for u in units if u[0] == stage and u[1] == ds]
            d = sum(done[u] for u in us_)
            row[stage] = (d, len(us_))
            tot[stage][0] += d
            tot[stage][1] += len(us_)
            bad = [u for u in us_ if not done[u] and set_aside(root, u)]
            nf += len(bad)
            failed += bad
        print(f"{ds:13s} {row['te'][0]:8d} /{row['te'][1]:5d}    {row['tight'][0]:5d} /{row['tight'][1]:5d} {nf:10d}")
    print(f"{'all':13s} {tot['te'][0]:8d} /{tot['te'][1]:5d}    {tot['tight'][0]:5d} /{tot['tight'][1]:5d} "
          f"{len(failed):10d}")
    # complete rounds (every run trained and evaluated)
    for ds in DATASETS:
        full = [r for r in rounds_of(ds, args.smoke)
                if all(done[u] for u in units if u[0] == "te" and u[1] == ds and u[2] == r)]
        print(f"  {ds:13s} rounds with every run evaluated: {len(full)} of {len(rounds_of(ds, args.smoke))}")
    tdir = root / "timing"
    for stage in STAGES:
        for ds in DATASETS:
            secs = [float((read_json(p) or {}).get("seconds", 0.0))
                    for p in tdir.glob(f"{stage}__{ds}__r*__c*__s*.json")]
            if secs:
                left = sum(1 for u in units if u[0] == stage and u[1] == ds and not done[u])
                print(f"  time per unit  {stage:5s} {ds:13s} median {median(secs) / 60:7.1f} min "
                      f"(n={len(secs)}); left {left} units ~ {left * median(secs) / 3600:.0f} process-hours")
    for u in failed[:15]:
        st = unit_state(root, u)
        print(f"  set aside: {unit_name(u)} (fails {st['fails']}, starts {st['attempts']}, "
              f"last exit code {st.get('last_rc')}, last job {st.get('last_job')})")
    if len(failed) > 15:
        print(f"  ... and {len(failed) - 15} more")
    if failed:
        print("  after fixing the cause:  python3 heldout/exp_heldout_binary.py --phase retry-failed")


def retry_failed(args) -> None:
    root = root_of(args.out_root, args.smoke)
    n = 0
    for u in all_units(args.smoke):
        sp = state_path(root, u)
        st = read_json(sp)
        if st and not is_done(root, u) and (st["fails"] or st["attempts"] >= MAX_ATTEMPTS):
            st["fails"], st["attempts"] = 0, 0
            atomic_json(st, sp)
            n += 1
    print(f"reset {n} unit(s); run --phase work again to run them")


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

def study_units(study: Path) -> Dict[Tuple[str, str], Tuple[str, dict]]:
    """(dataset, family) -> (unit name, config) of exp_heldout.py; family is
    'dlm' (our method) or 'ocsdf' (OCSDF with labels), both with one labelled class."""
    v = read_json(Path(study) / "verified.json") or {}
    out: Dict[Tuple[str, str], Tuple[str, dict]] = {}
    for unit, cfg in (v.get("units") or {}).items():
        try:
            fam = uc.unit_family(cfg["kind"], cfg.get("arm"))
            for ds in cfg["datasets"]:
                out[(ds, fam)] = (unit, cfg)
        except (KeyError, TypeError):
            continue
    return out


def study_metrics(study: Path, units, ds: str, fam: str, r: int, c: int, s: int) -> Optional[dict]:
    if (ds, fam) not in units:
        return None
    unit, cfg = units[(ds, fam)]
    p = uc.run_dir(cfg["kind"], uc.round_root(Path(study), unit, r), cfg.get("arm"), ds, c, s) / uc.EVAL_JSON
    return (read_json(p) or {}).get("metrics")


def wilcoxon_p(d: np.ndarray) -> Optional[float]:
    d = np.asarray(d, dtype=np.float64)
    if len(d) < 2 or not np.any(d != 0):
        return None
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(d).pvalue)
    except Exception:       # noqa: BLE001   (scipy missing or degenerate sample)
        return None


METHOD_LABEL = {"binary": "Binary classifier, one labelled class",
                "dlm": "DLM-SVDD, one labelled class",
                "ocsdf": "OCSDF with labels, one labelled class"}


def table(args) -> None:
    root = root_of(args.out_root, args.smoke)
    study = Path(args.heldout_root)
    units_s = study_units(study)
    lines = [f"Certified binary classifier (Lipschitz margin, BRO) with held-out anomaly classes ({VERSION})",
             f"{short(root)} | DLM-SVDD and OCSDF rows read from {short(study)}"
             + ("" if units_s else "  (NOT FOUND: binary classifier rows only)"),
             "one labelled anomaly class per run (CIFAR-100: one superclass); validation anomalies from the",
             "same class; groups keep all test normals and the named anomalies.  Rows of the other two",
             "methods are restricted to the runs the binary classifier has finished.", ""]
    long_rows: List[dict] = []
    per_run: Dict[str, Dict[str, Dict[tuple, dict]]] = {ds: defaultdict(dict) for ds in DATASETS}
    worst_full = worst_sub = 0.0
    lines.append("completeness (runs with held-out evaluation / expected):")
    for ds in DATASETS:
        cells = [u for u in all_units(args.smoke) if u[0] == "te" and u[1] == ds]
        n = 0
        for u in cells:
            row = read_json(cell_dir(root, u) / HELDOUT_JSON)
            if not row or not row.get("complete"):
                continue
            n += 1
            key = (u[2], u[3], u[4])
            per_run[ds]["binary"][key] = {"metrics": row["metrics"], "offset": int(row["seen"]["offset"])}
            worst_full = max(worst_full, float(row["checks"]["full_test_auroc_absdiff"]))
            worst_sub = max(worst_sub, float(row["checks"]["max_subset_absdiff"]))
            for fam in ("dlm", "ocsdf"):
                m = study_metrics(study, units_s, ds, fam, *key)
                if m:
                    per_run[ds][fam][key] = {"metrics": m, "offset": int(row["seen"]["offset"])}
        lines.append(f"  {ds:13s} {n:5d}/{len(cells):<5d} {'COMPLETE' if n == len(cells) else 'partial'}")
    lines.append(f"  consistency with test_metrics.json: worst full-test AUROC diff {worst_full:.2e}, "
                 f"worst subset-metric diff {worst_sub:.2e}")

    for ds in DATASETS:
        if not per_run[ds]["binary"]:
            continue
        lines += ["", f"{DS_LABEL[ds]} -- mean over (class, labelled class, seed) runs",
                  f"{'method':40s} {'group':13s} {'runs':>5s} " + " ".join(f"{m:>8s}" for m in METRICS)]
        for meth in ("binary", "dlm", "ocsdf"):
            runs = per_run[ds][meth]
            if not runs:
                continue
            for g in GROUPS:
                vals = [r["metrics"][g] for r in runs.values() if g in r["metrics"]]
                if not vals:
                    continue
                mean = {m: float(np.mean([v[m] for v in vals])) for m in METRICS}
                lines.append(f"{METHOD_LABEL[meth]:40s} {g:13s} {len(vals):5d} "
                             + " ".join(f"{mean[m]:8.3f}" for m in METRICS))
            for key, r in runs.items():
                for g, v in r["metrics"].items():
                    long_rows.append({"dataset": ds, "method": meth, "round": key[0], "class": key[1],
                                      "seed": key[2], "offset": r["offset"], "group": g,
                                      **{m: v.get(m) for m in METRICS}})

    # Paired comparisons on tasks = (normal class, labelled class), seeds averaged.
    comp_rows: List[dict] = []
    lines += ["", "paired comparison on tasks (normal class, labelled class), seeds averaged; two-sided "
                  "Wilcoxon signed-rank;", "a = first method, b = binary classifier",
              f"{'dataset':13s} {'a':6s} {'group':7s} {'metric':8s} {'tasks':>6s} {'mean a':>8s} "
              f"{'mean b':>8s} {'a - b':>8s} {'a ahead':>9s} {'p':>10s}"]
    for ds in DATASETS:
        B = per_run[ds]["binary"]
        for fam in ("dlm", "ocsdf"):
            A = per_run[ds][fam]
            common = sorted(set(A) & set(B))
            if not common:
                continue
            for g in ("unseen", "seen", "all"):
                for m in ("auroc", "cauc_72", "area"):
                    ta, tb = defaultdict(list), defaultdict(list)
                    for key in common:
                        t = (key[1], B[key]["offset"])
                        ta[t].append(A[key]["metrics"][g][m])
                        tb[t].append(B[key]["metrics"][g][m])
                    tasks = sorted(ta)
                    a = np.array([np.mean(ta[t]) for t in tasks])
                    b = np.array([np.mean(tb[t]) for t in tasks])
                    p = wilcoxon_p(a - b)
                    comp_rows.append({"dataset": ds, "a": fam, "b": "binary", "group": g, "metric": m,
                                      "tasks": len(tasks), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
                                      "diff": float((a - b).mean()), "a_ahead": int((a > b).sum()), "p": p})
                    lines.append(f"{ds:13s} {fam:6s} {g:7s} {m:8s} {len(tasks):6d} {a.mean():8.3f} "
                                 f"{b.mean():8.3f} {(a - b).mean():+8.3f} {int((a > b).sum()):5d}/{len(tasks):<4d}"
                                 f"{('%.2e' % p) if p is not None else '--':>9s}")

    # Attacks by group.
    lines += ["", "attacks on the binary classifier, by kind of attacked input;",
              "R~cert: median certified radius; T_R: median R_cert / R_flip over inputs whose decision was changed;",
              "ASR: share of inputs whose decision was changed within l2 radius 2",
              f"{'dataset':13s} {'input':7s} {'runs':>5s} {'inputs':>7s} {'correct':>8s} {'R~cert':>7s} "
              f"{'T_R':>5s} {'ASR':>6s} {'violations':>10s}"]
    f3 = lambda x, n=3: "--" if x is None else f"{x:.{n}f}"       # noqa: E731
    att_rows: List[dict] = []
    for ds in DATASETS:
        acc: Dict[str, Dict[str, list]] = {g: defaultdict(list) for g in ("normal", "seen", "unseen")}
        nruns = 0
        for u in all_units(args.smoke):
            if u[0] != "tight" or u[1] != ds:
                continue
            blob = read_json(tight_dir(root, u) / GROUPS_JSON)
            if not blob or not blob.get("complete"):
                continue
            nruns += 1
            for r in blob["rows"]:
                a = acc[r["group"]]
                a["correct"].append(bool(r["correct"]))
                a["violation"].append(bool(r["violation"]))
                a["found"].append(bool(r["found"]))
                if r["R_cert"] is not None:
                    a["rcert"].append(float(r["R_cert"]))
                    if r["found"] and r["R_flip"]:
                        a["tr"].append(float(r["R_cert"]) / float(r["R_flip"]))
        for g in ("normal", "seen", "unseen"):
            a = acc[g]
            n = len(a["correct"])
            if not n:
                continue
            row = {"dataset": ds, "input": g, "runs": nruns, "inputs": n,
                   "correct": float(np.mean(a["correct"])),
                   "rcert_median": median(a["rcert"]) if a["rcert"] else None,
                   "T_R_median": median(a["tr"]) if a["tr"] else None,
                   "asr_radius2": float(np.mean(a["found"])), "violations": int(np.sum(a["violation"]))}
            att_rows.append(row)
            lines.append(f"{ds:13s} {g:7s} {nruns:5d} {n:7d} {row['correct']:8.3f} {f3(row['rcert_median']):>7s} "
                         f"{f3(row['T_R_median'], 2):>5s} {row['asr_radius2']:6.3f} {row['violations']:10d}")

    dest = root / "table"
    dest.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (dest / "HELDOUT_TABLE.txt").write_text(text, encoding="utf-8")
    for name, rows in (("heldout_runs.csv", long_rows), ("heldout_paired.csv", comp_rows),
                       ("heldout_attacks.csv", att_rows)):
        with (dest / name).open("w", newline="", encoding="utf-8") as fh:
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print(text)
    print(f"written to {short(dest)}: HELDOUT_TABLE.txt heldout_runs.csv heldout_paired.csv "
          f"heldout_attacks.csv")


def plan(args) -> None:
    units = all_units(args.smoke)
    root = root_of(args.out_root, args.smoke)
    te = [u for u in units if u[0] == "te"]
    per = {ds: sum(1 for u in te if u[1] == ds) for ds in DATASETS}
    print(f"{len(te)} runs ({', '.join(f'{ds} {n}' for ds, n in per.items())}), {len(units)} units of work "
          f"(stages: {', '.join(STAGES)}); {sum(is_done(root, u) for u in units)} already complete | {short(root)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True,
                    choices=("plan", "status", "table", "pending", "work", "cell", "retry-failed"))
    ap.add_argument("--out-root", type=Path, default=Path(os.environ.get("LIPMH_OUT", str(DEFAULT_OUT))))
    ap.add_argument("--heldout-root", type=Path, default=Path(os.environ.get("UNSEEN_OUT", str(DEFAULT_STUDY))),
                    help="--out-root of exp_heldout.py (DLM-SVDD and OCSDF rows of the table)")
    ap.add_argument("--data-root", type=Path,
                    default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")))
    ap.add_argument("--margin", type=float, default=float(os.environ.get("LIPM_MARGIN", repr(72.0 / 255.0))))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=23.0)
    ap.add_argument("--smoke", action="store_true", help="tiny rehearsal in <out-root>/smoke; not a result")
    ap.add_argument("--stage", choices=("te", "tight"))
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--round", type=int)
    ap.add_argument("--cls", type=int)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    a.out_root = a.out_root.expanduser()
    a.heldout_root = a.heldout_root.expanduser()
    if not (0 <= a.shard < max(1, a.nshards)):
        ap.error("--shard must be in [0, nshards)")
    if a.phase == "cell":
        if None in (a.stage, a.dataset, a.round, a.cls, a.seed):
            ap.error("--phase cell needs --stage --dataset --round --cls --seed")
        run_cell(a)
    elif a.phase == "work":
        work(a)
    elif a.phase == "pending":
        print(pending(a))
    elif a.phase == "status":
        status(a)
    elif a.phase == "table":
        table(a)
    elif a.phase == "plan":
        plan(a)
    else:
        retry_failed(a)


if __name__ == "__main__":
    main()
