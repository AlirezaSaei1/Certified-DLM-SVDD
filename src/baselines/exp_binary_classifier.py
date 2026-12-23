#!/usr/bin/env python3
"""
exp_binary_classifier.py: runs the certified binary classifier baseline
(binary_classifier.py; Table 4) with the protocol of the other experiments:

    encoders  bro, lot
    datasets  fashionmnist (10 classes), cifar10 (10), cifar100 (100)
    seeds     0, 1, 2                                  -> 360 runs per encoder

Each run has two units of work:
    te      training, evaluation on the test subset, per-input intervals on
            the full test set
    tight   the attack protocol (50 normal + 50 anomalous test inputs)

All "te" units come before all "tight" units, and bro before lot, so the
certified AUROC values are complete first.

Parallel jobs without a shared queue: the runs are numbered once, and job i of
K owns the runs with (number mod K) == i: first the "te" unit of each of its
runs, then the "tight" unit of each.  Two jobs never work on the same run.  A
unit that is complete is skipped, a unit that was interrupted resumes (training
at the last epoch, attacks at the last batch), and a unit whose process fails
twice is set aside and reported.  Every unit runs in its own process.

Usage (from src/)
-----------------
    python3 baselines/exp_binary_classifier.py --phase selftest
    python3 baselines/exp_binary_classifier.py --phase plan
    # one job; for K parallel jobs use --shard 0..K-1 --nshards K
    python3 baselines/exp_binary_classifier.py --phase work --out-root runs/binary_classifier
    python3 baselines/exp_binary_classifier.py --phase status
    python3 baselines/exp_binary_classifier.py --phase table
    python3 baselines/exp_binary_classifier.py --phase retry-failed

    # one unit, or a tiny rehearsal (not a result)
    python3 baselines/exp_binary_classifier.py --phase cell --stage te --arm bro --dataset cifar10 --cls 0 --seed 0
    python3 baselines/exp_binary_classifier.py --phase work --smoke

The paper reports the BRO encoder (LIPM_ARMS=bro runs only that encoder).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, median
from typing import List, Optional, Tuple

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

VERSION = "1.0-binary-classifier"
HOME = Path.home()
DEFAULT_OUT = Path("runs") / "binary_classifier"
ALL_ARMS = ("bro", "lot")
# Two environment variables select a subset of the encoders or the plain hinge loss.
ARMS = tuple(a for a in os.environ.get("LIPM_ARMS", "bro,lot").split(",") if a)
LOSS = os.environ.get("LIPM_LOSS", "balanced")          # "balanced" (default) or "vanilla"
if LOSS not in ("balanced", "vanilla") or not ARMS or any(a not in ALL_ARMS for a in ARMS):
    raise SystemExit(f"bad LIPM_LOSS={LOSS!r} or LIPM_ARMS={ARMS!r}")
VANILLA_LOSS_TEXT = "hinge, one mean over the whole batch (not class-balanced): mean relu(m + s) over " \
                    "normals and relu(m - s) over anomalies together"
DATASETS = ("fashionmnist", "cifar10", "cifar100")
N_CLASSES = {"fashionmnist": 10, "cifar10": 10, "cifar100": 100}
SEEDS = (0, 1, 2)
STAGES = ("te", "tight")
METHOD = "lipmargin"
DETECTOR = "detector_lipmargin.pt"
WORK_DTYPE = "float32"                  # as in all experiments of the paper
C100_EPOCHS, C100_EVAL_EVERY = 50, 2    # the CIFAR-100 schedule (cifar100_protocol.EPOCH_POLICY)
MAX_FAIL = 2                            # a unit whose process fails this often is set aside
MAX_ATTEMPTS = 12                       # starts of one unit, including starts cut off by the time limit
DS_LABEL = {"fashionmnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}

Unit = Tuple[str, str, str, int, int]   # stage, arm, dataset, class, seed


def short(p) -> str:
    s, h = str(p), str(HOME)
    return "~" + s[len(h):] if s.startswith(h) else s


def atomic_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Units, paths, state
# ---------------------------------------------------------------------------

def all_units(smoke: bool = False, arms=ARMS, datasets=DATASETS) -> List[Unit]:
    units: List[Unit] = []
    for stage in STAGES:
        for arm in arms:
            for ds in datasets:
                classes = [0] if smoke else range(N_CLASSES[ds])
                for c in classes:
                    for s in ([0] if smoke else SEEDS):
                        units.append((stage, arm, ds, int(c), int(s)))
    return units


def root_of(out: Path, smoke: bool) -> Path:
    return Path(out) / ("smoke" if smoke else "paper")


def unit_name(u: Unit) -> str:
    stage, arm, ds, c, s = u
    return f"{stage}__{arm}__{ds}__c{c}__s{s}"


def cell_dir(root: Path, u: Unit) -> Path:
    _, arm, ds, c, s = u
    return root / "arms" / arm / "runs" / ds / METHOD / f"c{c}_s{s}"


def tight_dir(root: Path, u: Unit) -> Path:
    _, arm, ds, c, s = u
    return root / "arms" / arm / "tightness" / ds / METHOD / f"c{c}_s{s}"


def csv_rows(path: Path) -> int:
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            return max(0, sum(1 for _ in fh) - 1)
    except OSError:
        return 0


def te_done(root: Path, u: Unit) -> bool:
    r = cell_dir(root, u)
    return all((r / f).exists() for f in ("summary.json", DETECTOR, "test_metrics.json",
                                          "unseen_eval.json", "unseen_eval.npz"))


def tight_rows_needed(root: Path) -> int:
    return int((read_json(root / "tightness_rows.json") or {}).get("rows", 100))


def is_done(root: Path, u: Unit) -> bool:
    if u[0] == "te":
        return te_done(root, u)
    return csv_rows(tight_dir(root, u) / "samples.csv") >= tight_rows_needed(root)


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
    cells = sorted({u[1:] for u in units}, key=lambda c: [u[1:] for u in units].index(c))
    owner = {c: i % args.nshards for i, c in enumerate(cells)}
    return [u for u in units if owner[u[1:]] == args.shard]


# ---------------------------------------------------------------------------
# One unit, in this process
# ---------------------------------------------------------------------------

def run_cell(args) -> None:
    import torch
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    import runner as base
    import backbones as bk
    import cifar100_support as c100
    import binary_classifier as lm

    lm.numpy2_compat()
    c100.install(base)                              # adds the CIFAR-100 branch (fine labels)
    bk.set_work_dtype(WORK_DTYPE)
    if LOSS == "vanilla":
        # Variant with the plain hinge loss.  The loss text is part of the protocol hash, so
        # these runs cannot be mixed with the class-balanced runs.
        def vanilla_hinge(s_, y_, margin_):
            sign = (y_ == 1).to(s_.dtype) * 2.0 - 1.0          # normals +1, anomalies -1
            return torch.relu(float(margin_) + sign * s_).mean()
        lm.balanced_hinge = vanilla_hinge
        lm.LIPMARGIN_CFG["loss"] = VANILLA_LOSS_TEXT
        print("[loss] vanilla hinge (not class-balanced)", flush=True)
    ds, arm, c, s = args.dataset, args.arm, int(args.cls), int(args.seed)
    if ds == "cifar100":
        base.CFG["epochs"] = C100_EPOCHS
        base.CFG["eval_every"] = C100_EVAL_EVERY
    if args.smoke:
        import exp_heldout as us
        us.apply_smoke(base)
        base.CFG["eval_every"] = 1
    root = root_of(args.out_root, args.smoke)
    ns = argparse.Namespace(
        classes=list(range(N_CLASSES[ds])), seeds=list(SEEDS), data_root=Path(args.data_root),
        margin=float(args.margin),
        tightness_per_side=2 if args.smoke else int(base.CFG["tightness_per_side"]),
        tightness_batch=2 if args.smoke else int(base.CFG["tightness_batch"]),
        epochs_override=2 if args.smoke else None)
    phash = lm.arm_hash(ns, arm, ds)

    # One protocol file per arm and dataset; identical for every cell, so concurrent
    # writers produce the same content.
    pp = root / f"protocol__{arm}__{ds}.json"
    old = read_json(pp)
    if old is None:
        atomic_json({"campaign": VERSION, "protocol_hash": phash,
                     "protocol": lm.science_protocol(ns, arm, ds), "created_unix": time.time()}, pp)
    elif old.get("protocol_hash") != phash:
        raise RuntimeError(f"{pp}: stored protocol hash {old.get('protocol_hash')} != {phash}. "
                           f"The settings changed; use another --out-root.")
    rows = root / "tightness_rows.json"
    if not rows.exists():
        atomic_json({"rows": 2 * int(ns.tightness_per_side)}, rows)

    device = torch.device(args.device)
    kw = dict(args=ns, arm=arm, root=root, phash=phash, dataset=ds, seed=s, device=device)
    t0 = time.time()
    if args.stage == "te":
        lm.train_one(normal_class=c, **kw)
        lm.evaluate_one(cls=c, **kw)
    else:
        lm.run_tightness_one(cls=c, **kw)
    u: Unit = (args.stage, arm, ds, c, s)
    tp = root / "timing" / f"{unit_name(u)}.json"
    prev = read_json(tp) or {"seconds": 0.0, "starts": 0}
    atomic_json({"seconds": float(prev["seconds"]) + time.time() - t0, "starts": int(prev["starts"]) + 1,
                 "threads": int(torch.get_num_threads())}, tp)


# ---------------------------------------------------------------------------
# Worker: the units of this shard, one process each
# ---------------------------------------------------------------------------

def spawn_cell(args, u: Unit) -> int:
    stage, arm, ds, c, s = u
    cmd = [sys.executable, "-u", str(HERE / "exp_binary_classifier.py"), "--phase", "cell",
           "--stage", stage, "--arm", arm, "--dataset", ds, "--cls", str(c), "--seed", str(s),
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
    while True:
        todo = [u for u in mine if runnable(root, u)]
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
# Status and table
# ---------------------------------------------------------------------------

def status(args) -> None:
    root = root_of(args.out_root, args.smoke)
    units = all_units(args.smoke)
    print(f"Lipschitz-margin baseline ({VERSION}) | {short(root)}")
    print(f"{'arm':4s} {'dataset':13s} {'trained+evaluated':>18s} {'attacked':>10s} {'set aside':>10s}")
    tot = {"te": [0, 0], "tight": [0, 0]}
    failed: List[Unit] = []
    for arm in ARMS:
        for ds in DATASETS:
            row = {}
            for stage in STAGES:
                us_ = [u for u in units if u[0] == stage and u[1] == arm and u[2] == ds]
                d = sum(is_done(root, u) for u in us_)
                row[stage] = (d, len(us_))
                tot[stage][0] += d
                tot[stage][1] += len(us_)
                failed += [u for u in us_ if not is_done(root, u) and set_aside(root, u)]
            nf = sum(1 for u in failed if u[1] == arm and u[2] == ds)
            print(f"{arm:4s} {ds:13s} {row['te'][0]:8d} /{row['te'][1]:4d}     "
                  f"{row['tight'][0]:4d} /{row['tight'][1]:4d} {nf:10d}")
    print(f"{'all':4s} {'':13s} {tot['te'][0]:8d} /{tot['te'][1]:4d}     "
          f"{tot['tight'][0]:4d} /{tot['tight'][1]:4d} {len(failed):10d}")
    # measured time per unit, to judge what is left
    tdir = root / "timing"
    for stage in STAGES:
        for arm in ARMS:
            for ds in DATASETS:
                secs = [float((read_json(p) or {}).get("seconds", 0.0))
                        for p in tdir.glob(f"{stage}__{arm}__{ds}__c*__s*.json")]
                if secs:
                    left = sum(1 for u in units if u[0] == stage and u[1] == arm and u[2] == ds
                               and not is_done(root, u))
                    print(f"  time per unit  {stage:5s} {arm:4s} {ds:13s} median {median(secs) / 60:7.1f} min "
                          f"(n={len(secs)}); left {left} units ~ {left * median(secs) / 3600:.0f} process-hours")
    for u in failed[:15]:
        st = unit_state(root, u)
        print(f"  set aside: {unit_name(u)} (fails {st['fails']}, starts {st['attempts']}, "
              f"last exit code {st.get('last_rc')}, last job {st.get('last_job')})")
    if len(failed) > 15:
        print(f"  ... and {len(failed) - 15} more")
    if failed:
        print("  after fixing the cause:  python3 baselines/exp_binary_classifier.py --phase retry-failed")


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


def fnum(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0", "yes")


def table(args) -> None:
    root = root_of(args.out_root, args.smoke)
    lines = [f"Certified binary classifier (Lipschitz margin) ({VERSION})",
             "loss: " + ("class-balanced hinge" if LOSS == "balanced" else "VANILLA hinge, one mean over the "
                         "batch") + f" | encoders: {', '.join(ARMS)}",
             "mean over class-seed runs; R~cert: median over attacked inputs (finite radii);",
             "R~cert(c): correct decisions only; R~cert(0): a wrong decision counts as radius 0;",
             "T_R: median R_cert / R_flip; ASR: share of decisions changed within l2 radius 2;",
             "AUROC: full test set; AUCsub: clean AUROC on the balanced test subset the certified values use", "",
             f"{'dataset':13s} {'arm':4s} {'runs':>9s} {'AUROC':>6s} {'AUCsub':>6s} {'c8':>6s} {'c16':>6s} {'c36':>6s} "
             f"{'c72':>6s} {'area':>6s} | {'attacked':>9s} {'acc':>6s} {'R~cert':>7s} {'R~cert(c)':>9s} "
             f"{'R~cert(0)':>9s} {'T_R':>5s} {'ASR':>6s} {'viol':>5s}"]
    rows = []
    f3 = lambda x, n=3: "   --" if x is None else f"{x:.{n}f}"      # noqa: E731
    for ds in DATASETS:
        for arm in ARMS:
            tms = []
            for p in sorted((root / "arms" / arm / "runs" / ds / METHOD).glob("c*_s*/test_metrics.json")):
                tm = read_json(p) or {}
                if fnum(tm.get("test_auroc")) is not None and fnum(tm.get("cauc_area_0_72")) is not None:
                    tms.append(tm)
            rc, rcc, rc0, tr = [], [], [], []
            n_att = n_found = n_cor = viol = n_runs_att = 0
            need = tight_rows_needed(root)
            for p in sorted((root / "arms" / arm / "tightness" / ds / METHOD).glob("c*_s*/samples.csv")):
                if csv_rows(p) < need:
                    continue
                n_runs_att += 1
                with p.open(newline="", encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        n_att += 1
                        c = fnum(r.get("R_cert_final"))
                        cor = is_true(r.get("clean_correct"))
                        n_cor += cor
                        viol += is_true(r.get("certificate_violation"))
                        if c is not None:
                            rc.append(c)
                            if cor:
                                rcc.append(c)
                        rc0.append(c if (cor and c is not None) else 0.0)
                        if is_true(r.get("flip_found_combined")):
                            n_found += 1
                            fl = fnum(r.get("R_flip_combined"))
                            if c is not None and fl:
                                tr.append(c / fl)
            g = lambda k: mean(float(t[k]) for t in tms) if tms else None    # noqa: E731
            row = {"dataset": ds, "arm": arm, "runs": len(tms), "runs_expected": 3 * N_CLASSES[ds],
                   "auroc": g("test_auroc"),
                   "auroc_subset": (mean(float(t["clean_auc_subset"]) for t in tms
                                         if fnum(t.get("clean_auc_subset")) is not None)
                                    if any(fnum(t.get("clean_auc_subset")) is not None for t in tms) else None),
                   "cauc_8": g("cauc_8"), "cauc_16": g("cauc_16"),
                   "cauc_36": g("cauc_36"), "cauc_72": g("cauc_72"), "area": g("cauc_area_0_72"),
                   "runs_attacked": n_runs_att, "attacked_inputs": n_att,
                   "clean_acc_attacked": n_cor / n_att if n_att else None,
                   "rcert_median": median(rc) if rc else None,
                   "rcert_median_correct": median(rcc) if rcc else None,
                   "rcert_median_wrong0": median(rc0) if rc0 else None,
                   "T_R_median": median(tr) if tr else None,
                   "asr_radius2": n_found / n_att if n_att else None, "violations": viol}
            rows.append(row)
            lines.append(
                f"{DS_LABEL[ds]:13s} {arm:4s} {len(tms):4d}/{3 * N_CLASSES[ds]:<4d} {f3(row['auroc']):>6s} "
                f"{f3(row['auroc_subset']):>6s} "
                f"{f3(row['cauc_8']):>6s} {f3(row['cauc_16']):>6s} {f3(row['cauc_36']):>6s} "
                f"{f3(row['cauc_72']):>6s} {f3(row['area']):>6s} | {n_runs_att:4d}/{3 * N_CLASSES[ds]:<4d} "
                f"{f3(row['clean_acc_attacked']):>6s} {f3(row['rcert_median']):>7s} "
                f"{f3(row['rcert_median_correct']):>9s} {f3(row['rcert_median_wrong0']):>9s} "
                f"{f3(row['T_R_median'], 2):>5s} {f3(row['asr_radius2']):>6s} {viol:5d}")
    dest = root / "table"
    dest.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (dest / "BINARY_CLASSIFIER_TABLE.txt").write_text(text, encoding="utf-8")
    with (dest / "binary_classifier_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(text)
    print(f"written to {short(dest)}: BINARY_CLASSIFIER_TABLE.txt binary_classifier_table.csv")


def plan(args) -> None:
    units = all_units(args.smoke)
    root = root_of(args.out_root, args.smoke)
    te = [u for u in units if u[0] == "te"]
    print(f"{len(te)} runs ({', '.join(ARMS)}; {', '.join(DATASETS)}), {len(units)} units of work; "
          f"{sum(is_done(root, u) for u in units)} already complete | {short(root)}")


def selftest(args) -> None:
    import torch
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    import binary_classifier as lm
    lm.numpy2_compat()
    sys.exit(1 if lm.self_test() else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True,
                    choices=("selftest", "plan", "status", "table", "pending", "work", "cell", "retry-failed"))
    ap.add_argument("--out-root", type=Path, default=Path(os.environ.get("LIPM_OUT", str(DEFAULT_OUT))))
    ap.add_argument("--data-root", type=Path,
                    default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")))
    ap.add_argument("--margin", type=float, default=float(os.environ.get("LIPM_MARGIN", repr(72.0 / 255.0))))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=23.0)
    ap.add_argument("--smoke", action="store_true", help="tiny rehearsal in <out-root>/smoke; not a result")
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--arm", choices=ALL_ARMS)
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--cls", type=int)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    a.out_root = a.out_root.expanduser()
    if not (0 <= a.shard < max(1, a.nshards)):
        ap.error("--shard must be in [0, nshards)")
    if a.phase == "cell":
        if None in (a.stage, a.arm, a.dataset, a.cls, a.seed):
            ap.error("--phase cell needs --stage --arm --dataset --cls --seed")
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
    elif a.phase == "retry-failed":
        retry_failed(a)
    else:
        selftest(a)


if __name__ == "__main__":
    main()
