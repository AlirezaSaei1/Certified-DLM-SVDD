#!/usr/bin/env python3
"""
operating_point_metrics.py: metrics at fixed operating points (Table 9),
computed from files that already exist.  Nothing is trained and no model is loaded.

Inputs
  <study>/verified.json                      reference units and the folders of their runs
  <study>/reference/<unit>/<ds>/c*_s*/unseen_eval.npz, unseen_eval.json
        per-input score f and certified intervals [lo, hi] on the FULL test set
        and the deployed threshold tau, for the models of the main experiments
        (DLM-SVDD, OCSDF, OCSDF with labels); written by the reference tasks of
        exp_heldout.py, <study> is its --out-root
  <binary>/arms/bro/runs/<ds>/lipmargin/c*_s*/unseen_eval.npz, unseen_eval.json
        the same files for the certified binary classifier; written by
        exp_binary_classifier.py, <binary> is its <out-root>/paper
  .../tightness/<ds>/<method>/c*_s*/samples.csv
        the attack protocol (50 normal + 50 anomalous test inputs per run)
  .../runs/<ds>/<method>/c*_s*/test_metrics.json
        only for the cross-check of the certified recall

Decision rule: normal iff f <= tau.  At a budget eps a normal input is
certified accepted iff hi <= tau and an anomaly is certified flagged iff
lo > tau.

Tables written to <out>/OPERATING_POINT.txt (and CSV files):

  1. Certified-correct rates at the deployed threshold, by direction
     (clean and at 8, 16, 36, 72/255), full test set.
  2. Certified TPR at a fixed clean FPR of 1 % and 5 %: with n test normals
     and m = floor(0.01 n) (or 0.05 n), the threshold t is the (m + 1)-th
     largest clean normal score, so the clean FPR is m / n.  Certified TPR =
     share of anomalies with lo > t; worst-case FPR bound = share of normals
     with hi > t.  CIFAR-100 has 100 test normals per class, so its 1 % point
     rests on a single normal input; the 5 % point is the more stable one.
  3. Attack success: share of decisions changed within l2 radius 2, and at each
     budget the bracket  certified robust accuracy <= true <= empirical robust
     accuracy (decision correct and no attack found within the budget).
  4. Median certified radius: all inputs with a finite radius, correct
     decisions only, and with a wrong decision counted as 0.
  5. The numbers of 3 and 4 restricted to the runs that were attacked for every method
     (on CIFAR-100 exp_cifar100.py attacks every fifth class).

Usage (from src/)
-----------------
    python3 heldout/operating_point_metrics.py --study runs/heldout \
        --binary runs/binary_classifier/paper --out runs/operating_point
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))
import heldout_common as uc  # noqa: E402

VERSION = "1.1-operating-point"
EPS = (8, 16, 36, 72)
FPR_LEVELS = (0.01, 0.05)
DATASETS = ("fashionmnist", "cifar10", "cifar100")
DS_LABEL = {"fashionmnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
METHODS = ("ref_dlm", "ref_ocsdfpure", "ref_ocsdflab", "ref_binary")
LABEL = {"ref_dlm": "DLM-SVDD (ours)", "ref_ocsdfpure": "OCSDF", "ref_ocsdflab": "OCSDF with labels",
         "ref_binary": "Binary classifier"}
RUN_METRICS = ("test_auroc", "cauc_72", "cauc_area_0_72")


def short(p) -> str:
    """Path for printing, without the home directory."""
    s, h = str(p), str(Path.home())
    return "~" + s[len(h):] if s.startswith(h) else s


def fnum(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0", "yes")


def fpr_threshold(s_normal: np.ndarray, q: float) -> float:
    """Largest-FPR threshold not exceeding q: with m = floor(q * n) allowed
    false alarms, t is the (m + 1)-th largest clean normal score, so that the
    share of normals with score > t is m / n (<= q; exactly q without ties)."""
    a = np.sort(np.asarray(s_normal, dtype=np.float64))[::-1]
    m = int(math.floor(q * len(a) + 1e-9))
    return float(a[min(m, len(a) - 1)])


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover(study: Path, binary: Optional[Path]) -> List[dict]:
    v = json.loads((study / "verified.json").read_text(encoding="utf-8"))
    smoke = bool(v.get("smoke"))
    seeds = [0] if smoke else list(uc.SEEDS)
    jobs = []
    for ref, cfg in v.get("references", {}).items():
        if "error" in cfg:
            print(f"reference {ref} not available in the study: {cfg['error']}")
            continue
        method = ("ref_dlm" if ref.startswith("ref_dlm") else
                  "ref_ocsdflab" if ref.startswith("ref_ocsdflab") else "ref_ocsdfpure")
        proot = Path(cfg["paper_root"])
        for ds in cfg["datasets"]:
            for c in range(2 if smoke else uc.N_CLASSES[ds]):
                for s in seeds:
                    jobs.append({
                        "dataset": ds, "method": method, "class": c, "seed": s,
                        "eval": str(uc.ref_dir(study, ref, ds, c, s)),
                        "run": str(uc.run_dir(cfg["kind"], proot, cfg.get("arm"), ds, c, s)),
                        "tight": str(uc.tight_dir(cfg["kind"], proot, cfg.get("arm"), ds, c, s))})
    lip = (binary / "arms" / "bro") if binary is not None else None
    if lip is not None and (lip / "runs").is_dir():
        for ds in DATASETS:
            for c in range(1 if smoke else uc.N_CLASSES[ds]):
                for s in seeds:
                    r = lip / "runs" / ds / "lipmargin" / f"c{c}_s{s}"
                    jobs.append({"dataset": ds, "method": "ref_binary", "class": c, "seed": s,
                                 "eval": str(r), "run": str(r),
                                 "tight": str(lip / "tightness" / ds / "lipmargin" / f"c{c}_s{s}")})
    elif binary is not None:
        print(f"binary classifier runs not found under {short(binary)}: its rows are left out")
    return jobs


# ---------------------------------------------------------------------------
# Per-run computation
# ---------------------------------------------------------------------------

def read_samples(sp: Path) -> List[dict]:
    with sp.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_metrics(job: dict) -> dict:
    out = {"job": job, "missing_eval": False, "missing_tight": False, "op": None, "atk": None,
           "check": None, "correct_source": None, "tm": None}
    tmj = Path(job["run"]) / "test_metrics.json"
    if tmj.exists():
        t_ = json.loads(tmj.read_text(encoding="utf-8"))
        if all(fnum(t_.get(k)) is not None for k in RUN_METRICS):
            out["tm"] = {k: float(t_[k]) for k in RUN_METRICS}
    d = Path(job["eval"])
    npz, jp = d / uc.EVAL_NPZ, d / uc.EVAL_JSON
    f = lo = hi = y = tau = None
    if npz.exists() and jp.exists():
        meta = json.loads(jp.read_text(encoding="utf-8"))
        with np.load(npz, allow_pickle=False) as z:
            blob = {k: z[k] for k in z.files}
        f, lo, hi, eps = uc.intervals(blob)
        if [int(round(e * 255)) for e in eps] != list(EPS):
            raise RuntimeError(f"{short(npz)}: unexpected budgets {eps}")
        y = np.asarray(blob["y"]).astype(np.int64)
        tau = fnum(meta.get("tau"))
    else:
        out["missing_eval"] = True

    sp = Path(job["tight"]) / "samples.csv"
    rows = read_samples(sp) if sp.exists() else None
    if rows is None or not rows:
        out["missing_tight"] = True
        rows = None
    if tau is None and rows:
        tau = fnum(rows[0].get("tau"))
    if f is not None and tau is None:
        raise RuntimeError(f"{short(jp)}: no deployed threshold (tau) found")

    # ---- tables 1 and 2: operating point, full test set ---------------------
    if f is not None:
        N, A = y == 1, y == -1
        sN, sA = f[N], f[A]
        op = {"n_normal": int(N.sum()), "n_anomaly": int(A.sum()), "tau": tau,
              "normal_recall_0": float((sN <= tau).mean()), "anomaly_recall_0": float((sA > tau).mean())}
        for j, e in enumerate(EPS):
            op[f"normal_recall_{e}"] = float((hi[j][N] <= tau).mean())
            op[f"anomaly_recall_{e}"] = float((lo[j][A] > tau).mean())
        for q in FPR_LEVELS:
            k = int(round(q * 100))
            t = fpr_threshold(sN, q)
            op[f"fpr{k}_fpr_0"] = float((sN > t).mean())
            op[f"fpr{k}_tpr_0"] = float((sA > t).mean())
            for j, e in enumerate(EPS):
                op[f"fpr{k}_tpr_{e}"] = float((lo[j][A] > t).mean())
                op[f"fpr{k}_fpr_{e}"] = float((hi[j][N] > t).mean())
        out["op"] = op

        # Cross-check with the evaluation stored with the run (its balanced test subset).
        tmp = Path(job["run"]) / "test_metrics.json"
        if tmp.exists() and "test_cert_per_side" in blob:
            tm = json.loads(tmp.read_text(encoding="utf-8"))
            sub = uc.balanced_subset_indices(y, int(blob["test_cert_per_side"]),
                                             uc.paper_subset_seed(job["class"], job["seed"]))
            ys = y[sub]
            diffs = []
            for j, e in enumerate(EPS):
                for key, val in ((f"normal_cert_recall_{e}", float((hi[j][sub][ys == 1] <= tau).mean())),
                                 (f"anomaly_cert_recall_{e}", float((lo[j][sub][ys == -1] > tau).mean()))):
                    if fnum(tm.get(key)) is not None:
                        diffs.append(abs(val - float(tm[key])))
            out["check"] = max(diffs) if diffs else None

    # ---- tables 3 and 4: attacked inputs ------------------------------------
    if rows is not None:
        yy = np.array([int(float(r["y_pm1"])) for r in rows], dtype=np.int64)
        rc_raw = [fnum(r.get("R_cert_final")) for r in rows]
        defined = np.array([x is not None for x in rc_raw])
        rc = np.array([x if x is not None else 0.0 for x in rc_raw], dtype=np.float64)
        found = np.array([is_true(r.get("flip_found_combined")) for r in rows])
        rf_raw = [fnum(r.get("R_flip_combined")) for r in rows]
        rf = np.array([x if (x is not None and fd) else np.inf for x, fd in zip(rf_raw, found)])
        if "clean_correct" in rows[0] and rows[0]["clean_correct"] not in ("", None):
            correct = np.array([is_true(r["clean_correct"]) for r in rows])
            out["correct_source"] = "samples.csv:clean_correct"
        elif "clean_decision" in rows[0] and rows[0]["clean_decision"] not in ("", None):
            correct = np.array([(str(r["clean_decision"]).strip().lower() == "normal") == (yv == 1)
                                for r, yv in zip(rows, yy)])
            out["correct_source"] = "samples.csv:clean_decision"
        elif f is not None:
            ti = np.array([int(r["test_index"]) for r in rows])
            correct = (f[ti] <= tau) == (yy == 1)
            out["correct_source"] = "unseen_eval.npz and tau"
        else:
            raise RuntimeError(f"{short(sp)}: cannot determine the clean decision")
        tix = np.array([int(float(r["test_index"])) if r.get("test_index") not in ("", None) else -1
                        for r in rows], dtype=np.int64)
        out["atk"] = {"ti": tix, "cls": np.full(len(rows), job["class"], dtype=np.int64),
                      "seed": np.full(len(rows), job["seed"], dtype=np.int64),
                      "y": yy, "rc": rc, "defined": defined, "found": found, "rf": rf,
                      "correct": correct,
                      "violation": np.array([is_true(r.get("certificate_violation")) for r in rows])}
    return out


def _safe(job):
    try:
        return run_metrics(job)
    except Exception as exc:                            # reported, never silently dropped
        return {"job": job, "error": repr(exc), "missing_eval": True, "missing_tight": True,
                "op": None, "atk": None, "check": None, "correct_source": None, "tm": None}


# ---------------------------------------------------------------------------
# Aggregation and printing
# ---------------------------------------------------------------------------

def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "   --"
    if isinstance(x, float) and math.isinf(x):
        return "  inf"
    return f"{x:.{nd}f}"


def med(a: np.ndarray) -> float:
    return float(np.median(a)) if len(a) else float("nan")


def attack_summary(parts: List[dict]) -> Dict[str, dict]:
    """Pooled over all attacked inputs of a dataset x method, by side."""
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    res = {}
    for side, m in (("all", np.ones(len(cat["y"]), bool)), ("normal", cat["y"] == 1),
                    ("anomaly", cat["y"] == -1)):
        rc, found, rf, cor = cat["rc"][m], cat["found"][m], cat["rf"][m], cat["correct"][m]
        dfn = cat["defined"][m]
        r = {"n": int(m.sum()), "clean_acc": float(cor.mean()),
             "asr_r2": float(found.mean()),
             "asr_r2_correct": float(found[cor].mean()) if cor.any() else float("nan"),
             "violations": int(cat["violation"][m].sum()),
             "share_inf": float(np.isinf(rc).mean()), "share_undefined": float((~dfn).mean()),
             "rcert_all": med(rc[dfn & np.isfinite(rc)]),
             "rcert_correct": med(rc[dfn & np.isfinite(rc) & cor]),
             "rcert_wrong": med(rc[dfn & np.isfinite(rc) & ~cor]),
             "rcert_wrong0": med(np.where(cor, rc, 0.0))}
        for e in EPS:
            eps = e / 255.0
            flipped = found & (rf <= eps)
            r[f"cert_rob_{e}"] = float((rc >= eps).mean())
            r[f"emp_rob_{e}"] = float((~flipped).mean())
            r[f"cert_acc_{e}"] = float((cor & (rc >= eps)).mean())
            r[f"emp_acc_{e}"] = float((cor & ~flipped).mean())
            r[f"asr_{e}"] = float(flipped.mean())
        res[side] = r
    return res


def common_run_tables(by) -> List[str]:
    """Output table 5: the attack-based numbers, restricted to the runs that were
    attacked for every method."""
    lines = ["", "5. Attack-based numbers on the runs that were attacked for every method"]
    printed = False
    for ds in DATASETS:
        sets = {m: {(r["job"]["class"], r["job"]["seed"]) for r in by.get((ds, m)) or [] if r.get("atk")}
                for m in METHODS}
        sets = {m: v for m, v in sets.items() if v}
        if len(sets) < 2:
            continue
        common = set.intersection(*sets.values())
        if all(v == common for v in sets.values()):
            continue
        printed = True
        lines += [f"   {DS_LABEL[ds]}: {len(common)} common runs "
                  f"({', '.join(f'{LABEL[m]} {len(v)}' for m, v in sets.items())}); "
                  f"classes {len({c for c, _ in common})}",
                  f"   {'method':20s} {'n':>6s} {'acc':>6s} {'ASR':>6s} | "
                  + " ".join(f"{'cert@' + str(e):>7s} {'emp@' + str(e):>7s}" for e in EPS)
                  + f" | {'R~all':>7s} {'correct':>7s} {'wrong->0':>8s}"]
        for m in sets:
            parts = [r["atk"] for r in by[(ds, m)]
                     if r.get("atk") and (r["job"]["class"], r["job"]["seed"]) in common]
            r = attack_summary(parts)["all"]
            lines.append(f"   {LABEL[m]:20s} {r['n']:6d} {fmt(r['clean_acc']):>6s} {fmt(r['asr_r2']):>6s} | "
                         + " ".join(f"{fmt(r[f'cert_acc_{e}']):>7s} {fmt(r[f'emp_acc_{e}']):>7s}" for e in EPS)
                         + f" | {fmt(r['rcert_all']):>7s} {fmt(r['rcert_correct']):>7s} "
                           f"{fmt(r['rcert_wrong0']):>8s}")
    if not printed:
        lines.append("   every method has attack results for the same runs; tables 3 and 4 already are this comparison")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", type=Path, default=Path("runs") / "heldout",
                    help="--out-root of exp_heldout.py (its reference tasks must have run)")
    ap.add_argument("--binary", type=Path, default=Path("runs") / "binary_classifier" / "paper",
                    help="<out-root>/paper of exp_binary_classifier.py")
    ap.add_argument("--out", type=Path, default=Path("runs") / "operating_point")
    ap.add_argument("--jobs", type=int, default=1, help="processes (1 is fine; minutes in total)")
    a = ap.parse_args()
    study = a.study.expanduser()
    binary = a.binary.expanduser()
    dest = a.out.expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    jobs = discover(study, binary)
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(_safe, jobs, chunksize=8))
    else:
        res = [_safe(j) for j in jobs]

    by = defaultdict(list)
    for r in res:
        by[(r["job"]["dataset"], r["job"]["method"])].append(r)

    L = [f"Operating-point metrics ({VERSION}) | {short(study)} | {short(binary)}",
         "All rates are means over class-seed runs.  Decision rule: normal iff f <= tau.", ""]
    L.append("completeness (runs with intervals / with attack results / expected):")
    errors = []
    for ds in DATASETS:
        for m in METHODS:
            rr = by.get((ds, m))
            if not rr:
                continue
            ne = sum(not r["missing_eval"] for r in rr)
            nt = sum(not r["missing_tight"] for r in rr)
            state = "COMPLETE" if ne == len(rr) and nt == len(rr) else "INCOMPLETE"
            L.append(f"  {ds:13s} {LABEL[m]:20s} {ne:4d} / {nt:4d} / {len(rr):4d}   {state}")
            errors += [r for r in rr if r.get("error")]
    chk = [r["check"] for r in res if r.get("check") is not None]
    L.append(f"  cross-check of the certified recall with test_metrics.json (test subset): "
             + (f"{len(chk)} runs, worst difference {max(chk):.2e}" if chk else "no test_metrics.json found"))
    src = sorted({r["correct_source"] for r in res if r.get("correct_source")})
    L.append(f"  clean decision of the attacked inputs taken from: {', '.join(src) if src else '--'}")
    for r in errors[:20]:
        L.append(f"  ERROR {r['job']['dataset']} {r['job']['method']} c{r['job']['class']} "
                 f"s{r['job']['seed']}: {r['error']}")
    if len(errors) > 20:
        L.append(f"  ... and {len(errors) - 20} more errors")

    op_rows, atk_rows = [], []

    # ---- table 1 ----------------------------------------------------------
    L += ["", "1. Certified-correct rates at the deployed threshold (full test set)",
          "   normals certified accepted (hi <= tau) | anomalies certified flagged (lo > tau)",
          f"   {'dataset':13s} {'method':20s} {'runs':>4s} | " + " ".join(f"{'N@' + str(e):>6s}" for e in (0,) + EPS)
          + " | " + " ".join(f"{'A@' + str(e):>6s}" for e in (0,) + EPS)]
    for ds in DATASETS:
        for m in METHODS:
            ops = [r["op"] for r in by.get((ds, m), []) if r["op"]]
            if not ops:
                continue
            row = {"dataset": ds, "method": m, "runs": len(ops)}
            for e in (0,) + EPS:
                row[f"normal_recall_{e}"] = mean([o[f"normal_recall_{e}"] for o in ops])
                row[f"anomaly_recall_{e}"] = mean([o[f"anomaly_recall_{e}"] for o in ops])
            for q in FPR_LEVELS:
                k = int(round(q * 100))
                for e in (0,) + EPS:
                    row[f"fpr{k}_tpr_{e}"] = mean([o[f"fpr{k}_tpr_{e}"] for o in ops])
                    row[f"fpr{k}_fpr_{e}"] = mean([o[f"fpr{k}_fpr_{e}"] for o in ops])
            op_rows.append(row)
            L.append(f"   {DS_LABEL[ds]:13s} {LABEL[m]:20s} {len(ops):4d} | "
                     + " ".join(f"{fmt(row[f'normal_recall_{e}']):>6s}" for e in (0,) + EPS) + " | "
                     + " ".join(f"{fmt(row[f'anomaly_recall_{e}']):>6s}" for e in (0,) + EPS))

    # ---- table 2 ----------------------------------------------------------
    for q in FPR_LEVELS:
        k = int(round(q * 100))
        L += ["", f"2. Fixed clean FPR of {k} % (threshold set on the clean scores of the test normals)",
              "   certified TPR (anomalies with lo > t) | worst-case FPR bound (normals with hi > t)",
              f"   {'dataset':13s} {'method':20s} {'runs':>4s} | "
              + " ".join(f"{'TPR@' + str(e):>6s}" for e in (0,) + EPS) + " | "
              + " ".join(f"{'FPR@' + str(e):>6s}" for e in (0,) + EPS)]
        for row in op_rows:
            L.append(f"   {DS_LABEL[row['dataset']]:13s} {LABEL[row['method']]:20s} {row['runs']:4d} | "
                     + " ".join(f"{fmt(row[f'fpr{k}_tpr_{e}']):>6s}" for e in (0,) + EPS) + " | "
                     + " ".join(f"{fmt(row[f'fpr{k}_fpr_{e}']):>6s}" for e in (0,) + EPS))

    # ---- tables 3 and 4 -----------------------------------------------------
    summ = {}
    for ds in DATASETS:
        for m in METHODS:
            parts = [r["atk"] for r in by.get((ds, m), []) if r["atk"]]
            if parts:
                summ[(ds, m)] = attack_summary(parts)
                for side, r in summ[(ds, m)].items():
                    atk_rows.append({"dataset": ds, "method": m, "side": side, "runs": len(parts), **r})
    L += ["", "3. Attacks (perturbations capped at l2 norm 2)",
          "   ASR = share of decisions changed within radius 2 (all attacked inputs, then normal / anomalous)",
          "   at each budget: certified robust accuracy <= true value <= empirical robust accuracy",
          f"   {'dataset':13s} {'method':20s} {'n':>6s} {'acc':>6s} {'ASR':>6s} {'ASR_N':>6s} {'ASR_A':>6s} | "
          + " ".join(f"{'cert@' + str(e):>7s} {'emp@' + str(e):>7s}" for e in EPS) + f" | {'viol':>4s}"]
    for (ds, m), s in summ.items():
        r = s["all"]
        L.append(f"   {DS_LABEL[ds]:13s} {LABEL[m]:20s} {r['n']:6d} {fmt(r['clean_acc']):>6s} "
                 f"{fmt(r['asr_r2']):>6s} {fmt(s['normal']['asr_r2']):>6s} {fmt(s['anomaly']['asr_r2']):>6s} | "
                 + " ".join(f"{fmt(r[f'cert_acc_{e}']):>7s} {fmt(r[f'emp_acc_{e}']):>7s}" for e in EPS)
                 + f" | {r['violations']:4d}")
    L += ["", "   by direction: certified / empirical robust accuracy on normals (false alarm) and anomalies (evasion)",
          f"   {'dataset':13s} {'method':20s} {'side':8s} {'acc':>6s} | "
          + " ".join(f"{'cert@' + str(e):>7s} {'emp@' + str(e):>7s}" for e in EPS)]
    for (ds, m), s in summ.items():
        for side in ("normal", "anomaly"):
            r = s[side]
            L.append(f"   {DS_LABEL[ds]:13s} {LABEL[m]:20s} {side:8s} {fmt(r['clean_acc']):>6s} | "
                     + " ".join(f"{fmt(r[f'cert_acc_{e}']):>7s} {fmt(r[f'emp_acc_{e}']):>7s}" for e in EPS))
    L += ["", "4. Median certified radius over the attacked inputs (pooled over runs)",
          "   all = finite radii, all inputs (the rule of the main tables); correct = correct decisions only;",
          "   wrong = wrong decisions only; wrong->0 = a wrong decision counts as radius 0",
          f"   {'dataset':13s} {'method':20s} {'acc':>6s} {'all':>7s} {'correct':>7s} {'wrong':>7s} "
          f"{'wrong->0':>8s} {'inf':>6s} {'undef':>6s}"]
    for (ds, m), s in summ.items():
        r = s["all"]
        L.append(f"   {DS_LABEL[ds]:13s} {LABEL[m]:20s} {fmt(r['clean_acc']):>6s} {fmt(r['rcert_all']):>7s} "
                 f"{fmt(r['rcert_correct']):>7s} {fmt(r['rcert_wrong']):>7s} {fmt(r['rcert_wrong0']):>8s} "
                 f"{fmt(r['share_inf']):>6s} {fmt(r['share_undefined']):>6s}")

    try:
        L += common_run_tables(by)
    except Exception as exc:                            # one table must not hide the others
        L += ["", f"common_run_tables failed: {exc!r}"]
    L += ["", f"{time.time() - t0:.0f} s"]

    def write_csv(rows, path):
        if not rows:
            return
        keys = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write_csv(op_rows, dest / "operating_point.csv")
    write_csv(atk_rows, dest / "attacks_and_radius.csv")
    per_run = [{"dataset": r["job"]["dataset"], "method": r["job"]["method"], "class": r["job"]["class"],
                "seed": r["job"]["seed"], **r["op"]} for r in res if r["op"]]
    write_csv(per_run, dest / "operating_point_per_run.csv")
    text = "\n".join(L) + "\n"
    (dest / "OPERATING_POINT.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {short(dest)}: OPERATING_POINT.txt operating_point.csv "
          f"operating_point_per_run.csv attacks_and_radius.csv")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
