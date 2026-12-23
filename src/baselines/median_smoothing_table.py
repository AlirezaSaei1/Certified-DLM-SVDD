#!/usr/bin/env python3
"""
median_smoothing_table.py: median-smoothing row of the baseline comparison,
from the output files of exp_median_smoothing.py or
exp_median_smoothing_cifar100.py.  Read-only.

    AUROC    mean "test_auroc"        (smoothed point-median AUROC, full test set)
    cAUC72   mean "cauc_72"           (probabilistic certified AUROC at 72/255)
    Area     mean "cauc_area_0_72"    (anchored at the certified cAUC at 0),
             and "cauc_area_0_72_pointanchor" for reference
    R~cert   mean over runs of the per-run median radius ("radius_median_pooled"),
             the value that `exp_median_smoothing.py --phase report` prints;
             the median over runs and, if attacks were run, the median over the
             attacked inputs are printed for reference
    base     mean "base_test_auroc"   (the unsmoothed ResNet-50 detector)

With --dlm-base, DLM-SVDD (BRO) is summarized on exactly the same (class, seed)
runs and compared with two-sided Wilcoxon tests, which matters when smoothing
covers only a subset of the CIFAR-100 classes.

Usage (from src/)
-----------------
    python3 baselines/median_smoothing_table.py --root runs/smoothing --dataset cifar10
    python3 baselines/median_smoothing_table.py --root runs/smoothing_cifar100 --dataset cifar100 \
        --dlm-base runs/c100/dlm_bro_radius
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def fnum(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def sig_tag(s: float) -> str:
    return f"{float(s):g}"


def mstat(rows, key, fn=mean):
    v = [x for x in (fnum(r.get(key)) for r in rows) if x is not None]
    return fn(v) if v else None


def wilcoxon_p(a, b):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    if len(a) < 6 or all(abs(x - y) < 1e-15 for x, y in zip(a, b)):
        return None
    return float(wilcoxon(a, b, alternative="two-sided").pvalue)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--dataset", required=True, choices=("fashionmnist", "cifar10", "cifar100"))
    ap.add_argument("--sigma", type=float, default=0.12)
    ap.add_argument("--dlm-base", type=Path, default=None,
                    help="folder holding runs/<dataset>/radius_integral_b0.5/ of the DLM-SVDD runs")
    a = ap.parse_args()
    root = a.root.expanduser()
    sdir = root / "sigmas" / f"sigma_{sig_tag(a.sigma)}"
    runs = {}
    for p in sorted((sdir / "eval" / a.dataset).glob("c*_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        runs[(int(d["class"]), int(d["seed"]))] = d
    if not runs:
        raise SystemExit(f"no eval files under {sdir / 'eval' / a.dataset}")
    trows = []
    for p in sorted((sdir / "tightness" / a.dataset).glob("c*_s*/samples.csv")):
        with p.open(newline="", encoding="utf-8") as fh:
            trows.extend(csv.DictReader(fh))
    rows = list(runs.values())
    f = lambda v, d=3: "--" if v is None else f"{v:.{d}f}"
    classes = sorted({c for c, _ in runs})
    print(f"Median smoothing (ResNet-50, post-hoc), sigma={sig_tag(a.sigma)}, {a.dataset}: "
          f"{len(rows)} runs, {len(classes)} classes")
    print(f"  AUROC (smoothed)        {f(mstat(rows, 'test_auroc'))}")
    print(f"  base AUROC (unsmoothed) {f(mstat(rows, 'base_test_auroc'))}")
    print(f"  cAUC72                  {f(mstat(rows, 'cauc_72'))}")
    print(f"  Area (anchored cAUC@0)  {f(mstat(rows, 'cauc_area_0_72'))}")
    print(f"  Area (point-anchored)   {f(mstat(rows, 'cauc_area_0_72_pointanchor'))}")
    print(f"  R~cert, mean of per-run medians    {f(mstat(rows, 'radius_median_pooled'))}")
    print(f"  R~cert, median of per-run medians  {f(mstat(rows, 'radius_median_pooled', median))}")
    rc = [x for x in (fnum(t.get('R_cert_final')) for t in trows) if x is not None]
    print(f"  R~cert, median over tightness samples  {f(median(rc)) if rc else '-- (no tightness)'}"
          f"{'' if not rc else f' (n={len(rc)})'}")
    print(f"  runs at the MC radius ceiling (mean frac)  {f(mstat(rows, 'frac_at_r_max'))}")
    viol = sum(str(t.get('certificate_violation', '')).lower() in ('true', '1') for t in trows)
    if trows:
        print(f"  tightness violations: {viol} of {len(trows)} (probabilistic certificate; "
              f"nominal failure rate alpha_radius+alpha_confirm)")

    if a.dlm_base:
        base = a.dlm_base.expanduser() / "runs" / a.dataset / "radius_integral_b0.5"
        dlm = {}
        for k in runs:
            p = base / f"c{k[0]}_s{k[1]}" / "test_metrics.json"
            if p.exists():
                dlm[k] = json.loads(p.read_text(encoding="utf-8"))
        keys = sorted(set(runs) & set(dlm))
        print(f"\nDLM-SVDD (BRO) on the same {len(keys)} runs ({base}):")
        if len(keys) < len(runs):
            print(f"  WARNING: {len(runs) - len(keys)} smoothing runs have no DLM-SVDD counterpart")
        for key, label in (("test_auroc", "AUROC"), ("cauc_72", "cAUC72"), ("cauc_area_0_72", "Area")):
            d = [fnum(dlm[k].get(key)) for k in keys]
            s = [fnum(runs[k].get(key)) for k in keys]
            pr = [(x, y) for x, y in zip(d, s) if x is not None and y is not None]
            if not pr:
                continue
            xs, ys = zip(*pr)
            p = wilcoxon_p(list(xs), list(ys))
            print(f"  {label:7s} DLM {mean(xs):.3f}  smoothing {mean(ys):.3f}  diff {mean(xs) - mean(ys):+.3f}  "
                  f"DLM wins {sum(x > y for x, y in pr)}/{len(pr)}  p {('--' if p is None else f'{p:.2g}')}")
        print("  (Area of DLM-SVDD is anchored at its clean AUROC, smoothing's at certified cAUC@0, "
              "as in the paper.)")


if __name__ == "__main__":
    main()
