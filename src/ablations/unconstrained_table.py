#!/usr/bin/env python3
"""
unconstrained_table.py: table of exp_unconstrained.py (read-only): clean
AUROC, AUROC under attack and certified AUROC for the plain (unconstrained),
BRO, LOT and ResNet-50 DLM-SVDD detectors.

  Clean      AUROC on the attacked test subset (same inputs as the attacks)
  @8..@72    AUROC under the l2 attack at 8, 16, 36, 72 /255
  cAUC72     certified AUROC at 72/255 (plain uses its global bound; ResNet-50
             has no deterministic certificate); the certified AUROC at all four
             budgets is printed below each block
  viol       attacked scores outside their certified interval (must be 0)

CIFAR-100: the ResNet-50 detectors exist only for the classes of the smoothing
run (every fifth class), so the CIFAR-100 block is reported on the runs common
to all families; the small-network families are also reported on all 300 runs.

Paired tests: two-sided Wilcoxon over matched class-seed runs, BRO against
every other family, Holm within dataset and metric.

Usage (from src/)
-----------------
    python3 ablations/unconstrained_table.py --root runs/unconstrained
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, median

DATASETS = ("cifar10", "cifar100", "fashionmnist")
DS_LABEL = {"fashionmnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
FAMILIES = ("plain", "resnet50", "bro", "lot")
F_LABEL = {"plain": "Same architecture, unconstrained", "resnet50": "ResNet-50, unconstrained",
           "bro": "BRO (certified)", "lot": "LOT (certified)"}
EPS = (8, 16, 36, 72)


def fnum(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def wilcoxon_p(a, b):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    if len(a) < 6 or all(abs(x - y) < 1e-15 for x, y in zip(a, b)):
        return None
    return float(wilcoxon(a, b, alternative="two-sided").pvalue)


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    adj, run, m = [None] * len(ps), 0.0, len(order)
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def load(root: Path):
    data = {}
    for fam in FAMILIES:
        for ds in DATASETS:
            d = {}
            for p in sorted((root / "attack" / fam / ds).glob("c*_s*.json")):
                r = json.loads(p.read_text())
                d[(int(r["class"]), int(r["seed"]))] = r
            data[(fam, ds)] = d
    return data


def summarise(rows):
    rows = list(rows)
    e = {"n": len(rows)}
    if not rows:
        return e
    e["params"] = median([r["n_params"] for r in rows])
    e["clean"] = mean(r["clean_auc_subset"] for r in rows)
    for k in EPS:
        e[f"att{k}"] = mean(r[f"attacked_auc_{k}"] for r in rows)
        if f"cauc_{k}" in rows[0]:
            e[f"cauc{k}"] = mean(r[f"cauc_{k}"] for r in rows)
    e["viol"] = sum(int(r.get(f"interval_violations_{k}", 0)) for r in rows for k in EPS)
    e["max_norm_over_eps"] = max(r[f"attack_valid_{k}"]["max_norm_over_eps"] for r in rows for k in EPS)
    e["domain_ok"] = all(r[f"attack_valid_{k}"]["domain_ok"] for r in rows for k in EPS)
    if "L_pre" in rows[0]:
        e["L_pre_median"] = median(r["L_pre"] for r in rows)
    if "clean_score_consistency" in rows[0]:
        e["score_consistency_max"] = max(r["clean_score_consistency"] for r in rows)
    return e


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path,
                    default=Path(os.environ.get("UNCONSTRAINED_OUT", str(Path("runs") / "unconstrained"))))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    root = a.root.expanduser().resolve()
    out = (a.out or root / "table").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    data = load(root)

    f = lambda v, d=3: "--" if v is None else f"{v:.{d}f}"
    L, rows_csv, tests = [], [], []
    for ds in DATASETS:
        present = [fam for fam in FAMILIES if data[(fam, ds)]]
        if not present:
            continue
        common = set.intersection(*(set(data[(fam, ds)]) for fam in present))
        blocks = [("common runs", common)]
        if ds == "cifar100":
            blocks.append(("all runs", None))
        for label, keys in blocks:
            L.append(f"\n{DS_LABEL[ds]} -- {label}")
            L.append(f"{'family':34s}{'n':>5s}{'params':>10s}{'clean':>8s}" +
                     "".join(f"{'@' + str(k):>8s}" for k in EPS) + f"{'cAUC72':>8s}{'viol':>6s}{'L_pre':>12s}")
            certified = []
            for fam in present:
                rr = [r for k, r in data[(fam, ds)].items() if keys is None or k in keys]
                if keys is None and fam == "resnet50":
                    continue
                e = summarise(rr)
                rows_csv.append({"dataset": ds, "block": label, "family": fam, **e})
                L.append(f"{F_LABEL[fam]:34s}{e['n']:>5d}{e['params']:>10.0f}{f(e['clean']):>8s}" +
                         "".join(f"{f(e[f'att{k}']):>8s}" for k in EPS) +
                         f"{f(e.get('cauc72')):>8s}{e['viol']:>6d}" +
                         f"{('%.3g' % e['L_pre_median']) if 'L_pre_median' in e else '--':>12s}")
                if "cauc8" in e:
                    certified.append(f"  certified AUROC, {F_LABEL[fam]}, at 8, 16, 36, 72: "
                                     + ", ".join(f(e.get(f"cauc{k}")) for k in EPS))
                if e["max_norm_over_eps"] > 1 + 1e-5 or not e["domain_ok"]:
                    L.append(f"  WARNING: attack validity {fam}: max norm/eps {e['max_norm_over_eps']:.6f}, "
                             f"domain ok {e['domain_ok']}")
            L += certified
            # paired tests on the common runs: BRO vs each other family
            if label == "common runs" and "bro" in present:
                for metric in ["clean"] + [f"att{k}" for k in EPS]:
                    block = []
                    for fam in present:
                        if fam == "bro":
                            continue
                        key = "clean_auc_subset" if metric == "clean" else f"attacked_auc_{metric[3:]}"
                        ks = sorted(common)
                        xa = [data[("bro", ds)][k][key] for k in ks]
                        xb = [data[(fam, ds)][k][key] for k in ks]
                        block.append({"dataset": ds, "metric": metric, "family": fam, "n": len(ks),
                                      "bro_minus_other": mean(x - y for x, y in zip(xa, xb)),
                                      "bro_wins": sum(x > y for x, y in zip(xa, xb)),
                                      "p": wilcoxon_p(xa, xb)})
                    for t, p in zip(block, holm([t["p"] for t in block])):
                        t["p_holm"] = p
                    tests += block

    if tests:
        L.append("\nBRO minus other family on the common runs (two-sided Wilcoxon, Holm within dataset x metric):")
        for t in tests:
            s = "" if t["p_holm"] is None else ("  sig" if t["p_holm"] < 0.05 else "  n.s.")
            L.append(f"  {DS_LABEL[t['dataset']]:14s}{t['metric']:7s} vs {t['family']:9s} diff "
                     f"{t['bro_minus_other']:+.3f}  BRO wins {t['bro_wins']}/{t['n']}  "
                     f"p_holm {f(t['p_holm'], 4)}{s}")
    total_viol = sum(r.get("viol", 0) for r in rows_csv)
    L.append(f"\ncertified-interval violations across all certified runs: {total_viol}"
             + ("  <-- INVESTIGATE" if total_viol else " (none)"))
    text = "\n".join(L)
    (out / "TABLE.txt").write_text(text + "\n")
    for name, rows in (("summary.csv", rows_csv), ("paired_tests.csv", tests)):
        if rows:
            keys = sorted({k for r in rows for k in r})
            with (out / name).open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)

    print(text)
    print(f"\nwritten: {out}/TABLE.txt, summary.csv, paired_tests.csv")


if __name__ == "__main__":
    main()
