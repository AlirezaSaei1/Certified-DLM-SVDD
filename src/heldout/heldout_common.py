#!/usr/bin/env python3
"""
heldout_common.py: numpy-only pieces shared by the held-out anomaly class
experiment (exp_heldout.py, exp_heldout_binary.py) and by the scripts that
read its files:

  * the labeled-class rule (which anomaly classes are seen in training),
  * the directory layout of every run (the drivers assert these paths against
    the experiment scripts they call),
  * exact re-implementations of the metrics on stored per-input intervals
    (clean AUROC, strict AUC, strict pairwise certified AUROC, normalized
    trapezoid area 0..72/255),
  * evaluation groups (all / seen / unseen / near / far / test subset).

Design (Deep SAD scenario (i), Ruff et al., ICLR 2020, k_l = 1)
--------------------------------------------------------------
Fashion-MNIST, CIFAR-10: labeled anomalies come from ONE anomaly class k != c.
    All 9 choices of k are run for every normal class c and every seed, i.e.
    the full 90 (c, k) grid x 3 seeds = 270 runs per method and dataset.
CIFAR-100 (fine classes): labeled anomalies come from ONE superclass g that
    is not the normal class's own superclass (5 fine classes).  All 19 choices
    of g are run for every fine class and seed: 100 x 19 x 3 = 5700 runs.

Rounds.  The grid is organized in rounds so that every round has the shape of
the main experiments (all classes x 3 seeds) and every finished round is a
balanced design on its own:

    offset(r, s) = ((r - 1 + s) mod K) + 1,      K = 9 (FC) or 19 (CIFAR-100)
    FC        : k = (c + offset) mod 10
    CIFAR-100 : g = (coarse(c) + offset) mod 20

For fixed (c, s), r -> offset is a bijection onto 1..K, so the union over all
rounds is exactly the full grid with each (c, k, s) once.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

STUDY_VERSION = "1.0-unseen-anomaly"
SEEDS = (0, 1, 2)
FC_DATASETS = ("fashionmnist", "cifar10")
DATASETS = ("fashionmnist", "cifar10", "cifar100")
KIND_OF = {"fashionmnist": "fc", "cifar10": "fc", "cifar100": "c100"}
N_CLASSES = {"fashionmnist": 10, "cifar10": 10, "cifar100": 100}
N_ROUNDS = {"fc": 9, "c100": 19}
EPS_255 = (8, 16, 36, 72)

# Method folder names used by the original runners (asserted by the driver).
DLM_METHOD = "radius_integral_b0.5"
OCSDF_METHOD = "ocsdf_hkr"
EVAL_NPZ = "unseen_eval.npz"
EVAL_JSON = "unseen_eval.json"


# ---------------------------------------------------------------------------
# Labelled-class rule
# ---------------------------------------------------------------------------

def offset(kind: str, rnd: int, seed: int) -> int:
    K = N_ROUNDS[kind]
    if not (1 <= int(rnd) <= K):
        raise ValueError(f"round must be in 1..{K} for {kind}, got {rnd}")
    return ((int(rnd) - 1 + int(seed)) % K) + 1


def seen_set(dataset: str, normal: int, seed: int, rnd: int,
             coarse_of_fine: Optional[Sequence[int]] = None) -> dict:
    """Seen (labelled) anomaly classes for one run."""
    kind = KIND_OF[dataset]
    o = offset(kind, rnd, seed)
    if kind == "fc":
        k = (int(normal) + o) % 10
        return {"kind": kind, "round": int(rnd), "offset": o,
                "seen_fine": [int(k)], "seen_coarse": None, "normal_coarse": None}
    if coarse_of_fine is None:
        raise ValueError("CIFAR-100 needs the fine->coarse map")
    cm = np.asarray(coarse_of_fine, dtype=np.int64)
    g_n = int(cm[int(normal)])
    g = (g_n + o) % 20
    fine = sorted(int(f) for f in np.flatnonzero(cm == g))
    if len(fine) != 5 or g == g_n:
        raise RuntimeError(f"bad CIFAR-100 seen set: superclass {g}, fine {fine}")
    return {"kind": kind, "round": int(rnd), "offset": o, "seen_fine": fine,
            "seen_coarse": int(g), "normal_coarse": g_n}


def round_spec(kind: str, rnd: int) -> dict:
    """Bound into every protocol hash of a study round (separates rounds from
    each other and from the paper's cells)."""
    return {
        "study": STUDY_VERSION,
        "design": "class-held-out labelled anomalies (Deep SAD scenario (i), k_l=1)",
        "kind": kind,
        "round": int(rnd),
        "seen_rule": ("k=(c+((r-1+s)%9)+1)%10" if kind == "fc" else
                      "g=(coarse(c)+((r-1+s)%19)+1)%20; seen = the 5 fine classes of g"),
        "pool": "round(neg_to_pos_ratio * n_train_normal) labelled anomalies, drawn "
                "uniformly without replacement from the training images of the seen "
                "class(es) only, seeded by the run seed (paper sampler)",
        "validation": "paper split; anomalies restricted to the seen class(es)",
    }


def task_rounds(kind: str) -> List[int]:
    return list(range(1, N_ROUNDS[kind] + 1))


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def unit_family(kind: str, arm: Optional[str]) -> str:
    """'dlm' or 'ocsdf' for a verified unit config.  The kind is the label of
    the script that produced the runs: "v64" = exp_encoders.py (DLM-SVDD),
    "v65" = exp_ocsdf.py (OCSDF), anything else = a configuration of
    exp_cifar100.py, whose name starts with the method."""
    if kind == "v64":
        return "dlm"
    if kind == "v65":
        return "ocsdf"
    return "dlm" if str(arm).startswith("dlm") else "ocsdf"


def cell_base(kind: str, root: Path, arm: Optional[str]):
    """(directory holding runs/ and tightness/, method folder name)."""
    root = Path(root)
    if kind == "v64":
        return root / "backbones" / "bro", DLM_METHOD
    if kind == "v65":
        return root / "arms" / "bro", OCSDF_METHOD
    if str(arm).startswith("dlm"):
        return root / str(arm), DLM_METHOD
    return root / str(arm) / "arms" / "bro", OCSDF_METHOD


def run_dir(kind: str, root: Path, arm: Optional[str], dataset: str, c: int, s: int) -> Path:
    b, m = cell_base(kind, root, arm)
    return b / "runs" / dataset / m / f"c{int(c)}_s{int(s)}"


def tight_dir(kind: str, root: Path, arm: Optional[str], dataset: str, c: int, s: int) -> Path:
    b, m = cell_base(kind, root, arm)
    return b / "tightness" / dataset / m / f"c{int(c)}_s{int(s)}"


def detector_name(kind: str, arm: Optional[str]) -> str:
    # File names of the stored detectors, as written by runner.py and exp_ocsdf.py.
    return "detector_v63.pt" if unit_family(kind, arm) == "dlm" else "detector_ocsdf.pt"


def round_root(out: Path, unit: str, rnd: int) -> Path:
    return Path(out) / unit / f"r{int(rnd):02d}"


def ref_dir(out: Path, ref_unit: str, dataset: str, c: int, s: int) -> Path:
    return Path(out) / "reference" / ref_unit / dataset / f"c{int(c)}_s{int(s)}"


# ---------------------------------------------------------------------------
# Metrics (exact re-implementations; the driver checks them against the
# original functions on every evaluated cell)
# ---------------------------------------------------------------------------

def clean_auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score((np.asarray(y) == -1).astype(np.int64), np.asarray(s)))


def strict_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    sn, sa = s[y == 1], s[y == -1]
    if len(sn) == 0 or len(sa) == 0:
        return 0.5
    return float(np.searchsorted(np.sort(sn), sa, side="left").sum()) / float(len(sn) * len(sa))


def interval_cauc(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y)
    hiN = np.sort(np.asarray(hi)[y == 1])
    loA = np.asarray(lo)[y == -1]
    if len(hiN) == 0 or len(loA) == 0:
        return 0.5
    return float(np.searchsorted(hiN, loA, side="left").sum()) / (len(hiN) * len(loA))


def _trapz(y, x) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(np.asarray(y), np.asarray(x)))


def curve_metrics(f: np.ndarray, lo: np.ndarray, hi: np.ndarray, y: np.ndarray,
                  eps: Sequence[float]) -> Dict[str, float]:
    """lo/hi have shape (len(eps), n).  Same fields and area rule as the paper
    (area anchored at eps=0 by the strict clean AUC, normalized by 72/255)."""
    out = {"auroc": clean_auc(y, f), "strict_auc": strict_auc(y, f),
           "n_normal": int((y == 1).sum()), "n_anomaly": int((y == -1).sum())}
    ys = [out["strict_auc"]]
    for j, e in enumerate(eps):
        v = interval_cauc(lo[j], hi[j], y)
        out[f"cauc_{int(round(float(e) * 255))}"] = v
        ys.append(v)
    xs = [0.0] + [float(e) for e in eps]
    out["area"] = _trapz(ys, xs) / max(xs[-1], 1e-15)
    return out


def intervals(blob) -> tuple:
    """(f, lo, hi, eps) from a stored unseen_eval.npz (dict-like).  OCSDF
    intervals are rebuilt with the runner's own arithmetic s -/+ L*eps."""
    eps = [float(e) for e in np.asarray(blob["eps"])]
    f = np.asarray(blob["f"], dtype=np.float64)
    if str(np.asarray(blob["family"])) == "ocsdf":
        L = float(np.asarray(blob["L_score"]))
        lo = np.stack([f - L * e for e in eps])
        hi = np.stack([f + L * e for e in eps])
    else:
        lo = np.asarray(blob["lo"], dtype=np.float64)
        hi = np.asarray(blob["hi"], dtype=np.float64)
    return f, lo, hi, eps


def balanced_subset_indices(y: np.ndarray, per_side: int, seed: int) -> np.ndarray:
    """Exact copy of base.balanced_subset_indices (paper test subset)."""
    rng = np.random.default_rng(int(seed))
    chosen = []
    for side in (1, -1):
        idx = np.flatnonzero(np.asarray(y) == side)
        if per_side > 0 and len(idx) > int(per_side):
            idx = rng.choice(idx, size=int(per_side), replace=False)
        chosen.append(np.asarray(idx, dtype=np.int64))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def paper_subset_seed(c: int, s: int) -> int:
    return 2_000_000 + 1000 * int(s) + int(c)


def group_selections(dataset: str, normal: int, y: np.ndarray, fine: np.ndarray,
                     seen: Optional[dict], coarse_of_fine: Optional[Sequence[int]],
                     per_side: int = 500, seed: int = 0) -> Dict[str, np.ndarray]:
    """Boolean selections over the full test set.  Every group keeps all test
    normals and a subset of anomalies, except 'paper_subset', which is the
    paper's balanced certified-AUROC subset (normals and anomalies)."""
    y = np.asarray(y)
    fine = np.asarray(fine)
    normal_m = y == 1
    anom = y == -1
    sel = {"all": normal_m | anom}
    sub = np.zeros_like(normal_m)
    sub[balanced_subset_indices(y, per_side, paper_subset_seed(normal, seed))] = True
    sel["paper_subset"] = sub
    if seen is not None:
        seen_m = anom & np.isin(fine, np.asarray(seen["seen_fine"]))
        sel["seen"] = normal_m | seen_m
        sel["unseen"] = normal_m | (anom & ~seen_m)
        if KIND_OF[dataset] == "c100":
            cm = np.asarray(coarse_of_fine)
            near = anom & ~seen_m & (cm[fine] == cm[int(normal)])
            sel["unseen_near"] = normal_m | near
            sel["unseen_far"] = normal_m | (anom & ~seen_m & ~near)
    return sel


def cell_group_metrics(blob, dataset: str, normal: int, seed: int,
                       seen: Optional[dict]) -> Dict[str, Dict[str, float]]:
    f, lo, hi, eps = intervals(blob)
    y = np.asarray(blob["y"])
    fine = np.asarray(blob["fine"])
    cm = np.asarray(blob["coarse_of_fine"]) if "coarse_of_fine" in blob else None
    per_side = int(np.asarray(blob["test_cert_per_side"])) if "test_cert_per_side" in blob else 500
    out = {}
    for g, m in group_selections(dataset, normal, y, fine, seen, cm, per_side, seed).items():
        out[g] = curve_metrics(f[m], lo[:, m], hi[:, m], y[m], eps)
    return out


def finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False
