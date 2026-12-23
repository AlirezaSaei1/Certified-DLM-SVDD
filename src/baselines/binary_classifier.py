#!/usr/bin/env python3
"""
binary_classifier.py: certified binary classifier baseline of Table 4 (model,
training, certificate, evaluation and attacks for one run).

A certifiable encoder (BRO or LOT) with a 1-Lipschitz linear head, trained as a
binary classifier of normal inputs against the labeled anomalies with a
Lipschitz-margin (hinge) loss, and certified with the Lipschitz-margin argument
(Tsuzuku, Sato, Sugiyama, NeurIPS 2018).  No kernel, no hypersphere, no
synthetic negatives.  The data protocol, subsets, selection rule, attacks and
their constants are those of runner.py (`base`).

The baseline
------------
  * encoder phi = the encoder stack of DLM-SVDD (pre-normalization features,
    64-d), "bro" or "lot"; L_pre-Lipschitz with its declared constant;
  * head: s(x) = <w / ||w||, phi(x)> + b, a unit-norm linear functional plus a
    bias, so s is L-Lipschitz with L = L_pre;
  * decision: anomalous iff s(x) > tau, tau = 0;
  * loss: class-balanced hinge with margin m on the signed score,
        normals     relu(m + s(x))        (want s <= -m)
        anomalies   relu(m - s(x))        (want s >= +m)
    mean over the normals of the batch plus mean over its labeled anomalies.
    With L ~ 1 the margin is in input l2 units: a sample beyond the margin has
    certified radius >= m.  m = 72/255, the largest evaluated budget; it is
    ramped linearly over base.CFG["eps_anneal_epochs"] epochs, like the radius
    term of the DLM-SVDD loss;
  * everything else is the encoder training of DLM-SVDD: Adam with
    base.CFG["lr"] and base.CFG["weight_decay"], batch size
    base.CFG["batch_train"], gradient clipping base.CFG["grad_clip"],
    base.CFG["epochs"] epochs (CIFAR-100: 50 epochs with validation every 2),
    the same labeled examples.

Certificate
-----------
For ||delta||_2 <= eps:  |s(x + delta) - s(x)| <= L * eps.  The certified score
interval is [s - L*eps, s + L*eps] and the decision radius is
R_cert = |s - tau| / L.  The interval enters the same strict pairwise cAUC as
every other method.

Shared measurement protocol (imported from base, not re-implemented)
--------------------------------------------------------------------
base.load_data / split (CIFAR-100 through cifar100_support), validation
subset, checkpoint selection every base.CFG["eval_every"] epochs by validation
cAUC at 8/255 then clean AUROC, test subset, radii 8/16/36/72 /255, strict
cAUC, area rule, tightness subset, and base.run_existing_pgd_search +
base.fmn_style_l2_search combined by base.choose_combined_attack.

The experiment driver is exp_binary_classifier.py.  `python
binary_classifier.py` runs the self-tests of this module.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import certifier as dlm  # noqa: E402
import backbones as bk  # noqa: E402
import runner as base  # noqa: E402

if getattr(dlm, "__version__", None) != "6.3":
    raise RuntimeError(f"expected certifier.py version 6.3, got {dlm.__version__!r}")
if not str(getattr(bk, "__version__", "")).startswith("6.4"):
    raise RuntimeError(f"expected backbones.py version 6.4, got {bk.__version__!r}")

RUNNER_VERSION = "1.0-lipmargin"
METHOD = "lipmargin"
DETECTOR = "detector_lipmargin.pt"
ARMS = ("bro", "lot")
TAU = 0.0
EVAL_NPZ, EVAL_JSON = "unseen_eval.npz", "unseen_eval.json"   # names read by operating_point_metrics.py

LIPMARGIN_CFG: Dict[str, Any] = {
    "margin": 72.0 / 255.0,
    "margin_schedule": "linear ramp over base.CFG['eps_anneal_epochs'] epochs",
    "loss": "class-balanced hinge: mean_normals relu(m + s) + mean_anomalies relu(m - s)",
    "head": "s(x) = <w/||w||, phi(x)> + b on the 64-d pre-normalisation features",
    "optimizer": "Adam, base.CFG['lr'], base.CFG['weight_decay']",
    "batch_size": "base.CFG['batch_train']",
    "grad_clip": "base.CFG['grad_clip']",
    "epochs": "base.CFG['epochs'] (CIFAR-100: 50, eval_every 2)",
    "threshold": "tau = 0",
    "synthetic_negatives": False,
}

PROTOCOL_EXTRA: Dict[str, Any] = {}


# Entries of base.CFG that define the shared measurement protocol (part of the protocol hash).
SHARED_CFG_KEYS = (
    "val_split", "neg_to_pos_ratio", "batch_eval", "val_cert_per_side", "test_cert_per_side",
    "eval_eps", "eval_every", "tightness_per_side", "tightness_batch",
    "inside_cert_fraction", "min_start_eps", "start_multiplier_over_cert", "bracket_growth",
    "max_bracket_rounds", "binary_rounds", "search_max_eps", "pgd_steps", "pgd_restarts",
    "pgd_step_frac", "unresolved_steps", "unresolved_restarts", "unresolved_step_frac",
    "direction_refine_rounds", "score_tol", "fmn_steps", "fmn_runs", "fmn_alpha_end",
    "fmn_gamma_end", "fmn_min_eps", "width", "feat_dim", "tau_sn", "bjorck_head",
    "fallback_quantile",
)


def numpy2_compat() -> None:
    if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
        np.trapz = np.trapezoid  # type: ignore[attr-defined]


def _rng_blob(gen: torch.Generator) -> dict:
    return {"python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": base._rng_byte_cpu(torch.get_rng_state(), "torch_rng").clone(),
            "cuda_rng": base._cuda_rng_states_cpu(),
            "loader_rng": base._rng_byte_cpu(gen.get_state(), "loader_rng").clone()}


def _restore_rng(blob: dict, gen: torch.Generator) -> None:
    random.setstate(blob["python_rng"])
    np.random.set_state(blob["numpy_rng"])
    torch.set_rng_state(base._rng_byte_cpu(blob["torch_rng"], "torch_rng"))
    base._restore_cuda_rng_states(blob.get("cuda_rng"))
    gen.set_state(base._rng_byte_cpu(blob["loader_rng"], "loader_rng"))


# =============================================================================
# Network and score
# =============================================================================

class LipMarginNet(nn.Module):
    """forward(x) = phi(x), the encoder's pre-normalisation features; the head is
    applied by score_from_features (training) or LipMarginScore (evaluation, attacks)."""

    def __init__(self, arm: str, in_ch: int, width: int, feat_dim: int):
        super().__init__()
        self.arm, self.in_ch, self.width, self.feat_dim = str(arm), int(in_ch), int(width), int(feat_dim)
        self.enc = bk.build_backbone(arm, in_ch=in_ch, width=width, feat_dim=feat_dim,
                                     tau_sn=float(base.CFG["tau_sn"]),
                                     bjorck_head=bool(base.CFG["bjorck_head"]))
        self.w = nn.Parameter(torch.randn(int(feat_dim)) / math.sqrt(int(feat_dim)))
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc.pre_features(x)

    def score_from_features(self, u: torch.Tensor) -> torch.Tensor:
        w = self.w / self.w.norm().clamp_min(1e-12)
        return u @ w.to(u.dtype) + self.b.to(u.dtype)

    @torch.no_grad()
    def lipschitz_pre(self) -> float:
        return float(self.enc.lipschitz_pre())

    @torch.no_grad()
    def head64(self) -> Tuple[torch.Tensor, float]:
        """(unit head vector in float64 on the CPU, bias)."""
        w = self.w.detach().to("cpu", torch.float64)
        return w / w.norm().clamp_min(1e-300), float(self.b.detach().cpu())

    @torch.no_grad()
    def lipschitz_score(self) -> float:
        """Declared Lipschitz constant of s: L_pre times the norm of the head as it
        is applied (1 up to rounding), with a 1e-9 safety factor."""
        w, _ = self.head64()
        return float(self.enc.lipschitz_pre()) * float(w.norm()) * (1.0 + 1e-9)

    def net_kwargs(self) -> Dict[str, Any]:
        return {"arm": self.arm, "in_ch": self.in_ch, "width": self.width,
                "feat_dim": self.feat_dim}


class LipMarginScore:
    """Adapter for the attack code of runner.py, which evaluates
    svdd.decision_function_torch(model(x)) with "normal iff score <= tau"."""

    fenchel_slack_fix = False

    def __init__(self, w_unit: torch.Tensor, b: float):
        self.w = w_unit.detach().to(torch.float64)
        self.b = float(b)

    def decision_function_torch(self, u: torch.Tensor) -> torch.Tensor:
        return u.to(torch.float64) @ self.w.to(u.device) + self.b


# =============================================================================
# Scores, intervals, metrics (same fields as base.cert_interval_metrics_tensors)
# =============================================================================

@torch.no_grad()
def scores(model: LipMarginNet, x: torch.Tensor, device) -> np.ndarray:
    model.eval()
    sc = LipMarginScore(*model.head64())
    B = int(base.CFG["batch_eval"])
    out = []
    for s0 in range(0, len(x), B):
        out.append(sc.decision_function_torch(model(x[s0:s0 + B].to(device))).cpu())
    return torch.cat(out).numpy().astype(np.float64)


@torch.no_grad()
def scores_loader(model: LipMarginNet, loader, device):
    model.eval()
    sc = LipMarginScore(*model.head64())
    ss, yy = [], []
    for xb, yb in loader:
        ss.append(sc.decision_function_torch(model(xb.to(device))).cpu())
        yy.append(yb.cpu())
    return torch.cat(ss).numpy().astype(np.float64), torch.cat(yy)


def score_intervals(s: np.ndarray, L: float, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    r = float(L) * float(eps)
    return s - r, s + r


def interval_metrics(s: np.ndarray, y: torch.Tensor, eps_list: Sequence[float], tau: float,
                     L: float) -> Dict[str, Any]:
    if not (math.isfinite(L) and L > 0):
        raise RuntimeError(f"invalid declared Lipschitz constant {L!r}")
    yn = y.detach().cpu().numpy()
    out: Dict[str, Any] = {
        "clean_auc_subset": base.clean_auc(y, torch.from_numpy(s)),
        "strict_clean_auc_subset": base.strict_auc(y, s),
    }
    for eps in eps_list:
        e = int(round(float(eps) * 255))
        lo, hi = score_intervals(s, L, eps)
        out[f"cauc_{e}"] = float(dlm.RBFCertifier.interval_certified_auc(lo, hi, yn))
        normal, anomaly = yn == 1, yn == -1
        nr = float((hi[normal] <= float(tau)).mean()) if normal.any() else float("nan")
        ar = float((lo[anomaly] > float(tau)).mean()) if anomaly.any() else float("nan")
        out[f"normal_cert_recall_{e}"] = nr
        out[f"anomaly_cert_recall_{e}"] = ar
        out[f"cbacc_{e}"] = 0.5 * (nr + ar)
        out[f"certfrac_{e}"] = float(((hi <= float(tau)) | (lo > float(tau))).mean())
    xs = [0.0] + [float(e) for e in eps_list]
    ys = [float(out["strict_clean_auc_subset"])] + [
        float(out[f"cauc_{int(round(float(e) * 255))}"]) for e in eps_list]
    out["cauc_area_0_72"] = float(np.trapz(np.asarray(ys), np.asarray(xs)) / max(xs[-1], 1e-15))
    return out


def quick_validation(model, data, device, seed, L) -> Tuple[float, float, float]:
    x, yv, _ = base.fixed_split_subset(data, "val", int(base.CFG["val_cert_per_side"]),
                                       subset_seed=1_000_000 + int(seed))
    m = interval_metrics(scores(model, x, device), yv, (8 / 255, 16 / 255), TAU, L)
    return float(m["clean_auc_subset"]), float(m["cauc_8"]), float(m["cauc_16"])


def balanced_hinge(s: torch.Tensor, y: torch.Tensor, margin: float) -> torch.Tensor:
    """mean over normals of relu(m + s) plus mean over anomalies of relu(m - s)."""
    terms = []
    n, a = y == 1, y == -1
    if bool(n.any()):
        terms.append(torch.relu(float(margin) + s[n]).mean())
    if bool(a.any()):
        terms.append(torch.relu(float(margin) - s[a]).mean())
    if not terms:
        raise RuntimeError("empty training batch")
    return sum(terms)


# =============================================================================
# Protocol hash / paths
# =============================================================================

def science_protocol(args, arm: str, dataset: str) -> dict:
    d = {
        "runner": RUNNER_VERSION, "method": METHOD, "solver_module": dlm.__version__,
        "backbones_module": bk.__version__, "arm": arm, "arm_spec": bk.BACKBONE_SPECS[arm],
        "work_dtype": str(bk.work_dtype()).replace("torch.", ""),
        "dataset": dataset, "classes": list(args.classes), "seeds": list(args.seeds),
        "lipmargin_cfg": {**LIPMARGIN_CFG, "margin": float(args.margin)},
        "training_from_base_cfg": {k: base.CFG[k] for k in
                                   ("lr", "weight_decay", "batch_train", "grad_clip", "epochs",
                                    "eps_anneal_epochs")},
        "shared_v63_cfg": {k: (list(v) if isinstance(v, tuple) else v)
                           for k, v in base.CFG.items() if k in SHARED_CFG_KEYS},
        "certificate": "|s(x') - s(x)| <= L*eps, L = L_pre*||w_unit||; intervals [s-L*eps, s+L*eps]; "
                       "R_cert = |s - tau|/L; tau = 0",
        "selection": "validation cAUC@8 then clean AUROC (frozen v6.3 rule)",
        "tightness_combination": "min(successful existing-PGD, successful FMN-style L2)",
        "runtime_protocol_overrides": {"tightness_per_side": int(args.tightness_per_side),
                                       "tightness_batch": int(args.tightness_batch)},
    }
    d.update(PROTOCOL_EXTRA)
    return d


def arm_hash(args, arm: str, dataset: str) -> str:
    import hashlib
    blob = json.dumps(science_protocol(args, arm, dataset), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


def cell_dir(root: Path, arm: str, dataset: str, cls: int, seed: int) -> Path:
    return Path(root) / "arms" / arm / "runs" / dataset / METHOD / f"c{int(cls)}_s{int(seed)}"


def tightness_dir(root: Path, arm: str, dataset: str, cls: int, seed: int) -> Path:
    return Path(root) / "arms" / arm / "tightness" / dataset / METHOD / f"c{int(cls)}_s{int(seed)}"


def cell_name(arm: str, dataset: str, cls: int, seed: int) -> str:
    return f"{arm}__{dataset}__{METHOD}__c{int(cls)}__s{int(seed)}"


# =============================================================================
# Persistence
# =============================================================================

def save_detector(model: LipMarginNet, path: Path, meta: dict) -> None:
    blob = {"format": 1, "kind": "lipmargin_detector", "runner_version": RUNNER_VERSION,
            "net_kwargs": model.net_kwargs(),
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "tau": float(TAU), "meta": meta}
    tmp = path.with_suffix(path.suffix + ".tmp")
    base.atomic_torch_save(blob, tmp)
    os.replace(tmp, path)


def load_detector(path: Path, device) -> Tuple[LipMarginNet, float, dict]:
    blob = base.torch_load_cpu(path)
    if blob.get("kind") != "lipmargin_detector":
        raise RuntimeError(f"{path}: not a Lipschitz-margin detector checkpoint")
    kw = blob["net_kwargs"]
    model = LipMarginNet(kw["arm"], int(kw["in_ch"]), int(kw["width"]), int(kw["feat_dim"]))
    model.load_state_dict(blob["model_state"], strict=True)
    return model.to(device).eval(), float(blob["tau"]), dict(blob.get("meta") or {})


# =============================================================================
# Training (one cell), epoch-resumable
# =============================================================================

def train_one(*, args, arm: str, root: Path, phash: str, dataset: str, normal_class: int,
              seed: int, device: torch.device) -> dict:
    rdir = cell_dir(root, arm, dataset, normal_class, seed)
    summary_path, det_path, prog_path = rdir / "summary.json", rdir / DETECTOR, rdir / "progress.pt"
    cname = cell_name(arm, dataset, normal_class, seed)
    if summary_path.exists() and det_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        base.require_hash(s, phash, summary_path)
        print(f"[resume completed training] {cname}")
        return s
    rdir.mkdir(parents=True, exist_ok=True)
    epochs = int(getattr(args, "epochs_override", None) or base.CFG["epochs"])
    eval_every = int(base.CFG["eval_every"])
    margin = float(args.margin)
    anneal = max(1, int(base.CFG["eps_anneal_epochs"]))
    clip = float(base.CFG["grad_clip"])

    base.set_seed(seed)
    data = base.load_data(dataset, normal_class, seed, args.data_root)
    ytr_all = data["ytr"]
    train_idx = np.asarray(data["train_idx"], dtype=np.int64)
    ds_train = base.TensorDatasetIndexed(data["xtr"], ytr_all, train_idx)
    kw = dict(num_workers=0, pin_memory=torch.cuda.is_available())
    gen = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(ds_train, batch_size=int(base.CFG["batch_train"]), shuffle=True,
                              generator=gen, **kw)
    loaders = base.make_loaders(data, seed)          # fixed-order train / val / test loaders
    ytr_np = ytr_all.numpy()[train_idx]
    n_normal, n_lab = int((ytr_np == 1).sum()), int((ytr_np == -1).sum())
    if n_normal == 0 or n_lab == 0:
        raise RuntimeError(f"{cname}: training pool has {n_normal} normals and {n_lab} labelled anomalies")

    model = LipMarginNet(arm, int(data["in_ch"]), int(base.CFG["width"]), int(base.CFG["feat_dim"])).to(device)
    base.set_seed(seed)                               # construction draws differ across arms
    L_decl = model.lipschitz_pre()
    if not abs(L_decl - 1.0) < 1e-3:
        raise RuntimeError(f"{cname}: declared L_pre={L_decl:.8f} is not ~1")

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=float(base.CFG["lr"]), weight_decay=float(base.CFG["weight_decay"]))
    start = 1
    history: List[dict] = []
    best_key, best_state, best_epoch, best_metrics = (-float("inf"), -float("inf")), None, -1, None
    if prog_path.exists():
        b = base.torch_load_cpu(prog_path)
        base.require_hash(b, phash, prog_path)
        start = int(b["epoch"]) + 1
        model.load_state_dict(b["model_state"], strict=True)
        opt.load_state_dict(b["optimizer_state"])
        base._move_optimizer_state(opt, device)
        history = list(b["history"])
        best_key, best_state = tuple(b["best_key"]), b["best_state"]
        best_epoch, best_metrics = int(b["best_epoch"]), b["best_metrics"]
        _restore_rng(b["rng"], gen)
        print(f"\n=== RESUME {cname} epoch {start} ===")
    else:
        print(f"\n=== TRAIN {cname} | L_pre={L_decl:.6f} | {epochs} epochs | margin {margin:.4f} | "
              f"{n_normal} normals, {n_lab} labelled anomalies ===")

    def save(epoch_: int) -> None:
        base.atomic_torch_save(
            {"format": 1, "protocol_hash": phash, "epoch": int(epoch_),
             "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
             "optimizer_state": opt.state_dict(), "history": history, "rng": _rng_blob(gen),
             "best_key": tuple(best_key), "best_state": best_state, "best_epoch": int(best_epoch),
             "best_metrics": best_metrics}, prog_path)

    params = [p for p in model.parameters() if p.requires_grad]
    for ep in range(start, epochs + 1):
        t0 = time.time()
        m_ep = margin * min(1.0, ep / anneal)
        model.train()
        losses, sn, sa = [], [], []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            s = model.score_from_features(model(xb))
            loss = balanced_hinge(s, yb, m_ep)
            loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            losses.append(float(loss.detach()))
            with torch.no_grad():
                if bool((yb == 1).any()):
                    sn.append(float(s[yb == 1].mean()))
                if bool((yb == -1).any()):
                    sa.append(float(s[yb == -1].mean()))
        L_ep = model.lipschitz_score()
        val_auc = val_c8 = val_c16 = None
        if ep % eval_every == 0 or ep == epochs:
            sv, yv = scores_loader(model, loaders["val"], device)
            val_auc = base.clean_auc(yv, torch.from_numpy(sv))
            _, val_c8, val_c16 = quick_validation(model, data, device, seed, L_ep)
            key = (float(val_c8), float(val_auc))
            if key > best_key:
                best_key, best_epoch = key, int(ep)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"val_auroc": float(val_auc), "val_cauc8": float(val_c8),
                                "val_cauc16": float(val_c16), "L_score": float(L_ep)}
        row = {"epoch": ep, "margin": m_ep, "loss": base.mean(losses), "score_normal": base.mean(sn),
               "score_anomaly": base.mean(sa), "L_score": L_ep, "val_auroc": val_auc,
               "val_cauc8": val_c8, "val_cauc16": val_c16, "runtime_sec": time.time() - t0}
        history.append(row)
        if val_auc is not None:
            print(f"ep {ep:03d}/{epochs} loss={row['loss']:.5f} sN={row['score_normal']:.4f} "
                  f"sA={row['score_anomaly']:.4f} m={m_ep:.4f} val_auc={val_auc:.4f} "
                  f"cAUC8={val_c8:.4f} best@{best_epoch} ({row['runtime_sec']:.1f}s)", flush=True)
        save(ep)

    if best_state is None or best_metrics is None:
        raise RuntimeError("no validation checkpoint selected")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    L_final = model.lipschitz_score()
    s_te, y_te = scores_loader(model, loaders["test"], device)
    from sklearn.metrics import balanced_accuracy_score
    test_auc = base.clean_auc(y_te, torch.from_numpy(s_te))
    test_bacc = float(balanced_accuracy_score(y_te.numpy(), np.where(s_te <= TAU, 1, -1)))
    meta = {"protocol_hash": phash, "runner_version": RUNNER_VERSION, "method": METHOD, "arm": arm,
            "dataset": dataset, "normal_class": int(normal_class), "seed": int(seed),
            "tau": float(TAU), "tau_source": "lipmargin_sign_rule", "L_score": L_final,
            "L_pre": model.lipschitz_pre(), "best_epoch": int(best_epoch),
            "best_metrics": best_metrics,
            "lipmargin": {**LIPMARGIN_CFG, "margin": margin, "epochs_used": epochs}}
    save_detector(model, det_path, meta)
    summary = {"complete": True, "protocol_hash": phash, "runner_version": RUNNER_VERSION,
               "method": METHOD, "arm": arm, "dataset": dataset, "normal_class": int(normal_class),
               "seed": int(seed), "epochs": epochs, "margin": margin,
               "best_epoch": int(best_epoch), "best_val_auroc": float(best_metrics["val_auroc"]),
               "best_val_cauc8": float(best_metrics["val_cauc8"]),
               "best_val_cauc16": float(best_metrics["val_cauc16"]),
               "test_auroc": float(test_auc), "test_bacc_deployed": float(test_bacc),
               "tau": float(TAU), "tau_source": "lipmargin_sign_rule", "L_score": L_final,
               "n_train_normal": n_normal, "n_train_labelled": n_lab,
               "train_seconds": float(sum(h["runtime_sec"] for h in history)),
               "detector_path": str(det_path.resolve())}
    base.atomic_json({"history": history}, rdir / "history.json")
    base.atomic_json(summary, summary_path)
    if prog_path.exists():
        prog_path.unlink()
    print(f"FINAL {cname}: AUROC={test_auc:.5f} BAcc={test_bacc:.5f} best@{best_epoch} "
          f"L={L_final:.6f}", flush=True)
    model = data = None   # release before the next cell
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# =============================================================================
# Evaluation: the test subset of runner.py, and per-input intervals on the full test set
# =============================================================================

def evaluate_one(*, args, arm: str, root: Path, phash: str, dataset: str, cls: int, seed: int,
                 device: torch.device) -> dict:
    rdir = cell_dir(root, arm, dataset, cls, seed)
    sp, dp, rp = rdir / "summary.json", rdir / DETECTOR, rdir / "test_metrics.json"
    cname = cell_name(arm, dataset, cls, seed)
    if rp.exists() and (rdir / EVAL_JSON).exists():
        r = json.loads(rp.read_text(encoding="utf-8"))
        base.require_hash(r, phash, rp)
        print(f"[resume completed eval] {cname}")
        return r
    if not sp.exists() or not dp.exists():
        raise FileNotFoundError(f"missing completed training cell {cname}")
    base.require_hash(json.loads(sp.read_text(encoding="utf-8")), phash, sp)
    model, tau, meta = load_detector(dp, device)
    L = model.lipschitz_score()
    data = base.load_data(dataset, cls, seed, args.data_root)
    xte = data["xte"]
    yte = data["yte"]
    s_full = scores(model, xte, device)
    from sklearn.metrics import balanced_accuracy_score
    full_auc = base.clean_auc(yte, torch.from_numpy(s_full))
    full_bacc = float(balanced_accuracy_score(yte.numpy(), np.where(s_full <= tau, 1, -1)))
    eps_list = [float(e) for e in base.CFG["eval_eps"]]

    # Per-input intervals on every test image (for the operating-point tables).
    lo, hi = zip(*(score_intervals(s_full, L, e) for e in eps_list))
    tmp = rdir / f"unseen_eval.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, eps=np.asarray(eps_list, dtype=np.float64),
                        y=yte.numpy().astype(np.int8), family=np.str_("lipmargin"),
                        f=s_full, lo=np.stack(lo), hi=np.stack(hi),
                        test_cert_per_side=np.int64(base.CFG["test_cert_per_side"]))
    os.replace(tmp, rdir / EVAL_NPZ)

    x, y, _ = base.fixed_split_subset(data, "test", int(base.CFG["test_cert_per_side"]),
                                      subset_seed=2_000_000 + 1000 * int(seed) + int(cls))
    cm = interval_metrics(scores(model, x, device), y, eps_list, tau, L)
    row = {"complete": True, "protocol_hash": phash, "method": METHOD, "arm": arm, "backbone": arm,
           "dataset": dataset, "class": int(cls), "seed": int(seed), "tau": tau,
           "tau_source": str(meta.get("tau_source", "lipmargin_sign_rule")),
           "deploy_fallback": False, "certificate_defined": True,
           "positive_radius_geometry": True, "strict_interior_geometry": True, "L_pre": L,
           "L_score": L, "test_auroc": float(full_auc), "test_bacc_deployed": float(full_bacc), **cm}
    base.atomic_json(row, rp)
    base.atomic_json({"protocol_hash": phash, "method": METHOD, "arm": arm, "dataset": dataset,
                      "class": int(cls), "seed": int(seed), "tau": tau, "L_score": L,
                      "test_auroc": float(full_auc), "n_test": int(len(s_full))}, rdir / EVAL_JSON)
    print(f"[eval] {cname}: AUROC={full_auc:.5f} c8={cm['cauc_8']:.4f} c72={cm['cauc_72']:.4f} "
          f"area={cm['cauc_area_0_72']:.4f}", flush=True)
    del model, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


# =============================================================================
# Tightness: frozen combined PGD + FMN searches against the Lipschitz-margin certificate
# =============================================================================

def run_tightness_one(*, args, arm: str, root: Path, phash: str, dataset: str, cls: int, seed: int,
                      device: torch.device) -> List[dict]:
    rdir = cell_dir(root, arm, dataset, cls, seed)
    sp, dp = rdir / "summary.json", rdir / DETECTOR
    cname = cell_name(arm, dataset, cls, seed)
    if not sp.exists() or not dp.exists():
        raise FileNotFoundError(f"missing detector {cname}")
    base.require_hash(json.loads(sp.read_text(encoding="utf-8")), phash, sp)
    model, tau, meta = load_detector(dp, device)
    L = model.lipschitz_score()
    score = LipMarginScore(*model.head64())
    tdir = tightness_dir(root, arm, dataset, cls, seed)
    samples_path, state_root = tdir / "samples.csv", tdir / "state"
    existing = base.read_csv(samples_path)
    for r in existing:
        base.require_hash(r, phash, samples_path)
    data = base.load_data(dataset, cls, seed, args.data_root)
    xall, yall, test_indices = base.fixed_split_subset(
        data, "test", int(args.tightness_per_side),
        subset_seed=2_700_000 + 10_000 * (1 if dataset == "fashionmnist" else 2)
        + 1000 * int(seed) + int(cls))
    done = {int(r["test_index"]) for r in existing}
    bs = int(args.tightness_batch)
    for b0 in range(0, len(xall), bs):
        b1 = min(len(xall), b0 + bs)
        idx_np = test_indices[b0:b1]
        if all(int(i) in done for i in idx_np):
            continue
        xb, yb = xall[b0:b1].to(device), yall[b0:b1].to(device)
        with torch.no_grad():
            s_clean = score.decision_function_torch(model(xb))
        clean_normal = s_clean <= tau
        rcert = (s_clean - tau).abs() / L
        pgd = base.run_existing_pgd_search(
            dataset=dataset, normal_class=cls, data_seed=seed, batch_start=b0, model=model,
            svdd=score, x=xb, cert_radius=rcert, tau=tau,
            state_path=state_root / f"pgd_b{b0:04d}.pt", phash=phash)
        fmn_path = state_root / f"fmn_b{b0:04d}.pt"
        if fmn_path.exists():
            raw = base.torch_load_cpu(fmn_path)
            base.require_hash(raw, phash, fmn_path)
            fmn = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                   for k, v in raw.items() if k != "protocol_hash"}
        else:
            fmn = base.fmn_style_l2_search(dataset=dataset, normal_class=cls, data_seed=seed,
                                           batch_start=b0, model=model, svdd=score, x=xb, tau=tau)
            base.save_attack_state(fmn_path, fmn, phash)
        comb = base.choose_combined_attack(xb, pgd, fmn)
        n = xb.shape[0]
        nan = torch.full((n,), float("nan"), dtype=torch.float64, device=device)
        dnorm, dd, bl, q = nan.clone(), nan.clone(), nan.clone(), nan.clone()
        found = comb["found"]
        if bool(found.any()):
            with torch.no_grad():
                idx = torch.nonzero(found, as_tuple=False).flatten()
                xa = comb["best_adv"][idx]
                s_adv = score.decision_function_torch(model(xa))
                dn_ = (xa - xb[idx]).flatten(1).norm(dim=1).to(torch.float64)
                dnorm[idx] = dn_
                dd[idx] = (s_adv - s_clean[idx]).abs()
                bl[idx] = L * dn_
                q[idx] = dd[idx] / bl[idx].clamp_min(1e-15)
        pred = torch.where(clean_normal, 1, -1).to(yb.dtype)
        new_rows = []
        for i, ti in enumerate(idx_np):
            if int(ti) in done:
                continue
            fp, ff, fc = (bool(pgd["found"][i].item()), bool(fmn["found"][i].item()),
                          bool(comb["found"][i].item()))
            r_pgd = float(pgd["best_norm"][i]) if fp else float("nan")
            r_fmn = float(fmn["best_norm"][i]) if ff else float("nan")
            r_flip = float(comb["best_norm"][i]) if fc else float("nan")
            r_cert = float(rcert[i])
            viol = bool(pgd["certificate_violation"][i].item())
            if fc and math.isfinite(r_cert):
                viol = viol or (r_flip < r_cert - 1e-8)
            row = {"protocol_hash": phash, "method": METHOD, "arm": arm, "backbone": arm,
                   "dataset": dataset, "class": int(cls), "seed": int(seed),
                   "test_index": int(ti), "y_pm1": int(yb[i].item()),
                   "clean_score": float(s_clean[i]),
                   "clean_decision": "normal" if bool(clean_normal[i]) else "anomalous",
                   "clean_correct": bool(pred[i] == yb[i]), "tau": tau,
                   "tau_source": str(meta.get("tau_source", "lipmargin_sign_rule")),
                   "positive_radius_geometry": True, "certificate_defined": True, "L_pre": L,
                   "R_metric_global": r_cert, "R_final_global": r_cert,
                   "R_metric_DW": float("nan"), "R_cap_DW": float("nan"),
                   "R_grad_DW": float("nan"), "R_cert_final": r_cert,
                   "inside_cert_eps": float(pgd["inside_eps"][i]),
                   "inside_cert_flip": bool(pgd["inside_flip"][i]),
                   "flip_found_pgd": fp, "R_flip_PGD": r_pgd,
                   "pgd_attack_calls": int(pgd["attack_calls"][i]),
                   "flip_found_fmn": ff, "R_flip_FMN": r_fmn,
                   "fmn_attack_calls": int(fmn["attack_calls"][i]), "fmn_variant": fmn["variant"],
                   "flip_found_combined": fc, "R_flip_combined": r_flip,
                   "combined_attack_winner": comb["winner"][i],
                   "R_cert_over_R_flip_combined": base.safe_ratio(r_cert, r_flip),
                   "R_flip_combined_minus_R_cert": (r_flip - r_cert if fc and math.isfinite(r_flip)
                                                    else float("nan")),
                   "certificate_violation": bool(viol),
                   "flip_delta_norm": float(dnorm[i]), "D_score_at_flip": float(dd[i]),
                   "B_lip_at_flip": float(bl[i]), "q_lip_at_flip": float(q[i])}
            row["R_cert_final_over_R_flip_combined"] = (base.safe_ratio(r_cert, r_flip) if fc
                                                        else float("nan"))
            new_rows.append(row)
            done.add(int(ti))
        existing.extend(new_rows)
        existing.sort(key=lambda r: int(r["test_index"]))
        base.write_csv(existing, samples_path)
        print(f"[tightness saved] {cname} batch {b0}:{b1} rows={len(existing)}", flush=True)
    del model, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return existing


# =============================================================================
# Self-test (CPU, no data): certificate soundness on random inputs
# =============================================================================

def self_test() -> List[str]:
    fails = []

    def ck(name, ok, detail=""):
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
        if not ok:
            fails.append(name)

    prev_dtype = bk.work_dtype()
    bk.set_work_dtype("float32")
    for arm in ARMS:
        torch.manual_seed(0)
        m = LipMarginNet(arm, 3, 16, 64).eval()
        L = m.lipschitz_score()
        ck(f"{arm}: declared L ~ 1", abs(L - 1.0) < 1e-3, f"{L:.8f}")
        x = torch.rand(16, 3, 32, 32)
        worst = 0.0
        s0 = scores(m, x, "cpu")
        for eps in (8 / 255, 36 / 255, 72 / 255):
            lo, hi = score_intervals(s0, L, eps)
            for _ in range(20):
                delta = torch.randn_like(x)
                delta = delta / delta.flatten(1).norm(dim=1).view(-1, 1, 1, 1) * eps
                s1 = scores(m, x + delta, "cpu")
                worst = max(worst, float(np.max(lo - s1)), float(np.max(s1 - hi)))
        ck(f"{arm}: random perturbations stay inside the certified score intervals", worst <= 1e-6,
           f"worst excess {worst:.2e}")
        sc = LipMarginScore(*m.head64())
        xr = x.clone().requires_grad_(True)
        g, = torch.autograd.grad(sc.decision_function_torch(m(xr)).sum(), xr)
        ck(f"{arm}: score adapter differentiable", bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0)
        gn = float(g.flatten(1).norm(dim=1).max())
        ck(f"{arm}: input-gradient norm of the score <= L", gn <= L * (1 + 1e-4), f"max {gn:.6f}")
        m.train()
        y = torch.tensor([1] * 12 + [-1] * 4)
        loss = balanced_hinge(m.score_from_features(m(x)), y, 72 / 255)
        loss.backward()
        ck(f"{arm}: loss differentiable w.r.t. head and encoder",
           m.w.grad is not None and bool(torch.isfinite(m.w.grad).all()))
        s_train = m.score_from_features(m(x)).detach().double().numpy()
        m.eval()
        ck(f"{arm}: training-time and evaluation-time scores agree",
           float(np.max(np.abs(s_train - scores(m, x, "cpu")))) < 1e-4)
    bk.set_work_dtype(prev_dtype)
    print("ALL PASS" if not fails else f"FAILURES {fails}", flush=True)
    return fails


if __name__ == "__main__":
    numpy2_compat()
    sys.exit(1 if self_test() else 0)
