#!/usr/bin/env python3
"""
exp_floor_ablation.py: ablation of the floor tau_sn of the safe normalization
(Table 6; BRO encoder, Fashion-MNIST and CIFAR-10).

The encoder is built in exp_encoders.train_one_backbone with
tau_sn = runner.CFG["tau_sn"].  This script sets that entry at run time and then
calls the main() of exp_encoders.py.  Data splits, schedule, checkpoint rule,
certificate, evaluation and attack protocol are unchanged.

Each value has its own folder <out-root>/tau_<value>, so a folder never mixes
two values (a guard file refuses it).  After training, every stored detector
is loaded once and its tau_sn is compared with the requested value.

Usage (from src/)
-----------------
    # one process per value; the paper uses 0.05, 0.5, 1, 2, 4 and 8
    python3 ablations/exp_floor_ablation.py --tau 0.5 --out-root runs/floor --work-dtype float32

    # tiny rehearsal on a few samples (not a result)
    python3 ablations/exp_floor_ablation.py --tau 0.5 --out-root runs/floor --work-dtype float32 --smoke

    # table over every value found under --out-root, with the value selected on
    # validation data marked; includes the CIFAR-100 runs of
    # exp_floor_ablation_cifar100.py when they are under the same --out-root
    python3 ablations/exp_floor_ablation.py --table --out-root runs/floor

Re-running the same command resumes (training resumes at epoch granularity and
the attacks at batch granularity).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import mean, median
from typing import List, Optional

HERE = Path(__file__).resolve().parent
# The scripts are grouped in folders under src/.  Make every folder importable.
for _dir in (HERE, *(HERE.parent / _n for _n in ('core', 'experiments', 'baselines', 'ablations', 'heldout'))):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

VERSION = "1.2-floor-ablation"
BACKBONE = "bro"
METHOD = "radius_integral_b0.5"
DATASETS = ("fashionmnist", "cifar10")              # the datasets this script runs
TABLE_DATASETS = DATASETS + ("cifar100",)           # CIFAR-100 runs come from exp_floor_ablation_cifar100.py
C100_ARM = "dlm_bro_radius"
EXPECTED_RUNS = {"fashionmnist": 30, "cifar10": 30, "cifar100": 300}
DS_LABEL = {"fashionmnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
PHASES = ("train", "eval", "diagnostics", "tightness", "report")


def tau_dir(out_root: Path, tau: float, smoke: bool) -> Path:
    return out_root / (f"tau_{tau:g}" + ("_smoke" if smoke else ""))


def fnum(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0", "yes")


# ---------------------------------------------------------------------------
# GPU linear-algebra backend
# ---------------------------------------------------------------------------
# The BRO layers call torch.linalg.solve on the GPU.  PyTorch has two GPU
# backends for it (MAGMA and cuSOLVER); on some GPU / PyTorch combinations one of
# them has no code for the device ("no kernel image is available").  Each
# candidate is tried in a separate process, with the functions and the matrix
# sizes the encoders use, and the first one that works is selected
# (cuSOLVER first).  Both backends solve the same linear systems; they differ
# only in rounding.

_PROBE = r"""
import sys, torch
lib = sys.argv[1]
if lib != "default":
    torch.backends.cuda.preferred_linalg_library(lib)
d = "cuda"
x = torch.randn(64, 64, device=d); (x @ x).sum().item()
torch.nn.functional.conv2d(torch.randn(2, 3, 8, 8, device=d), torch.randn(4, 3, 3, 3, device=d), padding=1).sum().item()
torch.fft.fft2(torch.randn(2, 3, 8, 8, device=d)).abs().sum().item()
torch.fft.irfft2(torch.fft.rfft2(torch.randn(2, 3, 8, 8, device=d))).sum().item()
print("BASIC_OK", flush=True)
C = (torch.complex64, torch.complex128, torch.float32, torch.float64)
name = lambda dt: str(dt).split(".")[-1]
# PyTorch picks a different routine depending on matrix size and batch size, so
# the sizes of the real layers have to be covered (batches of 64x64 to 256x256
# systems), not only small ones.
for n, batches in ((4, (1, 2, 160)), (16, (1, 2, 160)), (33, (2, 160)), (64, (2, 48, 160)),
                   (128, (1, 2, 48, 160)), (256, (1, 2, 48, 160)), (600, (1, 3))):
    for b in batches:
        for dt in C:
            print(f"CASE solve n={n} batch={b} {name(dt)}", flush=True)
            A = torch.randn(b, n, n, dtype=dt, device=d) + n * torch.eye(n, dtype=dt, device=d)
            B = torch.randn(b, n, 2 * n, dtype=dt, device=d)
            torch.linalg.solve(A, B).abs().sum().item()
            del A, B
print("SOLVE_OK", flush=True)
for shape in ((64, 1024), (1024, 64), (64, 48), (16, 8, 6), (48, 64, 64), (2, 256, 256)):
    for dt in C:
        print(f"CASE svd shape={shape} {name(dt)}", flush=True)
        A = torch.randn(*shape, dtype=dt, device=d)
        torch.linalg.svdvals(A).sum().item()
        torch.linalg.matrix_norm(A, ord=2).sum().item()
        del A
print("ALL_OK", flush=True)
"""


def gpu_report() -> str:
    import torch
    cap = ".".join(map(str, torch.cuda.get_device_capability(0)))
    return (f"torch {torch.__version__} (CUDA {torch.version.cuda}) | GPU {torch.cuda.get_device_name(0)} "
            f"(capability {cap}) | build supports {' '.join(torch.cuda.get_arch_list())}")


def choose_linalg(requested: str) -> str:
    """Return the backend to use ('default', 'cusolver' or 'magma')."""
    import subprocess
    # cuSOLVER first: it is NVIDIA's own library and exists for every GPU the CUDA
    # version supports, so every session and every GPU type uses the same backend.
    cands = ("cusolver", "default", "magma") if requested == "auto" else (requested,)
    seen = {}
    for lib in cands:
        r = subprocess.run([sys.executable, "-c", _PROBE, lib], capture_output=True, text=True)
        seen[lib] = (r.stdout, r.stderr)
        tail = (r.stderr.strip().splitlines() or [""])[-1][:160]
        last = ([ln for ln in r.stdout.splitlines() if ln.startswith("CASE")] or ["before the first case"])[-1]
        print(f"[linalg] {lib:8s}: {'works' if 'ALL_OK' in r.stdout else 'FAILS'}"
              + ("" if "ALL_OK" in r.stdout else f" at: {last} | {tail}"), flush=True)
        if "ALL_OK" in r.stdout:
            return lib
    if not any("BASIC_OK" in o for o, _ in seen.values()):
        sys.exit("[linalg] even basic GPU operations fail: the installed PyTorch has no code for this GPU.\n"
                 f"         {gpu_report()}\n"
                 "         Use another GPU type or reinstall PyTorch.")
    sys.exit(f"[linalg] no GPU linear-algebra backend works on this machine.\n         {gpu_report()}")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(a) -> None:
    import exp_encoders as enc

    cfg = enc.base.CFG
    if "tau_sn" not in cfg:
        sys.exit('the runner configuration has no entry "tau_sn"; this script does not apply')
    default_tau = float(cfg["tau_sn"])
    tau = float(a.tau)
    if not (tau > 0.0):
        sys.exit("--tau must be positive")
    root = tau_dir(a.out_root, tau, a.smoke)
    root.mkdir(parents=True, exist_ok=True)
    guard = root / "tau_sn.json"
    want = {"tau_sn": tau, "work_dtype": a.work_dtype, "smoke": bool(a.smoke),
            "default_tau_sn": default_tau, "script": VERSION}
    if guard.exists():
        old = json.loads(guard.read_text(encoding="utf-8"))
        for k in ("tau_sn", "work_dtype", "smoke"):
            if old.get(k) != want[k]:
                sys.exit(f"{guard}: folder was created with {k}={old.get(k)!r}, now {want[k]!r}. "
                         f"Use another --out-root.")
    else:
        guard.write_text(json.dumps({**want, "created_unix": time.time()}, indent=1), encoding="utf-8")

    cfg["tau_sn"] = tau                      # the only change to the configuration
    print(f"[tau_sn] default value {default_tau:g} -> {tau:g} | folder {root}", flush=True)

    if str(a.device).startswith("cuda"):
        import torch
        print(f"[linalg] {gpu_report()}", flush=True)
        lib = choose_linalg(a.linalg)
        if lib != "default":
            torch.backends.cuda.preferred_linalg_library(lib)
        print(f"[linalg] using backend: {lib}", flush=True)
        with (root / "linalg_backend.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"unix": time.time(), "backend": lib, "gpu": torch.cuda.get_device_name(0),
                                 "torch": torch.__version__}) + "\n")
    else:
        lib = "cpu"

    def call(phase: str) -> None:
        argv = ["exp_encoders.py", "--backbones", BACKBONE,
                "--datasets", *a.datasets, "--classes", *map(str, a.classes),
                "--seeds", *map(str, a.seeds), "--out-root", str(root),
                "--data-root", str(a.data_root), "--work-dtype", a.work_dtype,
                "--device", a.device, "--phase", phase]
        if a.smoke:
            argv.append("--smoke")
        sys.argv = argv
        enc.main()
        if float(enc.base.CFG["tau_sn"]) != tau:
            sys.exit("the runner changed tau_sn during the run; results are not usable")

    eff = root / "smoke" if a.smoke else root      # the runner's --smoke writes to <out-root>/smoke
    phases = PHASES if a.phase == "all" else (a.phase,)
    for ph in phases:
        try:
            call(ph)
        except Exception as exc:
            # A routine the probe did not cover has no code for this GPU: start again in
            # a fresh process with cuSOLVER (the runner resumes where it stopped).
            if "no kernel image" in str(exc) and a.linalg == "auto" and lib not in ("cusolver", "cpu"):
                print(f"[linalg] backend {lib} failed during {ph}: {str(exc).splitlines()[0]}\n"
                      f"[linalg] restarting with --linalg cusolver", flush=True)
                sys.stdout.flush()
                os.execv(sys.executable, [sys.executable] + a.orig_argv + ["--linalg", "cusolver"])
            raise
        if ph == "train":
            check_detectors(enc, eff, tau)

    man = json.loads((eff / "campaign_manifest.json").read_text(encoding="utf-8"))
    got = fnum((man.get("cfg") or {}).get("tau_sn"))
    if got is None or abs(got - tau) > 0.0:
        sys.exit(f"campaign_manifest.json records tau_sn={got!r}, expected {tau!r}")
    print(f"[tau_sn] finished phase(s) {', '.join(phases)} for tau_sn = {tau:g}", flush=True)


def check_detectors(enc, root: Path, tau: float) -> None:
    """Every trained detector must carry the requested floor."""
    dets = sorted((root / "backbones" / BACKBONE / "runs").glob("*/*/c*_s*/detector_v63.pt"))
    bad = []
    for dp in dets:
        model = enc.dlm.load_detector(dp, device="cpu")[0]
        t = float(model.tau_sn)
        if abs(t - tau) > 1e-12:
            bad.append((str(dp), t))
        del model
    if bad:
        sys.exit(f"detectors with a different tau_sn than {tau:g}: {bad[:5]}")
    print(f"[tau_sn] checked {len(dets)} detectors: all have tau_sn = {tau:g}", flush=True)


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

def table(a) -> None:
    """One table for every floor value found under --out-root: Fashion-MNIST and CIFAR-10
    (this script) and CIFAR-100 (exp_floor_ablation_cifar100.py).  The validation columns are the runner's
    own model-selection values; the floor marked * is the one they select."""
    rows, lines = [], [f"tau_sn ablation ({VERSION}); BRO encoder; mean over class-seed runs", ""]
    # tau_* folders directly under --out-root (one process per value) or deeper
    # (one folder per parallel job); folders with the same value are pooled.
    found = [p for p in a.out_root.rglob("tau_*")
             if p.is_dir() and (p / "tau_sn.json").exists() and not p.name.endswith("_smoke")]
    if not found:
        sys.exit(f"no tau_* folders in {a.out_root}")
    by_tau = {}
    for p in found:
        t = float(json.loads((p / "tau_sn.json").read_text(encoding="utf-8"))["tau_sn"])
        by_tau.setdefault(t, []).extend([p / "backbones" / BACKBONE, p / C100_ARM])
    roots = sorted(by_tau)
    head = (f"{'dataset':13s} {'tau_sn':>7s}  {'runs':>5s} {'vAUC':>6s} {'vC8':>6s} {'vC16':>6s} |"
            f"{'AUROC':>6s} {'cAUC8':>6s} {'cAUC72':>7s} {'Area':>6s} |{'att':>4s} {'R~cert':>7s} {'T_R':>5s} "
            f"{'ASR':>6s} |{'R_med':>6s} {'R_min':>6s} {'<=tau':>6s} {'viol':>5s}")
    f3 = lambda x, n=3: "--" if x is None else f"{x:.{n}f}"   # noqa: E731
    for ds in TABLE_DATASETS:
        ds_rows = []
        for tau in roots:
            arms = by_tau[tau]
            files = lambda sub, pat: sorted(q for arm in arms for q in (arm / sub).glob(pat))   # noqa: E731
            tms = []
            for p in files(Path("runs") / ds / METHOD, "c*_s*/test_metrics.json"):
                tm = json.loads(p.read_text(encoding="utf-8"))
                if all(fnum(tm.get(k)) is not None for k in ("test_auroc", "cauc_72", "cauc_area_0_72")):
                    tms.append(tm)
            sums = []
            for p in files(Path("runs") / ds / METHOD, "c*_s*/summary.json"):
                if (p.parent / "test_metrics.json").exists():
                    sums.append(json.loads(p.read_text(encoding="utf-8")))
            rc: List[float] = []
            tr: List[float] = []
            n_att = n_found = viol = 0
            n_tight = 0
            for p in files(Path("tightness") / ds / METHOD, "c*_s*/samples.csv"):
                n_tight += 1
                with p.open(newline="", encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        n_att += 1
                        c = fnum(r.get("R_cert_final"))
                        if c is not None:
                            rc.append(c)
                        viol += is_true(r.get("certificate_violation"))
                        if is_true(r.get("flip_found_combined")):
                            n_found += 1
                            fl = fnum(r.get("R_flip_combined"))
                            if c is not None and fl:
                                tr.append(c / fl)
            if not tms and not n_tight:
                continue
            reps = [json.loads(p.read_text(encoding="utf-8"))
                    for p in files(Path("diagnostics") / ds, "c*_s*/backbone_report.json")]
            g = lambda k: [x for x in (fnum(r.get(k)) for r in reps) if x is not None]  # noqa: E731
            sv = lambda k: [x for x in (fnum(r.get(k)) for r in sums) if x is not None]  # noqa: E731
            tv = lambda k: [x for x in (fnum(t.get(k)) for t in tms) if x is not None]   # noqa: E731
            val_ok = bool(sums) and all(len(sv(k)) == len(tms) for k in ("best_val_cauc8", "best_val_auroc"))
            row = {"dataset": ds, "tau_sn": tau, "runs": len(tms), "runs_expected": EXPECTED_RUNS[ds],
                   "val_auroc": mean(sv("best_val_auroc")) if sv("best_val_auroc") else None,
                   "val_cauc8": mean(sv("best_val_cauc8")) if sv("best_val_cauc8") else None,
                   "val_cauc16": mean(sv("best_val_cauc16")) if sv("best_val_cauc16") else None,
                   "val_complete": val_ok and len(tms) == EXPECTED_RUNS[ds],
                   "selected_on_validation": False,
                   "auroc": mean(tv("test_auroc")) if tms else None,
                   "cauc_8": mean(tv("cauc_8")) if tv("cauc_8") else None,
                   "cauc_72": mean(tv("cauc_72")) if tms else None,
                   "area": mean(tv("cauc_area_0_72")) if tms else None,
                   "runs_attacked": n_tight,
                   "rcert_median": median(rc) if rc else None, "T_R_median": median(tr) if tr else None,
                   "asr_radius2": n_found / n_att if n_att else None,
                   "R_pre_median": mean(g("R_pre_median")) if g("R_pre_median") else None,
                   "R_pre_min": min(g("R_pre_min")) if g("R_pre_min") else None,
                   "R_pre_frac_le_tau": max(g("R_pre_frac_le_tau")) if g("R_pre_frac_le_tau") else None,
                   "violations": viol}
            ds_rows.append(row)
        if not ds_rows:
            continue
        cand = [r for r in ds_rows if r["val_complete"]]
        if cand:                                   # the runner's own rule: cAUC@8/255, then AUROC
            max(cand, key=lambda r: (round(r["val_cauc8"], 6), r["val_auroc"]))["selected_on_validation"] = True
        lines.append(head)
        for row in ds_rows:
            star = "*" if row["selected_on_validation"] else " "
            lines.append(
                f"{DS_LABEL[ds]:13s} {row['tau_sn']:7g}{star} {row['runs']:5d} {f3(row['val_auroc']):>6s} "
                f"{f3(row['val_cauc8']):>6s} {f3(row['val_cauc16']):>6s} |{f3(row['auroc']):>6s} "
                f"{f3(row['cauc_8']):>6s} {f3(row['cauc_72']):>7s} {f3(row['area']):>6s} |{row['runs_attacked']:4d} "
                f"{f3(row['rcert_median']):>7s} {f3(row['T_R_median'], 2):>5s} {f3(row['asr_radius2']):>6s} |"
                f"{f3(row['R_pre_median']):>6s} {f3(row['R_pre_min']):>6s} {f3(row['R_pre_frac_le_tau']):>6s} "
                f"{row['violations']:5d}")
        n_done = sum(r["val_complete"] for r in ds_rows)
        lines.append(f"  * = floor selected on validation among the {n_done} value(s) with all "
                     f"{EXPECTED_RUNS[ds]} runs finished" if cand else
                     f"  no value has all {EXPECTED_RUNS[ds]} runs finished yet: no selection")
        lines.append("")
        rows += ds_rows
    lines += ["runs: class-seed runs with test metrics (30 per dataset, CIFAR-100: 300, when complete).",
              "vAUC, vC8, vC16: VALIDATION AUROC and certified AUROC at 8/255 and 16/255 of the selected epoch,",
              "  the values the runner itself selects models with.  * uses them: highest vC8, then vAUC.",
              "  The test columns to the right must not be used to choose the floor.",
              "att: runs attacked so far (R~cert, T_R, ASR and viol use only those runs).",
              "R~cert: median certified radius over the attacked inputs; T_R: median R_cert / R_flip;",
              "ASR: share of decisions changed within l2 radius 2; R_med, R_min, <=tau: pre-normalisation",
              "length (mean of the per-model medians, overall minimum, largest per-model share at or below tau_sn;",
              "  not computed for CIFAR-100)."]
    if not rows:
        sys.exit(f"no finished runs under {a.out_root}")
    dest = a.out_root / "table"
    dest.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (dest / "TAU_SN_TABLE.txt").write_text(text, encoding="utf-8")
    with (dest / "tau_sn_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(text)
    print(f"written to {str(dest).replace(str(Path.home()), '~')}: TAU_SN_TABLE.txt tau_sn_table.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--out-root", type=Path, default=Path("runs/floor"))
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("DLM_DATA_ROOT", "./data")))
    ap.add_argument("--work-dtype", choices=("float32", "float64"), default="float32",
                    help="working precision of the encoder; the paper uses float32 (default)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--classes", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--linalg", default="auto", choices=("auto", "default", "cusolver", "magma"),
                    help="GPU linear-algebra backend; auto tries cusolver, default, magma and uses the first that works")
    ap.add_argument("--phase", default="all", choices=("all",) + PHASES)
    ap.add_argument("--smoke", action="store_true", help="the runner's tiny rehearsal; not a result")
    a = ap.parse_args()
    a.orig_argv = list(sys.argv)             # the runner's calls overwrite sys.argv later
    a.out_root = a.out_root.expanduser()
    if a.table:
        table(a)
        return
    if a.tau is None:
        ap.error("--tau is required to run")
    run(a)


if __name__ == "__main__":
    main()
