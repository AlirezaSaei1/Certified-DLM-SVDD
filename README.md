# Certified Deep Large-Margin SVDD for Robust Anomaly Detection

Code for the paper "Certified Deep Large-Margin SVDD for Robust
Anomaly Detection" (IEEE SaTML 2027).

**Authors:** Alireza Dastmalchi Saei and Mohammad Mahmoody,
Computer Engineering Department, Bilkent University

**Contact:** dastmalchi@bilkent.edu.tr, m.mahmoody@bilkent.edu.tr

**Archived version (Zenodo):** https://doi.org/10.5281/zenodo.25567218

The repository contains the deterministic certificate for DLM-SVDD, the
certifiable encoders, the training code, the attacks, the baselines, and the
scripts of every experiment in the paper. An archived copy of this repository
is on Zenodo; its DOI is given in the Open Science section of the paper.

## Installation

```bash
pip install -r requirements.txt
```

The experiments were run with Python 3.12.3, PyTorch 2.14.1 (CUDA 13.0 build),
torchvision 0.29.1, NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1. Install
the PyTorch build that matches your CUDA version.

Fashion-MNIST, CIFAR-10 and CIFAR-100 are downloaded automatically through
torchvision into `./data` (or the folder in the environment variable
`DLM_DATA_ROOT`).

All commands below are run from `src/`.

## Repository structure

```
src/
  core/          code that every experiment loads
  experiments/   main experiments
  baselines/     OCSDF, certified binary classifier, median smoothing
  ablations/     training loss, floor of the normalization, unconstrained encoders
  heldout/       held-out anomaly classes and fixed operating points
```

- `core/certifier.py`: DLM-SVDD solver and the deterministic certificate.
- `core/backbones.py`: the certifiable encoders (SOC, LOT, Cayley, BRO, AOL).
- `core/runner.py`: shared training, evaluation, certification and attack code.
- `experiments/exp_encoders.py`: encoder comparison and certificate steps on
  Fashion-MNIST and CIFAR-10.
- `experiments/exp_cifar100.py`, `cifar100_protocol.py`, `cifar100_support.py`:
  the CIFAR-100 experiments.
- `baselines/exp_ocsdf.py`: OCSDF and OCSDF with labels.
- `baselines/binary_classifier.py`, `exp_binary_classifier.py`: certified
  binary classifier.
- `baselines/exp_median_smoothing.py`, `exp_median_smoothing_cifar100.py`,
  `median_smoothing_table.py`: median smoothing.
- `ablations/exp_loss_ablation.py`: clean loss against the certified-area loss.
- `ablations/exp_floor_ablation.py`, `exp_floor_ablation_cifar100.py`: floor
  of the safe normalization.
- `ablations/exp_unconstrained.py`, `unconstrained_table.py`: unconstrained
  encoders and AUROC under attack.
- `heldout/exp_heldout.py`, `exp_heldout_binary.py`, `heldout_common.py`:
  held-out anomaly classes.
- `heldout/operating_point_metrics.py`: metrics at fixed operating points.

Every script makes the five folders importable when it starts, so no
installation step or `PYTHONPATH` setting is needed.

## Protocol

- One-class protocol: each class in turn is normal, with seeds 0, 1 and 2.
  This gives 30 runs per configuration on Fashion-MNIST and CIFAR-10 and 300 on
  CIFAR-100.
- Certified AUROC is evaluated at the l2 budgets 8/255, 16/255, 36/255 and
  72/255.
- The floor of the safe normalization is `tau_sn = 4`, the value selected on
  validation data. It is the default in `core/runner.py`; the environment
  variable `DLM_TAU_SN` sets another value.
- The reported runs use single precision for the encoder (`--work-dtype
  float32`), which is the default of every script. The certificate itself is
  always computed in double precision.
- The code has two training losses for the encoder: the original DLM-SVDD
  loss (the clean margin loss) and the same loss plus the certified-area loss
  of the paper, which is the default.
- The default settings of every script are the settings of the paper.
- Every script is resumable: running the same command again continues where it
  stopped. Results and reports are written under the output folder.
- Most scripts have a `--smoke` option that runs a tiny end-to-end check. Its
  output is not a result.

## Which script produces which result

| Result in the paper | Scripts |
|---|---|
| Table I, certifiable encoders | `experiments/exp_encoders.py`, `experiments/exp_cifar100.py` |
| Table II, certificate steps | `experiments/exp_encoders.py`, `experiments/exp_cifar100.py` |
| Table III, training loss | `ablations/exp_loss_ablation.py`, `experiments/exp_cifar100.py` |
| Table IV, baselines | `baselines/exp_ocsdf.py`, `baselines/exp_binary_classifier.py`, `baselines/exp_median_smoothing.py`, `baselines/exp_median_smoothing_cifar100.py`, `experiments/exp_cifar100.py` |
| Table VI, floor of the normalization | `ablations/exp_floor_ablation.py`, `ablations/exp_floor_ablation_cifar100.py` |
| Table VII, unconstrained encoders | `ablations/exp_unconstrained.py`, `ablations/unconstrained_table.py` |
| Table VIII, held-out anomaly classes | `heldout/exp_heldout.py`, `heldout/exp_heldout_binary.py` |
| Table IX, fixed operating points | `heldout/operating_point_metrics.py` |
| Soundness and tightness | the attack phases of `exp_encoders.py`, `exp_cifar100.py`, `exp_ocsdf.py` and `exp_binary_classifier.py` |

Comments in the code use Arabic numbers for the same tables (Table 4 is
Table IV).

## Main experiments

Run these first. The later experiments read their output folders, and the
folder names below are the defaults that the later scripts expect.

### Encoders, certificate steps, soundness and tightness (Fashion-MNIST, CIFAR-10)

```bash
python3 experiments/exp_encoders.py --out-root runs/encoders
```

### OCSDF baselines

```bash
python3 baselines/exp_ocsdf.py --out-root runs/ocsdf
python3 baselines/exp_ocsdf.py --use-labeled-anomalies --out-root runs/ocsdf_labeled
```

### CIFAR-100

Five encoders, the two encoders with the clean loss, and the OCSDF versions,
on all 100 fine classes. The attacks run on every fifth class.

```bash
python3 experiments/exp_cifar100.py --phase plan --out-root runs/c100

for s in 0 1 2; do
    python3 experiments/exp_cifar100.py --phase train     --shard $s --num-shards 3 --out-root runs/c100
    python3 experiments/exp_cifar100.py --phase eval      --shard $s --num-shards 3 --out-root runs/c100
    python3 experiments/exp_cifar100.py --phase tightness --shard $s --num-shards 3 --out-root runs/c100
done

python3 experiments/exp_cifar100.py --phase report --out-root runs/c100
```

The shards can run as parallel jobs.

The defaults are the settings of the paper: all 100 fine classes for training
and evaluation, and attacks on every fifth class. Two options change the
classes. They were not used in the paper, and each setting needs its own
`--out-root`.

- `--label-mode coarse` uses the 20 superclasses as classes; training,
  evaluation and attacks then cover all 20.
- `--attack-class-step 1` attacks every class instead of every fifth.

### Certified binary classifier

```bash
python3 baselines/exp_binary_classifier.py --phase selftest
python3 baselines/exp_binary_classifier.py --phase plan
LIPM_ARMS=bro python3 baselines/exp_binary_classifier.py --phase work --out-root runs/binary_classifier
LIPM_ARMS=bro python3 baselines/exp_binary_classifier.py --phase table --out-root runs/binary_classifier
```

The paper reports the BRO encoder with the class-balanced hinge loss. Without
`LIPM_ARMS=bro` the script also runs the LOT encoder, and `LIPM_LOSS=vanilla`
selects the plain hinge loss.

### Median smoothing

```bash
python3 baselines/exp_median_smoothing.py --train-mode posthoc --sigmas 0.12 0.25 0.50 \
    --storage local --out-root runs/smoothing

python3 baselines/exp_median_smoothing_cifar100.py --phase verify --paper-root runs/smoothing --out-root runs/smoothing_cifar100
python3 baselines/exp_median_smoothing_cifar100.py --phase all    --paper-root runs/smoothing --out-root runs/smoothing_cifar100

python3 baselines/median_smoothing_table.py --root runs/smoothing --dataset fashionmnist
python3 baselines/median_smoothing_table.py --root runs/smoothing --dataset cifar10
python3 baselines/median_smoothing_table.py --root runs/smoothing_cifar100 --dataset cifar100 --dlm-base runs/c100/dlm_bro_radius
```

## Ablations

### Training loss

```bash
python3 ablations/exp_loss_ablation.py --out-root runs/loss --reference-root runs/encoders
```

### Floor of the safe normalization

One process per value. The paper uses 0.05, 0.5, 1, 2, 4 and 8.

```bash
python3 ablations/exp_floor_ablation.py --tau 0.5 --out-root runs/floor

python3 ablations/exp_floor_ablation_cifar100.py --tau 0.5 --phase train     --shard 0 --num-shards 1 --out-root runs/floor
python3 ablations/exp_floor_ablation_cifar100.py --tau 0.5 --phase eval      --shard 0 --num-shards 1 --out-root runs/floor
python3 ablations/exp_floor_ablation_cifar100.py --tau 0.5 --phase tightness --shard 0 --num-shards 1 --out-root runs/floor

python3 ablations/exp_floor_ablation.py --table --out-root runs/floor
```

### Unconstrained encoders

Needs the folders of the encoder, CIFAR-100 and smoothing runs.

```bash
python3 ablations/exp_unconstrained.py --phase verify
python3 ablations/exp_unconstrained.py --phase plan
python3 ablations/exp_unconstrained.py --phase all --unit plain_cifar10
python3 ablations/exp_unconstrained.py --phase all --unit attack_resnet50_cifar10
python3 ablations/unconstrained_table.py --root runs/unconstrained
```

`--phase plan` lists all units.

## Held-out anomaly classes and fixed operating points

### Held-out anomaly classes

Needs the folders of the encoder, OCSDF and CIFAR-100 runs.

```bash
python3 heldout/exp_heldout.py --phase verify --out-root runs/heldout
python3 heldout/exp_heldout.py --phase plan   --out-root runs/heldout
python3 heldout/exp_heldout.py --phase job    --out-root runs/heldout --workers 3 --max-hours 24
python3 heldout/exp_heldout.py --phase status --out-root runs/heldout

python3 heldout/exp_heldout_binary.py --phase plan
python3 heldout/exp_heldout_binary.py --phase work  --out-root runs/heldout_binary
python3 heldout/exp_heldout_binary.py --phase table --heldout-root runs/heldout
```

### Fixed operating points

Reads files written by `exp_heldout.py` and `exp_binary_classifier.py`.
Nothing is trained.

```bash
python3 heldout/operating_point_metrics.py --study runs/heldout \
    --binary runs/binary_classifier/paper --out runs/operating_point
```

## Options

Every script prints its options with `--help`, for example

```bash
python3 experiments/exp_encoders.py --help
```

## Names in the result files

A few names are fixed labels of the file format and appear in the code and in
the output folders:

- `detector_v63.pt` is the stored DLM-SVDD detector of a run.
- `v64` marks runs of `exp_encoders.py`, and `v65` marks runs of
  `exp_ocsdf.py`.

They carry no other meaning.

## Citation

```bibtex
@inproceedings{dastmalchisaei2027certified,
  title     = {Certified Deep Large-Margin {SVDD} for Robust Anomaly Detection},
  author    = {Dastmalchi Saei, Alireza and Mahmoody, Mohammad},
  booktitle = {IEEE Conference on Secure and Trustworthy Machine Learning (SaTML)},
  year      = {2027}
}
```

## License

MIT, see `LICENSE`.
