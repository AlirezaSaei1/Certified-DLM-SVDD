#!/usr/bin/env python3
"""
cifar100_protocol.py: installs one (encoder, loss) configuration onto
runner.py, so that `base.train_one` / `base.evaluate_one` /
`base.run_tightness_one` train any certifiable encoder under either the
radius-integral (certified-area) or the clean DLM-SVDD loss.  Used by
exp_cifar100.py.

It mirrors what `exp_encoders.install_protocol` and exp_loss_ablation.py do:

  * encoder swap.  `base.train_one` builds its model with
        dlm.CayleyLipschitzBackbone(in_ch=, width=, feat_dim=, tau_sn=,
                                    bjorck_head=)
    and `bk.build_backbone(name, in_ch, width, feat_dim, tau_sn, bjorck_head)`
    has the same signature (for name="cayley" it is that call).  Rebinding
    the `dlm.CayleyLipschitzBackbone` attribute to an encoder factory swaps
    the encoder without changing anything else in the training loop.

  * generic checkpoint IO.  runner.py saves with `dlm.save_detector` and
    reloads with `dlm.load_detector`, both of which assume a built-in encoder
    of certifier.py.  They are wrapped to store `backbone_kwargs` in the
    metadata and to rebuild any registered encoder on load, like
    `bk.save_detector` / `bk.load_detector_any`, but without recursing into
    the attributes being replaced.

  * clean-loss shim.  As in exp_loss_ablation.py: a zero-weight spec of the
    radius-integral shape lets the same training loop run, and the robust
    term is replaced by an exact differentiable zero, so the optimised
    objective is exactly L_clean.

  * CIFAR-100 epoch policy: 50 epochs with eval_every=2 (see `EPOCH_POLICY`).

Everything else (solver, certificate routes, selection rule, attack
constants, data protocol) is unchanged.

Usage
-----
    import cifar100_protocol as proto
    proto.install(base, dlm, bk, arm="bro", loss="radius", work_dtype="float32",
                  epochs=50, eval_every=2)

`install` is per-process and single-shot: one encoder/loss per process.
exp_cifar100.py therefore runs one configuration per subprocess.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

__version__ = "1.1-c100-protocol"

# Radius-integral is the certified-area loss; "clean" is the loss ablation.
LOSS_METHOD_NAME: Dict[str, str] = {
    "radius": "radius_integral_b0.5",
    "clean": "clean",
}

# A CIFAR-100 fine class has about 440 training samples, against about 4400 on
# CIFAR-10 / Fashion-MNIST, so 25 epochs would give far fewer optimizer
# updates.  Matching the number of updates would need about 220 epochs, but a
# pilot with 220 epochs showed that checkpoint selection almost always picked
# one of the first evaluated epochs: clean validation AUROC keeps rising while
# certified validation AUROC at eps=8/255, the first key of the selection rule,
# falls.  Training past about 50 epochs is therefore never selected.
# eval_every=2 gives 25 selection points, so the peak is resolved.
EPOCH_POLICY: Dict[str, Dict[str, int]] = {
    "cifar100": {"epochs": 50, "eval_every": 2},
}

_STATE: Dict[str, Any] = {"installed": False}


# ---------------------------------------------------------------------------
# Backbone swap
# ---------------------------------------------------------------------------

def _make_backbone_factory(dlm, bk, arm: str):
    """Return a drop-in for dlm.CayleyLipschitzBackbone that yields `arm`.

    Re-entrancy guard: bk.build_backbone("cayley") itself calls
    dlm.CayleyLipschitzBackbone, which is the attribute we are replacing.  The
    guard routes that inner call to the original class so arm="cayley" stays
    exact.

    The drop-in is a class rather than a plain function because the replaced
    attribute is also used as a *type*:

        certifier.save_detector       isinstance(backbone, CayleyLipschitzBackbone)
        backbones.backbone_name_of    isinstance(model, dlm.CayleyLipschitzBackbone)

    and isinstance() rejects a function as its second argument.  With a
    metaclass, __call__ keeps the factory behaviour, while __instancecheck__
    and __subclasscheck__ delegate to the original class, so the type tests
    give exactly the answers they would give unpatched: True for a genuine
    Cayley backbone, False for BRO/LOT/spectral.
    """
    original = dlm.CayleyLipschitzBackbone
    depth = {"n": 0}

    class _ArmFactoryMeta(type):
        def __call__(cls, *a, **kw):
            if depth["n"]:
                return original(*a, **kw)
            depth["n"] += 1
            try:
                return bk.build_backbone(arm, *a, **kw)
            finally:
                depth["n"] -= 1

        # Delegate type tests to the class we displaced.  No instance of
        # _ArmFactory is ever created, so this is the only sane answer.
        def __instancecheck__(cls, obj):
            return isinstance(obj, original)

        def __subclasscheck__(cls, sub):
            return issubclass(sub, original)

    class _ArmFactory(metaclass=_ArmFactoryMeta):
        pass

    _ArmFactory.__name__ = f"build_{arm}_backbone"
    _ArmFactory.__qualname__ = _ArmFactory.__name__
    _ArmFactory._original_cayley = original
    return _ArmFactory


# ---------------------------------------------------------------------------
# Generic checkpoint IO
# ---------------------------------------------------------------------------

def _install_checkpoint_io(dlm, bk) -> None:
    orig_save = dlm.save_detector
    orig_load = dlm.load_detector

    def save_detector(model, svdd, path, meta: Optional[dict] = None) -> None:
        meta = dict(meta or {})
        meta.setdefault("backbone", bk.backbone_name_of(model))
        meta["backbone_kwargs"] = bk.backbone_kwargs_of(model)
        meta["backbones_module_version"] = bk.__version__
        orig_save(model, svdd, path, meta=meta)

    def load_detector(path, device=None, backbone=None):
        # An explicit instance always wins; never reconstruct behind the
        # caller's back.
        if backbone is not None:
            return orig_load(path, device=device, backbone=backbone)
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(path, map_location="cpu")
        meta = blob.get("meta", {}) or {}
        kw = meta.get("backbone_kwargs")
        if kw is None:
            # Checkpoint of a built-in encoder of certifier.py.
            return orig_load(path, device=device)
        return orig_load(path, device=device, backbone=bk.rebuild_backbone(kw))

    save_detector.__name__ = "save_detector_generic"
    load_detector.__name__ = "load_detector_generic"
    dlm.save_detector = save_detector
    dlm.load_detector = load_detector


# ---------------------------------------------------------------------------
# Clean-loss shim
# ---------------------------------------------------------------------------

def _install_clean_loss(base) -> None:
    """Optimise exactly L_clean while reusing the radius-integral loop."""
    orig_method_spec = base.method_spec
    name = LOSS_METHOD_NAME["clean"]

    def method_spec(m: str):
        if m == name:
            return {
                "kind": "radius_integral",
                "beta": 0.0,
                "objective": "clean_only",
                "scientific_note": (
                    "compatibility shim; the optimized loss is exactly L_clean"
                ),
            }
        return orig_method_spec(m)

    def zero_radius_loss(model, pre, f, y, svdd, radius_scale, Lpre):
        """Exact differentiable zero; no radius-integral term is computed."""
        return f.sum() * 0.0

    base.method_spec = method_spec
    base.soft_pair_radius_loss = zero_radius_loss


# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------

def install(
    base,
    dlm,
    bk,
    *,
    arm: str,
    loss: str,
    work_dtype: str = "float32",
    epochs: Optional[int] = None,
    eval_every: Optional[int] = None,
) -> Dict[str, Any]:
    """Bind one (arm, loss) protocol into the imported modules.

    Returns the resolved settings for logging / manifest purposes.
    """
    if _STATE["installed"]:
        prev = _STATE["spec"]
        raise RuntimeError(
            f"cifar100_protocol already installed as {prev['arm']}/{prev['loss']} in "
            f"this process; run one configuration per process so the protocol "
            f"hash and the patched objective cannot drift during a run."
        )
    if loss not in LOSS_METHOD_NAME:
        raise ValueError(f"loss must be one of {sorted(LOSS_METHOD_NAME)}, got {loss!r}")
    if arm not in bk.BACKBONE_SPECS:
        raise ValueError(f"unknown arm {arm!r}; known: {bk.available_backbones()}")
    ok, msg = bk.backbone_requirement_ok(arm)
    if not ok:
        raise ImportError(msg)

    bk.set_work_dtype(getattr(torch, work_dtype))

    method = LOSS_METHOD_NAME[loss]
    dlm.CayleyLipschitzBackbone = _make_backbone_factory(dlm, bk, arm)
    _install_checkpoint_io(dlm, bk)
    if loss == "clean":
        _install_clean_loss(base)

    # Lock the method list so every phase driver iterates exactly one method
    # and the protocol hash names it.
    base.METHODS = (method,)

    if epochs is not None:
        base.CFG["epochs"] = int(epochs)
    if eval_every is not None:
        base.CFG["eval_every"] = int(eval_every)

    spec = {
        "protocol_module": __version__,
        "arm": arm,
        "arm_spec": bk.BACKBONE_SPECS[arm],
        "loss": loss,
        "method": method,
        "work_dtype": work_dtype,
        "epochs": int(base.CFG["epochs"]),
        "eval_every": int(base.CFG["eval_every"]),
        "objective": (
            "L_clean" if loss == "clean" else "L_clean + 0.5 * L_radius_integral"
        ),
    }
    _STATE.update({"installed": True, "spec": spec})
    return spec


def epoch_policy_for(dataset: str) -> Dict[str, int]:
    """Epoch/eval_every override for a dataset, or {} to keep base.CFG."""
    return dict(EPOCH_POLICY.get(str(dataset).lower(), {}))


def installed_spec() -> Optional[Dict[str, Any]]:
    return _STATE.get("spec")
