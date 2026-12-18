"""Shape tests for every model + checkpoint round-trips (incl. notebook-style pickles).

    python -m pytest tests -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stfusion.checkpoint import load_model, save_checkpoint  # noqa: E402
from stfusion.models import (ALL_SR_MODELS, NEEDS_REFERENCES, PAPER_LABELS, build_model,  # noqa: E402
                             count_parameters, legacy_class_map)

REFS = dict(hr=torch.rand(7, 1, 256, 256), lr=torch.rand(7, 1, 64, 64))

# Parameter counts printed by inferencia.ipynb for the Colab checkpoints.
NOTEBOOK_PARAMS = {"SwinIR": 1_883_056, "SwinIR_boost": 3_748_808, "SRCNN": 8_129, "EDSR": 3_002_753,
                   "SRResNet": 935_043, "SRCNNSE": 8_769, "RCAN": 5_491_973, "STFusionNet": 1_597_673}


@pytest.mark.parametrize("name", ALL_SR_MODELS + ["Bicubic"])
def test_forward_shape(name):
    m = build_model(name, scale=4, hr_size=256, refs=REFS if name in NEEDS_REFERENCES else None).eval()
    with torch.no_grad():
        y = m(torch.rand(2, 1, 64, 64))
    assert y.shape == (2, 1, 256, 256)


@pytest.mark.parametrize("name", sorted(NOTEBOOK_PARAMS))
def test_param_count_matches_notebook(name):
    m = build_model(name, scale=4, hr_size=256, refs=REFS if name in NEEDS_REFERENCES else None)
    assert count_parameters(m) == NOTEBOOK_PARAMS[name]


@pytest.mark.parametrize("name", ["SRCNN", "STFusionNet", "SwinIR_boost", "SwinTextureNetTT", "SwinCTextureFusion",
                                  "SwinCTextureFusion_noref"])
def test_checkpoint_roundtrip(tmp_path, name):
    m = build_model(name, refs=REFS if name in NEEDS_REFERENCES else None).eval()
    p = str(tmp_path / "best.pt")
    save_checkpoint(p, m, name, {}, 4, 256)
    m2, info = load_model(p, refs=REFS if name in NEEDS_REFERENCES else None)
    x = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x), atol=1e-5)
    assert info["model_name"] == name
    if name in NEEDS_REFERENCES:  # the (possibly large) reference pool is not stored in the checkpoint
        assert not any("ct_ref" in k for k in torch.load(p, weights_only=False)["state_dict"])
        with pytest.raises(ValueError):
            load_model(p)


def test_retrieval_excludes_own_patient():
    from stfusion.models.retrieval import select_most_similar
    refs = torch.rand(6, 1, 8, 8)
    group = torch.tensor([0, 0, 1, 1, 2, 2])
    x = refs[[0, 3]].clone()                       # exact copies of references of patients 0 and 1
    idx, _ = select_most_similar(x, refs, refs)
    assert idx.tolist() == [0, 3]                  # without exclusion: retrieves itself
    idx, _ = select_most_similar(x, refs, refs, group, torch.tensor([0, 1]))
    assert group[idx[0]] != 0 and group[idx[1]] != 1


def test_legacy_notebook_pickle(tmp_path):
    """Simulate `torch.save(model, 'model_X.pth')` executed in a notebook (classes in __main__)."""
    import __main__
    m = build_model("STFusionNet", refs=REFS).eval()
    # legacy STFusionNet kept the references as plain attributes, not buffers
    for k in ("ct_ref_normal", "ct_ref_downsampled"):
        t = m._buffers.pop(k)
        m.__dict__[k] = t
    classes = legacy_class_map()
    saved = {}
    try:
        for n, c in classes.items():
            saved[n] = c.__module__
            c.__module__ = "__main__"
            setattr(__main__, n, c)
        p = str(tmp_path / "model_STFusionNet.pth")
        torch.save(m, p)
    finally:
        for n, c in classes.items():
            c.__module__ = saved[n]
            if hasattr(__main__, n):
                delattr(__main__, n)
    m2, info = load_model(p)
    assert info["legacy"] and info["model_name"] == "STFusionNet"
    assert "ct_ref_normal" in m2._buffers
    x = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x), atol=1e-5)


def test_labels_cover_models():
    assert set(ALL_SR_MODELS) <= set(PAPER_LABELS)


def test_texture_transfer_v2():
    """v2 starts exactly as SwinIR (zero-init fusion), copies HR texture from the matched location and never
    uses a reference of the input's own patient."""
    torch.manual_seed(0)
    refs = dict(hr=torch.rand(6, 1, 256, 256), lr=torch.rand(6, 1, 64, 64), group=torch.tensor([0, 0, 1, 1, 2, 2]))
    m = build_model("SwinTextureNetTT", {"top_k": 2}, refs=refs).eval()
    base = build_model("SwinIR")
    base.load_state_dict(m.swin.state_dict())
    base.eval()
    x = refs["lr"][[0, 3]].clone()
    with torch.no_grad():
        assert torch.allclose(m(x), base(x), atol=1e-5)          # zero-init fusion -> identical to SwinIR
        idx = m._retrieve(x, torch.tensor([0, 1]))
        assert all(refs["group"][j] != g for row, g in zip(idx, (0, 1)) for j in row)
        tex, conf = m.transfer(x, torch.tensor([0, 1]))
        assert tex.shape == (2, 64, 64, 64) and conf.shape == (2, 1, 64, 64)
    m2 = build_model("SwinTextureNetTT", {"top_k": 2}, refs=refs).train()
    y = m2(x, exclude=torch.tensor([0, 1]))
    y.mean().backward()
    assert m2.tex_enc[0].weight.grad is not None                # texture branch receives gradients


def test_swin_ctextureFusion_reference_branch():
    """Figure-1 design: HR reference retrieved by PSNR at LR (never the own patient), fused at x2 and x4; the
    output depends on the reference; ablations: random reference and no reference branch."""
    from stfusion.models.swin_ctf import SwinCTextureFusion
    torch.manual_seed(0)
    refs = dict(hr=torch.rand(6, 1, 256, 256), lr=torch.rand(6, 1, 64, 64), group=torch.tensor([0, 0, 1, 1, 2, 2]))
    small = dict(depths=((2,), (2,), (2,)), num_heads=((4,), (4,), (4,)))
    m = build_model("SwinCTextureFusion", small, refs=refs).eval()
    assert m.uses_references and m.ref_mode == "psnr"
    x = refs["lr"][[0, 3]].clone()
    with torch.no_grad():
        idx, ref = m.select_reference(x)
        assert idx.tolist() == [0, 3] and ref.shape == (2, 1, 256, 256)       # HR reference, not LR
        idx, _ = m.select_reference(x, torch.tensor([0, 1]))
        assert refs["group"][idx[0]] != 0 and refs["group"][idx[1]] != 1
        y1 = m(x, exclude=torch.tensor([0, 1]))
        m.ct_ref_normal.mul_(0)                                                 # change the HR references
        y2 = m(x, exclude=torch.tensor([0, 1]))
    assert y1.shape == (2, 1, 256, 256) and not torch.allclose(y1, y2)          # the reference is actually used
    r = build_model("SwinCTextureFusion_randref", small, refs=refs).eval()
    for _ in range(5):
        idx, _ = r.select_reference(x, torch.tensor([0, 1]))
        assert refs["group"][idx[0]] != 0 and refs["group"][idx[1]] != 1
    n = build_model("SwinCTextureFusion_noref", small)
    assert not n.uses_references and not hasattr(n, "ref_conv1")
    assert count_parameters(n) < count_parameters(m)
    e = build_model("SwinCTextureFusion_noedge", small, refs=refs)
    assert e.stage1.conv_in.in_channels == 1
    t = build_model("SwinCTextureFusion", dict(small, use_checkpoint=True), refs=refs).train()
    t(x, exclude=torch.tensor([0, 1])).mean().backward()
    assert t.ref_conv1[0].weight.grad is not None and t.ref_conv2[0].weight.grad is not None
