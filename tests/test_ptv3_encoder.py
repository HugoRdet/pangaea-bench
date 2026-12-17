"""PTv3 / LitePT raster encoders (needs CUDA and the point_transformer_v3 package)."""

import pytest
import torch
from hydra.utils import instantiate

pytest.importorskip("point_transformer_v3")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Triton)")

from tests.conftest import compose_cfg, no_download  # noqa: E402

BASE_RANGE = (78e6, 95e6)


def build(name, dataset="spacenet7", size=128):
    cfg = no_download(compose_cfg([
        "task=segmentation", f"dataset={dataset}", "decoder=seg_unet_generic",
        "preprocessing=seg_default", "criterion=dice", "finetune=True",
        f"encoder={name}", f"dataset.img_size={size}",
    ]))
    enc = instantiate(cfg.encoder)
    dec = instantiate(cfg.decoder, encoder=enc).cuda()
    return cfg, enc, dec


@pytest.mark.parametrize("name, strides", [
    ("e1_ptv3_b", [1, 2, 4, 8, 16]),
    ("e1_litept_b", [1, 2, 4, 8, 16]),
    ("e1_litept_s4_b", [4, 8, 16, 32, 64]),
    ("e1_ptv3_s4_b", [4, 8, 16, 32, 64]),
])
def test_base_encoder(name, strides):
    cfg, enc, dec = build(name)
    n = sum(p.numel() for p in enc.parameters())
    print(f"{name}: {n / 1e6:.1f}M")
    assert BASE_RANGE[0] < n < BASE_RANGE[1]
    assert enc.output_strides == strides
    x = {m: torch.randn(2, len(b), 1, 128, 128, device="cuda") for m, b in cfg.dataset.bands.items()}
    feats = enc({k: v[:, :, 0] for k, v in x.items()})
    for f, s, c in zip(feats, strides, enc.output_dim):
        assert f.shape == (2, c, -(-128 // s), -(-128 // s))
    out = dec(x, output_shape=(128, 128))
    assert out.shape == (2, 1, 128, 128)
    out.mean().backward()


@pytest.mark.parametrize("name, cell", [("e1_litept_b", 1), ("e1_litept_s4_b", 4)])
def test_level0_is_spatially_aligned(name, cell):
    """Level 0 of LitePT is conv-only: perturbing one input pixel must change
    level-0 features only around that pixel's cell (checks the 2D write-back)."""
    cfg, enc, _ = build(name, size=64)
    enc = enc.cuda().eval()
    x = torch.randn(1, 3, 64, 64, device="cuda")
    y, xx = 37, 21
    x2 = x.clone()
    x2[0, :, y, xx] += 10.0
    with torch.no_grad():
        d = (enc({"optical": x2})[0] - enc({"optical": x})[0]).abs().sum(1)[0]
    changed = torch.nonzero(d > 1e-4)
    assert len(changed) > 0
    cy, cx = y // cell, xx // cell
    # stem 5x5 + 2 conv blocks of 3x3 -> radius <= 4 cells
    assert (changed[:, 0] - cy).abs().max() <= 4 and (changed[:, 1] - cx).abs().max() <= 4
    assert d[cy, cx] > 0


def test_multimodal_input_channels():
    cfg, enc, dec = build("e1_ptv3_b", dataset="sen1floods11", size=64)
    x = {m: torch.randn(1, len(b), 1, 64, 64, device="cuda") for m, b in cfg.dataset.bands.items()}
    assert dec(x, output_shape=(64, 64)).shape == (1, 2, 64, 64)
