"""E1 from-scratch encoders: build, run with the generic UNet decoder, report sizes."""

import pytest
import torch
from hydra.utils import instantiate

from tests.conftest import compose_cfg, no_download

E1_ENCODERS = [
    "e1_vit_b", "e1_swin_b", "e1_resnet_b", "e1_unet_b",
    "e1_vit_s", "e1_swin_t", "e1_resnet_s", "e1_unet_s",
]
BASE_RANGE = (78e6, 95e6)  # ~86M +- 10%


def n_params(m):
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("dataset", ["spacenet7", "sen1floods11"])
@pytest.mark.parametrize("name", E1_ENCODERS)
def test_e1_encoder(name, dataset):
    cfg = no_download(compose_cfg([
        "task=segmentation", f"dataset={dataset}", "decoder=seg_unet_generic",
        "preprocessing=seg_default", "criterion=dice", "finetune=True",
        f"encoder={name}", "dataset.img_size=256",
    ]))
    enc = instantiate(cfg.encoder)
    n = n_params(enc)
    print(f"{name} {dataset}: {n / 1e6:.1f}M")
    if name.endswith("_b"):
        assert BASE_RANGE[0] < n < BASE_RANGE[1], f"{name}: {n / 1e6:.1f}M"
    dec = instantiate(cfg.decoder, encoder=enc)
    x = {m: torch.randn(1, len(b), 1, 256, 256) for m, b in cfg.dataset.bands.items()}
    out = dec(x, output_shape=(256, 256))
    assert out.shape == (1, int(cfg.dataset.num_classes), 256, 256)
    out.mean().backward()
    assert all(p.grad is not None for p in enc.parameters() if p.requires_grad)
