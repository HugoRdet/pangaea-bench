"""Generic UNet decoder: builds and runs with every from-scratch backbone family."""

import pytest
import torch
import torch.nn as nn
from hydra.utils import instantiate

from pangaea.decoders.unet_generic import SegMTUNetGeneric, SegUNetGeneric
from pangaea.encoders.base import Encoder
from tests.conftest import compose_cfg, no_download

SN7 = [
    "task=segmentation",
    "dataset=spacenet7",
    "decoder=seg_unet_generic",
    "preprocessing=seg_default",
    "criterion=dice",
    "finetune=True",
]


def build(overrides):
    cfg = no_download(compose_cfg(overrides))
    encoder = instantiate(cfg.encoder)
    return cfg, instantiate(cfg.decoder, encoder=encoder)


def run(decoder, bands, size, T=1, B=2):
    x = {m: torch.randn(B, len(b), T, size, size) for m, b in bands.items()}
    out = decoder(x, output_shape=(size, size))
    out.mean().backward()
    return out


@pytest.mark.parametrize(
    "encoder, extra, expected_strides",
    [
        ("unet_encoder", [], [1, 2, 4, 8, 16]),
        ("resnet50_scratch", ["encoder.depth=18"], [4, 8, 16, 32]),
        # ViT goes through the 4x/2x/1x/0.5x neck: 16 -> 4, 8, 16, 32
        ("vit_scratch", ["encoder.input_size=256"], [4, 8, 16, 32]),
    ],
)
def test_single_temporal(encoder, extra, expected_strides):
    cfg, dec = build(SN7 + [f"encoder={encoder}"] + extra)
    assert sorted(2**k for k in dec.level_log2) == expected_strides
    size = int(cfg.encoder.input_size)
    out = run(dec, cfg.dataset.bands, size)
    assert out.shape == (2, 1, size, size)
    # decoder ends at full resolution: every block down to stride 1 exists
    assert set(dec.blocks.keys()) == {str(k) for k in range(max(dec.level_log2))}


def test_decoder_widths_do_not_depend_on_backbone():
    _, d1 = build(SN7 + ["encoder=resnet50_scratch", "encoder.depth=18"])
    _, d2 = build(SN7 + ["encoder=resnet50_scratch", "encoder.depth=50"])
    blocks = lambda d: sum(p.numel() for p in d.blocks.parameters())  # noqa: E731
    assert blocks(d1) == blocks(d2)


class _StridedEncoder(Encoder):
    """Toy encoder declaring output_strides (no probe pass), coarse-first order."""

    def __init__(self):
        super().__init__(
            model_name="toy",
            encoder_weights=None,
            input_bands={"optical": ["B4", "B3", "B2"]},
            input_size=64,
            embed_dim=0,
            output_dim=[48, 24],
            output_layers=None,
            multi_temporal=False,
            multi_temporal_output=False,
            pyramid_output=True,
            download_url=None,
        )
        self.output_strides = [8, 2]
        self.c8 = nn.Conv2d(3, 48, 8, stride=8)
        self.c2 = nn.Conv2d(3, 24, 2, stride=2)

    def forward(self, x):
        x = x["optical"]
        return [self.c8(x), self.c2(x)]

    def load_encoder_weights(self, logger):
        pass


def test_declared_strides_and_odd_sizes():
    dec = SegUNetGeneric(_StridedEncoder(), num_classes=3, finetune=True)
    assert dec.level_log2 == [3, 1]
    out = run(dec, {"optical": [0, 1, 2]}, 64)
    assert out.shape == (2, 3, 64, 64)
    # label size that is not a multiple of the strides
    x = {"optical": torch.randn(1, 3, 1, 64, 64)}
    assert dec(x, output_shape=(61, 63)).shape == (1, 3, 61, 63)


@pytest.mark.parametrize("strategy", ["ltae", "linear", "mean"])
def test_multi_temporal(strategy):
    cfg, dec = build(
        [
            "task=segmentation",
            "dataset=pastis",
            "decoder=seg_unet_generic_mt_ltae",
            "preprocessing=seg_default",
            "criterion=cross_entropy",
            "finetune=True",
            "encoder=resnet50_scratch",
            "encoder.depth=18",
            "encoder.input_size=128",
            f"decoder.multi_temporal_strategy={strategy}",
        ]
    )
    assert isinstance(dec, SegMTUNetGeneric)
    T = int(cfg.dataset.multi_temporal)
    out = run(dec, cfg.encoder.input_bands, 128, T=T)
    assert out.shape == (2, int(cfg.dataset.num_classes), 128, 128)
