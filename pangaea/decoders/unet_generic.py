"""Backbone-agnostic UNet decoder.

PANGAEA's ``seg_unet`` only works with its own UNet encoder: it reads
``encoder.topology``, expects a full-resolution first level with exact 2x steps
and never upsamples its output. This decoder works with any encoder that returns
a list of 2D feature maps (ViT, Swin, ResNet, UNet, point backbones scattered
back to a grid, ...), so that the decoder is the same for every backbone.

How it works:

1. Each encoder level is assigned a stride (input size / feature size), either
   from ``encoder.output_strides`` when the encoder declares it, or from one
   dummy forward pass at build time. Non-pyramid encoders (ViT) first go through
   the same 4x / 2x / 1x / 0.5x rescaling neck as UPerNet.
2. Every level is projected by a 1x1 conv to a fixed width that depends only on
   its stride (``widths[log2(stride)]``), so the decoder widths do not depend on
   the backbone's channel counts.
3. Starting from the coarsest level, the decoder upsamples by 2 at each step
   down to stride 1 (full input resolution). At each stride it concatenates the
   projected encoder level if one exists (skip connection), then applies a
   conv-BN-ReLU x2 block. Strides without an encoder level (for example 1 and 2
   for stride-4 backbones) get plain upsampling followed by the same block.
4. A 1x1 conv gives the logits, which are resized to the label size if needed.

``SegMTUNetGeneric`` runs a single-temporal encoder on each frame and fuses the
frames with one L-TAE per level, applied after the projection, at that level's
width.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from pangaea.decoders.base import Decoder
from pangaea.decoders.ltae import LTAE2d
from pangaea.decoders.upernet import Feature2Pyramid
from pangaea.encoders.base import Encoder

# widths[i] is the decoder width at stride 2**i (1, 2, 4, 8, 16, 32, 64)
DEFAULT_WIDTHS = (32, 32, 64, 128, 256, 512, 512)


def conv_bn_relu(in_ch: int, out_ch: int, kernel_size: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=False),
        nn.SyncBatchNorm(out_ch),
        nn.ReLU(inplace=True),
    )


class DoubleConv(nn.Sequential):
    """(conv 3x3 => BN => ReLU) * 2"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(conv_bn_relu(in_ch, out_ch), conv_bn_relu(out_ch, out_ch))


class SegUNetGeneric(Decoder):
    """UNet decoder that works with any encoder.

    Args:
        encoder (Encoder): encoder returning a list of (B, C_i, H_i, W_i) maps.
        num_classes (int): number of output channels.
        finetune (bool): train the encoder too. Must be True for scratch runs.
        widths (list[int]): decoder width at each stride 2**i, i = 0, 1, 2, ...
        upsample_mode (str): "bilinear" or "nearest" for the 2x upsampling steps.
        in_channels (list[int] | None): override the encoder's output_dim.
        probe_size (int | None): spatial size of the dummy input used to find the
            level strides. Defaults to encoder.input_size.
    """

    def __init__(
        self,
        encoder: Encoder,
        num_classes: int,
        finetune: bool,
        widths: list[int] = DEFAULT_WIDTHS,
        upsample_mode: str = "bilinear",
        in_channels: list[int] | None = None,
        probe_size: int | None = None,
    ):
        super().__init__(encoder=encoder, num_classes=num_classes, finetune=finetune)
        self.model_name = "UNetGeneric"
        self.align_corners = False
        self.upsample_mode = upsample_mode
        self.widths = list(widths)

        if not self.finetune:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # ---- 1. channels and strides of each encoder level ----
        level_channels, level_strides = self._probe_encoder(in_channels, probe_size)

        # non-pyramid encoders (ViT): same rescaling neck as UPerNet. The neck
        # always targets the patch-16 pyramid (strides 4, 8, 16, 32), so a
        # finer-patch ViT feeds the decoder at the same strides: patch 16 ->
        # x4, x2, x1, x0.5; patch 8 -> x2, x1, x0.5, x0.25; patch 4 -> x1,
        # x0.5, x0.25, x0.125.
        if getattr(self.encoder, "pyramid_output", True):
            self.neck = None
        else:
            n = len(level_channels)
            scales = [4, 2, 1, 0.5]
            targets = [16 / scales[int(i / n * 4)] for i in range(n)]
            rescales = [s / t for s, t in zip(level_strides, targets)]
            self.neck = Feature2Pyramid(embed_dim=level_channels, rescales=rescales)
            level_strides = [s / r for s, r in zip(level_strides, rescales)]

        level_log2 = []
        for s in level_strides:
            k = round(math.log2(s))
            if abs(2**k - s) / s > 0.05:
                raise ValueError(
                    f"Encoder level stride {s:.3f} is not a power of 2 "
                    f"(strides: {level_strides})."
                )
            if k >= len(self.widths):
                raise ValueError(
                    f"Stride {2**k} has no decoder width; widths={self.widths}."
                )
            level_log2.append(k)
        self.level_log2 = level_log2
        self.level_channels = level_channels

        # ---- 2. 1x1 projections to fixed widths ----
        self.proj = nn.ModuleList(
            conv_bn_relu(c, self.widths[k], kernel_size=1)
            for c, k in zip(level_channels, level_log2)
        )

        # ---- 3. top-down path from the coarsest stride to stride 1 ----
        self.top = max(level_log2)
        self.has_skip = [k in level_log2 for k in range(self.top + 1)]
        self.blocks = nn.ModuleDict()
        for k in range(self.top - 1, -1, -1):
            in_ch = self.widths[k + 1] + (self.widths[k] if self.has_skip[k] else 0)
            self.blocks[str(k)] = DoubleConv(in_ch, self.widths[k])

        # ---- 4. classifier ----
        self.conv_seg = nn.Conv2d(self.widths[0], num_classes, kernel_size=1)

    # ------------------------------------------------------------------ setup
    @torch.no_grad()
    def _probe_encoder(
        self, in_channels: list[int] | None, probe_size: int | None
    ) -> tuple[list[int], list[float]]:
        """Returns (channels, stride) of each encoder output level."""
        enc = self.encoder
        strides = getattr(enc, "output_strides", None)
        channels = in_channels
        if channels is None and strides is not None:
            channels = enc.output_dim
            if isinstance(channels, int):
                channels = [channels] * len(strides)
        if channels is not None and strides is not None:
            return list(channels), [float(s) for s in strides]

        # one dummy forward pass on CPU, in eval mode so BN stats are untouched
        size = probe_size or enc.input_size
        x = {
            m: torch.zeros(1, len(b), size, size)
            for m, b in enc.input_bands.items()
        }
        was_training = enc.training
        enc.eval()
        try:
            feats = self._encode(x)
        finally:
            enc.train(was_training)
        probed_channels = [f.shape[1] for f in feats]
        probed_strides = [size / f.shape[-1] for f in feats]
        if in_channels is not None and list(in_channels) != probed_channels:
            raise ValueError(
                f"in_channels={in_channels} but encoder returns {probed_channels}"
            )
        return probed_channels, probed_strides

    def _encode(self, x: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """Encoder forward on (B, C, H, W) inputs, with or without grads."""
        if self.finetune:
            feats = self.encoder(x)
        else:
            with torch.no_grad():
                feats = self.encoder(x)
        feats = list(feats)
        if feats and feats[0].dim() == 5:  # (B C T=1 H W)
            feats = [f.squeeze(2) for f in feats]
        return feats

    # ---------------------------------------------------------------- forward
    def project(self, feats: list[torch.Tensor]) -> dict[int, torch.Tensor]:
        """Applies the neck and the projections; returns {log2 stride: map}."""
        if self.neck is not None:
            feats = list(self.neck(feats))
        levels: dict[int, torch.Tensor] = {}
        for f, k, proj in zip(feats, self.level_log2, self.proj):
            f = proj(f)
            levels[k] = levels[k] + f if k in levels else f
        return levels

    def decode(
        self, levels: dict[int, torch.Tensor], output_shape: tuple[int, int]
    ) -> torch.Tensor:
        H, W = output_shape
        x = levels[self.top]
        for k in range(self.top - 1, -1, -1):
            if self.has_skip[k]:
                size = levels[k].shape[-2:]
            else:
                size = (math.ceil(H / 2**k), math.ceil(W / 2**k))
            x = F.interpolate(
                x,
                size=size,
                mode=self.upsample_mode,
                align_corners=None if self.upsample_mode == "nearest" else False,
            )
            if self.has_skip[k]:
                x = torch.cat([x, levels[k]], dim=1)
            x = self.blocks[str(k)](x)
        output = self.conv_seg(x)
        if output.shape[-2:] != (H, W):
            output = F.interpolate(output, size=(H, W), mode="bilinear")
        return output

    def forward(
        self, img: dict[str, torch.Tensor], output_shape: torch.Size | None = None
    ) -> torch.Tensor:
        """img[modality] has shape (B C T=1 H W); returns (B num_classes H' W')."""
        if output_shape is None:
            output_shape = img[list(img.keys())[0]].shape[-2:]
        feats = self._encode({k: v[:, :, 0, :, :] for k, v in img.items()})
        return self.decode(self.project(feats), tuple(output_shape))


class SegMTUNetGeneric(SegUNetGeneric):
    """Generic UNet decoder for multi-temporal inputs.

    The single-temporal encoder runs on each of the T frames. Each level is
    projected per frame, then one L-TAE per level fuses the T frames at that
    level's width (instead of UPerNet's single L-TAE on padded channels).

    Args:
        multi_temporal (int): number of frames T.
        multi_temporal_strategy (str): "ltae", "linear" (learned weights over
            T) or "mean".
        ltae_n_head (int): L-TAE heads; every width must be divisible by it.
    """

    def __init__(
        self,
        encoder: Encoder,
        num_classes: int,
        finetune: bool,
        multi_temporal: int,
        multi_temporal_strategy: str = "ltae",
        widths: list[int] = DEFAULT_WIDTHS,
        upsample_mode: str = "bilinear",
        in_channels: list[int] | None = None,
        probe_size: int | None = None,
        ltae_n_head: int = 16,
    ):
        if encoder.multi_temporal:
            raise NotImplementedError(
                "SegMTUNetGeneric expects a single-temporal encoder applied per frame."
            )
        super().__init__(
            encoder=encoder,
            num_classes=num_classes,
            finetune=finetune,
            widths=widths,
            upsample_mode=upsample_mode,
            in_channels=in_channels,
            probe_size=probe_size,
        )
        self.model_name = "UNetGeneric_MT"
        self.multi_temporal = multi_temporal
        self.multi_temporal_strategy = multi_temporal_strategy

        ks = sorted(set(self.level_log2))
        if multi_temporal_strategy == "ltae":
            self.tmap = nn.ModuleDict(
                {
                    str(k): LTAE2d(
                        positional_encoding=False,
                        in_channels=self.widths[k],
                        n_head=ltae_n_head,
                        mlp=[self.widths[k], self.widths[k]],
                        d_model=self.widths[k],
                    )
                    for k in ks
                }
            )
        elif multi_temporal_strategy == "linear":
            self.tmap = nn.ModuleDict(
                {str(k): nn.Linear(multi_temporal, 1) for k in ks}
            )
        elif multi_temporal_strategy == "mean":
            self.tmap = None
        else:
            raise ValueError(f"Unknown multi_temporal_strategy {multi_temporal_strategy}")

    def forward(
        self, img: dict[str, torch.Tensor], output_shape: torch.Size | None = None
    ) -> torch.Tensor:
        """img[modality] has shape (B C T H W); returns (B num_classes H' W')."""
        if output_shape is None:
            output_shape = img[list(img.keys())[0]].shape[-2:]
        T = img[list(img.keys())[0]].shape[2]

        per_frame = [
            self.project(self._encode({k: v[:, :, t] for k, v in img.items()}))
            for t in range(T)
        ]
        levels = {}
        for k in per_frame[0]:
            f = torch.stack([p[k] for p in per_frame], dim=2)  # (B C T H W)
            if self.multi_temporal_strategy == "ltae":
                f = self.tmap[str(k)](f)
            elif self.multi_temporal_strategy == "linear":
                f = self.tmap[str(k)](f.permute(0, 1, 3, 4, 2)).squeeze(-1)
            else:
                f = f.mean(dim=2)
            levels[k] = f
        return self.decode(levels, tuple(output_shape))
