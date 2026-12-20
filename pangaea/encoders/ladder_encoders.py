"""Encoders for the E2 Part A ladder (ViT -> UNet), trained from scratch.

Each rung changes one thing relative to the previous one:

  ViT-B/16 (E1 ``e1_vit_b``)                       patchify, sin-cos PE, global attention
  ``FlatLadder`` tokenizer="convstem"              + conv stem (Xiao et al. 2021, one block fewer)
  ``FlatLadder`` mixer="window"                    flat windowed control (stride 16, shifted windows)
  ``HierLadder`` conv stem to stride 4             + 4-level Swin-B hierarchy (strides 4-32)
  ``HierLadder`` stride-1/2 stages prepended       + stride 1 (6 levels, strides 1-32)
  ``HierLadder`` mixer="conv"                      attention -> 3x3 conv, same everything else

``FlatLadder`` with tokenizer="patchify" and pos_embed="sincos" is E1's
``ViTScratch`` (same modules, same init); ``HierLadder`` with stem="patchify"
is E1's ``SwinScratch`` (same timm stages, same init), so the E1 runs are the
references for the first rungs.

Building blocks are timm's (``vision_transformer.Block``,
``swin_transformer.SwinTransformerStage`` / ``SwinTransformerBlock`` /
``PatchMerging``) so attention, windows, shifts, relative position bias and
padding of non-divisible grids behave exactly as in E1's Swin-B.
"""

from functools import partial
from logging import Logger

import torch
import torch.nn as nn
from timm.models import named_apply
from timm.models.swin_transformer import (
    PatchMerging,
    SwinTransformerBlock,
    SwinTransformerStage,
)
from timm.models.vision_transformer import Block, PatchEmbed, init_weights_vit_timm
from timm.layers import Mlp, DropPath

from pangaea.encoders.base import Encoder
from pangaea.encoders.pos_embed import get_2d_sincos_pos_embed
from pangaea.encoders.scratch_encoders import concat_modalities, n_input_channels


# --------------------------------------------------------------------- stems
class ConvStem(nn.Module):
    """Stack of 3x3 conv-BN-ReLU, then a 1x1 conv to ``embed_dim`` (Xiao et al. 2021).

    ``channels[i]`` / ``strides[i]`` describe the i-th 3x3 conv. The ViT-B
    stem of the paper (their 18GF model) is channels 64, 128, 128, 256, 256,
    512 with strides 2, 2, 1, 2, 1, 2 (total stride 16). Returns NHWC, with a
    LayerNorm like timm's patch embedding.
    """

    def __init__(self, in_chans, embed_dim, channels, strides, out_norm=True):
        super().__init__()
        layers, c = [], in_chans
        for co, s in zip(channels, strides):
            layers += [
                nn.Conv2d(c, co, 3, stride=s, padding=1, bias=False),
                nn.BatchNorm2d(co),
                nn.ReLU(inplace=True),
            ]
            c = co
        layers.append(nn.Conv2d(c, embed_dim, 1))
        self.proj = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(embed_dim) if out_norm else nn.Identity()
        self.stride = 1
        for s in strides:
            self.stride *= s
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):  # (B C H W) -> (B H' W' D)
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


class PatchifyStem(nn.Module):
    """timm-style patch embedding: one conv, kernel = stride = patch. Returns NHWC."""

    def __init__(self, in_chans, embed_dim, patch_size, out_norm=True):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim) if out_norm else nn.Identity()
        self.stride = patch_size

    def forward(self, x):
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


def build_stem(kind, in_chans, embed_dim, stride, conv_channels, conv_strides, out_norm):
    if kind == "patchify":
        return PatchifyStem(in_chans, embed_dim, stride, out_norm)
    if kind == "convstem":
        stem = ConvStem(in_chans, embed_dim, conv_channels, conv_strides, out_norm)
        assert stem.stride == stride, f"conv stem stride {stem.stride} != {stride}"
        return stem
    raise ValueError(f"unknown stem {kind}")


# --------------------------------------------------------------- conv mixer
class ConvMixerBlock(nn.Module):
    """Swin block with the windowed attention replaced by a 3x3 conv.

    x = x + conv3x3(LN(x)); x = x + MLP(LN(x)). Norms, MLP, residuals and
    drop path are the Swin block's. ``groups=2`` gives 4.5 C^2 weights per
    position, close to attention's 4 C^2 (qkv + proj), so params and FLOPs stay
    within a few % of the attention rung and only the mixer changes.
    """

    def __init__(self, dim, mlp_ratio=4.0, groups=2, drop_path=0.0, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1, groups=groups)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), act_layer=nn.GELU)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):  # (B H W C)
        y = self.conv(self.norm1(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = x + self.drop_path1(y)
        return x + self.drop_path2(self.mlp(self.norm2(x)))


class ConvStage(nn.Module):
    """Same layout as timm's SwinTransformerStage (PatchMerging + blocks), conv mixer."""

    def __init__(self, dim, out_dim, depth, downsample, mlp_ratio, groups, drop_path):
        super().__init__()
        self.downsample = PatchMerging(dim, out_dim) if downsample else nn.Identity()
        if not downsample:
            assert dim == out_dim
        dp = drop_path if isinstance(drop_path, (list, tuple)) else [drop_path] * depth
        self.blocks = nn.Sequential(
            *[ConvMixerBlock(out_dim, mlp_ratio, groups, dp[i]) for i in range(depth)]
        )

    def forward(self, x):
        return self.blocks(self.downsample(x))


# ------------------------------------------------------------- flat models
class FlatLadder(Encoder):
    """Flat (single-resolution) transformer for the first ladder rungs.

    tokenizer: "patchify" (one patch x patch conv, as ViT) or "convstem".
    pos_embed: "sincos" (fixed 2D sin-cos, as E1's ViT) or "none".
    mixer: "global" (ViT blocks with a cls token, as E1) or "window"
      (Swin blocks with shifted windows and relative position bias, no cls
      token) for the flat windowed control.
    Returns ``len(output_layers)`` maps at stride ``patch_size``.
    """

    def __init__(
        self,
        input_bands: dict[str, list[str]],
        input_size: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        output_layers: list[int],
        patch_size: int = 16,
        tokenizer: str = "patchify",
        stem_channels: list[int] = (64, 128, 128, 256, 256, 512),
        stem_strides: list[int] = (2, 2, 1, 2, 1, 2),
        pos_embed: str = "sincos",
        mixer: str = "global",
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        encoder_weights: str | None = None,
        download_url: str | None = None,
    ):
        super().__init__(
            model_name=f"flat_ladder_{tokenizer}_{pos_embed}_{mixer}",
            encoder_weights=encoder_weights,
            input_bands=input_bands,
            input_size=input_size,
            embed_dim=embed_dim,
            output_layers=list(output_layers),
            output_dim=embed_dim,
            multi_temporal=False,
            multi_temporal_output=False,
            pyramid_output=False,
            download_url=download_url,
        )
        assert input_size % patch_size == 0
        assert mixer in ("global", "window") and pos_embed in ("sincos", "none")
        self.patch_size = patch_size
        self.grid = input_size // patch_size
        self.output_strides = [patch_size] * len(self.output_layers)
        self.mixer = mixer
        self.tokenizer = tokenizer
        in_chans = n_input_channels(input_bands)
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        if tokenizer == "patchify":
            # exactly E1's ViTScratch tokenizer (no norm after the projection)
            self.patch_embed = PatchEmbed(input_size, patch_size, in_chans=in_chans, embed_dim=embed_dim)
        else:
            self.patch_embed = build_stem(
                tokenizer, in_chans, embed_dim, patch_size, stem_channels, stem_strides, out_norm=False
            )
        self.use_cls = mixer == "global"
        if self.use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if pos_embed == "sincos":
            pos = get_2d_sincos_pos_embed(embed_dim, self.grid, cls_token=self.use_cls)
            self.register_buffer("pos_embed", torch.from_numpy(pos).float().unsqueeze(0), persistent=False)
        else:
            self.pos_embed = None

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        if mixer == "global":
            self.blocks = nn.ModuleList(
                Block(embed_dim, num_heads, mlp_ratio, qkv_bias=qkv_bias, drop_path=dpr[i], norm_layer=norm_layer)
                for i in range(depth)
            )
        else:
            ws = min(window_size, self.grid)
            self.blocks = nn.ModuleList(
                SwinTransformerBlock(
                    embed_dim,
                    input_resolution=(self.grid, self.grid),
                    num_heads=num_heads,
                    window_size=ws,
                    shift_size=0 if i % 2 == 0 else ws // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            )
        self.norm = norm_layer(embed_dim)
        self._init_weights()

    def _init_weights(self):
        if self.tokenizer == "patchify":
            w = self.patch_embed.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        if self.use_cls:
            nn.init.normal_(self.cls_token, std=0.02)

        def _init(m):  # MAE / E1 ViT initialisation
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        self.blocks.apply(_init)

    def _tokens(self, x):
        if self.tokenizer == "patchify":
            return self.patch_embed(x)  # (B N D)
        return self.patch_embed(x).flatten(1, 2)  # NHWC -> (B N D)

    def forward(self, image):
        x = self._tokens(concat_modalities(image))
        B, N, D = x.shape
        g = self.grid
        if self.use_cls:
            x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        if self.mixer == "window":
            x = x.reshape(B, g, g, D)
        output, last = [], len(self.blocks) - 1
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i == last:
                x = self.norm(x)
            if i in self.output_layers:
                if self.mixer == "window":
                    out = x.permute(0, 3, 1, 2)
                else:
                    out = x[:, 1:].transpose(1, 2).reshape(B, D, g, g)
                output.append(out.contiguous())
        return output

    def load_encoder_weights(self, logger: Logger) -> None:
        pass


# ------------------------------------------------------- hierarchical models
class HierLadder(Encoder):
    """Swin-style hierarchy: stem to ``stem_stride``, then one stage per level,
    each stage after the first starting with a 2x2 patch merging.

    stem: "patchify" (Swin's 4x4 patch embedding) or "convstem" (3x3 convs).
    mixer: "attn" (timm Swin stages: shifted windows, relative position bias)
      or "conv" (``ConvMixerBlock``: windowed attention -> 3x3 conv).
    Level i has width dims[i], depth depths[i], stride stem_stride * 2**i.
    Returns every level, channels first.
    """

    def __init__(
        self,
        input_bands: dict[str, list[str]],
        input_size: int,
        dims: list[int],
        depths: list[int],
        num_heads: list[int],
        stem: str = "convstem",
        stem_stride: int = 4,
        stem_channels: list[int] = (64, 128, 128),
        stem_strides: list[int] = (2, 2, 1),
        mixer: str = "attn",
        window_size: int = 8,
        conv_groups: int = 2,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.0,
        encoder_weights: str | None = None,
        download_url: str | None = None,
    ):
        assert len(dims) == len(depths) == len(num_heads)
        super().__init__(
            model_name=f"hier_ladder_{stem}_s{stem_stride}_{mixer}",
            encoder_weights=encoder_weights,
            input_bands=input_bands,
            input_size=input_size,
            embed_dim=dims[0],
            output_layers=list(range(len(depths))),
            output_dim=list(dims),
            multi_temporal=False,
            multi_temporal_output=False,
            pyramid_output=True,
            download_url=download_url,
        )
        self.output_strides = [stem_stride * 2**i for i in range(len(depths))]
        self.stem = build_stem(
            stem, n_input_channels(input_bands), dims[0], stem_stride, stem_channels, stem_strides, out_norm=True
        )
        # stagewise drop path as timm Swin
        dpr = [x.tolist() for x in torch.linspace(0, drop_path_rate, sum(depths)).split(list(depths))]
        grid = input_size // stem_stride
        stages, in_dim = [], dims[0]
        for i, (d, n, h) in enumerate(zip(dims, depths, num_heads)):
            if mixer == "attn":
                stages.append(
                    SwinTransformerStage(
                        dim=in_dim,
                        out_dim=d,
                        # timm convention: resolution *before* the stage's patch merging
                        input_resolution=(grid // 2 ** max(i - 1, 0),) * 2,
                        depth=n,
                        downsample=i > 0,
                        num_heads=h,
                        window_size=window_size,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=True,
                        drop_path=dpr[i],
                    )
                )
            elif mixer == "conv":
                stages.append(ConvStage(in_dim, d, n, i > 0, mlp_ratio, conv_groups, dpr[i]))
            else:
                raise ValueError(f"unknown mixer {mixer}")
            in_dim = d
        self.stages = nn.ModuleList(stages)
        if mixer == "attn":
            for i, st in enumerate(self.stages):
                assert st.output_resolution == (grid // 2**i,) * 2, (i, st.output_resolution)
        # timm Swin init (trunc normal .02 on Linear, zero bias) for the stages
        for s in self.stages:
            named_apply(init_weights_vit_timm, s)

    def forward(self, image):
        x = self.stem(concat_modalities(image))
        out = []
        for s in self.stages:
            x = s(x)
            out.append(x.permute(0, 3, 1, 2).contiguous())
        return out

    def load_encoder_weights(self, logger: Logger) -> None:
        pass
