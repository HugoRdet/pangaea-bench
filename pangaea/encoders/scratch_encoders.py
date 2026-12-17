"""Encoders for from-scratch training (E1), sized by config to a common tier.

Each encoder:
- concatenates every input modality along channels (optical + SAR, ...);
- loads no pretrained weights;
- returns (B, C, H, W) maps and declares ``output_strides`` for the decoder.

``ViTScratch`` differs from ``vit_encoder.VIT_Encoder`` (``vit_scratch``) in one
important way: the upstream class keeps its positional embedding at zero and
frozen, so it trains with no positional information at all. Here it is a fixed
2D sin-cos embedding, as in MAE.
"""

from functools import partial
from logging import Logger

import torch
import torch.nn as nn
from timm.models.vision_transformer import Block, PatchEmbed
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.models.resnet import BasicBlock, Bottleneck, ResNet

from pangaea.encoders.base import Encoder
from pangaea.encoders.pos_embed import get_2d_sincos_pos_embed


def concat_modalities(image: dict[str, torch.Tensor]) -> torch.Tensor:
    """(B, C_m, [T=1,] H, W) per modality -> (B, sum C_m, H, W)."""
    xs = [v.squeeze(2) if v.dim() == 5 else v for v in image.values()]
    return torch.cat(xs, dim=1)


def n_input_channels(input_bands: dict[str, list[str]]) -> int:
    return sum(len(b) for b in input_bands.values())


class ViTScratch(Encoder):
    """Plain ViT with fixed 2D sin-cos positional embedding.

    Returns ``len(output_layers)`` maps at stride ``patch_size`` (non-pyramid;
    decoders apply their 4x/2x/1x/0.5x neck).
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
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        encoder_weights: str | None = None,
        download_url: str | None = None,
    ):
        super().__init__(
            model_name="vit_scratch_sincos",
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
        assert input_size % patch_size == 0, "input_size must be a multiple of patch_size"
        self.patch_size = patch_size
        self.grid = input_size // patch_size
        self.output_strides = [patch_size] * len(self.output_layers)

        self.patch_embed = PatchEmbed(
            input_size, patch_size, in_chans=n_input_channels(input_bands), embed_dim=embed_dim
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        pos = get_2d_sincos_pos_embed(embed_dim, self.grid, cls_token=True)
        self.register_buffer(
            "pos_embed", torch.from_numpy(pos).float().unsqueeze(0), persistent=False
        )
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.ModuleList(
            Block(
                embed_dim,
                num_heads,
                mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
            )
            for i in range(depth)
        )
        self.norm = norm_layer(embed_dim)
        self._init_weights()

    def _init_weights(self):
        # MAE / timm ViT initialisation
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.normal_(self.cls_token, std=0.02)

        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        self.blocks.apply(_init)

    def forward(self, image):
        x = self.patch_embed(concat_modalities(image))
        B = x.shape[0]
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1) + self.pos_embed
        output = []
        last = len(self.blocks) - 1
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i == last:
                x = self.norm(x)
            if i in self.output_layers:
                out = x[:, 1:].transpose(1, 2).reshape(B, -1, self.grid, self.grid)
                output.append(out.contiguous())
        return output

    def load_encoder_weights(self, logger: Logger) -> None:
        pass


class SwinScratch(Encoder):
    """timm Swin Transformer, random init, channels-first pyramid at 1/4 ... 1/32.

    ``window_size`` must divide ``input_size / 4 / 2**3`` ... in practice pick
    a window that divides input_size / 32 (8 for 256 px crops).
    """

    def __init__(
        self,
        input_bands: dict[str, list[str]],
        input_size: int,
        embed_dim: int,
        depths: list[int],
        num_heads: list[int],
        window_size: int = 8,
        drop_path_rate: float = 0.0,
        encoder_weights: str | None = None,
        download_url: str | None = None,
    ):
        import timm

        dims = [embed_dim * 2**i for i in range(len(depths))]
        super().__init__(
            model_name="swin_scratch",
            encoder_weights=encoder_weights,
            input_bands=input_bands,
            input_size=input_size,
            embed_dim=embed_dim,
            output_layers=list(range(len(depths))),
            output_dim=dims,
            multi_temporal=False,
            multi_temporal_output=False,
            pyramid_output=True,
            download_url=download_url,
        )
        self.output_strides = [4 * 2**i for i in range(len(depths))]
        self.backbone = timm.create_model(
            "swin_base_patch4_window7_224",  # architecture template; sizes overridden below
            pretrained=False,
            features_only=True,
            img_size=input_size,
            in_chans=n_input_channels(input_bands),
            embed_dim=embed_dim,
            depths=tuple(depths),
            num_heads=tuple(num_heads),
            window_size=window_size,
            drop_path_rate=drop_path_rate,
        )
        assert list(self.backbone.feature_info.channels()) == dims

    def forward(self, image):
        feats = self.backbone(concat_modalities(image))
        # timm Swin returns channels-last maps
        return [f.permute(0, 3, 1, 2).contiguous() for f in feats]

    def load_encoder_weights(self, logger: Logger) -> None:
        pass


class ResNetScratch(Encoder):
    """torchvision ResNet with configurable depth and width, random init.

    ``layers`` and ``width_per_group`` set the size: [3, 4, 6, 3] / 64 is
    ResNet-50, [3, 4, 23, 3] / 128 is Wide ResNet-101-2. Outputs layer1..layer4
    at strides 4, 8, 16, 32.
    """

    def __init__(
        self,
        input_bands: dict[str, list[str]],
        input_size: int,
        layers: list[int],
        width_per_group: int = 64,
        block: str = "bottleneck",
        encoder_weights: str | None = None,
        download_url: str | None = None,
    ):
        blk = {"bottleneck": Bottleneck, "basic": BasicBlock}[block]
        dims = [64 * 2**i * blk.expansion for i in range(4)]
        super().__init__(
            model_name=f"resnet_scratch_{sum(layers) * (3 if blk is Bottleneck else 2) + 2}"
            f"_w{width_per_group}",
            encoder_weights=encoder_weights,
            input_bands=input_bands,
            input_size=input_size,
            embed_dim=0,
            output_layers=["layer1", "layer2", "layer3", "layer4"],
            output_dim=dims,
            multi_temporal=False,
            multi_temporal_output=False,
            pyramid_output=True,
            download_url=download_url,
        )
        self.output_strides = [4, 8, 16, 32]
        if blk is BasicBlock and width_per_group != 64:
            raise ValueError("BasicBlock only supports width_per_group=64")
        net = ResNet(blk, list(layers), width_per_group=width_per_group)
        net.conv1 = nn.Conv2d(
            n_input_channels(input_bands), 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        nn.init.kaiming_normal_(net.conv1.weight, mode="fan_out", nonlinearity="relu")
        net = nn.Sequential(*list(net.children())[:-2])  # drop avgpool + fc
        # children: conv1 bn1 relu maxpool layer1..4 -> named "4".."7"
        self.backbone = create_feature_extractor(net, {"4": "l1", "5": "l2", "6": "l3", "7": "l4"})

    def forward(self, image):
        return list(self.backbone(concat_modalities(image)).values())

    def load_encoder_weights(self, logger: Logger) -> None:
        pass
