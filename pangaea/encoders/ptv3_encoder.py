"""PTv3 and LitePT encoders on rasters, trained from scratch (E1).

Pixels (``stem_stride: 1``) or stride-4 patches (``stem_stride: 4``) become
points at ``grid_coord = (col, row, 0)``; their features are the concatenated
input bands (or a 4x4 patch embedding). The backbone is the standalone
``point_transformer_v3`` package (pure PyTorch + Triton, no spconv or
flash-attn), built encoder-only. Every encoder stage is scattered back to a
dense (B, C, H / s, W / s) map using its ``grid_coord``, which at level l is
the parent cell ``grid_coord >> l``, so the read-out does not depend on the
serialization order. Levels sit at strides ``stem_stride * 2**l``.

LitePT is the same backbone with blocks re-classed after construction, as in
Atomizer (``training/atomiser/atomizer_ptv3.py``): levels below
``conv_levels`` keep only their CPE (sparse conv + Linear + LayerNorm), the
coarser levels keep attention + MLP, drop the CPE and get 2D RoPE. This is a
reimplementation of LitePT (Yue et al., CVPR 2026) on the PTv3 package, not
the official code. ``ConvOnlyBlock``, ``NoCpe``, ``Rope2d`` and
``ShiftedWindowAttention`` are copied from Atomizer.

Install the package next to PANGAEA (it is not a PANGAEA dependency):
``uv pip install -e /path/to/PointTransformerV3``.
"""

from logging import Logger

import torch
import torch.nn as nn
import torch.nn.functional as F

from pangaea.encoders.base import Encoder


def _import_ptv3():
    try:
        from point_transformer_v3 import Config, PointTransformerV3
        from point_transformer_v3.modules import Block, SerializedAttention
        from point_transformer_v3.model import _release
        from point_transformer_v3.structure import Level
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "PTv3Scratch needs the point_transformer_v3 package: "
            "uv pip install -e /path/to/PointTransformerV3"
        ) from e
    return Config, PointTransformerV3, Block, SerializedAttention, Level, _release


# ----------------------------------------------------------------------------
# Block modifications (from Atomizer, training/atomiser/atomizer_ptv3.py)
# ----------------------------------------------------------------------------


class NoCpe(nn.Module):
    """Stands in for a block's CPE: Block.forward adds cpe(x), so a scalar 0
    removes the conditional positional encoding."""

    def forward(self, x, grid):
        return x.new_zeros(())


def conv_only_forward(self, x, grid, order, cpe_input=None):
    """LitePT convolution block: x + drop_path(cpe(x)); no attention, no MLP."""
    branch = self.drop_path(self.cpe(x if cpe_input is None else cpe_input, grid))
    return x + branch, branch


class Rope2d(nn.Module):
    """2D rotary embedding of q and k: each head splits into an x half and a y
    half rotated by the point's x (resp. y) coordinate / ``unit``. z ignored.
    Same call as the package's ``SerializedAttention.rope``."""

    inv_freq: torch.Tensor

    def __init__(self, head_dim, base=100.0, unit=1.0):
        super().__init__()
        if head_dim % 4:
            raise ValueError(f"2D RoPE needs head_dim divisible by 4, got {head_dim}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        self.unit = float(unit)
        half = self.head_dim // 2
        self.register_buffer(
            "inv_freq", 1.0 / (self.base ** (torch.arange(0, half, 2).float() / half))
        )

    @staticmethod
    def _rot_half(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat([-b, a], dim=-1)

    def forward(self, qkv, coord):
        hd, half = self.head_dim, self.head_dim // 2
        xy = coord[:, :2].float() / self.unit
        ax = xy[:, 0:1] * self.inv_freq
        ay = xy[:, 1:2] * self.inv_freq
        ang = torch.cat([ax, ax, ay, ay], dim=-1)[:, None, None, :]
        cos, sin = ang.cos(), ang.sin()
        t = qkv.unflatten(1, (3, -1, hd))
        qk, v = t[:, :2], t[:, 2:]
        qx, qy = qk.float().split(half, dim=-1)
        rotated = torch.cat([self._rot_half(qx), self._rot_half(qy)], dim=-1)
        qk = qk.float() * cos + rotated * sin
        return torch.cat([qk.to(qkv.dtype), v], dim=1).flatten(1)

    def extra_repr(self):
        return f"head_dim={self.head_dim}, base={self.base:g}, unit={self.unit:g}"


class PointRope(nn.Module):
    """Official LitePT PointROPE (prs-eth/LitePT, libs/pointrope/pointrope_torch.py):
    each head splits into three equal x / y / z parts, each rotated by that
    coordinate with frequencies ``base ** (-2i / D)``, D = head_dim / 3. Our
    rasters put every point at z = 0, so the z third is left unrotated. Use it
    when head_dim is a multiple of 6 but not of 4 (LitePT-L: 18 = 6 / 6 / 6).
    Same call as ``Rope2d``."""

    inv_freq: torch.Tensor

    def __init__(self, head_dim, base=100.0, unit=1.0):
        super().__init__()
        if head_dim % 6:
            raise ValueError(f"PointROPE needs head_dim divisible by 6, got {head_dim}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        self.unit = float(unit)
        d = self.head_dim // 3
        self.register_buffer(
            "inv_freq", 1.0 / (self.base ** (torch.arange(0, d, 2).float() / d))
        )

    @staticmethod
    def _rot_half(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat([-b, a], dim=-1)

    def forward(self, qkv, coord):
        hd, d = self.head_dim, self.head_dim // 3
        pos = coord[:, :3].float() / self.unit
        ang = [pos[:, i : i + 1] * self.inv_freq for i in range(3)]
        ang = torch.cat([torch.cat([a, a], dim=-1) for a in ang], dim=-1)[:, None, None, :]
        cos, sin = ang.cos(), ang.sin()
        t = qkv.unflatten(1, (3, -1, hd))
        qk, v = t[:, :2], t[:, 2:]
        parts = qk.float().split(d, dim=-1)
        rotated = torch.cat([self._rot_half(p) for p in parts], dim=-1)
        qk = qk.float() * cos + rotated * sin
        return torch.cat([qk.to(qkv.dtype), v], dim=1).flatten(1)

    def extra_repr(self):
        return f"head_dim={self.head_dim}, base={self.base:g}, unit={self.unit:g}, split=xyz"


def shifted_window_forward(self, x, grid, order):
    """Swin-style shifted windows on a dense raster level (Atomizer's
    ``ShiftedWindowAttention.forward``); falls back to serialized attention
    when the level is not a dense raster or fits in one window."""
    plan = _window_plan(grid, self.window, self.shift)
    if plan is None:
        return type(self).forward(self, x, grid, order)  # class method: serialized attention
    H, hd = self.num_heads, self.head_dim
    C = H * hd
    qkv = self.qkv(x)
    if self.rope is not None:
        qkv = self.rope(qkv, grid.coord)
    out = qkv.new_empty(x.shape[0], C)
    step = max(1, 16384 // H)
    for idx in plan:
        nW, c = idx.shape
        flat = idx.reshape(-1)
        t = qkv.index_select(0, flat).view(nW, c, 3, H, hd)
        q, k, v = (t[:, :, i].transpose(1, 2) for i in range(3))
        o = torch.cat(
            [
                F.scaled_dot_product_attention(
                    q[i : i + step], k[i : i + step], v[i : i + step], scale=self.scale
                )
                for i in range(0, nW, step)
            ],
            0,
        )
        out.index_copy_(0, flat, o.transpose(1, 2).reshape(nW * c, C).to(out.dtype))
    return self.proj(out)


def _window_plan(grid, window, shift):
    key = ("shifted_windows", window, shift)
    if key in grid.cache:
        return grid.cache[key]
    plan = None
    gc = grid.grid_coord
    N = gc.shape[0]
    if N and not bool(gc[:, 2].any()):
        x, y = gc[:, 0].long(), gc[:, 1].long()
        Hl, Wl = int(y.max()) + 1, int(x.max()) + 1
        B = len(grid.seq_lens)
        if (Hl > window or Wl > window) and N == B * Hl * Wl:
            ws, sh = window, shift
            nwh, nww = -(-(Hl + sh) // ws), -(-(Wl + sh) // ws)
            b = grid.batch_index().long()
            wid = (b * nwh + (y + sh) // ws) * nww + (x + sh) // ws
            pos = ((y + sh) % ws) * ws + (x + sh) % ws
            perm = torch.argsort(wid * (ws * ws) + pos)
            counts = torch.bincount(wid, minlength=B * nwh * nww)
            starts = torch.cumsum(counts, 0) - counts
            plan = []
            for c in sorted(set(counts[counts > 0].tolist())):
                w = torch.nonzero(counts == c).flatten()
                plan.append(perm[starts[w].unsqueeze(1) + torch.arange(c, device=gc.device)])
    grid.cache[key] = plan
    return plan


def _release_grid(grid):
    """Drop the index tables of a cached grid chain (level 0 and the coarse grids it caches)."""
    seen = set()
    stack = [grid]
    while stack:
        g = stack.pop()
        if g is None or id(g) in seen:
            continue
        seen.add(id(g))
        stack += [v for v in g.cache.values() if type(v) is type(g)]
        g.cache.clear()


# ----------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------


class PTv3Scratch(Encoder):
    """PTv3 / LitePT encoder for rasters, random init.

    Args:
        input_bands: bands per modality; all modalities are concatenated.
        input_size: crop size (H = W).
        enc_channels, enc_depths: per encoder stage (5 stages = strides
            1, 2, 4, 8, 16 times stem_stride).
        head_dim: attention head size (heads = channels // head_dim).
        patch_size: serialized attention patch size (points).
        stem_stride: 1 (one point per pixel) or 4 (4x4 patch embedding).
        stem: PTv3 stem, "conv" (5x5 sparse conv) or "linear".
        norm: norm of stem / poolings, "ln" or "bn" (blocks always LayerNorm).
        drop_path: largest drop-path rate.
        lite: LitePT blocks (see module doc); conv_levels sets L_c.
        rope: "2d" puts 2D RoPE in every attention block (LitePT always does).
        rope_split: "xy" = head split in x / y halves (``Rope2d``, head_dim % 4);
            "xyz" = official LitePT PointROPE, x / y / z thirds (``PointRope``,
            head_dim % 6), needed by LitePT-L's 18-dim heads.
        cpe: False removes the CPE from every block (ablation).
        shift_windows: every second block attends in shifted square windows.
        precision: the package's autocast ("fp32" keeps all models in fp32).
        cache_grids: keep each input shape's point grid (serialization orders,
            kernel maps, poolings, attention patches) across forwards; rasters
            always give the same layout for a given (B, H, W).
        max_cached_grids: shapes kept (oldest dropped first), e.g. train batch,
            last partial batch, eval batch.
        output_levels: which stages to return (default: all).
    """

    def __init__(
        self,
        input_bands: dict[str, list[str]],
        input_size: int,
        enc_channels: list[int],
        enc_depths: list[int],
        head_dim: int = 32,
        patch_size: int = 1024,
        stem_stride: int = 1,
        stem: str = "conv",
        norm: str = "ln",
        drop_path: float = 0.1,
        mlp_ratio: float = 4.0,
        lite: bool = False,
        conv_levels: int = 3,
        rope: str | None = None,
        rope_base: float = 100.0,
        rope_split: str = "xy",
        cpe: bool = True,
        shift_windows: bool = False,
        orders: list[str] = ("z", "z-trans", "hilbert", "hilbert-trans"),
        shuffle_orders: bool = True,
        precision: str = "fp32",
        output_levels: list[int] | None = None,
        cache_grids: bool = True,
        max_cached_grids: int = 4,
        encoder_weights: str | None = None,
        download_url: str | None = None,
    ):
        Config, PointTransformerV3, Block, SerializedAttention, _, _ = _import_ptv3()
        n_levels = len(enc_channels)
        output_levels = list(range(n_levels)) if output_levels is None else list(output_levels)
        super().__init__(
            model_name=("litept" if lite else "ptv3") + f"_s{stem_stride}",
            encoder_weights=encoder_weights,
            input_bands=input_bands,
            input_size=input_size,
            embed_dim=enc_channels[0],
            output_layers=output_levels,
            output_dim=[enc_channels[i] for i in output_levels],
            multi_temporal=False,
            multi_temporal_output=False,
            pyramid_output=True,
            download_url=download_url,
        )
        self.output_strides = [stem_stride * 2**i for i in output_levels]
        self.stem_stride = stem_stride
        self.cache_grids = cache_grids
        self.max_cached_grids = max_cached_grids
        self._grid_cache: dict = {}  # (B, H, W, device) -> level-0 PointGrid
        in_ch = sum(len(b) for b in input_bands.values())

        if stem_stride == 1:
            self.patch_embed = None
            point_in = in_ch
        elif stem_stride > 1:
            # 4x4 stride-4 patch embedding, then one point per patch
            self.patch_embed = nn.Conv2d(in_ch, enc_channels[0], stem_stride, stride=stem_stride)
            point_in = enc_channels[0]
        else:
            raise ValueError(f"stem_stride must be >= 1, got {stem_stride}")

        for c in enc_channels:
            assert c % head_dim == 0, f"width {c} not divisible by head_dim={head_dim}"
        cfg = Config(
            in_channels=point_in,
            stem=stem,
            norm=norm,
            orders=tuple(orders),
            shuffle_orders=shuffle_orders,
            strides=(2,) * (n_levels - 1),
            enc_depths=tuple(enc_depths),
            enc_channels=tuple(enc_channels),
            enc_num_heads=tuple(c // head_dim for c in enc_channels),
            enc_patch_sizes=(patch_size,) * n_levels,
            dec_depths=(),  # encoder only
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
        )
        self.backbone = PointTransformerV3(config=cfg, precision=precision)

        # unit=1: coordinates are in input-grid cells (the point grid of level 0)
        blocks = [(s, b) for s, st in enumerate(self.backbone.enc) for b in st.blocks]
        for level, blk in blocks:
            if not cpe:
                blk.cpe = NoCpe()
            if lite and level < conv_levels:
                blk.forward = conv_only_forward.__get__(blk)
                blk.norm1 = blk.attn = blk.norm2 = blk.mlp = nn.Identity()
                continue
            if lite:
                blk.cpe = NoCpe()
            if lite or rope == "2d":
                rope_cls = {"xy": Rope2d, "xyz": PointRope}[rope_split]
                blk.attn.rope = rope_cls(blk.attn.head_dim, base=rope_base, unit=1.0)
        if shift_windows:
            win = int(round(patch_size**0.5))
            assert win * win == patch_size, "shift_windows needs a square patch_size"
            for _, st in enumerate(self.backbone.enc):
                for i, blk in enumerate(st.blocks):
                    if i % 2 == 1 and isinstance(blk.attn, SerializedAttention):
                        blk.attn.window, blk.attn.shift = win, win // 2
                        blk.attn.forward = shifted_window_forward.__get__(blk.attn)

    # ------------------------------------------------------------------
    def _points(self, x: torch.Tensor):
        """(B, C, H, W) -> point dict with one point per cell, row-major."""
        B, C, H, W = x.shape
        feat = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
        rows = torch.arange(H, device=x.device).repeat_interleave(W)
        cols = torch.arange(W, device=x.device).repeat(H)
        gc = torch.stack([cols, rows, torch.zeros_like(rows)], dim=1).int()
        grid_coord = gc.repeat(B, 1)
        offset = torch.arange(1, B + 1, device=x.device) * (H * W)
        return {"feat": feat.float(), "grid_coord": grid_coord, "offset": offset}, (B, H, W)

    def _level0_grid(self, x: torch.Tensor):
        """Level-0 grid and point features of a (B, C, H, W) raster.

        The point layout of a raster depends only on (B, H, W): the coordinates,
        the coarser grids, every serialization order, the kernel maps and the
        attention patches are the same at every call. With ``cache_grids`` the
        level-0 ``PointGrid`` (whose ``cache`` holds all of those, built lazily
        on first use) is kept per (B, H, W, device) and reused, so they are
        computed once instead of at every forward. The orders drawn per forward
        (``shuffle_orders``) still change: each order's tables are cached by name.
        """
        B, C, H, W = x.shape
        feat = x.permute(0, 2, 3, 1).reshape(B * H * W, C).float()
        key = (B, H, W, x.device)
        if self.cache_grids and key in self._grid_cache:
            self._grid_cache[key] = grid = self._grid_cache.pop(key)  # most recent last
            return grid, feat
        point, _ = self._points(x)
        grid, feat = self.backbone._level0(point)
        if self.cache_grids:
            self._grid_cache[key] = grid
            while len(self._grid_cache) > self.max_cached_grids:  # oldest first
                _release_grid(self._grid_cache.pop(next(iter(self._grid_cache))))
        return grid, feat

    def forward(self, image):
        xs = [v.squeeze(2) if v.dim() == 5 else v for v in image.values()]
        x = torch.cat(xs, dim=1)
        if self.patch_embed is not None:
            x = self.patch_embed(x)
        B, _, H, W = x.shape

        _, _, _, _, Level, _release = _import_ptv3()
        bb = self.backbone
        device = x.device
        with bb._autocast(device):
            grid, feat = self._level0_grid(x)
            levels = bb._forward_levels(Level(feat, grid), None)

        outputs = []
        for lv in self.output_layers:
            level = levels[lv]
            g = level.grid
            s = 2**lv
            Hl, Wl = -(-H // s), -(-W // s)
            flat = g.cache.get(("dense_index", Hl, Wl))
            if flat is None:
                gc = g.grid_coord.long()
                b = g.batch_index().long()
                if gc.shape[0] != B * Hl * Wl:
                    raise RuntimeError(
                        f"level {lv}: {gc.shape[0]} cells, expected a dense {B}x{Hl}x{Wl} grid"
                    )
                flat = (b * Hl + gc[:, 1]) * Wl + gc[:, 0]
                g.cache[("dense_index", Hl, Wl)] = flat
            f = level.feat.float()
            dense = f.new_zeros(B * Hl * Wl, f.shape[1]).index_copy(0, flat, f)
            outputs.append(dense.view(B, Hl, Wl, -1).permute(0, 3, 1, 2).contiguous())
        if not self.cache_grids:
            _release(levels)  # frees the index tables now; a cached grid keeps them
        return outputs

    def load_encoder_weights(self, logger: Logger) -> None:
        pass
