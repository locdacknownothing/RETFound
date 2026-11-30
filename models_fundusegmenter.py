"""
Exact FunduSegmenter network architecture integrated for RETFound segmentation.

Faithfully mirrors `/dscilab_hvch_dacloc/workspace/DacLoc/FundusImageSegmentation/src/references/FunduSegmenter`:
  - `PreAdapter` (3 -> 64 -> 64 -> 3 with `ReLU` and `0.1`-initialized learnable residual weight)
  - `VisionTransformer` (`patch_size=16, n_layers=24, d_model=1024, d_ff=4096, n_heads=16, n_cls=1000,
    LayerNorm eps=1e-5`, pre-attention `VitAdapter(1024, 128)` inside `AdapterBlock`,
    intermediate feature taps at 0-based `[5, 11, 17, 23]` before final `norm`)
  - `SegmenterDecoder` (`n_layers=2, n_heads=16, d_model=1024, d_ff=4096, dropout=0.1`,
    cosine patch-class similarity + `SpatialMaskNorm`)
  - `PostAdapter` (4-level skip projections + `CBAM` + progressive `Conv` fusion + bicubic upsampling)
"""

import math
import os
import re
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from huggingface_hub import hf_hub_download
from timm.layers import DropPath, trunc_normal_
from timm.models.vision_transformer import _load_weights
from torch.utils.checkpoint import checkpoint as grad_ckpt

from util.lora import apply_lora


def _safe_interpolate(x: torch.Tensor, **kwargs) -> torch.Tensor:
    """Run `F.interpolate` in fp32 when input is bfloat16 (no-op in fp32)."""
    if x.dtype == torch.bfloat16:
        return F.interpolate(x.float(), **kwargs).to(dtype=x.dtype)
    return F.interpolate(x, **kwargs)


def init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


def resize_pos_embed(
    posemb: torch.Tensor,
    grid_old_shape: Optional[Tuple[int, int]],
    grid_new_shape: Tuple[int, int],
    num_extra_tokens: int,
) -> torch.Tensor:
    posemb_tok, posemb_grid = (
        posemb[:, :num_extra_tokens],
        posemb[0, num_extra_tokens:],
    )
    if grid_old_shape is None:
        gs_old_h = int(math.sqrt(len(posemb_grid)))
        gs_old_w = gs_old_h
    else:
        gs_old_h, gs_old_w = grid_old_shape

    gs_h, gs_w = grid_new_shape
    posemb_grid = posemb_grid.reshape(1, gs_old_h, gs_old_w, -1).permute(0, 3, 1, 2)
    posemb_grid = _safe_interpolate(posemb_grid, size=(gs_h, gs_w), mode="bilinear")
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_h * gs_w, -1)
    posemb = torch.cat([posemb_tok, posemb_grid], dim=1)
    return posemb


def interpolate_pos_embed(model: nn.Module, checkpoint_model: dict) -> None:
    if "pos_embed" in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model["pos_embed"]
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_patches = model.patch_embed.num_patches
        num_extra_tokens = model.pos_embed.shape[-2] - num_patches
        # height (== width) for the checkpoint position embedding
        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
        # height (== width) for the new position embedding
        new_size = int(num_patches ** 0.5)
        # class_token and dist_token are kept unchanged
        if orig_size != new_size:
            print(
                "Position interpolate from %dx%d to %dx%d"
                % (orig_size, orig_size, new_size, new_size)
            )
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            # only the position tokens are interpolated
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(
                -1, orig_size, orig_size, embedding_size
            ).permute(0, 3, 1, 2)
            pos_tokens = _safe_interpolate(
                pos_tokens,
                size=(new_size, new_size),
                mode="bicubic",
                align_corners=False,
            )
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            checkpoint_model["pos_embed"] = new_pos_embed


class BasicConv(nn.Module):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        relu: bool = True,
        bn: bool = True,
        bias: bool = False,
    ):
        super().__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.bn = (
            nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True)
            if bn
            else None
        )
        self.relu = nn.ReLU() if relu else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


def logsumexp_2d(tensor: torch.Tensor) -> torch.Tensor:
    tensor_flatten = tensor.view(tensor.size(0), tensor.size(1), -1)
    s, _ = torch.max(tensor_flatten, dim=2, keepdim=True)
    outputs = s + (tensor_flatten - s).exp().sum(dim=2, keepdim=True).log()
    return outputs


class ChannelGate(nn.Module):
    def __init__(
        self,
        gate_channels: int,
        reduction_ratio: int = 16,
        pool_types: Optional[List[str]] = None,
    ):
        super().__init__()
        if pool_types is None:
            pool_types = ["avg", "max"]
        self.gate_channels = gate_channels
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(gate_channels // reduction_ratio, gate_channels),
        )
        self.pool_types = list(pool_types)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel_att_sum = None
        for pool_type in self.pool_types:
            if pool_type == "avg":
                avg_pool = F.avg_pool2d(
                    x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3))
                )
                channel_att_raw = self.mlp(avg_pool)
            elif pool_type == "max":
                max_pool = F.max_pool2d(
                    x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3))
                )
                channel_att_raw = self.mlp(max_pool)
            elif pool_type == "lp":
                lp_pool = F.lp_pool2d(
                    x, 2, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3))
                )
                channel_att_raw = self.mlp(lp_pool)
            elif pool_type == "lse":
                lse_pool = logsumexp_2d(x)
                channel_att_raw = self.mlp(lse_pool)
            else:
                raise ValueError(f"Unsupported pool_type: {pool_type}")

            if channel_att_sum is None:
                channel_att_sum = channel_att_raw
            else:
                channel_att_sum = channel_att_sum + channel_att_raw

        scale = torch.sigmoid(channel_att_sum).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * scale


class ChannelPool(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1
        )


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(
            2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid(x_out)
        return x * scale


class CBAM(nn.Module):
    def __init__(
        self,
        gate_channels: int,
        reduction_ratio: int = 16,
        pool_types: Optional[List[str]] = None,
        no_spatial: bool = False,
    ):
        super().__init__()
        if pool_types is None:
            pool_types = ["avg", "max"]
        self.ChannelGate = ChannelGate(gate_channels, reduction_ratio, pool_types)
        self.no_spatial = no_spatial
        if not no_spatial:
            self.SpatialGate = SpatialGate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_out = self.ChannelGate(x)
        if not self.no_spatial:
            x_out = self.SpatialGate(x_out)
        return x_out


class Conv(nn.Module):
    def __init__(
        self,
        input_channel: int = 3,
        output_channel: int = 64,
        norm: str = "bn",
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(input_channel, output_channel, 3, 1, 1, bias=bias)
        if norm == "bn":
            self.norm = nn.BatchNorm2d(output_channel)
        elif norm == "gn":
            self.norm = nn.GroupNorm(
                num_groups=(output_channel // 8), num_channels=output_channel
            )
        else:
            raise ValueError("Please select correct norm, bn or gn")
        self.relu = nn.ReLU()
        self.conv_block = nn.Sequential(
            self.conv,
            self.norm,
            self.relu,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x)


class PreAdapter(nn.Module):
    def __init__(
        self, input_channel: int = 3, mid_channel: int = 64, norm: str = "bn"
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, 3, 1, 1) * 0.1)

        self.conv1 = Conv(input_channel, mid_channel, norm)
        self.conv2 = Conv(mid_channel, mid_channel, norm)

        self.conv3 = nn.Conv2d(mid_channel, input_channel, 1, bias=True)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.weight * x + x1
        return x


class PostAdapter(nn.Module):
    def __init__(
        self,
        input_channel: int = 3,
        mid_channel: int = 64,
        output_channel: int = 3,
        norm: str = "bn",
    ):
        super().__init__()
        self.proj1 = nn.Conv2d(1024, mid_channel, 1, bias=True)
        self.proj2 = nn.Conv2d(1024, mid_channel, 1, bias=True)
        self.proj3 = nn.Conv2d(1024, mid_channel, 1, bias=True)
        self.proj4 = nn.Conv2d(1024, mid_channel, 1, bias=True)

        self.convx6 = Conv(mid_channel, mid_channel, norm)
        self.convx12 = Conv(mid_channel, mid_channel, norm)
        self.convx18 = Conv(mid_channel, mid_channel, norm)
        self.convx24 = Conv(mid_channel, mid_channel, norm)

        self.cbam1 = CBAM(mid_channel, 4)
        self.cbam2 = CBAM(mid_channel, 4)
        self.cbam3 = CBAM(mid_channel, 4)
        self.cbam4 = CBAM(mid_channel, 4)

        self.convcat1 = Conv(mid_channel * 2, mid_channel, norm)
        self.convcat2 = Conv(mid_channel * 2, mid_channel, norm)
        self.convcat3 = Conv(mid_channel * 2, mid_channel, norm)
        self.convcat4 = Conv(mid_channel * 2, mid_channel, norm)

        self.conv1 = Conv(input_channel, mid_channel, norm)
        self.conv2 = Conv(mid_channel, mid_channel, norm)
        self.conv3 = Conv(mid_channel, mid_channel, norm)
        self.conv4 = Conv(mid_channel, mid_channel, norm)
        self.conv5 = Conv(mid_channel, mid_channel, norm)

        self.outconv = nn.Conv2d(mid_channel, output_channel, 1, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        mid_features: List[torch.Tensor],
        ori_size: Tuple[int, int],
    ) -> torch.Tensor:
        x6, x12, x18, x24 = (
            mid_features[0],
            mid_features[1],
            mid_features[2],
            mid_features[3],
        )

        b, hw, c = x6.shape
        # Derive (h, w) from decoder spatial map so padded rectangular eval inputs work
        # cleanly while square inputs produce identical tensor shapes and math.
        h, w = x.shape[2], x.shape[3]
        if h * w != hw:
            raise ValueError(
                f"Patch token count {hw} does not match decoder grid ({h}, {w})"
            )

        x6 = x6.transpose(1, 2).reshape(b, c, h, w)
        x12 = x12.transpose(1, 2).reshape(b, c, h, w)
        x18 = x18.transpose(1, 2).reshape(b, c, h, w)
        x24 = x24.transpose(1, 2).reshape(b, c, h, w)

        x6 = self.proj1(x6)
        x12 = self.proj2(x12)
        x18 = self.proj3(x18)
        x24 = self.proj4(x24)

        x6 = _safe_interpolate(x6, scale_factor=16, mode="bicubic")
        x6 = self.convx6(x6)

        x12 = _safe_interpolate(x12, scale_factor=8, mode="bicubic")
        x12 = self.convx12(x12)

        x18 = _safe_interpolate(x18, scale_factor=4, mode="bicubic")
        x18 = self.convx18(x18)

        x24 = _safe_interpolate(x24, scale_factor=2, mode="bicubic")
        x24 = self.convx24(x24)

        x6 = self.cbam1(x6)
        x12 = self.cbam2(x12)
        x18 = self.cbam3(x18)
        x24 = self.cbam4(x24)

        masks = self.conv1(x)
        masks = _safe_interpolate(masks, scale_factor=2, mode="bicubic")

        masks = self.convcat1(torch.cat([masks, x24], dim=1))
        masks = self.conv2(masks)
        masks = _safe_interpolate(masks, scale_factor=2, mode="bicubic")

        masks = self.convcat2(torch.cat([masks, x18], dim=1))
        masks = self.conv3(masks)
        masks = _safe_interpolate(masks, scale_factor=2, mode="bicubic")

        masks = self.convcat3(torch.cat([masks, x12], dim=1))
        masks = self.conv4(masks)
        masks = _safe_interpolate(masks, scale_factor=2, mode="bicubic")

        masks = self.convcat4(torch.cat([masks, x6], dim=1))
        masks = self.conv5(masks)

        masks = self.outconv(masks)
        if masks.shape[-2:] != tuple(ori_size):
            masks = _safe_interpolate(masks, size=ori_size, mode="bicubic")
        return masks


class VitAdapter(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int):
        super().__init__()
        self.linear1 = nn.Linear(in_ch, mid_ch)
        self.gelu = nn.GELU()
        self.linear2 = nn.Linear(mid_ch, in_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.gelu(x)
        x = self.linear2(x)
        return x


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float,
        out_dim: Optional[int] = None,
    ):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        if out_dim is None:
            out_dim = dim
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    @property
    def unwrapped(self):
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, use_sdpa: bool = True):
        super().__init__()
        self.heads = heads
        head_dim = dim // heads
        self.scale = head_dim ** -0.5
        self.dropout_p = dropout
        self.use_sdpa = use_sdpa
        self.attn = None

        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    @property
    def unwrapped(self):
        return self

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.heads, C // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.use_sdpa and not return_attention and mask is None:
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout_p if self.training else 0.0,
                scale=self.scale,
            )
            attn = None
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x, attn


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_dim: int,
        dropout: float,
        drop_path: float,
        use_sdpa: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout, use_sdpa=use_sdpa)
        self.mlp = FeedForward(dim, mlp_dim, dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        y, attn = self.attn(self.norm1(x), mask, return_attention=return_attention)
        if return_attention:
            return attn
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class AdapterBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_dim: int,
        dropout: float,
        drop_path: float,
        use_sdpa: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.adapter = VitAdapter(dim, dim // 8)
        self.attn = Attention(dim, heads, dropout, use_sdpa=use_sdpa)
        self.mlp = FeedForward(dim, mlp_dim, dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        y, attn = self.attn(
            (self.norm1(x) + self.adapter(self.norm1(x))),
            mask,
            return_attention=return_attention,
        )
        if return_attention:
            return attn
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbedding(nn.Module):
    def __init__(
        self,
        image_size: Tuple[int, int],
        patch_size: int,
        embed_dim: int,
        channels: int,
    ):
        super().__init__()
        self.image_size = image_size
        if image_size[0] % patch_size != 0 or image_size[1] % patch_size != 0:
            raise ValueError("image dimensions must be divisible by the patch size")
        self.grid_size = (image_size[0] // patch_size, image_size[1] // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.patch_size = patch_size

        self.proj = nn.Conv2d(
            channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, im: torch.Tensor) -> torch.Tensor:
        x = self.proj(im).flatten(2).transpose(1, 2)
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        image_size: Tuple[int, int],
        patch_size: int,
        n_layers: int,
        d_model: int,
        d_ff: int,
        n_heads: int,
        n_cls: int,
        dropout: float = 0.1,
        drop_path_rate: float = 0.0,
        distilled: bool = False,
        channels: int = 3,
        use_adapter: bool = True,
        use_sdpa: bool = True,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(
            image_size,
            patch_size,
            d_model,
            channels,
        )
        self.patch_size = patch_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout)
        self.n_cls = n_cls

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.distilled = distilled
        if self.distilled:
            self.dist_token = nn.Parameter(torch.zeros(1, 1, d_model))
            self.pos_embed = nn.Parameter(
                torch.randn(1, self.patch_embed.num_patches + 2, d_model)
            )
            self.head_dist = nn.Linear(d_model, n_cls)
        else:
            self.pos_embed = nn.Parameter(
                torch.randn(1, self.patch_embed.num_patches + 1, d_model)
            )

        self.grad_checkpointing = bool(grad_checkpointing)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, n_layers)]
        block_cls = AdapterBlock if use_adapter else Block
        self.blocks = nn.ModuleList(
            [
                block_cls(d_model, n_heads, d_ff, dropout, dpr[i], use_sdpa=use_sdpa)
                for i in range(n_layers)
            ]
        )

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_cls)

        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)
        if self.distilled:
            trunc_normal_(self.dist_token, std=0.02)
        self.pre_logits = nn.Identity()

        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "dist_token"}

    @torch.jit.ignore()
    def load_pretrained(self, checkpoint_path, prefix=""):
        _load_weights(self, checkpoint_path, prefix)

    def forward(self, im: torch.Tensor, return_features: bool = False):
        B, _, H, W = im.shape
        PS = self.patch_size

        x = self.patch_embed(im)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        if self.distilled:
            dist_tokens = self.dist_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, dist_tokens, x), dim=1)
        else:
            x = torch.cat((cls_tokens, x), dim=1)

        pos_embed = self.pos_embed
        num_extra_tokens = 1 + self.distilled
        if (H // PS, W // PS) != self.patch_embed.grid_size or x.shape[
            1
        ] != pos_embed.shape[1]:
            pos_embed = resize_pos_embed(
                pos_embed,
                self.patch_embed.grid_size,
                (H // PS, W // PS),
                num_extra_tokens,
            )
        x = x + pos_embed
        x = self.dropout(x)

        mid_features = []
        for i, blk in enumerate(self.blocks):
            # In frozen mode `encoder.eval()` is set while `blk.adapter.train(mode)` tracks
            # training state, so check adapter.training as well for gradient checkpointing.
            in_train = self.training or getattr(
                getattr(blk, "adapter", None), "training", False
            )
            if self.grad_checkpointing and in_train and torch.is_grad_enabled():
                x = grad_ckpt(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if i in [5, 11, 17, 23]:
                mid_features.append(x)
        x = self.norm(x)

        if return_features:
            return x, mid_features

        if self.distilled:
            x, x_dist = x[:, 0], x[:, 1]
            x = self.head(x)
            x_dist = self.head_dist(x_dist)
            x = (x + x_dist) / 2
        else:
            x = x[:, 0]
            x = self.head(x)
        return x

    def get_attention_map(self, im: torch.Tensor, layer_id: int):
        if layer_id >= self.n_layers or layer_id < 0:
            raise ValueError(
                f"Provided layer_id: {layer_id} is not valid. 0 <= {layer_id} < {self.n_layers}."
            )
        B, _, H, W = im.shape
        PS = self.patch_size

        x = self.patch_embed(im)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        if self.distilled:
            dist_tokens = self.dist_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, dist_tokens, x), dim=1)
        else:
            x = torch.cat((cls_tokens, x), dim=1)

        pos_embed = self.pos_embed
        num_extra_tokens = 1 + self.distilled
        if (H // PS, W // PS) != self.patch_embed.grid_size or x.shape[
            1
        ] != pos_embed.shape[1]:
            pos_embed = resize_pos_embed(
                pos_embed,
                self.patch_embed.grid_size,
                (H // PS, W // PS),
                num_extra_tokens,
            )
        x = x + pos_embed

        for i, blk in enumerate(self.blocks):
            if i < layer_id:
                x = blk(x)
            else:
                return blk(x, return_attention=True)


class SpatialMaskNorm(nn.Module):
    """Normalize segmentation logits across spatial patch tokens per class."""

    def __init__(self, n_cls: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_cls))
        self.bias = nn.Parameter(torch.zeros(n_cls))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N_patches, n_cls)
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class SegmenterDecoder(nn.Module):
    def __init__(
        self,
        n_cls: int,
        patch_size: int,
        d_encoder: int,
        n_layers: int,
        n_heads: int,
        d_model: int,
        d_ff: int,
        drop_path_rate: float,
        dropout: float,
        use_sdpa: bool = True,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.d_encoder = d_encoder
        self.patch_size = patch_size
        self.n_layers = n_layers
        self.n_cls = n_cls
        self.d_model = d_model
        self.d_ff = d_ff
        self.scale = d_model ** -0.5
        self.grad_checkpointing = bool(grad_checkpointing)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, n_layers)]
        self.blocks = nn.ModuleList(
            [
                Block(d_model, n_heads, d_ff, dropout, dpr[i], use_sdpa=use_sdpa)
                for i in range(n_layers)
            ]
        )

        self.cls_emb = nn.Parameter(torch.randn(1, n_cls, d_model))
        self.proj_dec = nn.Linear(d_encoder, d_model)

        self.proj_patch = nn.Parameter(self.scale * torch.randn(d_model, d_model))
        self.proj_classes = nn.Parameter(self.scale * torch.randn(d_model, d_model))

        self.decoder_norm = nn.LayerNorm(d_model)
        self.mask_norm = SpatialMaskNorm(n_cls)

        self.apply(init_weights)
        trunc_normal_(self.cls_emb, std=0.02)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"cls_emb"}

    def forward(self, x: torch.Tensor, im_size: Tuple[int, int]) -> torch.Tensor:
        H, W = im_size
        GS = H // self.patch_size

        x = self.proj_dec(x)
        cls_emb = self.cls_emb.expand(x.size(0), -1, -1)
        x = torch.cat((x, cls_emb), 1)
        for blk in self.blocks:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = grad_ckpt(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = self.decoder_norm(x)

        patches, cls_seg_feat = x[:, : -self.n_cls], x[:, -self.n_cls :]
        patches = patches @ self.proj_patch
        cls_seg_feat = cls_seg_feat @ self.proj_classes

        patches = patches / patches.norm(dim=-1, keepdim=True)
        cls_seg_feat = cls_seg_feat / cls_seg_feat.norm(dim=-1, keepdim=True)

        masks = patches @ cls_seg_feat.transpose(1, 2)
        masks = self.mask_norm(masks)
        masks = rearrange(masks, "b (h w) n -> b n h w", h=int(GS))

        return masks

    def get_attention_map(self, x: torch.Tensor, layer_id: int):
        if layer_id >= self.n_layers or layer_id < 0:
            raise ValueError(
                f"Provided layer_id: {layer_id} is not valid. 0 <= {layer_id} < {self.n_layers}."
            )
        x = self.proj_dec(x)
        cls_emb = self.cls_emb.expand(x.size(0), -1, -1)
        x = torch.cat((x, cls_emb), 1)
        for i, blk in enumerate(self.blocks):
            if i < layer_id:
                x = blk(x)
            else:
                return blk(x, return_attention=True)


class FunduSegmenter(nn.Module):
    def __init__(
        self,
        pre_adapter: PreAdapter,
        encoder: VisionTransformer,
        decoder: SegmenterDecoder,
        post_adapter: PostAdapter,
        model_name: str = "RETFound_mae",
        adaptation: str = "frozen",
    ):
        super().__init__()
        self.patch_size = encoder.patch_size
        self.use_vit = True
        self.adaptation = adaptation
        self.model_name = model_name
        self.arch = "fundusegmenter"
        self.pre_adapter = pre_adapter
        self.encoder = encoder
        self.decoder = decoder
        self.post_adapter = post_adapter

    @torch.jit.ignore
    def no_weight_decay(self):
        def append_prefix_no_weight_decay(prefix, module):
            return set(map(lambda x: prefix + x, module.no_weight_decay()))

        nwd_params = append_prefix_no_weight_decay("encoder.", self.encoder).union(
            append_prefix_no_weight_decay("decoder.", self.decoder)
        )
        return nwd_params

    def train(self, mode: bool = True):
        super().train(mode)
        if self.adaptation == "frozen":
            self.encoder.eval()
            for blk in self.encoder.blocks:
                if hasattr(blk, "adapter"):
                    blk.adapter.train(mode)
        return self

    def forward(self, im: torch.Tensor) -> torch.Tensor:
        H_ori, W_ori = im.size(2), im.size(3)

        im = self.pre_adapter(im)
        H, W = im.size(2), im.size(3)

        x, mid_features = self.encoder(im, return_features=True)

        # remove CLS/DIST tokens for decoding
        num_extra_tokens = 1 + self.encoder.distilled
        x = x[:, num_extra_tokens:]

        mid_features[0] = mid_features[0][:, num_extra_tokens:]
        mid_features[1] = mid_features[1][:, num_extra_tokens:]
        mid_features[2] = mid_features[2][:, num_extra_tokens:]
        mid_features[3] = mid_features[3][:, num_extra_tokens:]

        x = self.decoder(x, (H, W))

        masks = self.post_adapter(x, mid_features, (H_ori, W_ori))

        return masks

    def get_attention_map_enc(self, im: torch.Tensor, layer_id: int):
        return self.encoder.get_attention_map(im, layer_id)

    def get_attention_map_dec(self, im: torch.Tensor, layer_id: int):
        x, _ = self.encoder(im, return_features=True)

        # remove CLS/DIST tokens for decoding
        num_extra_tokens = 1 + self.encoder.distilled
        x = x[:, num_extra_tokens:]

        return self.decoder.get_attention_map(x, layer_id)


def _resolve_retfound_ckpt(finetune_ckpt: str) -> str:
    if os.path.isfile(finetune_ckpt):
        print(f"[Backbone] Loading local checkpoint: {finetune_ckpt}")
        return finetune_ckpt

    repo_id = finetune_ckpt if "/" in finetune_ckpt else f"YukunZhou/{finetune_ckpt}"
    base_name = finetune_ckpt.split("/")[-1]
    filename = base_name if base_name.endswith(".pth") else f"{base_name}.pth"
    print(f"[Backbone] Downloading from HuggingFace Hub: {repo_id}/{filename}")
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception:
        return hf_hub_download(
            repo_id=repo_id, filename=filename, local_files_only=True
        )


def load_retfound_mae_weights(
    encoder: VisionTransformer, finetune_ckpt: str
) -> Tuple[List[str], List[str]]:
    """Load pre-trained RETFound_mae weights into FunduSegmenter's `VisionTransformer`."""
    if not finetune_ckpt:
        raise ValueError(
            "`finetune_ckpt` must be provided to load pre-trained RETFound weights."
        )

    checkpoint_path = _resolve_retfound_ckpt(finetune_ckpt)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint_encoder = dict(checkpoint["model"])
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint_encoder = dict(checkpoint["state_dict"])
    elif isinstance(checkpoint, dict):
        checkpoint_encoder = dict(checkpoint)
    else:
        raise ValueError(f"Unexpected checkpoint type: {type(checkpoint)}")

    state_dict = encoder.state_dict()
    for k in ["head.weight", "head.bias"]:
        if k in checkpoint_encoder and (
            k not in state_dict
            or checkpoint_encoder[k].shape != state_dict[k].shape
        ):
            del checkpoint_encoder[k]

    interpolate_pos_embed(encoder, checkpoint_encoder)
    msg = encoder.load_state_dict(checkpoint_encoder, strict=False)

    unexpected_missing = [
        k
        for k in msg.missing_keys
        if not (k.startswith("head.") or re.match(r"^blocks\.\d+\.adapter\.", k))
    ]
    if unexpected_missing:
        raise RuntimeError(
            f"Critical error loading FunduSegmenter RETFound_mae encoder: "
            f"unexpected missing keys: {unexpected_missing[:10]}"
        )

    print(
        f"[Backbone] Loaded FunduSegmenter RETFound_mae from {checkpoint_path} | "
        f"missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}"
    )
    return list(msg.missing_keys), list(msg.unexpected_keys)


def build_fundusegmenter_model(
    img_size: int = 592,
    num_classes: int = 1,
    adaptation: str = "frozen",
    drop_path_rate: float = 0.0,
    lora_rank: int = 16,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.05,
    grad_checkpointing: bool = False,
    finetune_ckpt: str = "RETFound_mae_natureCFP",
    norm: str = "bn",
) -> FunduSegmenter:
    """Build exact FunduSegmenter architecture with RETFound_mae backbone and adaptation setup."""
    eff_dp = 0.0 if adaptation == "frozen" else float(drop_path_rate)
    encoder = VisionTransformer(
        image_size=(int(img_size), int(img_size)),
        patch_size=16,
        n_layers=24,
        d_model=1024,
        d_ff=4096,
        n_heads=16,
        n_cls=1000,
        dropout=0.0,
        drop_path_rate=eff_dp,
        distilled=False,
        channels=3,
        use_adapter=True,
        use_sdpa=True,
        grad_checkpointing=bool(grad_checkpointing),
    )
    if finetune_ckpt:
        load_retfound_mae_weights(encoder, finetune_ckpt)

    decoder = SegmenterDecoder(
        n_cls=int(num_classes),
        patch_size=16,
        d_encoder=1024,
        n_layers=2,
        n_heads=16,
        d_model=1024,
        d_ff=4096,
        drop_path_rate=0.0,
        dropout=0.1,
        use_sdpa=True,
        grad_checkpointing=bool(grad_checkpointing),
    )
    pre_adapter = PreAdapter(input_channel=3, mid_channel=64, norm=norm)
    post_adapter = PostAdapter(
        input_channel=int(num_classes),
        mid_channel=64,
        output_channel=int(num_classes),
        norm=norm,
    )
    model = FunduSegmenter(
        pre_adapter=pre_adapter,
        encoder=encoder,
        decoder=decoder,
        post_adapter=post_adapter,
        model_name="RETFound_mae",
        adaptation=adaptation,
    )

    if adaptation == "frozen":
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        for block in model.encoder.blocks:
            for p in block.adapter.parameters():
                p.requires_grad_(True)
        model.train(True)
    elif adaptation == "lora":
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        n_lora = apply_lora(
            model.encoder,
            r=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            targets=("attn.qkv", "attn.proj"),
        )
        for block in model.encoder.blocks:
            for p in block.adapter.parameters():
                p.requires_grad_(True)
        print(
            f"[Adaptation] Applied LoRA (rank={lora_rank}, alpha={lora_alpha}) "
            f"to {n_lora} FunduSegmenter attention linear layers + per-block adapters."
        )
    elif adaptation == "finetune":
        for p in model.encoder.parameters():
            p.requires_grad_(True)
        for p in model.encoder.head.parameters():
            p.requires_grad_(False)
    else:
        raise ValueError(f"Unknown adaptation mode: {adaptation}")

    return model
