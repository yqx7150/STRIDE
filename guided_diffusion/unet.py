from abc import abstractmethod

import math
import torch
# from torchviz import make_dot
import numpy as np
import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import SiLU

from . fp16_util import convert_module_to_f16, convert_module_to_f32, freeze_module_grad
from . nn import (
    checkpoint,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)


class AttentionPool2d(nn.Module):
    """
    Adapted from CLIP: https://github.com/openai/CLIP/blob/main/clip/model.py
    """

    def __init__(
            self,
            spacial_dim: int,
            embed_dim: int,
            num_heads_channels: int,
            output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            th.randn(embed_dim, spacial_dim ** 2 + 1) / embed_dim ** 0.5
        )
        self.qkv_proj = conv_nd(1, embed_dim, 3 * embed_dim, 1)
        self.c_proj = conv_nd(1, embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        b, c, *_spatial = x.shape
        x = x.reshape(b, c, -1)  # NC(HW)
        x = th.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)  # NC(HW+1)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)  # NC(HW+1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)




class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.

    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
            self,
            channels,
            emb_channels,
            dropout,
            out_channels=None,
            use_conv=False,
            use_scale_shift_norm=False,
            dims=2,
            use_checkpoint=False,
            up=False,
            down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.

        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h



class ResBlock_fusion(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.

    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
            self,
            channels,
            emb_channels,
            dropout,
            out_channels,
            use_conv=False,
            use_scale_shift_norm=False,
            dims=2,
            use_checkpoint=False,
            up=False,
            down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.

        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h




class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.

    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
            self,
            channels,
            num_heads=1,
            num_head_channels=-1,
            use_checkpoint=False,
            use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                    channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        if use_new_attention_order:
            # split qkv before split heads
            self.attention = QKVAttention(self.num_heads)
        else:
            # split heads before split qkv
            self.attention = QKVAttentionLegacy(self.num_heads)

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(self._forward, (x,), self.parameters(), True)

    def _forward(self, x):
        b, c, *spatial = x.shape
        # print("x.shape : ",x.shape)
        x = x.reshape(b, c, -1)
        # print("x.reshape(b, c, -1) : ", x.shape)
        qkv = self.qkv(self.norm(x))
        # print("qkv. : ", qkv.shape)
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


def count_flops_attn(model, _x, y):
    """
    A counter for the `thop` package to count the operations in an
    attention operation.
    Meant to be used like:
        macs, params = thop.profile(
            model,
            inputs=(inputs, timestamps),
            custom_ops={QKVAttention: QKVAttention.count_flops},
        )
    """
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    # We perform two matmuls with the same number of ops.
    # The first computes the weight matrix, the second computes
    # the combination of the value vectors.
    matmul_ops = 2 * b * (num_spatial ** 2) * c
    model.total_ops += th.DoubleTensor([matmul_ops])


class QKVAttentionLegacy(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.

        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)

        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )
        # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention and splits in a different order.
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.

        :param qkv: an [N x (3 * H * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


# --------------------------------------------
# simpleEncoder
# --------------------------------------------

class ConvBlock(nn.Module):
    """
    Applies `num_layers` 3x3 convolutions each followed by ReLU then downsamples
    via 2x2 max pool.
    """

    def __init__(self, num_layers, in_channels, out_channels):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Sequential(
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, padding=1),
                SiLU()
            )
                for i in range(num_layers)]
        )
        self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        for conv in self.convs:
            x = conv(x)
        x = self.downsample(x)
        return x


class tinyEncoder(nn.Module):
    """
    Applies several ConvBlocks each doubling the number of channels, and
    halving the feature map size, before taking a global average.
    """

    def __init__(self, in_channels, first_channels, num_blocks, num_classes, use_fp16=True):
        super().__init__()

        self.dtype = th.float16 if use_fp16 else th.float32

        self.blocks = nn.ModuleList(
            [ConvBlock(
                2 if i == 0 else 2,
                in_channels=(in_channels if i == 0 else first_channels * (2 ** (i - 1))),
                out_channels=first_channels * (2 ** i))
                for i in range(num_blocks)]
        )
        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.linears = nn.Sequential(
            nn.Linear(first_channels * (2 ** (num_blocks - 1)) * 4 * 4,
                      first_channels * (2 ** (num_blocks - 1)) * 4 * 4),
            nn.Linear(first_channels * (2 ** (num_blocks - 1)) * 4 * 4, first_channels * (2 ** (num_blocks - 1)) * 4),
            nn.Linear(first_channels * (2 ** (num_blocks - 1) * 4), num_classes)
        )

    def forward(self, x):
        h = x.type(self.dtype)
        for block in self.blocks:
            h = block(h)
        h = self.global_pool(h)
        h = h.flatten(1)
        h = h.type(x.dtype)
        x = self.linears(h)
        return x

#=============================================调用这里===================================================================

class UNetModel_ct_img_test(nn.Module):

    def __init__(
            self,
            image_size,
            in_channels,
            out_channels,
            model_channels,
            num_res_blocks,
            attention_resolutions,
            dropout=0,
            channel_mult=(1, 2, 4, 8),
            conv_resample=True,
            dims=2,
            use_checkpoint=False,
            use_fp16=False,
            num_heads=1,
            num_head_channels=-1,
            num_heads_upsample=-1,
            use_scale_shift_norm=False,
            resblock_updown=False,
            use_new_attention_order=False,
            num_add_res=1,
            freeze_emd_encoder=False,
            w=1.50,
            cond_prob=0.5,
            weighted_condition=False, #训练的时候是False
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample

        time_embed_dim = model_channels * 4
        self.freeze_emd_encoder = freeze_emd_encoder
        self.cond_prob = th.tensor(cond_prob)
        self.weighted_condition = weighted_condition
        self.w = w
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        # 全局分支编码器（处理完整输入和条件信息）
        ch_global = int(channel_mult[0] * model_channels)
        self.global_input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(conv_nd(dims, in_channels * 2, ch_global, 3, padding=1))]
        )
        global_input_block_chans = [ch_global]
        global_ds = 1

        # 引导分支编码器（处理mask区域和条件信息）
        ch_guide = int(channel_mult[0] * model_channels)
        self.guide_input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(conv_nd(dims, in_channels * 2, ch_guide, 3, padding=1))]
        )
        guide_input_block_chans = [ch_guide]
        guide_ds = 1

        # # 特征融合模块
        # self.fusion_blocks = nn.ModuleList()

        for level, mult in enumerate(channel_mult):
            # 全局分支处理
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch_global,
                        time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch_global = int(mult * model_channels)
                if global_ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch_global,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.global_input_blocks.append(TimestepEmbedSequential(*layers))
                global_input_block_chans.append(ch_global)

            # 引导分支处理
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch_guide,
                        time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch_guide = int(mult * model_channels)
                if guide_ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch_guide,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.guide_input_blocks.append(TimestepEmbedSequential(*layers))
                guide_input_block_chans.append(ch_guide)


            # 下采样（两个分支同步下采样）
            if level != len(channel_mult) - 1:
                # 全局分支下采样
                out_ch_global = ch_global
                self.global_input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch_global,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch_global,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        ) if resblock_updown else Downsample(ch_global, conv_resample, dims=dims, out_channels=out_ch_global)
                    )
                )
                ch_global = out_ch_global
                global_input_block_chans.append(ch_global)
                global_ds *= 2
                
                # 引导分支下采样
                out_ch_guide = ch_guide
                self.guide_input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch_guide,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch_guide,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        ) if resblock_updown else Downsample(ch_guide, conv_resample, dims=dims, out_channels=out_ch_guide)
                    )
                )
                ch_guide = out_ch_guide
                guide_input_block_chans.append(ch_guide)
                guide_ds *= 2
                
                # # 添加特征融合模块
                # self.fusion_blocks.append(nn.Sequential(
                #     nn.Conv2d(ch_global + ch_guide, ch_global, kernel_size=1),
                #     nn.GroupNorm(8, ch_global),
                #     nn.SiLU()
                # ))


        # 中间块（两个分支独立处理后融合）
        self.global_middle_block = TimestepEmbedSequential(
            ResBlock(
                ch_global,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch_global,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_new_attention_order=use_new_attention_order,
            ),
            ResBlock(
                ch_global,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        
        self.guide_middle_block = TimestepEmbedSequential(
            ResBlock(
                ch_guide,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch_guide,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_new_attention_order=use_new_attention_order,
            ),
            ResBlock(
                ch_guide,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        
        # 定义中间层融合模块（使用TimestepEmbedSequential+ResBlock）
        self.fusion_middle = TimestepEmbedSequential(
            ResBlock_fusion(
                ch_global + ch_guide,  # 输入通道：拼接后的通道数
                time_embed_dim,    # 时间嵌入维度
                dropout,
                ch_global,           # 输出通道：保持与原特征一致
                dims=dims,                           # 2D卷积
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,        # 使用Scale-Shift归一化（扩散模型常用）
            )
        )

        # # 中间特征融合
        # self.fusion_middle = nn.Sequential(
        #     nn.Conv2d(ch_global + ch_guide, ch_global, kernel_size=1),
        #     nn.GroupNorm(8, ch_global),
        #     nn.SiLU()
        # )

        # 解码器（融合两个分支的特征）
        self.output_blocks = nn.ModuleList([])
        global_output_block_chans = global_input_block_chans 
        guide_output_block_chans = guide_input_block_chans 
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                # 获取全局分支和解码器分支的特征通道数
                ich_global = global_output_block_chans.pop() 
                ich_guide = guide_output_block_chans.pop()

                layers = [
                    ResBlock(
                        ch_global + ich_global + ich_guide,  # 融合四部分特征
                        time_embed_dim,
                        dropout,
                        out_channels=int(model_channels * mult),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]

                if global_ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch_global,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )

                if level and i == num_res_blocks:
                    out_ch = ch_global
                    layers.append(
                        ResBlock(
                            ch_global,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        ) if resblock_updown else Upsample(ch_global, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    global_ds //= 2
                    guide_ds //= 2

                self.output_blocks.append(TimestepEmbedSequential(*layers))
                ch_global = int(model_channels * mult)
                ch_guide = int(model_channels * mult)

        self.out = nn.Sequential(
            normalization(ch_global),
            nn.SiLU(),
            zero_module(conv_nd(dims, ch_global, out_channels, 3, padding=1)),
        )

    def convert_to_fp16(self):
        """转换模块到float16"""
        self.global_input_blocks.apply(convert_module_to_f16)
        self.guide_input_blocks.apply(convert_module_to_f16)
        self.global_middle_block.apply(convert_module_to_f16)
        self.guide_middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """转换模块到float32"""
        self.global_input_blocks.apply(convert_module_to_f32)
        self.guide_input_blocks.apply(convert_module_to_f32)
        self.global_middle_block.apply(convert_module_to_f32)
        self.guide_middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)

    def freeze_module(self):
        self.meas_encoder.apply(freeze_module_grad)

    def _forward(self, ipt, timesteps, weighted_condition):

        [x, sparse_sino, L_sparse_sino] = ipt # 全彩图

        c_ = 1. if weighted_condition else th.bernoulli(self.cond_prob).type(self.dtype)  # 训练的时候为False，走cond_prob
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        h_global = th.cat([x.type(self.dtype), c_ * sparse_sino.type(self.dtype)], dim=1) # 1*2*768*768
        h_guide = th.cat([x.type(self.dtype),  c_ *L_sparse_sino.type(self.dtype)], dim=1) # 1*2*768*768

        # 全局分支前向传播
        hs_global = []
        for module in self.global_input_blocks:
            h_global = module(h_global, emb)
            hs_global.append(h_global)

        # 引导分支前向传播
        hs_guide = []
        for module in self.guide_input_blocks:
            h_guide = module(h_guide, emb)
            hs_guide.append(h_guide)
        
        #中间层
        h_global = self.global_middle_block(h_global, emb) # 1*256*12*12
        h_guide = self.guide_middle_block(h_guide, emb) # 1*256*12*12

        h = self.fusion_middle(th.cat([h_global, h_guide], dim=1), emb) # 1*256*12*12

        for module in self.output_blocks:
            h = th.cat([h, hs_global.pop(), hs_guide.pop()], dim=1)
            h = module(h, emb)

        h = h.type(x.dtype) # 1*32*768*768

        return self.out(h)

    def forward(self, ipt, timesteps):
        if self.weighted_condition:
            out = self.w * self._forward(ipt, timesteps, weighted_condition=True) + \
                  (1 - self.w) * self._forward(ipt, timesteps, weighted_condition=False)
        else:
            out = self._forward(ipt, timesteps, weighted_condition=False)

        return out


class CT_IMG_Model_test(UNetModel_ct_img_test):
    """
    A UNetModel that performs super-resolution.

    Expects an extra kwarg `low_res` to condition on a low-resolution image.
    """

    def __init__(self, image_size, in_channels, *args, **kwargs):
        super().__init__(image_size, in_channels, *args, **kwargs)

    def forward(self, ipt, timesteps, **kwargs):
        return super().forward(ipt, timesteps, **kwargs)

