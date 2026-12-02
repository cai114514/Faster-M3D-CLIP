# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from collections.abc import Sequence
import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.blocks.patchembedding import PatchEmbeddingBlock
from monai.networks.blocks.transformerblock import TransformerBlock


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _fast_patch_embed(pe, x):
    # Pure-PyTorch equivalent of MONAI PatchEmbeddingBlock (perceptron, 3D) with zero einops graph breaks
    if pe.proj_type == "perceptron" and isinstance(pe.patch_embeddings, nn.Sequential) and len(pe.patch_embeddings) == 2 and x.ndim == 5:
        b, c, H, W, D = x.shape
        # Infer patch sizes from einops Rearrange axes_lengths
        axes_len = getattr(pe.patch_embeddings[0], "axes_lengths", None)
        if axes_len is not None and "p1" in axes_len and "p2" in axes_len and "p3" in axes_len:
            p1, p2, p3 = axes_len["p1"], axes_len["p2"], axes_len["p3"]
            h, w, d = H // p1, W // p2, D // p3
            x = x.view(b, c, h, p1, w, p2, d, p3).permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(b, h * w * d, p1 * p2 * p3 * c)
            x = pe.patch_embeddings[1](x)
            x = x + pe.position_embeddings
            if pe.dropout.p > 0.0:
                x = pe.dropout(x)
            return x
    return pe(x)


def _bf16_layer_norm(ln: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    # Keep internal LayerNorm stats in fp32 (PyTorch BF16 native_layer_norm accumulates in fp32)
    # while keeping inputs/outputs in bf16 when x is bf16.
    w = ln.weight.to(x.dtype) if ln.weight is not None else None
    b = ln.bias.to(x.dtype) if ln.bias is not None else None
    return F.layer_norm(x, ln.normalized_shape, w, b, ln.eps)


def _sablock_sdpa_forward(self, x):
    if self.save_attn:
        output = self.input_rearrange(self.qkv(x))
        q, k, v = output[0], output[1], output[2]
        att_mat = (torch.einsum("blxd,blyd->blxy", q, k) * self.scale).softmax(dim=-1)
        self.att_mat = att_mat.detach()
        att_mat = self.drop_weights(att_mat)
        x = torch.einsum("bhxy,bhyd->bhxd", att_mat, v)
        x = self.out_rearrange(x)
        x = self.out_proj(x)
        x = self.drop_output(x)
        return x

    b, s, _ = x.shape
    qkv = self.qkv(x).view(b, s, 3, self.num_heads, self.dim_head)
    q, k, v = qkv.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    drop_p = self.drop_weights.p if self.training else 0.0
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, scale=self.scale)
    x = x.transpose(1, 2).reshape(b, s, self.inner_dim)
    x = self.out_proj(x)
    if self.drop_output.p > 0.0:
        x = self.drop_output(x)
    return x

class ViT(nn.Module):
    """
    Vision Transformer (ViT), based on: "Dosovitskiy et al.,
    An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale <https://arxiv.org/abs/2010.11929>"

    ViT supports Torchscript but only works for Pytorch after 1.8.
    """

    def __init__(
        self,
        in_channels: int,
        img_size: Sequence[int] | int,
        patch_size: Sequence[int] | int,
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        num_layers: int = 12,
        num_heads: int = 12,
        pos_embed: str = "conv",
        classification: bool = False,
        num_classes: int = 2,
        dropout_rate: float = 0.0,
        spatial_dims: int = 3,
        post_activation="Tanh",
        qkv_bias: bool = False,
        save_attn: bool = False,
    ) -> None:
        """
        Args:
            in_channels (int): dimension of input channels.
            img_size (Union[Sequence[int], int]): dimension of input image.
            patch_size (Union[Sequence[int], int]): dimension of patch size.
            hidden_size (int, optional): dimension of hidden layer. Defaults to 768.
            mlp_dim (int, optional): dimension of feedforward layer. Defaults to 3072.
            num_layers (int, optional): number of transformer blocks. Defaults to 12.
            num_heads (int, optional): number of attention heads. Defaults to 12.
            pos_embed (str, optional): position embedding layer type. Defaults to "conv".
            classification (bool, optional): bool argument to determine if classification is used. Defaults to False.
            num_classes (int, optional): number of classes if classification is used. Defaults to 2.
            dropout_rate (float, optional): faction of the input units to drop. Defaults to 0.0.
            spatial_dims (int, optional): number of spatial dimensions. Defaults to 3.
            post_activation (str, optional): add a final acivation function to the classification head
                when `classification` is True. Default to "Tanh" for `nn.Tanh()`.
                Set to other values to remove this function.
            qkv_bias (bool, optional): apply bias to the qkv linear layer in self attention block. Defaults to False.
            save_attn (bool, optional): to make accessible the attention in self attention block. Defaults to False.

        Examples::

            # for single channel input with image size of (96,96,96), conv position embedding and segmentation backbone
            >>> net = ViT(in_channels=1, img_size=(96,96,96), pos_embed='conv')

            # for 3-channel with image size of (128,128,128), 24 layers and classification backbone
            >>> net = ViT(in_channels=3, img_size=(128,128,128), pos_embed='conv', classification=True)

            # for 3-channel with image size of (224,224), 12 layers and classification backbone
            >>> net = ViT(in_channels=3, img_size=(224,224), pos_embed='conv', classification=True, spatial_dims=2)

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size should be divisible by num_heads.")
        self.hidden_size = hidden_size
        self.classification = classification
        self.patch_embedding = PatchEmbeddingBlock(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            pos_embed=pos_embed,
            dropout_rate=dropout_rate,
            spatial_dims=spatial_dims,
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_size, mlp_dim, num_heads, dropout_rate, qkv_bias, save_attn)
                for i in range(num_layers)
            ]
        )
        self._vit_sdpa = _env_flag("M3D_VIT_SDPA")
        self._vit_bf16_res = _env_flag("M3D_VIT_BF16_RESIDUAL")
        self._vit_fast_pe = bool(os.environ.get("M3D_COMPILE_VIT", "").strip()) or self._vit_bf16_res
        if self._vit_sdpa:
            for blk in self.blocks:
                blk.attn.forward = types.MethodType(_sablock_sdpa_forward, blk.attn)
        self.norm = nn.LayerNorm(hidden_size)
        if self.classification:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
            # if post_activation == "Tanh":
            #     self.classification_head = nn.Sequential(nn.Linear(hidden_size, num_classes), nn.Tanh())
            # else:
            #     self.classification_head = nn.Linear(hidden_size, num_classes)  # type: ignore

    def _forward_block_bf16(self, blk, x):
        h = _bf16_layer_norm(blk.norm1, x)
        x = x + blk.attn(h)
        h2 = _bf16_layer_norm(blk.norm2, x)
        x = x + blk.mlp(h2)
        return x

    def _forward_last_block_cls(self, blk, x):
        b, s, c = x.shape
        h = _bf16_layer_norm(blk.norm1, x) if self._vit_bf16_res else blk.norm1(x)
        attn = blk.attn
        w = attn.qkv.weight
        bias = attn.qkv.bias
        inner = attn.inner_dim
        h_cls = h[:, :1, :]
        q = F.linear(h_cls, w[:inner], bias[:inner] if bias is not None else None)
        kv = F.linear(h, w[inner:], bias[inner:] if bias is not None else None)
        q = q.view(b, 1, attn.num_heads, attn.dim_head).transpose(1, 2)
        k, v = kv.view(b, s, 2, attn.num_heads, attn.dim_head).unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        drop_p = attn.drop_weights.p if attn.training else 0.0
        if self._vit_sdpa and not attn.save_attn:
            # S_q == 1: explicit matmul + fp32 softmax avoids a PyTorch 2.8 Inductor backward bug
            # in compiled SDPA for S_q=1 and is faster than split-KV FlashAttention.
            scores = torch.matmul(q, k.transpose(-2, -1)) * attn.scale
            probs = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype)
            if drop_p > 0.0:
                probs = F.dropout(probs, p=drop_p, training=True)
            attn_out = torch.matmul(probs, v)
        else:
            att_mat = (torch.einsum("blxd,blyd->blxy", q, k) * attn.scale).softmax(dim=-1)
            att_mat = attn.drop_weights(att_mat)
            attn_out = torch.einsum("bhxy,bhyd->bhxd", att_mat, v)
        attn_out = attn_out.transpose(1, 2).reshape(b, 1, inner)
        attn_out = attn.out_proj(attn_out)
        if attn.drop_output.p > 0.0:
            attn_out = attn.drop_output(attn_out)
        cls_x = x[:, :1, :] + attn_out
        h2 = _bf16_layer_norm(blk.norm2, cls_x) if self._vit_bf16_res else blk.norm2(cls_x)
        cls_x = cls_x + blk.mlp(h2)
        return cls_x

    def forward(self, x, cls_only: bool = False):
        if self._vit_fast_pe:
            x = _fast_patch_embed(self.patch_embedding, x)
        else:
            x = self.patch_embedding(x)
        if self._vit_bf16_res and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        if hasattr(self, "cls_token"):
            cls_token = self.cls_token.to(x.dtype) if self._vit_bf16_res else self.cls_token
            cls_token = cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1)
        if cls_only and len(self.blocks) > 0:
            if self._vit_bf16_res:
                for blk in self.blocks[:-1]:
                    x = self._forward_block_bf16(blk, x)
                x = self._forward_last_block_cls(self.blocks[-1], x)
                x = _bf16_layer_norm(self.norm, x)
            else:
                for blk in self.blocks[:-1]:
                    x = blk(x)
                x = self._forward_last_block_cls(self.blocks[-1], x)
                x = self.norm(x)
            return x, []
        hidden_states_out = []
        for blk in self.blocks:
            x = self._forward_block_bf16(blk, x) if self._vit_bf16_res else blk(x)
            hidden_states_out.append(x)
        x = _bf16_layer_norm(self.norm, x) if self._vit_bf16_res else self.norm(x)
        # if hasattr(self, "classification_head"):
        #     x = self.classification_head(x[:, 0])
        return x, hidden_states_out





class ViT3DTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.select_layer = config.vision_select_layer
        self.select_feature = config.vision_select_feature

        self.vision_tower = ViT(
            in_channels=self.config.image_channel,
            img_size=self.config.image_size,
            patch_size=self.config.patch_size,
            pos_embed="perceptron",
            spatial_dims=len(self.config.patch_size),
            classification=True,
        )

    def forward(self, images):
        last_feature, hidden_states = self.vision_tower(images)
        if self.select_layer == -1:
            image_features = last_feature
        elif self.select_layer < -1:
            image_features = hidden_states[self.select_feature]
        else:
            raise ValueError(f'Unexpected select layer: {self.select_layer}')

        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]
        elif self.select_feature == 'cls_patch':
            image_features = image_features
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')

        return image_features

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def hidden_size(self):
        return self.vision_tower.hidden_size