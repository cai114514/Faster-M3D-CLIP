import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PreTrainedModel, PretrainedConfig, BertModel, AutoConfig, AutoModel
from LaMed.src.model.multimodal_encoder.vit import ViT
from LaMed.src.utils.dist_utils import gather_features


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _bert_ln(x, w, b, eps: float, bf16_res: bool):
    if bf16_res:
        return F.layer_norm(x, (x.shape[-1],), w.to(x.dtype), b.to(x.dtype), eps)
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def _bert_emb_pre_drop(input_ids, word_w, tok_type_w0, pos_w, ln_w, ln_b, eps: float, bf16_res: bool):
    bsz, seq_len = input_ids.shape
    h = F.embedding(input_ids, word_w) + tok_type_w0 + pos_w[:seq_len]
    if bf16_res and torch.is_autocast_enabled("cuda"):
        h = h.to(torch.get_autocast_dtype("cuda"))
    return _bert_ln(h, ln_w, ln_b, eps, bf16_res)


def _bert_qkv_proj(h, wq, bq, wk, bk, wv, bv, num_heads: int, head_dim: int):
    bsz, seq_len, _ = h.shape
    w_qkv = torch.cat((wq, wk, wv), dim=0)
    b_qkv = torch.cat((bq, bk, bv), dim=0)
    qkv = F.linear(h, w_qkv, b_qkv).view(bsz, seq_len, 3, num_heads, head_dim)
    q, k, v = qkv.unbind(dim=2)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def _bert_out_proj(attn_out, w, b):
    bsz, num_heads, seq_len, head_dim = attn_out.shape
    x = attn_out.transpose(1, 2).reshape(bsz, seq_len, num_heads * head_dim)
    return F.linear(x, w, b)


def _bert_ln_ffn(attn_drop, residual, ln_w, ln_b, eps: float, w1, b1, w2, b2, bf16_res: bool):
    if bf16_res:
        attn_out = _bert_ln(attn_drop + residual, ln_w, ln_b, eps, True)
    else:
        attn_out = _bert_ln(attn_drop + residual, ln_w, ln_b, eps, False)
    inter = F.gelu(F.linear(attn_out, w1, b1))
    ffn_out = F.linear(inter, w2, b2)
    return attn_out, ffn_out


def _bert_res_ln(x, residual, ln_w, ln_b, eps: float, bf16_res: bool):
    return _bert_ln(x + residual, ln_w, ln_b, eps, bf16_res)


def _bert_res_ln_qkv(x, residual, ln_w, ln_b, eps: float, wq, bq, wk, bk, wv, bv, num_heads: int, head_dim: int, bf16_res: bool):
    h = _bert_ln(x + residual, ln_w, ln_b, eps, bf16_res)
    bsz, seq_len, _ = h.shape
    w_qkv = torch.cat((wq, wk, wv), dim=0)
    b_qkv = torch.cat((bq, bk, bv), dim=0)
    qkv = F.linear(h, w_qkv, b_qkv).view(bsz, seq_len, 3, num_heads, head_dim)
    q, k, v = qkv.unbind(dim=2)
    return h, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def _bert_last_cls_head(x_drop, residual, ln_w, ln_b, eps: float, proj_w, proj_b, bf16_res: bool):
    cls = _bert_ln(x_drop[:, 0] + residual[:, 0], ln_w, ln_b, eps, bf16_res)
    feats = F.linear(cls, proj_w, proj_b)
    return F.normalize(feats, dim=-1)


_COMPILED_BERT_OPS = {}
_INDUCTOR_CONFIGURED = False


def _configure_inductor():
    global _INDUCTOR_CONFIGURED
    if _INDUCTOR_CONFIGURED:
        return
    tune = os.environ.get("M3D_INDUCTOR_TUNE", "").strip().lower()
    if not tune or tune in ("0", "false", "off"):
        return
    import torch._inductor.config as icfg
    icfg.epilogue_fusion = True
    icfg.aggressive_fusion = True
    if tune in ("coord", "all", "gemm_coord"):
        icfg.coordinate_descent_tuning = True
    if tune in ("gemm", "gemm_coord"):
        icfg.max_autotune_gemm = True
        icfg.max_autotune_gemm_backends = "ATEN"
    elif tune == "all":
        icfg.max_autotune_gemm = True
        icfg.max_autotune_gemm_backends = "ATEN,TRITON"
    _INDUCTOR_CONFIGURED = True


def _get_bert_ops(compile_mode: str):
    if not compile_mode:
        return (
            _bert_emb_pre_drop,
            _bert_qkv_proj,
            _bert_out_proj,
            _bert_ln_ffn,
            _bert_res_ln,
            _bert_res_ln_qkv,
            _bert_last_cls_head,
        )
    if compile_mode not in _COMPILED_BERT_OPS:
        _configure_inductor()
        kw = {} if compile_mode in ("1", "true", "yes", "on", "default") else {"mode": compile_mode}
        _COMPILED_BERT_OPS[compile_mode] = (
            torch.compile(_bert_emb_pre_drop, **kw),
            torch.compile(_bert_qkv_proj, **kw),
            torch.compile(_bert_out_proj, **kw),
            torch.compile(_bert_ln_ffn, **kw),
            torch.compile(_bert_res_ln, **kw),
            torch.compile(_bert_res_ln_qkv, **kw),
            torch.compile(_bert_last_cls_head, **kw),
        )
    return _COMPILED_BERT_OPS[compile_mode]


class M3DCLIPConfig(PretrainedConfig):
    model_type = "m3d_clip"

    def __init__(
        self,
        language_model_name_or_path: str = "",
        local_loss: bool = False,
        gather_loss: bool = True,
        in_channels: int = 1,
        img_size: tuple = (32, 256, 256),
        patch_size: tuple = (4, 16, 16),
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        num_layers: int = 12,
        num_heads: int = 12,
        pos_embed: str = "perceptron",
        dropout_rate: float = 0,
        spatial_dims: int = 3,
        max_text_len: int = 128,
        vocab_size: int = 30522,
        **kwargs,
    ):
        self.language_model_name_or_path = language_model_name_or_path
        self.in_channels = in_channels
        self.img_size = img_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.mlp_dim = mlp_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.pos_embed = pos_embed
        self.dropout_rate = dropout_rate
        self.spatial_dims = spatial_dims
        self.local_loss = local_loss
        self.gather_loss = gather_loss
        self.max_text_len = max_text_len
        self.vocab_size = vocab_size
        super().__init__(**kwargs)




class M3DCLIP(PreTrainedModel):
    config_class = M3DCLIPConfig

    def __init__(self, config):
        super().__init__(config)
        self.vision_encoder = ViT(
            in_channels=config.in_channels,
            img_size=config.img_size,
            patch_size=config.patch_size,
            hidden_size=config.hidden_size,
            mlp_dim=config.mlp_dim,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            pos_embed=config.pos_embed,
            dropout_rate=config.dropout_rate,
            spatial_dims=config.spatial_dims,
            classification=True,
        )

        self.language_encoder = BertModel.from_pretrained(config.language_model_name_or_path)

        self.mm_vision_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.mm_language_proj = nn.Linear(config.hidden_size, config.hidden_size)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.local_loss = config.local_loss
        self.gather_loss = config.gather_loss

        self._use_cls_prune = _env_flag("M3D_CLS_PRUNE")
        self._use_bert_fast = _env_flag("M3D_BERT_FAST")
        self._use_bert_cudnn = _env_flag("M3D_BERT_CUDNN")
        self._use_bert_fused_ln_qkv = _env_flag("M3D_BERT_FUSED_LN_QKV")
        self._use_dual_stream = _env_flag("M3D_DUAL_STREAM")
        self._bert_bf16_res = _env_flag("M3D_BERT_BF16_RESIDUAL")
        self._compile_vit_mode = os.environ.get("M3D_COMPILE_VIT", "").strip()
        self._compile_bert_mode = os.environ.get("M3D_COMPILE_BERT_REGIONS", "").strip()
        self._compiled_vit_fn = None
        self._vit_stream = None

    def encode_image(self, image):
        image_feats, _ = self.vision_encoder(image)
        image_feats = self.mm_vision_proj(image_feats)
        image_feats = F.normalize(image_feats, dim=-1)

        return image_feats

    def encode_text(self, input_id, attention_mask):
        text_feats = self.language_encoder(input_id, attention_mask=attention_mask)["last_hidden_state"]
        text_feats = self.mm_language_proj(text_feats)
        text_feats = F.normalize(text_feats, dim=-1)

        return text_feats

    def _encode_image_cls_impl(self, image):
        image_feats, _ = self.vision_encoder(image, cls_only=True)
        image_feats = self.mm_vision_proj(image_feats[:, 0])
        image_feats = F.normalize(image_feats, dim=-1)
        return image_feats

    def _encode_image_cls(self, image):
        if self._compile_vit_mode:
            if self._compiled_vit_fn is None:
                _configure_inductor()
                kw = {} if self._compile_vit_mode in ("1", "true", "yes", "on", "default") else {"mode": self._compile_vit_mode}
                self._compiled_vit_fn = torch.compile(self._encode_image_cls_impl, **kw)
            return self._compiled_vit_fn(image)
        return self._encode_image_cls_impl(image)

    def _encode_text_cls(self, input_ids, attention_mask):
        bert = self.language_encoder
        input_shape = input_ids.size()
        extended_mask = bert.get_extended_attention_mask(attention_mask, input_shape)
        if not self._use_bert_fast:
            hidden = bert.embeddings(input_ids=input_ids)
            for layer in bert.encoder.layer:
                hidden = layer(hidden, attention_mask=extended_mask)[0]
            cls_out = hidden[:, 0]
            text_feats = self.mm_language_proj(cls_out)
            text_feats = F.normalize(text_feats, dim=-1)
            return text_feats

        emb_op, qkv_op, out_op, ln_ffn_op, res_ln_op, res_ln_qkv_op, last_cls_op = _get_bert_ops(self._compile_bert_mode)
        bf16_res = self._bert_bf16_res
        emb = bert.embeddings
        hidden = emb_op(
            input_ids,
            emb.word_embeddings.weight,
            emb.token_type_embeddings.weight[0],
            emb.position_embeddings.weight,
            emb.LayerNorm.weight,
            emb.LayerNorm.bias,
            emb.LayerNorm.eps,
            bf16_res,
        )
        hidden = emb.dropout(hidden)

        use_cudnn_sdp = (
            hidden.is_cuda
            and not torch.are_deterministic_algorithms_enabled()
            and torch.is_autocast_enabled("cuda")
        )
        if use_cudnn_sdp:
            extended_mask = extended_mask.to(torch.get_autocast_dtype("cuda"))

        layers = bert.encoder.layer
        n_layers = len(layers)
        fused_ln_qkv = self._use_bert_fused_ln_qkv
        q = k = v = None
        for idx, layer in enumerate(layers):
            sa = layer.attention.self
            so = layer.attention.output
            inter = layer.intermediate
            out_mod = layer.output

            if q is None:
                q, k, v = qkv_op(
                    hidden,
                    sa.query.weight, sa.query.bias,
                    sa.key.weight, sa.key.bias,
                    sa.value.weight, sa.value.bias,
                    sa.num_attention_heads, sa.attention_head_size,
                )
            drop_p = sa.dropout_prob if sa.training else 0.0
            if use_cudnn_sdp:
                if self._use_bert_cudnn:
                    with sdpa_kernel(
                        [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                        set_priority=True,
                    ):
                        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=extended_mask, dropout_p=drop_p)
                else:
                    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=extended_mask, dropout_p=drop_p)
            else:
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=extended_mask, dropout_p=drop_p)
            q = k = v = None

            attn_out = out_op(attn_out, so.dense.weight, so.dense.bias)
            attn_out = so.dropout(attn_out)

            attn_ln, ffn_out = ln_ffn_op(
                attn_out, hidden,
                so.LayerNorm.weight, so.LayerNorm.bias, so.LayerNorm.eps,
                inter.dense.weight, inter.dense.bias,
                out_mod.dense.weight, out_mod.dense.bias,
                bf16_res,
            )
            ffn_out = out_mod.dropout(ffn_out)

            if idx < n_layers - 1:
                if fused_ln_qkv:
                    next_sa = layers[idx + 1].attention.self
                    hidden, q, k, v = res_ln_qkv_op(
                        ffn_out, attn_ln,
                        out_mod.LayerNorm.weight, out_mod.LayerNorm.bias, out_mod.LayerNorm.eps,
                        next_sa.query.weight, next_sa.query.bias,
                        next_sa.key.weight, next_sa.key.bias,
                        next_sa.value.weight, next_sa.value.bias,
                        next_sa.num_attention_heads, next_sa.attention_head_size,
                        bf16_res,
                    )
                else:
                    hidden = res_ln_op(
                        ffn_out, attn_ln,
                        out_mod.LayerNorm.weight, out_mod.LayerNorm.bias, out_mod.LayerNorm.eps,
                        bf16_res,
                    )
            else:
                return last_cls_op(
                    ffn_out, attn_ln,
                    out_mod.LayerNorm.weight, out_mod.LayerNorm.bias, out_mod.LayerNorm.eps,
                    self.mm_language_proj.weight, self.mm_language_proj.bias,
                    bf16_res,
                )

    def forward(self, images, input_ids, attention_mask, labels, **kwargs):
        if self._compile_vit_mode == "reduce-overhead" or self._compile_bert_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        if self._use_cls_prune:
            if self._use_dual_stream and images.is_cuda:
                main_stream = torch.cuda.current_stream(images.device)
                if self._vit_stream is None:
                    self._vit_stream = torch.cuda.Stream(device=images.device)
                ev_start = torch.cuda.Event()
                ev_start.record(main_stream)
                with torch.cuda.stream(self._vit_stream):
                    self._vit_stream.wait_event(ev_start)
                    image_features = self._encode_image_cls(images)
                    ev_vit = torch.cuda.Event()
                    ev_vit.record(self._vit_stream)
                images.record_stream(self._vit_stream)
                text_features = self._encode_text_cls(input_ids, attention_mask)
                main_stream.wait_event(ev_vit)
                image_features.record_stream(main_stream)
            else:
                image_features = self._encode_image_cls(images)
                text_features = self._encode_text_cls(input_ids, attention_mask)
        else:
            image_features = self.encode_image(images)[:, 0]
            text_features = self.encode_text(input_ids, attention_mask)[:, 0]

        if self.gather_loss:
            all_image_features, all_text_features = gather_features(image_features, text_features)
            if self.local_loss:
                logits_per_image = self.logit_scale * image_features @ all_text_features.T
                logits_per_text = self.logit_scale * text_features @ all_image_features.T
            else:
                logits_per_image = self.logit_scale * all_image_features @ all_text_features.T
                logits_per_text = logits_per_image.T
        else:
            logits_per_image = self.logit_scale * image_features @ text_features.T
            logits_per_text = self.logit_scale * text_features @ image_features.T

        loss = (
                           F.cross_entropy(logits_per_image, labels) +
                           F.cross_entropy(logits_per_text, labels)
                   ) / 2

        ret = {
            "loss": loss,
            "logits": (logits_per_image + logits_per_text) / 2.0,
        }

        return ret

AutoConfig.register("m3d_clip", M3DCLIPConfig)
AutoModel.register(M3DCLIPConfig, M3DCLIP)