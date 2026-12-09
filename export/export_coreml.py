#!/usr/bin/env python3
"""Export CohereLabs/cohere-transcribe-2.0-nano to Core ML (.mlpackage) for Apple Neural Engine.

Produces:
  - encoder_{fp16,int6,int4}.mlpackage (24L FastConformer + fused 4L cross-attention K/V)
  - decoder_step_{fp16,int6,int4}.mlpackage (stateless 4L GQA KV-cache step)
  - Optional Swift runtime assets: swift_meta.json, vocab_pieces.json, dec_rope_cos.bin, dec_rope_sin.bin
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from coremltools.optimize.coreml import (
    OpPalettizerConfig,
    OptimizationConfig,
    palettize_weights,
)
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

T_MEL = 2000
T_ENC = 250
MAX_DEC = 128
RMS_EPS_MIN = 1e-6


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total / (1024 * 1024)


def safe_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    e = max(float(eps), RMS_EPS_MIN)
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return weight * (x * torch.rsqrt(var + e))


def rotate_half(x: torch.Tensor, half: int) -> torch.Tensor:
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    half: int,
):
    return (
        (q * cos) + (rotate_half(q, half) * sin),
        (k * cos) + (rotate_half(k, half) * sin),
    )


def repeat_kv(
    x: torch.Tensor,
    n_kv: int,
    n_rep: int,
    seq_len: int,
    head_dim: int,
) -> torch.Tensor:
    if n_rep == 1:
        return x
    return (
        x.unsqueeze(2)
        .expand(1, n_kv, n_rep, seq_len, head_dim)
        .reshape(1, n_kv * n_rep, seq_len, head_dim)
    )


class ExportEncoder(nn.Module):
    def __init__(self, full_model: nn.Module):
        super().__init__()
        self.enc = full_model.model.encoder
        self.proj = full_model.model.multi_modal_projector
        self.dec_layers = full_model.model.decoder.layers
        pos_ids = torch.arange(T_ENC, dtype=torch.long)[None]
        dummy = torch.zeros(1, T_ENC, self.enc.config.hidden_size, dtype=torch.float32)
        cos, sin = self.enc.rotary_emb(dummy, pos_ids)
        self.register_buffer("enc_cos", cos.unsqueeze(1).contiguous())
        self.register_buffer("enc_sin", sin.unsqueeze(1).contiguous())
        self.n_heads = self.enc.config.num_attention_heads
        self.hidden_size = self.enc.config.hidden_size
        self.head_dim = self.hidden_size // self.n_heads
        self.rope_half = self.head_dim // 2
        self.scale = self.head_dim ** -0.5
        self.dec_head_dim = full_model.model.decoder.config.head_dim
        self.n_kv_cross = (
            full_model.model.decoder.layers[0].encoder_attn.k_proj.out_features
            // self.dec_head_dim
        )

    def forward(
        self,
        input_features: torch.Tensor,
        mel_mask: torch.Tensor,
        sub_mask1: torch.Tensor,
        sub_mask2: torch.Tensor,
        enc_mask: torch.Tensor,
        enc_attn_bias: torch.Tensor,
    ):
        x = input_features * mel_mask.unsqueeze(-1)
        x = x.unsqueeze(1)
        sub_masks = [sub_mask1, sub_mask2, enc_mask]
        conv_idx = 0
        for layer in self.enc.subsampler.layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                if layer.stride != (1, 1):
                    m = sub_masks[conv_idx]
                    conv_idx += 1
                    x = x * m[:, None, :, None]
                else:
                    m = sub_masks[conv_idx - 1]
                    x = x * m[:, None, :, None]
        x = x.transpose(1, 2).reshape(1, T_ENC, self.enc.subsampler.linear.in_features)
        x = self.enc.subsampler.linear(x)

        enc_mask_ct = enc_mask.unsqueeze(1)
        for blk in self.enc.layers:
            res = x
            h = safe_rmsnorm(
                x, blk.norm_feed_forward1.weight, blk.norm_feed_forward1.variance_epsilon
            )
            h = blk.feed_forward1.down_proj(
                F.silu(blk.feed_forward1.gate_proj(h)) * blk.feed_forward1.up_proj(h)
            )
            x = res + 0.5 * h

            res = x
            h = safe_rmsnorm(
                x, blk.norm_self_att.weight, blk.norm_self_att.variance_epsilon
            )
            sa = blk.self_attn
            q = sa.q_proj(h).view(1, T_ENC, self.n_heads, self.head_dim)
            q = safe_rmsnorm(q, sa.q_norm.weight, sa.q_norm.variance_epsilon).transpose(
                1, 2
            )
            k = sa.k_proj(h).view(1, T_ENC, self.n_heads, self.head_dim)
            k = safe_rmsnorm(k, sa.k_norm.weight, sa.k_norm.variance_epsilon).transpose(
                1, 2
            )
            v = sa.v_proj(h).view(1, T_ENC, self.n_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, self.enc_cos, self.enc_sin, self.rope_half)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + enc_attn_bias
            probs = torch.softmax(scores, dim=-1)
            attn_out = (
                torch.matmul(probs, v).transpose(1, 2).reshape(1, T_ENC, self.hidden_size)
            )
            x = res + sa.o_proj(attn_out)

            res = x
            h = safe_rmsnorm(x, blk.norm_conv.weight, blk.norm_conv.variance_epsilon)
            h = h.transpose(1, 2)
            h = blk.conv.pointwise_conv1(h)
            a, b = torch.chunk(h, 2, dim=1)
            h = a * torch.sigmoid(b)
            h = h * enc_mask_ct
            h = blk.conv.depthwise_conv(h)
            h = blk.conv.norm(h)
            h = F.silu(h)
            h = blk.conv.pointwise_conv2(h)
            x = res + h.transpose(1, 2)

            res = x
            h = safe_rmsnorm(
                x, blk.norm_feed_forward2.weight, blk.norm_feed_forward2.variance_epsilon
            )
            h = blk.feed_forward2.down_proj(
                F.silu(blk.feed_forward2.gate_proj(h)) * blk.feed_forward2.up_proj(h)
            )
            x = res + 0.5 * h

        x = safe_rmsnorm(x, self.enc.out_norm.weight, self.enc.out_norm.variance_epsilon)
        enc_proj = self.proj.linear(x)

        cks, cvs = [], []
        for dl in self.dec_layers:
            ca = dl.encoder_attn
            ck = ca.k_proj(enc_proj).view(1, T_ENC, self.n_kv_cross, self.dec_head_dim)
            ck = safe_rmsnorm(ck, ca.k_norm.weight, ca.k_norm.variance_epsilon).transpose(
                1, 2
            )
            cv = (
                ca.v_proj(enc_proj)
                .view(1, T_ENC, self.n_kv_cross, self.dec_head_dim)
                .transpose(1, 2)
            )
            cks.append(ck.squeeze(0))
            cvs.append(cv.squeeze(0))
        return torch.stack(cks, dim=0), torch.stack(cvs, dim=0)


class ExportDecoderStep(nn.Module):
    def __init__(self, full_model: nn.Module):
        super().__init__()
        self.dec = full_model.model.decoder
        self.proj_out = full_model.proj_out
        self.n_heads = self.dec.config.num_attention_heads
        self.n_kv = self.dec.config.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv
        self.head_dim = self.dec.config.head_dim
        self.hidden_size = self.dec.config.hidden_size
        self.rope_half = self.head_dim // 2
        self.n_kv_cross = (
            self.dec.layers[0].encoder_attn.k_proj.out_features // self.head_dim
        )
        self.n_rep_cross = self.n_heads // self.n_kv_cross
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        input_id: torch.Tensor,
        pos_cos: torch.Tensor,
        pos_sin: torch.Tensor,
        self_k_cache: torch.Tensor,
        self_v_cache: torch.Tensor,
        self_attn_bias: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        cross_attn_bias: torch.Tensor,
    ):
        h = self.dec.embed_tokens(input_id)
        new_ks, new_vs = [], []

        for i, dl in enumerate(self.dec.layers):
            res = h
            x = safe_rmsnorm(
                h, dl.input_layernorm.weight, dl.input_layernorm.variance_epsilon
            )
            sa = dl.self_attn
            q = sa.q_proj(x).view(1, 1, self.n_heads, self.head_dim)
            q = safe_rmsnorm(q, sa.q_norm.weight, sa.q_norm.variance_epsilon).transpose(
                1, 2
            )
            k_cur = sa.k_proj(x).view(1, 1, self.n_kv, self.head_dim)
            k_cur = safe_rmsnorm(
                k_cur, sa.k_norm.weight, sa.k_norm.variance_epsilon
            ).transpose(1, 2)
            v_cur = sa.v_proj(x).view(1, 1, self.n_kv, self.head_dim).transpose(1, 2)

            q, k_cur = apply_rope(q, k_cur, pos_cos, pos_sin, self.rope_half)
            k_all = torch.cat([self_k_cache[i : i + 1], k_cur], dim=2)
            v_all = torch.cat([self_v_cache[i : i + 1], v_cur], dim=2)
            k_rep = repeat_kv(k_all, self.n_kv, self.n_rep, MAX_DEC, self.head_dim)
            v_rep = repeat_kv(v_all, self.n_kv, self.n_rep, MAX_DEC, self.head_dim)
            scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scale + self_attn_bias
            probs = torch.softmax(scores, dim=-1)
            out = (
                torch.matmul(probs, v_rep)
                .transpose(1, 2)
                .reshape(1, 1, self.hidden_size)
            )
            h = res + sa.o_proj(out)
            new_ks.append(k_cur.squeeze(0))
            new_vs.append(v_cur.squeeze(0))

            res = h
            x = safe_rmsnorm(
                h,
                dl.post_attention_layernorm.weight,
                dl.post_attention_layernorm.variance_epsilon,
            )
            ca = dl.encoder_attn
            q = ca.q_proj(x).view(1, 1, self.n_heads, self.head_dim)
            q = safe_rmsnorm(q, ca.q_norm.weight, ca.q_norm.variance_epsilon).transpose(
                1, 2
            )
            ck_rep = repeat_kv(
                cross_k[i : i + 1], self.n_kv_cross, self.n_rep_cross, T_ENC, self.head_dim
            )
            cv_rep = repeat_kv(
                cross_v[i : i + 1], self.n_kv_cross, self.n_rep_cross, T_ENC, self.head_dim
            )
            scores = (
                torch.matmul(q, ck_rep.transpose(-2, -1)) * self.scale + cross_attn_bias
            )
            probs = torch.softmax(scores, dim=-1)
            out = (
                torch.matmul(probs, cv_rep)
                .transpose(1, 2)
                .reshape(1, 1, self.hidden_size)
            )
            h = res + ca.o_proj(out)

            res = h
            x = safe_rmsnorm(
                h, dl.final_layernorm.weight, dl.final_layernorm.variance_epsilon
            )
            h = res + dl.mlp.down_proj(
                F.silu(dl.mlp.gate_proj(x)) * dl.mlp.up_proj(x)
            )

        h = safe_rmsnorm(h, self.dec.norm.weight, self.dec.norm.variance_epsilon)
        logits = self.proj_out(h).squeeze(1)
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


def export_runtime_assets(model, processor, assets_dir: str, language: str):
    os.makedirs(assets_dir, exist_ok=True)
    tok = processor.tokenizer
    vocab_pieces = [tok.convert_ids_to_tokens(i) for i in range(model.config.vocab_size)]
    with open(os.path.join(assets_dir, "vocab_pieces.json"), "w", encoding="utf-8") as f:
        json.dump(vocab_pieces, f)

    # Precompute decoder RoPE tables [MAX_DEC, head_dim] in float32
    pos_ids = torch.arange(MAX_DEC, dtype=torch.long)[None]
    dummy = torch.zeros(1, MAX_DEC, model.model.decoder.config.hidden_size, dtype=torch.float32)
    with torch.no_grad():
        cos, sin = model.model.decoder.rotary_emb(dummy, pos_ids)
    cos.squeeze(0).cpu().numpy().astype(np.float32).tofile(
        os.path.join(assets_dir, "dec_rope_cos.bin")
    )
    sin.squeeze(0).cpu().numpy().astype(np.float32).tofile(
        os.path.join(assets_dir, "dec_rope_sin.bin")
    )

    # Resolve prompt token IDs using a dummy silent clip
    dummy_wav = np.zeros(16000, dtype=np.float32)
    sample_inputs = processor.apply_transcription_request(dummy_wav, language=language)
    if "decoder_input_ids" in sample_inputs:
        prompt_ids = [int(x) for x in sample_inputs["decoder_input_ids"][0].tolist()]
    elif "input_ids" in sample_inputs:
        prompt_ids = [int(x) for x in sample_inputs["input_ids"][0].tolist()]
    else:
        prompt_ids = [
            int(tok.convert_tokens_to_ids(t))
            for t in [
                "\u2581",
                "<|startofcontext|>",
                "<|startoftranscript|>",
                "<|pnc|>",
                "<|verbatim|>",
                f"<|{language}|>",
            ]
        ]

    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 3)
    special_ids = sorted({int(i) for i in tok.all_special_ids})
    meta = {
        "T_MEL": T_MEL,
        "T_ENC": T_ENC,
        "MAX_DEC": MAX_DEC,
        "prompt_ids": prompt_ids,
        "eos_id": eos_id,
        "special_ids": special_ids,
    }
    with open(os.path.join(assets_dir, "swift_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved Swift runtime assets to {assets_dir} (language={language})", flush=True)


def parse_args():
    p = argparse.ArgumentParser(
        description="Export Cohere Transcribe 2.0-nano to Core ML (.mlpackage) for Apple Neural Engine."
    )
    p.add_argument(
        "--model-id",
        default="CohereLabs/cohere-transcribe-2.0-nano",
        help="Hugging Face model ID or local model directory.",
    )
    p.add_argument(
        "--out-dir",
        default="./coreml_models",
        help="Output directory for .mlpackage models and export_sizes.json.",
    )
    p.add_argument(
        "--assets-dir",
        default="./assets",
        help="Output directory for Swift runtime assets (vocab, RoPE tables, metadata).",
    )
    p.add_argument(
        "--skip-assets",
        action="store_true",
        help="Skip writing Swift runtime assets.",
    )
    p.add_argument(
        "--language",
        default="en",
        help="Default prompt language code written into swift_meta.json (default: en).",
    )
    p.add_argument(
        "--precisions",
        default="fp16,int6,int4",
        help="Comma-separated list of precisions to save: fp16, int6, int4 (default: fp16,int6,int4).",
    )
    p.add_argument(
        "--group-size",
        type=int,
        default=16,
        help="Grouped per-channel k-means palettization group size (default: 16).",
    )
    p.add_argument(
        "--weight-threshold",
        type=int,
        default=2048,
        help="Minimum weight tensor elements for palettization (default: 2048).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    precisions = [s.strip().lower() for s in args.precisions.split(",") if s.strip()]
    valid_precisions = {"fp16", "int6", "int4"}
    unknown = set(precisions) - valid_precisions
    if unknown:
        raise ValueError(f"Unsupported precisions: {sorted(unknown)}")

    print("=== Starting Core ML Export & Palettization ===", flush=True)
    t_start = time.time()

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model_id,
        dtype=torch.float32,
        use_kernels=False,
        attn_implementation="eager",
    )
    model.eval()

    if not args.skip_assets:
        export_runtime_assets(model, processor, args.assets_dir, args.language)

    enc_wrap = ExportEncoder(model).eval()
    dec_wrap = ExportDecoderStep(model).eval()

    os.makedirs(args.out_dir, exist_ok=True)
    sizes = {}

    # 1. Trace & convert Encoder
    print("Tracing Encoder...", flush=True)
    t0 = time.time()
    ex_enc = (
        torch.randn(1, T_MEL, 128),
        torch.ones(1, T_MEL),
        torch.ones(1, T_MEL // 2),
        torch.ones(1, T_MEL // 4),
        torch.ones(1, T_ENC),
        torch.zeros(1, 1, 1, T_ENC),
    )
    with torch.no_grad():
        tr_enc = torch.jit.trace(enc_wrap, ex_enc, strict=False)
    print(f"Traced Encoder in {time.time() - t0:.1f}s. Converting to Core ML FP16...", flush=True)

    t0 = time.time()
    ml_enc_fp16 = ct.convert(
        tr_enc,
        inputs=[
            ct.TensorType(name="input_features", shape=(1, T_MEL, 128), dtype=np.float32),
            ct.TensorType(name="mel_mask", shape=(1, T_MEL), dtype=np.float32),
            ct.TensorType(name="sub_mask1", shape=(1, T_MEL // 2), dtype=np.float32),
            ct.TensorType(name="sub_mask2", shape=(1, T_MEL // 4), dtype=np.float32),
            ct.TensorType(name="enc_mask", shape=(1, T_ENC), dtype=np.float32),
            ct.TensorType(name="enc_attn_bias", shape=(1, 1, 1, T_ENC), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="cross_k", dtype=np.float16),
            ct.TensorType(name="cross_v", dtype=np.float16),
        ],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    if "fp16" in precisions:
        p_enc_fp16 = os.path.join(args.out_dir, "encoder_fp16.mlpackage")
        ml_enc_fp16.save(p_enc_fp16)
        sizes["encoder_fp16_mb"] = round(dir_size_mb(p_enc_fp16), 2)
        print(
            f"Saved {p_enc_fp16} ({sizes['encoder_fp16_mb']} MiB) in {time.time() - t0:.1f}s",
            flush=True,
        )

    # 2. Trace & convert Decoder Step
    print("Tracing DecoderStep...", flush=True)
    t0 = time.time()
    n_layers = len(model.model.decoder.layers)
    n_kv = model.model.decoder.config.num_key_value_heads
    head_dim = model.model.decoder.config.head_dim
    n_kv_cross = dec_wrap.n_kv_cross
    ex_dec = (
        torch.tensor([[4]], dtype=torch.int32),
        torch.randn(1, 1, 1, head_dim),
        torch.randn(1, 1, 1, head_dim),
        torch.zeros(n_layers, n_kv, MAX_DEC - 1, head_dim),
        torch.zeros(n_layers, n_kv, MAX_DEC - 1, head_dim),
        torch.zeros(1, 1, 1, MAX_DEC),
        torch.zeros(n_layers, n_kv_cross, T_ENC, head_dim),
        torch.zeros(n_layers, n_kv_cross, T_ENC, head_dim),
        torch.zeros(1, 1, 1, T_ENC),
    )
    with torch.no_grad():
        tr_dec = torch.jit.trace(dec_wrap, ex_dec, strict=False)
    print(f"Traced DecoderStep in {time.time() - t0:.1f}s. Converting to Core ML FP16...", flush=True)

    t0 = time.time()
    ml_dec_fp16 = ct.convert(
        tr_dec,
        inputs=[
            ct.TensorType(name="input_id", shape=(1, 1), dtype=np.int32),
            ct.TensorType(name="pos_cos", shape=(1, 1, 1, head_dim), dtype=np.float16),
            ct.TensorType(name="pos_sin", shape=(1, 1, 1, head_dim), dtype=np.float16),
            ct.TensorType(
                name="self_k_cache",
                shape=(n_layers, n_kv, MAX_DEC - 1, head_dim),
                dtype=np.float16,
            ),
            ct.TensorType(
                name="self_v_cache",
                shape=(n_layers, n_kv, MAX_DEC - 1, head_dim),
                dtype=np.float16,
            ),
            ct.TensorType(name="self_attn_bias", shape=(1, 1, 1, MAX_DEC), dtype=np.float16),
            ct.TensorType(
                name="cross_k",
                shape=(n_layers, n_kv_cross, T_ENC, head_dim),
                dtype=np.float16,
            ),
            ct.TensorType(
                name="cross_v",
                shape=(n_layers, n_kv_cross, T_ENC, head_dim),
                dtype=np.float16,
            ),
            ct.TensorType(name="cross_attn_bias", shape=(1, 1, 1, T_ENC), dtype=np.float16),
        ],
        outputs=[
            ct.TensorType(name="logits", dtype=np.float16),
            ct.TensorType(name="new_k", dtype=np.float16),
            ct.TensorType(name="new_v", dtype=np.float16),
        ],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    if "fp16" in precisions:
        p_dec_fp16 = os.path.join(args.out_dir, "decoder_step_fp16.mlpackage")
        ml_dec_fp16.save(p_dec_fp16)
        sizes["decoder_step_fp16_mb"] = round(dir_size_mb(p_dec_fp16), 2)
        sizes["total_fp16_mb"] = round(
            sizes["encoder_fp16_mb"] + sizes["decoder_step_fp16_mb"], 2
        )
        print(
            f"Saved {p_dec_fp16} ({sizes['decoder_step_fp16_mb']} MiB) in {time.time() - t0:.1f}s",
            flush=True,
        )

    # 3. Grouped k-means palettization
    for tag, nbits in [("int6", 6), ("int4", 4)]:
        if tag not in precisions:
            continue
        print(f"=== Palettizing {tag} (k={nbits}, g={args.group_size}) ===", flush=True)
        op_cfg = OpPalettizerConfig(
            mode="kmeans",
            nbits=nbits,
            granularity="per_grouped_channel",
            group_size=args.group_size,
            weight_threshold=args.weight_threshold,
        )
        opt_cfg = OptimizationConfig(global_config=op_cfg)

        t0 = time.time()
        ml_enc_pal = palettize_weights(ml_enc_fp16, opt_cfg)
        p_enc = os.path.join(args.out_dir, f"encoder_{tag}.mlpackage")
        ml_enc_pal.save(p_enc)
        sizes[f"encoder_{tag}_mb"] = round(dir_size_mb(p_enc), 2)
        print(
            f"Saved {p_enc} ({sizes[f'encoder_{tag}_mb']} MiB) in {time.time() - t0:.1f}s",
            flush=True,
        )

        t0 = time.time()
        ml_dec_pal = palettize_weights(ml_dec_fp16, opt_cfg)
        p_dec = os.path.join(args.out_dir, f"decoder_step_{tag}.mlpackage")
        ml_dec_pal.save(p_dec)
        sizes[f"decoder_step_{tag}_mb"] = round(dir_size_mb(p_dec), 2)
        sizes[f"total_{tag}_mb"] = round(
            sizes[f"encoder_{tag}_mb"] + sizes[f"decoder_step_{tag}_mb"], 2
        )
        print(
            f"Saved {p_dec} ({sizes[f'decoder_step_{tag}_mb']} MiB) in {time.time() - t0:.1f}s",
            flush=True,
        )

    sizes["elapsed_s"] = round(time.time() - t_start, 1)
    sizes_path = os.path.join(args.out_dir, "export_sizes.json")
    with open(sizes_path, "w", encoding="utf-8") as f:
        json.dump(sizes, f, indent=2)
    print("=== EXPORT SIZES ===", json.dumps(sizes, indent=2), flush=True)


if __name__ == "__main__":
    main()
