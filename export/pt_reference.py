#!/usr/bin/env python3
"""Run PyTorch FP32 reference transcription for Cohere Transcribe 2.0-nano
and export padded [1, 2000, 128] float32 mel binaries for the Swift ANE runner.
"""

import argparse
import json
import os
import re
import time
import numpy as np
import soundfile as sf
import torch
from jiwer import wer
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

T_MEL = 2000


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\x27 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate PyTorch FP32 reference outputs and mel .bin inputs for Core ML parity benchmarking."
    )
    p.add_argument(
        "--model-id",
        default="CohereLabs/cohere-transcribe-2.0-nano",
        help="Hugging Face model ID or local model directory.",
    )
    p.add_argument(
        "--clips-json",
        required=True,
        help="JSON list of clips: [{id, source, group, filename, duration_s, ref_text}].",
    )
    p.add_argument(
        "--clips-dir",
        required=True,
        help="Directory containing audio files referenced by --clips-json.",
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for pt_ref_results.json and clip_XX_mel.bin files.",
    )
    p.add_argument(
        "--language",
        default="en",
        help="Language code passed to processor.apply_transcription_request (default: en).",
    )
    p.add_argument(
        "--include-silence-control",
        action="store_true",
        help="Append a synthetic 5.0-second silence control clip.",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Max tokens to generate per clip (default: 256).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for feature extraction dither (default: 42).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model_id,
        dtype=torch.float32,
        use_kernels=False,
        attn_implementation="eager",
    )
    model.eval()

    print("Total params:", f"{sum(p.numel() for p in model.parameters()):,}")

    with open(args.clips_json, "r", encoding="utf-8") as f:
        clips = json.load(f)

    clips_plus = list(clips)
    if args.include_silence_control:
        clips_plus.append(
            {
                "id": "control/silence_5s",
                "source": "control_silence",
                "group": "control",
                "filename": "silence_5s.flac",
                "duration_s": 5.0,
                "ref_text": "",
            }
        )

    results = []
    for idx, c in enumerate(clips_plus):
        if c.get("group") == "control" and c.get("source") == "control_silence":
            wav = np.zeros(16000 * 5, dtype=np.float32)
            sr = 16000
        else:
            audio_path = os.path.join(args.clips_dir, c["filename"])
            wav, sr = sf.read(audio_path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if sr != 16000:
                import librosa

                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                sr = 16000

        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        inputs = processor.apply_transcription_request(wav, language=args.language)
        feats = inputs["input_features"].cpu().numpy().astype(np.float32)
        attn_mask = inputs["attention_mask"].cpu().numpy().astype(np.int32)
        prompt_ids = (
            inputs["input_ids"].cpu().numpy().astype(np.int32)
            if "input_ids" in inputs
            else None
        )

        vf = min(int(attn_mask.sum()), T_MEL)
        pad = np.zeros((1, T_MEL, 128), dtype=np.float32)
        pad[0, :vf, :] = feats[0, :vf, :]
        pad.tofile(os.path.join(args.out_dir, f"clip_{idx:02d}_mel.bin"))

        t0 = time.time()
        with torch.no_grad():
            gen_out = model.generate(
                **{k: v for k, v in inputs.items() if k != "audio_chunk_index"},
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        dt = time.time() - t0
        seq = gen_out[0].cpu().numpy().tolist() if isinstance(gen_out, torch.Tensor) else gen_out.sequences[0].cpu().numpy().tolist()
        hyp = processor.decode([seq], skip_special_tokens=True)[0].strip()

        ref_text = c.get("ref_text", "")
        clip_wer = None
        if ref_text:
            clip_wer = round(float(wer(norm_text(ref_text), norm_text(hyp))), 4)

        row = {
            "idx": idx,
            "id": c.get("id", f"clip_{idx:02d}"),
            "group": c.get("group", "eval"),
            "source": c.get("source", "custom"),
            "filename": c.get("filename", ""),
            "duration_s": float(c.get("duration_s", len(wav) / float(sr))),
            "mel_shape": list(feats.shape),
            "valid_mel_frames": int(attn_mask.sum()),
            "prompt_ids": prompt_ids[0].tolist() if prompt_ids is not None else [],
            "gen_token_ids": seq,
            "ref_text": ref_text,
            "pt_hyp": hyp,
            "pt_wer": clip_wer,
            "pt_cpu_s": round(dt, 3),
        }
        results.append(row)
        print(
            f"[{idx:02d}] {row['group']} ({row['duration_s']:.2f}s, {dt:.2f}s) "
            f"WER={clip_wer} | HYP: {hyp}"
        )

    scored = [r for r in results if r["ref_text"]]
    overall_wer = None
    if scored:
        refs = [norm_text(r["ref_text"]) for r in scored]
        hyps = [norm_text(r["pt_hyp"]) for r in scored]
        overall_wer = round(float(wer(refs, hyps)), 4)

    summary = {
        "model_id": args.model_id,
        "language": args.language,
        "n_scored": len(scored),
        "overall_wer": overall_wer,
        "results": results,
    }
    out_json = os.path.join(args.out_dir, "pt_ref_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_json} (n_scored={len(scored)}, overall_wer={overall_wer})")


if __name__ == "__main__":
    main()
