#!/usr/bin/env python3
"""Convert one or more WAV/FLAC audio files (<= 20.0s) into padded [1, 2000, 128]
float32 mel binaries and a manifest.json ready for swift/cohere_ane_bench.swift.
"""

import argparse
import json
import os
import numpy as np
import soundfile as sf
from transformers import AutoProcessor

T_MEL = 2000


def parse_args():
    p = argparse.ArgumentParser(
        description="Prepare mel spectrogram binaries for the Swift Core ML / ANE runner."
    )
    p.add_argument(
        "--audio",
        nargs="+",
        required=True,
        help="Path(s) to input audio file(s) (.wav, .flac, etc., <= 20 seconds each).",
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for clip_XX_mel.bin and manifest.json.",
    )
    p.add_argument(
        "--model-id",
        default="CohereLabs/cohere-transcribe-2.0-nano",
        help="Hugging Face model ID or local path for AutoProcessor.",
    )
    p.add_argument(
        "--language",
        default="en",
        help="Language code passed to processor.apply_transcription_request (default: en).",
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

    results = []
    for idx, audio_path in enumerate(args.audio):
        wav, sr = sf.read(audio_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 16000:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            sr = 16000
        dur_s = len(wav) / float(sr)
        if dur_s > 20.0:
            print(
                f"WARNING: {audio_path} is {dur_s:.2f}s (> 20.0s window); truncating to 20.0s."
            )
            wav = wav[: 16000 * 20]
            dur_s = 20.0

        np.random.seed(args.seed)
        inputs = processor.apply_transcription_request(wav, language=args.language)
        feats = inputs["input_features"].cpu().numpy().astype(np.float32)
        attn_mask = inputs["attention_mask"].cpu().numpy().astype(np.int32)
        vf = min(int(attn_mask.sum()), T_MEL)

        pad = np.zeros((1, T_MEL, 128), dtype=np.float32)
        pad[0, :vf, :] = feats[0, :vf, :]
        bin_path = os.path.join(args.out_dir, f"clip_{idx:02d}_mel.bin")
        pad.tofile(bin_path)

        results.append(
            {
                "idx": idx,
                "id": os.path.basename(audio_path),
                "group": "user",
                "source": "audio",
                "filename": os.path.basename(audio_path),
                "duration_s": round(dur_s, 3),
                "valid_mel_frames": vf,
            }
        )
        print(f"[{idx:02d}] {audio_path} ({dur_s:.2f}s, {vf} mel frames) -> {bin_path}")

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2)
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
