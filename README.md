# Cohere Transcribe 2.0-Nano for Core ML / Apple Neural Engine

Native Core ML / Apple Neural Engine (ANE) port of [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (455.95M parameters, Apache 2.0).

Runs directly on Apple Silicon via Swift + Core ML (`MLModel`, `.cpuAndNeuralEngine`) with zero Python or PyTorch runtime dependencies on macOS.

- **Pre-converted Core ML weights:** Pre-converted INT6 / INT4 / FP16 `.mlpackage` downloads on Hugging Face are coming soon — in the meantime, export locally from `CohereLabs/cohere-transcribe-2.0-nano` using `export/export_coreml.py` (see Quickstart below).
- **Source repository:** [`shershah1024/cohere-transcribe-2.0-nano-coreml`](https://github.com/shershah1024/cohere-transcribe-2.0-nano-coreml)
- **License:** Apache 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE))

---

## Headline Benchmarks (Apple M1, 8 GB RAM, macOS 27.2.1)

Measured on **`n = 10` English clips** (5 Svarah Indian English across 5 L1s + 5 FLEURS English, `75.90 s` total audio) plus a **5.0 s silence control**. Because `n = 10` is a small verification panel rather than a full corpus benchmark, treat the WER figures as a Core ML vs. PyTorch conversion parity check rather than a leaderboard claim.

| Config | Compute Units | Total `.mlmodelc` (MiB) | Warm Reload (ms) | Enc Med (ms) | Dec Med (ms/tok) | Clip Med (ms) | Aggregate RTFx (`n=10`) | GT WER All (`n=10`) | Svarah IN-EN (`n=5`) | FLEURS EN (`n=5`) | Parity vs. PyTorch FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PyTorch FP32 (8 vCPU CPU ref) | CPU | 912.0 (BF16 ckpt) | — | — | — | 1070.0 | 6.8x | 5.85% (11/188) | 5.63% (4/71) | 5.98% (7/117) | Reference |
| **INT6 ANE (`k6, g=16`, recommended)** | `.cpuAndNeuralEngine` | **321.9** (`267.2 + 54.7`) | **392.7** | **37.2** | **2.41** | **118.1** | **63.8x** | **5.85%** (11/188) | **5.63%** (4/71) | **5.98%** (7/117) | **10/10 exact** (0.00% diff) |
| **INT4 ANE (`k4, g=16`, smallest/fastest)** | `.cpuAndNeuralEngine` | **213.8** (`177.4 + 36.4`) | **166.7** | **37.5** | **2.15** | **107.3** | **68.4x** | **5.85%** (11/188) | **7.04%** (5/71) | **5.13%** (6/117) | 6/10 exact (1.05% word diff) |
| **FP16 ANE** | `.cpuAndNeuralEngine` | **845.1** (`700.9 + 144.2`) | 65556.3 | 39.9 | 4.64 | 182.8 | **37.6x** | **5.85%** (11/188) | **5.63%** (4/71) | **5.98%** (7/117) | **10/10 exact** (0.00% diff) |
| INT4 CPU+GPU (`k4, g=16`) | `.cpuAndGPU` | 213.8 (`177.4 + 36.4`) | — | 122.8 | 10.65 | 441.8 | 15.8x | 5.32% (10/188) | 5.63% (4/71) | 5.13% (6/117) | 7/10 exact (0.53% word diff) |

Key takeaways:
- **INT6 ANE (`321.9 MiB`)** is the recommended default: **10/10 character-exact parity** with PyTorch FP32, **63.8x real-time**, `392.7 ms` warm reload.
- **INT4 ANE (`213.8 MiB`)** is **4.3x faster than M1 GPU** (`68.4x` vs. `15.8x` RTFx), `166.7 ms` warm reload, and matches overall `5.85%` GT WER (`n=10`) with one proper-noun shift on Svarah offset by one fix on FLEURS.
- **5.0 s silence control:** produces empty string `""` across PyTorch FP32, FP16 ANE (`65.8 ms`), INT6 ANE (`53.8 ms`), INT4 ANE (`54.0 ms`), and INT4 GPU (`200.8 ms`).

### ANE Placement (`MLComputePlan`)

Verified on Apple M1 (macOS 27.2.1) using Core ML's `MLComputePlan`:

| Model Component | Precision | Total MIL Ops | ANE Preferred | GPU Preferred | CPU Preferred | ANE Share |
|---|---|---:|---:|---:|---:|---:|
| Encoder (24L FastConformer + Cross-KV) | FP16 / INT6 / INT4 | 2328 | 2322 | 0 | 6 | **99.74%** |
| Decoder Step (4L GQA + KV-cache) | FP16 | 417 | 410 | 0 | 7 | **98.32%** |
| Decoder Step (4L GQA + KV-cache) | INT6 / INT4 | 421 | 410 | 0 | 11 | **97.39%** |

---

## Architecture Summary

`CohereLabs/cohere-transcribe-2.0-nano` is a 24-layer FastConformer encoder (`d=768`, 8 heads, 8x strided Conv2d subsampling) paired with a 4-layer GQA Transformer decoder (`d=1024`, 8 query heads, 4 self-KV heads, 8 cross-KV heads, 16,384 vocabulary).

To maximize Apple Neural Engine execution and avoid CPU fallbacks:
1. **Fixed 20.0 s encoder window (`T_MEL = 2000` -> `T_ENC = 250`)**: explicit zero-masking is applied across all 3 strided Conv2d subsampling stages and depthwise `k = 9` convolution modules so short clips produce exact masked outputs.
2. **FP16-safe `RMSNorm`**: variance epsilon is clamped to `>= 1e-6` so FP16 computation on ANE never underflows small epsilons (`2.44e-10`) to zero.
3. **Fused cross-attention K/V inside the encoder**: `multi_modal_projector` plus all 4 decoder layers' cross-attention `k_proj` / `k_norm` / `v_proj` run once per clip inside `encoder.mlmodelc`, outputting FP16 `cross_k` and `cross_v` (`[4, 8, 250, 128]`).
4. **Stateless static-`cat` KV-cache decoder step (`MAX_DEC = 128`)**: takes `input_id [1, 1]`, precomputed `pos_cos` / `pos_sin`, and `self_k_cache` / `self_v_cache [4, 4, 127, 128]`, concatenating the current step's key/value via static `cat` (zero `scatter_nd` ops on ANE). The Swift loop copies the new 4 KB slice into the cache buffer each step.
5. **Grouped k-means palettization (`group_size = 16`, `weight_threshold = 2048`)**: single-token autoregressive decoding is memory-bandwidth bound on Apple Silicon; compressing decoder weights from `144.2 MiB` (FP16) to `54.7 MiB` (INT6) or `36.4 MiB` (INT4) roughly doubles decoding speed (`4.64 ms/tok` -> `2.41 ms/tok` -> `2.15 ms/tok`).

---

## Quickstart (macOS / Apple Silicon)

### 1. Export Core ML `.mlpackage` Models and Runtime Assets Locally

> **Note:** Pre-converted INT6 / INT4 / FP16 `.mlpackage` weights on Hugging Face are coming soon. Until they are published, convert directly from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) on CPU (Linux or macOS with Python 3.10+ and at least 16 GB RAM recommended):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r export/requirements.txt

# Export the recommended INT6 models + Swift runtime assets (or pass fp16,int6,int4)
python3 export/export_coreml.py \
  --model-id CohereLabs/cohere-transcribe-2.0-nano \
  --out-dir ./models \
  --assets-dir ./assets \
  --precisions int6
```

This writes `models/encoder_int6.mlpackage`, `models/decoder_step_int6.mlpackage`, and the runtime asset files in `assets/` (`swift_meta.json`, `vocab_pieces.json`, `dec_rope_cos.bin`, `dec_rope_sin.bin`).

### 2. Compile `.mlpackage` to `.mlmodelc` (With Free Disk Guard)

First-time ANE compilation writes temporary scratch files. Compile one model at a time using `scripts/compile_mlmodelc.sh`, which verifies at least 2x model size of free disk space, monitors free space against a 1.2 GiB safety floor, and deletes each `.mlpackage` immediately after `.mlmodelc` compilation succeeds:

```bash
chmod +x scripts/compile_mlmodelc.sh
./scripts/compile_mlmodelc.sh models/encoder_int6.mlpackage models/
./scripts/compile_mlmodelc.sh models/decoder_step_int6.mlpackage models/
```

### 3. Build and Run the Swift ANE Runner

Compile the Swift runner (requires Xcode Command Line Tools on macOS 14.4+ for `MLComputePlan`):

```bash
swiftc -O swift/cohere_ane_bench.swift -o cohere_ane_bench
```

Prepare a mel spectrogram input binary from any 16 kHz `.wav` or `.flac` audio file (under 20 seconds):

```bash
python3 export/prepare_mel.py \
  --audio sample.wav \
  --out-dir ./sample_input \
  --language en
```

Run inference on the Apple Neural Engine:

```bash
./cohere_ane_bench \
  --enc models/encoder_int6.mlmodelc \
  --dec models/decoder_step_int6.mlmodelc \
  --assets assets \
  --mel sample_input/clip_00_mel.bin \
  --valid-frames "$(python3 -c 'import json; print(json.load(open("sample_input/manifest.json"))["results"][0]["valid_mel_frames"])')" \
  --compute-units ane \
  --check-plan
```

Or run a multi-clip benchmark directory (`--inputs` containing `swift_meta.json`, `vocab_pieces.json`, `dec_rope_cos.bin`, `dec_rope_sin.bin`, `manifest.json` or `pt_ref_results.json`, and `clip_XX_mel.bin`):

```bash
./cohere_ane_bench \
  --enc models/encoder_int6.mlmodelc \
  --dec models/decoder_step_int6.mlmodelc \
  --inputs ./bench_inputs \
  --compute-units ane \
  --check-plan \
  --out bench_int6_ane.json
```

---

## PyTorch FP32 Reference & Parity Evaluation (Optional)

To export all three benchmarked precisions (`fp16`, `int6`, `int4`) in one run:

```bash
python3 export/export_coreml.py \
  --model-id CohereLabs/cohere-transcribe-2.0-nano \
  --out-dir ./coreml_models \
  --assets-dir ./assets \
  --precisions fp16,int6,int4
```

To generate PyTorch FP32 reference transcriptions and mel binaries for a custom evaluation manifest:

```bash
python3 export/pt_reference.py \
  --model-id CohereLabs/cohere-transcribe-2.0-nano \
  --clips-json ./clips.json \
  --clips-dir ./clips \
  --out-dir ./bench_inputs \
  --language en \
  --include-silence-control
```

---

## Repository Layout

```text
.
├── LICENSE                      # Apache License 2.0
├── NOTICE                       # Attribution to Cohere Labs
├── README.md                    # Documentation and M1 ANE benchmarks
├── swift/
│   └── cohere_ane_bench.swift   # Standalone Swift Core ML / ANE runner & benchmark CLI
├── scripts/
│   └── compile_mlmodelc.sh      # Sequential coremlcompiler wrapper with free disk watchdog
└── export/
    ├── export_coreml.py         # PyTorch -> Core ML FP16 + INT6/INT4 k-means palettization
    ├── pt_reference.py          # PyTorch FP32 reference runner & mel feature exporter
    ├── prepare_mel.py           # Single-file WAV/FLAC -> mel .bin converter for Swift runner
    └── requirements.txt         # Python dependencies for export/reference scripts
```

---

## Limitations

- **Fixed 20.0 s window:** Audio longer than 20.0 seconds must be chunked externally (e.g., via VAD) before encoding.
- **Max decode length (`128` tokens):** Configured for clips up to 20.0 seconds (`MAX_DEC = 128` including the 6-token prompt).
- **Small verification set (`n = 10`):** Published accuracy and speed numbers come from `n = 10` English clips plus a 5.0 s silence control on an Apple M1 (8 GB, macOS 27.2.1).
- **Language support:** The upstream base model supports 14 languages (`en, fr, de, it, es, pt, el, nl, pl, zh, ja, ko, vi, ar`); the bundled `swift_meta.json` defaults to English (`<|en|>`, verbatim, punctuation enabled). Use `export/export_coreml.py --language <code>` or `export/prepare_mel.py --language <code>` to generate prompt IDs for other supported languages.

---

## Attribution

Based on [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) by Cohere Labs, released under the Apache License, Version 2.0.
