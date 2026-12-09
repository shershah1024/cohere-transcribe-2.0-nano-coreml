# Cohere Transcribe 2.0-Nano for Core ML / Apple Neural Engine

Native Core ML / Apple Neural Engine (ANE) port of [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (455.95M parameters, 14 languages, Apache 2.0).

Runs directly on Apple Silicon via Swift + Core ML (`MLModel`, `.cpuAndNeuralEngine`) with zero Python or PyTorch runtime dependencies on macOS.

### Verified Headline Results (Apple M1, 8 GB RAM, macOS 27.2.1)

- **1-Hour Real Speech in 25.7 Seconds (`140x` Real-Time, `67 MiB` Flat RAM):**
  - **INT6 ANE (`321.9 MiB`, recommended default):** `3,600 s` real speech (`329` unique clips, `180 x 20 s` windows) transcribed in **`25.71 s` (`140.0x` real-time)** at **`67.0 MiB` flat peak RSS** (`-4.3 MiB` drift across 180 windows).
  - **INT4 ANE (`213.8 MiB`, compact fallback):** `3,600 s` real speech transcribed in **`24.87 s` (`144.8x` real-time)** at **`66.9 MiB` flat peak RSS**.
- **All `14/14` Supported Languages Verified (`n = 48` + `5.0 s` Silence Control PASS):**
  - **INT6 ANE:** **`6.42%` WER / `2.41%` CER**, **`43/48` exact (`44/48` normalized-exact) vs. PyTorch FP16**, **`18/18` (`100%`) exact on English** (`10` Svarah Indian-accented EN + `8` FLEURS EN), and **zero semantic regressions** across all 14 languages.
  - **INT4 ANE:** `6.67%` WER / `2.59%` CER, `28/48` exact (`37/48` normalized-exact) vs. PyTorch FP16.
- **Hard Runtime ANE Silicon Proof (`xcrun xctrace --template "Core ML"`):**
  - **`16/16` encoder + `608/608` decoder `AneInference Prediction` hardware intervals (`0` GPU intervals)** vs. GPU positive control (`0` Cohere ANE / `2,117` `MpsGraphInference` GPU dispatches).
  - **INT4 ANE** is **`4.54x` faster than M1 GPU** (`6.1x` less RAM) and **`2.95x` faster than M1 CPU** (`17.9x` less RAM).
  - **INT6 ANE** is **`3.09x` faster and uses `27.2x` less RAM than INT6 GPU** (`109.7 MiB` vs. `2,989.5 MiB`).

- **Pre-converted Core ML weights (INT6 & INT4):** [`ShahirHF/cohere-transcribe-2.0-nano-coreml`](https://huggingface.co/ShahirHF/cohere-transcribe-2.0-nano-coreml)
- **Source repository:** [`shershah1024/cohere-transcribe-2.0-nano-coreml`](https://github.com/shershah1024/cohere-transcribe-2.0-nano-coreml)
- **License:** Apache 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE))

---

## 1-Hour Sequential Real-Speech Benchmark (Apple M1, 8 GB RAM)

Streamed sequentially (`1` window at a time inside `autoreleasepool` with reusable `MLMultiArray` buffers) across **`3,600.0 s` (`180 x 20.0 s` windows, `329` unique Svarah + FLEURS English clips, `0` repeats, `2,687.5 s` active speech)**:

| Metric (`3,600.0 s` Real Audio, `180 x 20 s` Windows) | INT6 ANE (`321.9 MiB`, Recommended) | INT4 ANE (`213.8 MiB`, Compact) |
|---|---:|---:|
| **Measured Wall-Clock Time** | **`25.71 s`** | **`24.87 s`** |
| **Aggregate Real-Time Factor (`RTFx`)** | **`140.0x`** | **`144.8x`** |
| **Encoder Total / Median per 20 s Window** | `6.74 s` / **`36.85 ms`** | `6.68 s` / **`36.74 ms`** |
| **Decoder Total / Median per Window / Median per Step** | `18.89 s` / `103.27 ms` / **`1.81 ms/step`** | `18.10 s` / `96.78 ms` / **`1.71 ms/step`** |
| **Disk I/O + f16→f32 Unpack Total (180 windows)** | `0.03 s` (`0.17 ms/win`) | `0.04 s` (`0.22 ms/win`) |
| **Median Window End-to-End** | **`140.98 ms`** | **`134.23 ms`** |
| **Total Decode Steps / Words Transcribed** | `10,089` steps / `5,943` words | `9,963` steps / `5,864` words |
| **Warm Model Load Time (enc + dec)** | `277.7 ms` + `56.1 ms` | `164.9 ms` + `51.0 ms` |
| **Peak RSS / Drift (`win_0 -> win_179`)** | **`67.0 MiB`** (`-4.3 MiB`, flat) | **`66.9 MiB`** (`-20.0 MiB`, flat) |
| **RSS Checkpoints (`win_0 / 45 / 90 / 135 / 179`)** | `61.0 / 57.2 / 56.3 / 56.6 / 56.7 MiB` | `60.8 / 65.6 / 52.8 / 52.3 / 40.8 MiB` |
| **Audited Transcript WER (`n=5` first-5 / `n=7` sampled)** | **`7.14%`** (`182 w`) / **`9.38%`** (`224 w`) | `10.99%` (`182 w`) / `12.50%` (`224 w`) |

Zero repetition loops, truncation, or memory growth occurred across all 180 windows.

---

## Multilingual & Accent Verification (`n = 48`, All `14/14` Languages)

Evaluated on **`48` real clips (`440.10 s` total; `43` non-CJK clips = `795` reference words; all `48` clips = `4,906` reference characters)** covering all `14/14` supported languages (`10` Svarah Indian-accented English across 10 L1s + `8` FLEURS English + `30` non-English FLEURS clips), plus a **`5.0 s` silence control**. Because `n = 48` (2–10 clips per language) is a multilingual Core ML parity and sanity suite rather than a full-corpus leaderboard benchmark, treat these numbers as conversion-parity verification against PyTorch FP32/FP16.

### Group Summary

| Group | `n` (Words / Chars) | Audio (s) | PyTorch FP32 W/C | PyTorch FP16 W/C | INT6 ANE W/C | INT6 vs. FP16 (Exact / Norm) | INT4 ANE W/C | INT4 vs. FP16 (Exact / Norm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (`n = 48`)** | 48 (795 w / 4,906 c) | 440.10 | 6.29% / 2.45% | 6.04% / 2.32% | **6.42% / 2.41%** | **43/48** (**44/48** = 91.7%) | 6.67% / 2.59% | 28/48 (37/48 = 77.1%) |
| **Svarah Indian EN (10 L1s)** | 10 (117 w / 655 c) | 59.48 | 8.55% / 4.43% | 6.84% / 3.51% | **6.84% / 3.51%** | **10/10 (100%)** | 7.69% / 3.66% | 8/10 (9/10) |
| **FLEURS EN** | 8 (181 w / 989 c) | 66.68 | 5.52% / 2.53% | 5.52% / 2.53% | **5.52% / 2.53%** | **8/8 (100%)** | 4.97% / 2.53% | 5/8 (6/8) |
| **Non-English (13 langs)** | 30 (497 w / 3,262 c) | 313.94 | 6.04% / 2.02% | 6.04% / 2.02% | **6.64% / 2.15%** | **25/30** (26/30) | 7.04% / 2.39% | 15/30 (22/30) |
| **5.0 s Silence Control** | 1 | 5.00 | `""` (PASS) | `""` (PASS) | **`""` (PASS, 55.9 ms)** | **1/1** | **`""` (PASS, 49.8 ms)** | **1/1** |

- **`n = 48` throughput on M1 ANE:** INT6 **`70.8x` aggregate RTFx** (`121.7 ms` median clip, `162.2 ms` warm reload); INT4 **`78.2x` aggregate RTFx** (`112.1 ms` median clip, `156.7 ms` warm reload).
- **All 5 INT6 ANE diffs vs. PyTorch FP16 across `n = 48` (zero semantic regressions):** `de` (`v. Chr.` -> `vor Christus`, equivalent expansion), `fr` (both misheard the same word), `ja` (**INT6 `公用語` matches ground truth** vs. FP16 `紅葉語`), `it` (casing only, `0.00%` WER/CER), and `ko` (`6:6` -> `6대 6`, closer to ground truth `6 대 6`).

### Full 14-Language Breakdown (`n = 48`)

| Language | `n` | Audio (s) | PyTorch FP32 W/C | PyTorch FP16 W/C | INT6 ANE W/C | INT6 = FP16 (Norm) | INT4 ANE W/C | INT4 = FP16 (Norm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `en` (Svarah, 10 L1s) | 10 | 59.5 | 8.55 / 4.43 | 6.84 / 3.51 | **6.84 / 3.51** | **10/10** (10/10) | 7.69 / 3.66 | 8/10 (9/10) |
| `en` (FLEURS) | 8 | 66.7 | 5.52 / 2.53 | 5.52 / 2.53 | **5.52 / 2.53** | **8/8** (8/8) | 4.97 / 2.53 | 5/8 (6/8) |
| `ar` (FLEURS `ar_eg`) | 2 | 18.9 | 3.03 / 0.47 | 3.03 / 0.47 | **3.03 / 0.47** | **2/2** (2/2) | 6.06 / 2.83 | 1/2 (1/2) |
| `de` (FLEURS `de_de`) | 3 | 38.6 | 5.00 / 1.23 | 5.00 / 1.23 | 8.33 / 2.96 | 2/3 (2/3) | 8.33 / 2.96 | 1/3 (2/3) |
| `el` (FLEURS `el_gr`) | 2 | 23.8 | 5.66 / 0.81 | 5.66 / 0.81 | **5.66 / 0.81** | **2/2** (2/2) | 7.55 / 1.08 | 1/2 (1/2) |
| `es` (FLEURS `es_419`) | 3 | 32.0 | 3.45 / 0.57 | 3.45 / 0.57 | **3.45 / 0.57** | **3/3** (3/3) | 3.45 / 0.57 | 2/3 (3/3) |
| `fr` (FLEURS `fr_fr`) | 3 | 28.7 | 9.72 / 3.83 | 9.72 / 3.83 | 9.72 / 3.83 | 2/3 (2/3) | 9.72 / 3.59 | 2/3 (2/3) |
| `it` (FLEURS `it_it`) | 2 | 22.9 | 0.00 / 0.00 | 0.00 / 0.00 | **0.00 / 0.00** | 1/2 (**2/2**) | **0.00 / 0.00** | 1/2 (**2/2**) |
| `ja` (FLEURS `ja_jp`) | 3 | 35.8 | — / 9.30 | — / 9.30 | **— / 8.14** | 2/3 (2/3) | — / 10.47 | 1/3 (2/3) |
| `ko` (FLEURS `ko_kr`) | 2 | 23.3 | 24.14 / 6.61 | 24.14 / 6.61 | 27.59 / **5.79** | 1/2 (1/2) | 31.03 / 6.61 | 0/2 (1/2) |
| `nl` (FLEURS `nl_nl`) | 2 | 10.9 | 3.45 / 0.57 | 3.45 / 0.57 | **3.45 / 0.57** | **2/2** (2/2) | **3.45 / 0.57** | **2/2** (2/2) |
| `pl` (FLEURS `pl_pl`) | 2 | 19.8 | 5.41 / 2.36 | 5.41 / 2.36 | **5.41 / 2.36** | **2/2** (2/2) | **5.41 / 2.36** | 1/2 (**2/2**) |
| `pt` (FLEURS `pt_br`) | 2 | 22.0 | 7.69 / 2.16 | 7.69 / 2.16 | **7.69 / 2.16** | **2/2** (2/2) | **5.13 / 0.87** | 1/2 (1/2) |
| `vi` (FLEURS `vi_vn`) | 2 | 18.6 | 2.56 / 0.61 | 2.56 / 0.61 | **2.56 / 0.61** | **2/2** (2/2) | **2.56 / 0.61** | **2/2** (2/2) |
| `zh` (FLEURS `cmn_hans_cn`) | 2 | 18.7 | — / 2.27 | — / 2.27 | **— / 2.27** | **2/2** (2/2) | — / 4.55 | 0/2 (1/2) |

*(Note: `swift/cohere_ane_bench.swift` assembles consecutive SentencePiece `<0xXX>` byte-fallback tokens into UTF-8 via `String(decoding: bytes, as: UTF8.self)` so CJK, Korean, and Vietnamese characters decode cleanly without raw `<0xXX>` escapes.)*

---

## Hard Runtime ANE Hardware Proof (Apple M1)

### 1. Three-Way Runtime Comparison (`ane` vs. `gpu` vs. `cpu`, `8.76 s` Clip, `38` Decode Steps)

| Precision & Compute Units | Repeats | Load (enc + dec) | Enc Med | Dec Med (`ms/step`) | Total Med | RTFx | Speed vs. ANE | Peak RSS | `MLComputePlan` (Enc / Dec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **INT4 ANE** (`.cpuAndNeuralEngine`) | 30 | `284.3 ms` | **`39.19 ms`** | **`69.28 ms`** (`1.82`) | **`108.48 ms`** | **`80.8x`** | **1.00x (ref)** | **`52.8 MiB`** | `2322/2328` (99.74%) / `410/421` (97.39%) ANE |
| **INT4 GPU** (`.cpuAndGPU`) | 30 | `3,443.3 ms` | `121.22 ms` | `371.21 ms` (`9.77`) | `492.43 ms` | `17.8x` | **4.54x slower** | `321.6 MiB` (6.1x) | `2328/2328` / `421/421` GPU |
| **INT4 CPU** (`.cpuOnly`) | 30 | `4,519.1 ms` | `134.68 ms` | `185.70 ms` (`4.89`) | `320.37 ms` | `27.3x` | **2.95x slower** | `944.6 MiB` (17.9x) | `2328/2328` / `421/421` CPU |
| **INT6 ANE** (`.cpuAndNeuralEngine`) | 10 | `5,465.4 ms` | **`38.30 ms`** | **`71.70 ms`** (`1.89`) | **`110.00 ms`** | **`79.6x`** | **1.00x (ref)** | **`109.7 MiB`** | `2322/2328` (99.74%) / `410/421` (97.39%) ANE |
| **INT6 GPU** (`.cpuAndGPU`) | 10 | `3,978.1 ms` | `112.07 ms` | `228.03 ms` (`6.00`) | `340.10 ms` | `25.8x` | **3.09x slower** | **`2,989.5 MiB`** (27.2x) | `2328/2328` / `421/421` GPU |

### 2. Apple Instruments `xctrace Core ML` Hardware Intervals (With GPU Positive Control)

Recorded via `xcrun xctrace record --template "Core ML"` and exported via `xcrun xctrace export` (`ane-hw-intervals` and `metal-gpu-intervals`):

| Instruments Run | Expected Passes (Warmup + Repeats) | `ane-hw-intervals` (Apple Neural Engine Driver) | `metal-gpu-intervals` (Benchmark Process) |
|---|---|---|---|
| **INT4 ANE** (`--compute-units ane --repeat 15`) | **16** encoder, **608** decoder (`16 x 38`) | **`16x` `encoder_int4_main__Op18_AneInference Prediction` (`590.63 ms`, `36.91 ms/pass`)** + **`608x` `decoder_step_int4_main__Op2_AneInference Prediction` (`656.00 ms`, `1.08 ms/step`)** | **`0` events (`0.00 ms`)** |
| **Positive Control: INT4 GPU** (`--compute-units gpu --repeat 3`) | **4** encoder, **152** decoder (`4 x 38`) | **`0x` Cohere `AneInference` events** | **`2,117` GPU Compute dispatches (`1,626.80 ms`)**, including `MpsGraphInference` (`152x/153x`) |

Every single encoder and decoder step (`16/16` + `608/608`) executes on Apple M1 Neural Engine hardware with zero GPU fallback.

---

## Architecture Summary

`CohereLabs/cohere-transcribe-2.0-nano` is a 24-layer FastConformer encoder (`d = 768`, 8 heads, 8x strided Conv2d subsampling) paired with a 4-layer GQA Transformer decoder (`d = 1024`, 8 query heads, 4 self-KV heads, 8 cross-KV heads, 16,384 vocabulary).

To maximize Apple Neural Engine execution and avoid CPU/GPU fallbacks:
1. **Fixed 20.0 s encoder window (`T_MEL = 2000` -> `T_ENC = 250`):** explicit zero-masking is applied across all 3 strided Conv2d subsampling stages and depthwise `k = 9` convolution modules so short clips produce exact masked outputs.
2. **FP16-safe `RMSNorm`:** variance epsilon is clamped to `>= 1e-6` so FP16 computation on ANE never underflows small epsilons (`2.44e-10`) to zero.
3. **Fused cross-attention K/V inside the encoder:** `multi_modal_projector` plus all 4 decoder layers' cross-attention `k_proj` / `k_norm` / `v_proj` run once per clip inside `encoder.mlmodelc`, outputting FP16 `cross_k` and `cross_v` (`[4, 8, 250, 128]`).
4. **Stateless static-`cat` KV-cache decoder step (`MAX_DEC = 128`):** takes `input_id [1, 1]`, precomputed `pos_cos` / `pos_sin`, and `self_k_cache` / `self_v_cache [4, 4, 127, 128]`, concatenating the current step's key/value via static `cat` (zero `scatter_nd` ops on ANE). The Swift loop copies the new 4 KB slice into reusable buffers each step.
5. **Grouped k-means palettization (`group_size = 16`, `weight_threshold = 2048`):** single-token autoregressive decoding is memory-bandwidth bound on Apple Silicon; compressing decoder weights from `144.2 MiB` (FP16) to `54.7 MiB` (INT6) or `36.4 MiB` (INT4) cuts decode latency roughly in half (`~1.7–1.8 ms/step` on M1 ANE) while keeping RSS under `~67 MiB`.
6. **UTF-8 SentencePiece `<0xXX>` byte-fallback detokenizer:** `swift/cohere_ane_bench.swift` buffers consecutive `<0xXX>` hex tokens into `[UInt8]` and decodes them with `String(decoding: bytes, as: UTF8.self)` before replacing `▁` boundaries, ensuring exact CJK, Korean, and Vietnamese text output.

---

## Quickstart (macOS / Apple Silicon)

### 1. Download Pre-Converted Core ML Weights (or Export Locally)

Download the pre-converted **INT6** (`321.9 MiB`, recommended default) or **INT4** (`213.8 MiB`, compact fallback) `.mlpackage` weights and Swift runtime assets directly from [`ShahirHF/cohere-transcribe-2.0-nano-coreml`](https://huggingface.co/ShahirHF/cohere-transcribe-2.0-nano-coreml):

```bash
huggingface-cli download ShahirHF/cohere-transcribe-2.0-nano-coreml \
  int6_mlpackages.tar \
  assets/swift_meta.json \
  assets/vocab_pieces.json \
  assets/dec_rope_cos.bin \
  assets/dec_rope_sin.bin \
  SHA256SUMS \
  --local-dir .

shasum -a 256 -c SHA256SUMS --ignore-missing
mkdir -p models
tar -xf int6_mlpackages.tar -C models/
```

*(Alternatively, to convert directly from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) on CPU — Linux or macOS with Python 3.10+ and at least 16 GB RAM recommended — run `export/export_coreml.py`:)*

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

Either path produces `models/encoder_int6.mlpackage`, `models/decoder_step_int6.mlpackage`, and the runtime asset files in `assets/` (`swift_meta.json`, `vocab_pieces.json`, `dec_rope_cos.bin`, `dec_rope_sin.bin`).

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

Run single-clip inference on the Apple Neural Engine (select any of the 14 supported languages via `--language <code>`):

```bash
./cohere_ane_bench \
  --enc models/encoder_int6.mlmodelc \
  --dec models/decoder_step_int6.mlmodelc \
  --assets assets \
  --mel sample_input/clip_00_mel.bin \
  --valid-frames "$(python3 -c 'import json; print(json.load(open("sample_input/manifest.json"))["results"][0]["valid_mel_frames"])')" \
  --language en \
  --compute-units ane \
  --check-plan
```

Run a multilingual batch or profiling sweep (`--compute-units ane|gpu|cpu`, `--repeat <N>`, `--clip-indices <i,j>`):

```bash
./cohere_ane_bench \
  --enc models/encoder_int6.mlmodelc \
  --dec models/decoder_step_int6.mlmodelc \
  --inputs ./bench_inputs \
  --compute-units ane \
  --repeat 15 \
  --check-plan \
  --out bench_int6_ane.json
```

Run a 1-hour sequential flat-RAM streamed benchmark (`N x [2000, 128]` float16 mel file + manifest JSON):

```bash
./cohere_ane_bench \
  --enc models/encoder_int6.mlmodelc \
  --dec models/decoder_step_int6.mlmodelc \
  --assets ./assets \
  --hour-mel ./hour1_mel_180x20s_f16.bin \
  --hour-manifest ./hour1_manifest.json \
  --compute-units ane \
  --out bench_int6_ane_1h.json
```

---

## PyTorch FP32 Reference & Parity Evaluation (Optional)

To export all three precisions (`fp16`, `int6`, `int4`) in one run:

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
├── README.md                    # Documentation, 1-hour / 14-lang / xctrace ANE benchmarks
├── swift/
│   └── cohere_ane_bench.swift   # Swift Core ML / ANE CLI (14 langs, UTF-8 <0xXX> fix, 1-hour streaming)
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

- **Fixed 20.0 s window:** Audio longer than 20.0 seconds must be chunked externally (e.g., via VAD or 20 s streaming windows).
- **Max decode length (`128` tokens):** Configured for clips up to 20.0 seconds (`MAX_DEC = 128` including the 6-token prompt).
- **Language coverage (`14` languages):** Supports `ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh` (pass `--language <code>` or per-clip `lang`/`prompt_ids`). Handles Indian-accented English well (`6.84%` WER on Svarah across 10 L1s), but does not support Hindi or other Indic scripts.
- **Verification scope:** Multilingual accuracy numbers come from `n = 48` clips across all 14 languages plus a 5.0 s silence control and a 1-hour (`3,600 s`, 329 unique English clips) sequential stream on an Apple M1 (8 GB RAM, macOS 27.2.1).

---

## Attribution

Based on [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) by Cohere Labs, released under the Apache License, Version 2.0.
