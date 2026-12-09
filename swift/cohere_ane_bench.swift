import Foundation
import CoreML
import Darwin

let SUPPORTED_LANGUAGES: [String] = [
    "ar", "de", "el", "en", "es", "fr", "it",
    "ja", "ko", "nl", "pl", "pt", "vi", "zh",
]
let SUPPORTED_LANGUAGE_SET = Set(SUPPORTED_LANGUAGES)

struct SwiftMeta: Codable {
    let T_MEL: Int
    let T_ENC: Int
    let MAX_DEC: Int
    let prompt_ids: [Int]
    let eos_id: Int
    let special_ids: [Int]
}

struct ClipRef: Codable {
    let idx: Int
    let id: String
    let group: String
    let source: String
    let lang: String?
    let filename: String
    let duration_s: Double
    let valid_mel_frames: Int
    let prompt_ids: [Int]?
    let ref_text: String?
    let pt_hyp: String?
    let fp32_hyp: String?
    let fp16_hyp: String?
}

struct RefBundle: Codable {
    let results: [ClipRef]
}

struct HourWindowRef: Codable {
    let window_idx: Int
    let start_s: Double
    let window_s: Double
    let active_audio_s: Double
    let valid_mel_frames: Int
    let ref_text: String
}

struct HourManifest: Codable {
    let n_windows: Int
    let window_s: Double
    let total_duration_s: Double
    let total_active_speech_s: Double
    let prompt_ids: [Int]
    let windows: [HourWindowRef]
}

struct ClipOut: Codable {
    let idx: Int
    let id: String
    let group: String
    let source: String
    let lang: String
    let duration_s: Double
    let enc_ms: Double
    let dec_ms: Double
    let total_ms: Double
    let rtfx: Double
    let n_decode_steps: Int
    let ms_per_step: Double
    let rss_mb: Double
    let repeat_count: Int
    let token_ids: [Int]
    let hyp: String
}

struct PlanStats: Codable {
    let total_ops: Int
    let ane_preferred: Int
    let gpu_preferred: Int
    let cpu_preferred: Int
    let other_preferred: Int
}

struct BenchReport: Codable {
    let compute_units: String
    let enc_load_ms: Double
    let dec_load_ms: Double
    let rss_after_load_mb: Double
    let peak_rss_mb: Double
    let repeat_count: Int
    let enc_plan: PlanStats?
    let dec_plan: PlanStats?
    let clips: [ClipOut]
}

struct HourSampleOut: Codable {
    let window_idx: Int
    let active_audio_s: Double
    let enc_ms: Double
    let dec_ms: Double
    let n_decode_steps: Int
    let rss_mb: Double
    let ref_text: String
    let hyp: String
}

struct HourBenchReport: Codable {
    let compute_units: String
    let enc_load_ms: Double
    let dec_load_ms: Double
    let n_windows: Int
    let total_audio_s: Double
    let total_active_speech_s: Double
    let wall_clock_s: Double
    let agg_rtfx: Double
    let enc_total_s: Double
    let dec_total_s: Double
    let io_unpack_total_s: Double
    let enc_med_ms: Double
    let dec_med_ms: Double
    let dec_step_med_ms: Double
    let win_med_ms: Double
    let total_decode_steps: Int
    let total_words: Int
    let rss_after_load_mb: Double
    let rss_win0_mb: Double
    let rss_last_mb: Double
    let peak_rss_mb: Double
    let rss_drift_mb: Double
    let rss_checkpoints: [String: Double]
    let sample_windows: [HourSampleOut]
}

func printUsage() {
    let langs = SUPPORTED_LANGUAGES.joined(separator: ", ")
    let msg = """
    Cohere Transcribe 2.0-Nano Core ML / Apple Neural Engine Runner

    Usage (batch / multilingual benchmark mode):
      cohere_ane_bench --enc <encoder.mlmodelc> --dec <decoder_step.mlmodelc> --inputs <dir> [options]

    Usage (single clip mode):
      cohere_ane_bench --enc <encoder.mlmodelc> --dec <decoder_step.mlmodelc> --assets <dir> --mel <mel.bin> --valid-frames <N> [options]

    Usage (1-hour sequential streamed mode — flat RAM, 1 window at a time):
      cohere_ane_bench --enc <encoder.mlmodelc> --dec <decoder_step.mlmodelc> --assets <dir> \\
        --hour-mel <hour1_mel_180x20s_f16.bin> --hour-manifest <hour1_manifest.json> [options]

    Required arguments:
      --enc <path>             Path to compiled encoder .mlmodelc bundle
      --dec <path>             Path to compiled decoder_step .mlmodelc bundle
      --inputs <dir>           Directory with manifest.json (or clips_n48.json / pt_ref_results.json),
                               clip_XX_mel.bin, and runtime assets (unless --assets is provided)
      --mel <path>             Single float32 mel binary [1, T_MEL, 128] (single clip mode)
      --hour-mel <path>        Streamed float16 mel binary (N x [2000, 128] f16) for 1-hour mode
      --hour-manifest <path>   Manifest JSON for 1-hour streamed mode

    Optional arguments:
      --assets <dir>           Directory containing swift_meta.json, vocab_pieces.json,
                               dec_rope_cos.bin, and dec_rope_sin.bin (defaults to --inputs)
      --valid-frames <N>       Number of valid (unpadded) mel frames for --mel (default: T_MEL)
      --language <code>        Prompt language code (\(langs)).
                               Used in --mel mode, --hour-mel override, or batch clips lacking prompt_ids/lang.
      --clip-indices <i,j>     Comma-separated clip indices to run in batch mode
      --compute-units <unit>   ane | gpu | cpu | all | cpuAndGPU | cpuOnly (default: ane)
      --repeat <N>             Repeat each clip N times and report median latency (default: 1)
      --hour-window-start <N>  Start window index for 1-hour mode (default: 0)
      --hour-window-count <K>  Number of windows to run in 1-hour mode (default: all remaining)
      --out <path>             Output JSON report path (default: bench_out.json)
      --check-plan             Inspect MLComputePlan ANE/GPU/CPU op placement (macOS 14.4+)
      --no-warmup              Skip the initial warmup pass
      -h, --help               Show this help message and exit
    """
    print(msg)
}

func nowMs() -> Double {
    return Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000.0
}

func currentRssMb() -> Double {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
    let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
        }
    }
    if kerr == KERN_SUCCESS {
        return Double(info.resident_size) / (1024.0 * 1024.0)
    }
    return -1.0
}

func loadFloat32Bin(_ path: String, count: Int) throws -> [Float] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    precondition(data.count == count * MemoryLayout<Float>.size, "Size mismatch for \(path): \(data.count) vs \(count * 4)")
    return data.withUnsafeBytes { raw in
        Array(raw.bindMemory(to: Float.self))
    }
}

func makeArrayF32(_ shape: [NSNumber], fill: Float = 0) throws -> MLMultiArray {
    let arr = try MLMultiArray(shape: shape, dataType: .float32)
    let count = shape.reduce(1) { $0 * $1.intValue }
    let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
    for i in 0..<count { ptr[i] = fill }
    return arr
}

func makeArrayF16(_ shape: [NSNumber], fill: Float16 = 0) throws -> MLMultiArray {
    let arr = try MLMultiArray(shape: shape, dataType: .float16)
    let count = shape.reduce(1) { $0 * $1.intValue }
    let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<count { ptr[i] = fill }
    return arr
}

func computePlanStats(url: URL, config: MLModelConfiguration) -> PlanStats? {
    if #available(macOS 14.4, *) {
        let sem = DispatchSemaphore(value: 0)
        var result: PlanStats? = nil
        Task {
            do {
                let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
                var total = 0, ane = 0, gpu = 0, cpu = 0, other = 0
                switch plan.modelStructure {
                case .program(let prog):
                    if let fn = prog.functions["main"] {
                        for op in fn.block.operations {
                            if let usage = plan.deviceUsage(for: op) {
                                total += 1
                                switch usage.preferred {
                                case .neuralEngine: ane += 1
                                case .gpu: gpu += 1
                                case .cpu: cpu += 1
                                default: other += 1
                                }
                            }
                        }
                    }
                default:
                    break
                }
                result = PlanStats(total_ops: total, ane_preferred: ane, gpu_preferred: gpu, cpu_preferred: cpu, other_preferred: other)
            } catch {
                fputs("MLComputePlan error: \(error)\n", stderr)
            }
            sem.signal()
        }
        sem.wait()
        return result
    }
    return nil
}

/// Parses a SentencePiece byte-fallback token of the form `<0xXX>` (two hex digits) into a raw byte.
func parseHexByteToken(_ piece: String) -> UInt8? {
    guard piece.utf8.count == 6,
          piece.hasPrefix("<0x"),
          piece.hasSuffix(">") else {
        return nil
    }
    let start = piece.index(piece.startIndex, offsetBy: 3)
    let end = piece.index(piece.startIndex, offsetBy: 5)
    return UInt8(piece[start..<end], radix: 16)
}

/// Decodes SentencePiece token IDs into UTF-8 text, assembling consecutive `<0xXX>`
/// byte-fallback tokens via `String(decoding: bytes, as: UTF8.self)` before flushing
/// non-byte pieces and converting `▁` (U+2581) word boundaries to spaces.
func decodeTokens(_ ids: [Int], vocab: [String], specialSet: Set<Int>) -> String {
    var out = ""
    var byteBuf: [UInt8] = []

    func flushBytes() {
        if !byteBuf.isEmpty {
            out += String(decoding: byteBuf, as: UTF8.self)
            byteBuf.removeAll(keepingCapacity: true)
        }
    }

    for tid in ids {
        if specialSet.contains(tid) {
            flushBytes()
            continue
        }
        guard tid >= 0 && tid < vocab.count else { continue }
        let piece = vocab[tid]
        if let b = parseHexByteToken(piece) {
            byteBuf.append(b)
        } else {
            flushBytes()
            out += piece
        }
    }
    flushBytes()

    return out
        .replacingOccurrences(of: "\u{2581}", with: " ")
        .trimmingCharacters(in: .whitespacesAndNewlines)
}

/// Resolves a prompt token sequence for one of the 14 supported languages by replacing the
/// `<|lang|>` slot in `basePrompt` with the vocabulary ID of `<|code|>`.
func resolvePrompt(lang: String?, basePrompt: [Int], langTokenIds: [String: Int]) -> [Int] {
    guard let rawLang = lang, !rawLang.isEmpty else {
        return basePrompt
    }
    let code = rawLang.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
    guard SUPPORTED_LANGUAGE_SET.contains(code) else {
        let allowed = SUPPORTED_LANGUAGES.joined(separator: ", ")
        fputs("ERROR: Unsupported language '\(rawLang)'. Supported languages (14): \(allowed).\n", stderr)
        exit(1)
    }
    guard let langId = langTokenIds[code] else {
        fputs("ERROR: Language token '<|\(code)|>' not found in vocab_pieces.json.\n", stderr)
        exit(1)
    }
    let knownLangIds = Set(langTokenIds.values)
    var prompt = basePrompt
    if let slotIdx = prompt.firstIndex(where: { knownLangIds.contains($0) }) {
        prompt[slotIdx] = langId
    } else if !prompt.isEmpty {
        prompt[prompt.count - 1] = langId
    } else {
        prompt = [langId]
    }
    return prompt
}

func inferPromptLanguage(prompt: [Int], vocab: [String]) -> String {
    for tid in prompt {
        if tid >= 0 && tid < vocab.count {
            let p = vocab[tid]
            if p.hasPrefix("<|") && p.hasSuffix("|>") {
                let code = String(p.dropFirst(2).dropLast(2))
                if SUPPORTED_LANGUAGE_SET.contains(code) {
                    return code
                }
            }
        }
    }
    return "en"
}

func argmaxF16(_ arr: MLMultiArray, count: Int) -> Int {
    let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
    var bestIdx = 0
    var bestVal = Float(ptr[0])
    for i in 1..<count {
        let v = Float(ptr[i])
        if v > bestVal {
            bestVal = v
            bestIdx = i
        }
    }
    return bestIdx
}

func main() throws {
    let args = CommandLine.arguments
    if args.contains("--help") || args.contains("-h") {
        printUsage()
        exit(0)
    }

    func getArg(_ flag: String, defaultVal: String = "") -> String {
        if let idx = args.firstIndex(of: flag), idx + 1 < args.count {
            return args[idx + 1]
        }
        return defaultVal
    }

    let encPath = getArg("--enc")
    let decPath = getArg("--dec")
    let inputsDir = getArg("--inputs")
    let assetsArg = getArg("--assets")
    let singleMelPath = getArg("--mel")
    let validFramesArg = getArg("--valid-frames")
    let langArg = getArg("--language")
    let clipIdxStr = getArg("--clip-indices")
    let hourMelPath = getArg("--hour-mel")
    let hourManifestPath = getArg("--hour-manifest")
    let hourWinStart = max(0, Int(getArg("--hour-window-start", defaultVal: "0")) ?? 0)
    let hourWinCountArg = Int(getArg("--hour-window-count", defaultVal: "0")) ?? 0
    let cuStr = getArg("--compute-units", defaultVal: "ane")
    let repeatCount = max(1, Int(getArg("--repeat", defaultVal: "1")) ?? 1)
    let outPath = getArg("--out", defaultVal: "bench_out.json")
    let checkPlan = args.contains("--check-plan")
    let noWarmup = args.contains("--no-warmup")

    let assetsDir = !assetsArg.isEmpty ? assetsArg : inputsDir
    let isHourMode = !hourMelPath.isEmpty
    let isSingleMode = !singleMelPath.isEmpty

    if encPath.isEmpty || decPath.isEmpty || assetsDir.isEmpty || (!isHourMode && !isSingleMode && inputsDir.isEmpty) {
        fputs("ERROR: Missing required arguments.\n\n", stderr)
        printUsage()
        exit(1)
    }

    let cfg = MLModelConfiguration()
    let cuNorm: String
    switch cuStr.lowercased() {
    case "ane", "cpuandneuralengine":
        cfg.computeUnits = .cpuAndNeuralEngine
        cuNorm = "ane"
    case "gpu", "cpuandgpu":
        cfg.computeUnits = .cpuAndGPU
        cuNorm = "gpu"
    case "cpu", "cpuonly":
        cfg.computeUnits = .cpuOnly
        cuNorm = "cpu"
    case "all":
        cfg.computeUnits = .all
        cuNorm = "all"
    default:
        fputs("ERROR: Unknown --compute-units '\(cuStr)'. Expected ane | gpu | cpu | all | cpuAndGPU | cpuOnly.\n", stderr)
        exit(1)
    }

    let encURL = URL(fileURLWithPath: encPath)
    let decURL = URL(fileURLWithPath: decPath)

    let t0 = nowMs()
    let encModel = try MLModel(contentsOf: encURL, configuration: cfg)
    let encLoadMs = nowMs() - t0
    let t1 = nowMs()
    let decModel = try MLModel(contentsOf: decURL, configuration: cfg)
    let decLoadMs = nowMs() - t1
    let rssLoad = currentRssMb()
    print(String(format: "Loaded (%@): enc=%.1fms dec=%.1fms RSS=%.1fMiB", cuNorm, encLoadMs, decLoadMs, rssLoad))

    var encPlan: PlanStats? = nil
    var decPlan: PlanStats? = nil
    if checkPlan {
        encPlan = computePlanStats(url: encURL, config: cfg)
        decPlan = computePlanStats(url: decURL, config: cfg)
        if let ep = encPlan {
            print("Encoder plan: total=\(ep.total_ops) ANE=\(ep.ane_preferred) GPU=\(ep.gpu_preferred) CPU=\(ep.cpu_preferred)")
        }
        if let dp = decPlan {
            print("Decoder plan: total=\(dp.total_ops) ANE=\(dp.ane_preferred) GPU=\(dp.gpu_preferred) CPU=\(dp.cpu_preferred)")
        }
    }

    let meta = try JSONDecoder().decode(SwiftMeta.self, from: Data(contentsOf: URL(fileURLWithPath: "\(assetsDir)/swift_meta.json")))
    let vocab = try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(fileURLWithPath: "\(assetsDir)/vocab_pieces.json")))
    let specialSet = Set(meta.special_ids)

    var langTokenIds: [String: Int] = [:]
    for code in SUPPORTED_LANGUAGES {
        if let idx = vocab.firstIndex(of: "<|\(code)|>") {
            langTokenIds[code] = idx
        }
    }

    let defaultPrompt = resolvePrompt(
        lang: langArg.isEmpty ? nil : langArg,
        basePrompt: meta.prompt_ids,
        langTokenIds: langTokenIds
    )

    let ropeCos = try loadFloat32Bin("\(assetsDir)/dec_rope_cos.bin", count: meta.MAX_DEC * 128)
    let ropeSin = try loadFloat32Bin("\(assetsDir)/dec_rope_sin.bin", count: meta.MAX_DEC * 128)

    let T_MEL = meta.T_MEL
    let T_ENC = meta.T_ENC
    let MAX_DEC = meta.MAX_DEC
    let CACHE_LEN = MAX_DEC - 1
    let vocabSize = vocab.count

    // Reusable encoder + decoder buffers for guaranteed flat RAM across long streams
    let melArr = try makeArrayF32([1, NSNumber(value: T_MEL), 128])
    let m0Arr = try makeArrayF32([1, NSNumber(value: T_MEL)])
    let m1Arr = try makeArrayF32([1, NSNumber(value: T_MEL / 2)])
    let m2Arr = try makeArrayF32([1, NSNumber(value: T_MEL / 4)])
    let m3Arr = try makeArrayF32([1, NSNumber(value: T_ENC)])
    let encBiasArr = try makeArrayF32([1, 1, 1, NSNumber(value: T_ENC)])
    let encIn = try MLDictionaryFeatureProvider(dictionary: [
        "input_features": melArr,
        "mel_mask": m0Arr,
        "sub_mask1": m1Arr,
        "sub_mask2": m2Arr,
        "enc_mask": m3Arr,
        "enc_attn_bias": encBiasArr,
    ])

    let inputIdArr = try MLMultiArray(shape: [1, 1], dataType: .int32)
    let posCosArr = try makeArrayF16([1, 1, 1, 128])
    let posSinArr = try makeArrayF16([1, 1, 1, 128])
    let selfKCache = try makeArrayF16([4, 4, NSNumber(value: CACHE_LEN), 128])
    let selfVCache = try makeArrayF16([4, 4, NSNumber(value: CACHE_LEN), 128])
    let selfAttnBias = try makeArrayF16([1, 1, 1, NSNumber(value: MAX_DEC)])
    let crossAttnBiasF16 = try makeArrayF16([1, 1, 1, NSNumber(value: T_ENC)])

    let melPtr = melArr.dataPointer.assumingMemoryBound(to: Float.self)
    let m0Ptr = m0Arr.dataPointer.assumingMemoryBound(to: Float.self)
    let m1Ptr = m1Arr.dataPointer.assumingMemoryBound(to: Float.self)
    let m2Ptr = m2Arr.dataPointer.assumingMemoryBound(to: Float.self)
    let m3Ptr = m3Arr.dataPointer.assumingMemoryBound(to: Float.self)
    let ebPtr = encBiasArr.dataPointer.assumingMemoryBound(to: Float.self)
    let cabPtr = crossAttnBiasF16.dataPointer.assumingMemoryBound(to: Float16.self)
    let skPtr = selfKCache.dataPointer.assumingMemoryBound(to: Float16.self)
    let svPtr = selfVCache.dataPointer.assumingMemoryBound(to: Float16.self)
    let idPtr = inputIdArr.dataPointer.assumingMemoryBound(to: Int32.self)
    let cosPtr = posCosArr.dataPointer.assumingMemoryBound(to: Float16.self)
    let sinPtr = posSinArr.dataPointer.assumingMemoryBound(to: Float16.self)
    let sabPtr = selfAttnBias.dataPointer.assumingMemoryBound(to: Float16.self)
    let cacheCount = 4 * 4 * CACHE_LEN * 128

    func outLen(_ L: Int) -> Int { return (L + 1 + 1 - 3) / 2 + 1 }

    func copyKV(src: MLMultiArray, dstPtr: UnsafeMutablePointer<Float16>, pos: Int) {
        // src shape: [4, 4, 1, 128], dst shape: [4, 4, CACHE_LEN, 128]
        let sPtr = src.dataPointer.assumingMemoryBound(to: Float16.self)
        for layer in 0..<4 {
            for head in 0..<4 {
                let srcOff = (layer * 4 + head) * 128
                let dstOff = ((layer * 4 + head) * CACHE_LEN + pos) * 128
                memcpy(dstPtr.advanced(by: dstOff), sPtr.advanced(by: srcOff), 128 * MemoryLayout<Float16>.size)
            }
        }
    }

    // Core single-window inference operating directly on pre-filled melPtr (flat RAM)
    func runLoadedMel(validFrames: Int, clipPrompt: [Int]) throws -> (Double, Double, Int, [Int], String) {
        let vf = min(validFrames, T_MEL)
        let l1 = outLen(vf)
        let l2 = outLen(l1)
        let l3 = outLen(l2)

        for i in 0..<T_MEL { m0Ptr[i] = i < vf ? 1.0 : 0.0 }
        for i in 0..<(T_MEL / 2) { m1Ptr[i] = i < l1 ? 1.0 : 0.0 }
        for i in 0..<(T_MEL / 4) { m2Ptr[i] = i < l2 ? 1.0 : 0.0 }
        for i in 0..<T_ENC {
            m3Ptr[i] = i < l3 ? 1.0 : 0.0
            ebPtr[i] = i < l3 ? 0.0 : -1e4
            cabPtr[i] = i < l3 ? Float16(0.0) : Float16(-1e4)
        }

        let tEnc0 = nowMs()
        let encOut = try encModel.prediction(from: encIn)
        let encMs = nowMs() - tEnc0

        let crossK = encOut.featureValue(for: "cross_k")!.multiArrayValue!
        let crossV = encOut.featureValue(for: "cross_v")!.multiArrayValue!

        memset(skPtr, 0, cacheCount * MemoryLayout<Float16>.size)
        memset(svPtr, 0, cacheCount * MemoryLayout<Float16>.size)

        let decIn = try MLDictionaryFeatureProvider(dictionary: [
            "input_id": inputIdArr,
            "pos_cos": posCosArr,
            "pos_sin": posSinArr,
            "self_k_cache": selfKCache,
            "self_v_cache": selfVCache,
            "self_attn_bias": selfAttnBias,
            "cross_k": crossK,
            "cross_v": crossV,
            "cross_attn_bias": crossAttnBiasF16,
        ])

        var tokens = clipPrompt
        var steps = 0
        var lastLogits: MLMultiArray? = nil

        let tDec0 = nowMs()
        // Prefill prompt tokens
        for (pos, tid) in clipPrompt.enumerated() {
            idPtr[0] = Int32(tid)
            let rOff = pos * 128
            for d in 0..<128 {
                cosPtr[d] = Float16(ropeCos[rOff + d])
                sinPtr[d] = Float16(ropeSin[rOff + d])
            }
            for k in 0..<CACHE_LEN { sabPtr[k] = k < pos ? Float16(0.0) : Float16(-1e4) }
            sabPtr[MAX_DEC - 1] = Float16(0.0)

            let decOut = try decModel.prediction(from: decIn)
            steps += 1
            lastLogits = decOut.featureValue(for: "logits")!.multiArrayValue!
            if pos < CACHE_LEN {
                copyKV(src: decOut.featureValue(for: "new_k")!.multiArrayValue!, dstPtr: skPtr, pos: pos)
                copyKV(src: decOut.featureValue(for: "new_v")!.multiArrayValue!, dstPtr: svPtr, pos: pos)
            }
        }

        var nextTid = argmaxF16(lastLogits!, count: vocabSize)
        var pos = clipPrompt.count
        while nextTid != meta.eos_id && pos < CACHE_LEN {
            tokens.append(nextTid)
            idPtr[0] = Int32(nextTid)
            let rOff = pos * 128
            for d in 0..<128 {
                cosPtr[d] = Float16(ropeCos[rOff + d])
                sinPtr[d] = Float16(ropeSin[rOff + d])
            }
            for k in 0..<CACHE_LEN { sabPtr[k] = k < pos ? Float16(0.0) : Float16(-1e4) }
            sabPtr[MAX_DEC - 1] = Float16(0.0)

            let decOut = try decModel.prediction(from: decIn)
            steps += 1
            lastLogits = decOut.featureValue(for: "logits")!.multiArrayValue!
            copyKV(src: decOut.featureValue(for: "new_k")!.multiArrayValue!, dstPtr: skPtr, pos: pos)
            copyKV(src: decOut.featureValue(for: "new_v")!.multiArrayValue!, dstPtr: svPtr, pos: pos)
            nextTid = argmaxF16(lastLogits!, count: vocabSize)
            pos += 1
        }
        tokens.append(meta.eos_id)
        let decMs = nowMs() - tDec0
        let hyp = decodeTokens(tokens, vocab: vocab, specialSet: specialSet)
        return (encMs, decMs, steps, tokens, hyp)
    }

    // === MODE A: 1-HOUR SEQUENTIAL STREAMED BENCHMARK (1 window at a time, flat RAM) ===
    if isHourMode {
        if hourManifestPath.isEmpty {
            fputs("ERROR: --hour-mel requires --hour-manifest.\n", stderr)
            exit(1)
        }
        let hm = try JSONDecoder().decode(HourManifest.self, from: Data(contentsOf: URL(fileURLWithPath: hourManifestPath)))
        let endIdx = hourWinCountArg > 0 ? min(hm.windows.count, hourWinStart + hourWinCountArg) : hm.windows.count
        let slice = Array(hm.windows[hourWinStart..<endIdx])
        if slice.isEmpty {
            fputs("ERROR: No windows selected in --hour-manifest.\n", stderr)
            exit(1)
        }

        let baseHourPrompt = hm.prompt_ids.isEmpty ? meta.prompt_ids : hm.prompt_ids
        let hourPrompt = resolvePrompt(
            lang: langArg.isEmpty ? nil : langArg,
            basePrompt: baseHourPrompt,
            langTokenIds: langTokenIds
        )

        let winElems = T_MEL * 128
        let winBytesF16 = winElems * MemoryLayout<Float16>.size

        let fh = try FileHandle(forReadingFrom: URL(fileURLWithPath: hourMelPath))
        defer { try? fh.close() }

        func loadWindowF16IntoMelPtr(_ winIdx: Int) throws -> Double {
            let tIo0 = nowMs()
            try fh.seek(toOffset: UInt64(winIdx) * UInt64(winBytesF16))
            let data = try fh.read(upToCount: winBytesF16) ?? Data()
            precondition(data.count == winBytesF16, "Short read at window \(winIdx): \(data.count) vs \(winBytesF16)")
            data.withUnsafeBytes { raw in
                let f16Ptr = raw.bindMemory(to: Float16.self)
                for i in 0..<winElems {
                    melPtr[i] = Float(f16Ptr[i])
                }
            }
            return nowMs() - tIo0
        }

        if !noWarmup {
            _ = try loadWindowF16IntoMelPtr(slice[0].window_idx)
            _ = try runLoadedMel(validFrames: slice[0].valid_mel_frames, clipPrompt: hourPrompt)
            print("1-hour mode warmup complete.")
        }

        var encMsList: [Double] = []
        var decMsList: [Double] = []
        var stepMsList: [Double] = []
        var winMsList: [Double] = []
        var ioTotalMs = 0.0
        var encTotalMs = 0.0
        var decTotalMs = 0.0
        var totalSteps = 0
        var totalWords = 0
        var peakRss = rssLoad
        var rssWin0 = rssLoad
        var rssLast = rssLoad
        var rssCheckpoints: [String: Double] = [:]
        var samples: [HourSampleOut] = []

        let wall0 = nowMs()
        for (i, w) in slice.enumerated() {
            try autoreleasepool {
                let ioMs = try loadWindowF16IntoMelPtr(w.window_idx)
                let (eMs, dMs, steps, _, hyp) = try runLoadedMel(validFrames: w.valid_mel_frames, clipPrompt: hourPrompt)
                ioTotalMs += ioMs
                encTotalMs += eMs
                decTotalMs += dMs
                totalSteps += steps
                let words = hyp.split(whereSeparator: { $0.isWhitespace }).count
                totalWords += words
                encMsList.append(eMs)
                decMsList.append(dMs)
                stepMsList.append(dMs / Double(max(steps, 1)))
                winMsList.append(ioMs + eMs + dMs)

                let rssNow = currentRssMb()
                if i == 0 { rssWin0 = rssNow }
                rssLast = rssNow
                if rssNow > peakRss { peakRss = rssNow }
                if i == 0 || i == 45 || i == 90 || i == 135 || i == slice.count - 1 {
                    rssCheckpoints["win_\(w.window_idx)"] = (rssNow * 10).rounded() / 10
                    print(String(format: "[1H win %03d/%03d] io=%.1fms enc=%.1fms dec=%.1fms (%d steps) RSS=%.1fMiB | %@",
                                 w.window_idx, slice.count, ioMs, eMs, dMs, steps, rssNow, String(hyp.prefix(80))))
                }
                if i < 5 || i >= slice.count - 2 {
                    samples.append(HourSampleOut(
                        window_idx: w.window_idx,
                        active_audio_s: w.active_audio_s,
                        enc_ms: (eMs * 100).rounded() / 100,
                        dec_ms: (dMs * 100).rounded() / 100,
                        n_decode_steps: steps,
                        rss_mb: (rssNow * 10).rounded() / 10,
                        ref_text: w.ref_text,
                        hyp: hyp
                    ))
                }
            }
        }
        let wallS = (nowMs() - wall0) / 1000.0
        let totalAudioS = Double(slice.count) * hm.window_s
        let totalActiveS = slice.reduce(0.0) { $0 + $1.active_audio_s }
        let aggRtfx = totalAudioS / max(wallS, 1e-6)

        encMsList.sort()
        decMsList.sort()
        stepMsList.sort()
        winMsList.sort()

        let report = HourBenchReport(
            compute_units: cuNorm,
            enc_load_ms: (encLoadMs * 100).rounded() / 100,
            dec_load_ms: (decLoadMs * 100).rounded() / 100,
            n_windows: slice.count,
            total_audio_s: (totalAudioS * 100).rounded() / 100,
            total_active_speech_s: (totalActiveS * 100).rounded() / 100,
            wall_clock_s: (wallS * 1000).rounded() / 1000,
            agg_rtfx: (aggRtfx * 100).rounded() / 100,
            enc_total_s: (encTotalMs / 10.0).rounded() / 100.0,
            dec_total_s: (decTotalMs / 10.0).rounded() / 100.0,
            io_unpack_total_s: (ioTotalMs / 10.0).rounded() / 100.0,
            enc_med_ms: (encMsList[encMsList.count / 2] * 100).rounded() / 100,
            dec_med_ms: (decMsList[decMsList.count / 2] * 100).rounded() / 100,
            dec_step_med_ms: (stepMsList[stepMsList.count / 2] * 100).rounded() / 100,
            win_med_ms: (winMsList[winMsList.count / 2] * 100).rounded() / 100,
            total_decode_steps: totalSteps,
            total_words: totalWords,
            rss_after_load_mb: (rssLoad * 10).rounded() / 10,
            rss_win0_mb: (rssWin0 * 10).rounded() / 10,
            rss_last_mb: (rssLast * 10).rounded() / 10,
            peak_rss_mb: (peakRss * 10).rounded() / 10,
            rss_drift_mb: ((rssLast - rssWin0) * 10).rounded() / 10,
            rss_checkpoints: rssCheckpoints,
            sample_windows: samples
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(report).write(to: URL(fileURLWithPath: outPath))
        print(String(format: "1-HOUR DONE (%@): %.1fs audio in %.2fs wall (%.1fx RTFx), peak RSS=%.1f MiB (drift=%.1f MiB) -> %@",
                     cuNorm, totalAudioS, wallS, aggRtfx, peakRss, rssLast - rssWin0, outPath))
        return
    }

    // === MODE B: SINGLE CLIP OR MULTILINGUAL BATCH / PROFILING MODE ===
    var peakRss = rssLoad
    var outs: [ClipOut] = []

    func runMelFile(melPath: String, validFrames: Int, clipPrompt: [Int]) throws -> (Double, Double, Int, [Int], String) {
        let melVals = try loadFloat32Bin(melPath, count: T_MEL * 128)
        melVals.withUnsafeBufferPointer { buf in
            melPtr.update(from: buf.baseAddress!, count: melVals.count)
        }
        return try runLoadedMel(validFrames: validFrames, clipPrompt: clipPrompt)
    }

    if isSingleMode {
        let vf = Int(validFramesArg) ?? T_MEL
        let durS = Double(vf) * 0.01
        let langCode = inferPromptLanguage(prompt: defaultPrompt, vocab: vocab)
        if !noWarmup && repeatCount > 1 {
            _ = try runMelFile(melPath: singleMelPath, validFrames: vf, clipPrompt: defaultPrompt)
        }
        var encTimes: [Double] = []
        var decTimes: [Double] = []
        var lastSteps = 0
        var lastTokens: [Int] = []
        var lastHyp = ""
        for _ in 0..<repeatCount {
            let (eMs, dMs, steps, toks, hyp) = try autoreleasepool {
                try runMelFile(melPath: singleMelPath, validFrames: vf, clipPrompt: defaultPrompt)
            }
            encTimes.append(eMs)
            decTimes.append(dMs)
            lastSteps = steps
            lastTokens = toks
            lastHyp = hyp
        }
        encTimes.sort()
        decTimes.sort()
        let encMed = encTimes[encTimes.count / 2]
        let decMed = decTimes[decTimes.count / 2]
        let totalMs = encMed + decMed
        let rtfx = durS / max(totalMs / 1000.0, 1e-6)
        let rssNow = currentRssMb()
        if rssNow > peakRss { peakRss = rssNow }

        let r = ClipOut(
            idx: 0,
            id: URL(fileURLWithPath: singleMelPath).lastPathComponent,
            group: "single",
            source: "cli",
            lang: langCode,
            duration_s: durS,
            enc_ms: (encMed * 100).rounded() / 100,
            dec_ms: (decMed * 100).rounded() / 100,
            total_ms: (totalMs * 100).rounded() / 100,
            rtfx: (rtfx * 100).rounded() / 100,
            n_decode_steps: lastSteps,
            ms_per_step: ((decMed / Double(max(lastSteps, 1))) * 100).rounded() / 100,
            rss_mb: (rssNow * 10).rounded() / 10,
            repeat_count: repeatCount,
            token_ids: lastTokens,
            hyp: lastHyp
        )
        outs.append(r)
        print(String(format: "[00] %@ | enc=%.1fms dec=%.1fms (%d steps, %.2fms/step) total=%.1fms RTFx=%.1fx RSS=%.1fMiB | %@",
                     r.lang, r.enc_ms, r.dec_ms, r.n_decode_steps, r.ms_per_step, r.total_ms, r.rtfx, r.rss_mb, r.hyp))
    } else {
        let fm = FileManager.default
        let candidates = [
            "\(inputsDir)/manifest.json",
            "\(inputsDir)/clips_n48.json",
            "\(inputsDir)/pt_ref_results.json",
        ]
        guard let bundlePath = candidates.first(where: { fm.fileExists(atPath: $0) }) else {
            fputs("ERROR: Could not find manifest.json, clips_n48.json, or pt_ref_results.json in \(inputsDir).\n", stderr)
            exit(1)
        }
        let refBundle = try JSONDecoder().decode(RefBundle.self, from: Data(contentsOf: URL(fileURLWithPath: bundlePath)))

        var selectedClips = refBundle.results
        if !clipIdxStr.isEmpty {
            let wanted = Set(clipIdxStr.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })
            selectedClips = refBundle.results.filter { wanted.contains($0.idx) }
        }
        if selectedClips.isEmpty {
            fputs("ERROR: No clips selected for --clip-indices '\(clipIdxStr)'.\n", stderr)
            exit(1)
        }

        func clipPromptFor(_ c: ClipRef) -> [Int] {
            if let explicit = c.prompt_ids, !explicit.isEmpty {
                return explicit
            }
            if let clipLang = c.lang, !clipLang.isEmpty {
                return resolvePrompt(lang: clipLang, basePrompt: meta.prompt_ids, langTokenIds: langTokenIds)
            }
            return defaultPrompt
        }

        func runClipOnce(_ c: ClipRef) throws -> (Double, Double, Int, [Int], String) {
            let melPath = String(format: "%@/clip_%02d_mel.bin", inputsDir, c.idx)
            return try runMelFile(melPath: melPath, validFrames: c.valid_mel_frames, clipPrompt: clipPromptFor(c))
        }

        if !noWarmup {
            _ = try runClipOnce(selectedClips[0])
            print("Warmup complete.")
        }

        for c in selectedClips {
            var encTimes: [Double] = []
            var decTimes: [Double] = []
            var lastSteps = 0
            var lastTokens: [Int] = []
            var lastHyp = ""
            for _ in 0..<repeatCount {
                let (eMs, dMs, steps, toks, hyp) = try autoreleasepool {
                    try runClipOnce(c)
                }
                encTimes.append(eMs)
                decTimes.append(dMs)
                lastSteps = steps
                lastTokens = toks
                lastHyp = hyp
            }
            encTimes.sort()
            decTimes.sort()
            let encMed = encTimes[encTimes.count / 2]
            let decMed = decTimes[decTimes.count / 2]
            let totalMs = encMed + decMed
            let rtfx = c.duration_s / max(totalMs / 1000.0, 1e-6)
            let rssNow = currentRssMb()
            if rssNow > peakRss { peakRss = rssNow }

            let resolvedPrompt = clipPromptFor(c)
            let clipLang = c.lang ?? inferPromptLanguage(prompt: resolvedPrompt, vocab: vocab)

            let out = ClipOut(
                idx: c.idx,
                id: c.id,
                group: c.group,
                source: c.source,
                lang: clipLang,
                duration_s: c.duration_s,
                enc_ms: (encMed * 100).rounded() / 100,
                dec_ms: (decMed * 100).rounded() / 100,
                total_ms: (totalMs * 100).rounded() / 100,
                rtfx: (rtfx * 100).rounded() / 100,
                n_decode_steps: lastSteps,
                ms_per_step: ((decMed / Double(max(lastSteps, 1))) * 100).rounded() / 100,
                rss_mb: (rssNow * 10).rounded() / 10,
                repeat_count: repeatCount,
                token_ids: lastTokens,
                hyp: lastHyp
            )
            outs.append(out)
            print(String(format: "[%02d] %@/%@ | enc=%.1fms dec=%.1fms (%d steps, %.2fms/step) total=%.1fms RTFx=%.1fx RSS=%.1fMiB | %@",
                         out.idx, out.lang, out.group, out.enc_ms, out.dec_ms, out.n_decode_steps, out.ms_per_step, out.total_ms, out.rtfx, out.rss_mb, out.hyp))
        }
    }

    let report = BenchReport(
        compute_units: cuNorm,
        enc_load_ms: (encLoadMs * 100).rounded() / 100,
        dec_load_ms: (decLoadMs * 100).rounded() / 100,
        rss_after_load_mb: (rssLoad * 10).rounded() / 10,
        peak_rss_mb: (peakRss * 10).rounded() / 10,
        repeat_count: repeatCount,
        enc_plan: encPlan,
        dec_plan: decPlan,
        clips: outs
    )
    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    try enc.encode(report).write(to: URL(fileURLWithPath: outPath))
    print("Wrote \(outPath)")
}

try main()
