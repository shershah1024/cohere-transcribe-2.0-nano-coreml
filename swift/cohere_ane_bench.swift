import Foundation
import CoreML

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
    let filename: String
    let duration_s: Double
    let valid_mel_frames: Int
    let ref_text: String?
    let pt_hyp: String?
}

struct RefBundle: Codable {
    let results: [ClipRef]
}

struct ClipOut: Codable {
    let idx: Int
    let id: String
    let group: String
    let source: String
    let duration_s: Double
    let enc_ms: Double
    let dec_ms: Double
    let total_ms: Double
    let rtfx: Double
    let n_decode_steps: Int
    let ms_per_step: Double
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
    let enc_plan: PlanStats?
    let dec_plan: PlanStats?
    let clips: [ClipOut]
}

func printUsage() {
    let msg = """
    Cohere Transcribe 2.0-Nano Core ML / Apple Neural Engine Runner

    Usage (batch / benchmark mode):
      cohere_ane_bench --enc <encoder.mlmodelc> --dec <decoder_step.mlmodelc> --inputs <dir> [options]

    Usage (single clip mode):
      cohere_ane_bench --enc <encoder.mlmodelc> --dec <decoder_step.mlmodelc> --assets <dir> --mel <mel.bin> --valid-frames <N> [options]

    Required arguments:
      --enc <path>             Path to compiled encoder .mlmodelc bundle
      --dec <path>             Path to compiled decoder_step .mlmodelc bundle
      --inputs <dir>           Directory with manifest.json (or pt_ref_results.json), clip_XX_mel.bin,
                               and runtime assets (unless --assets is provided separately)
      --mel <path>             Single float32 mel binary [1, T_MEL, 128] (single clip mode)
      --valid-frames <N>       Number of valid (unpadded) mel frames for --mel (default: T_MEL)

    Optional arguments:
      --assets <dir>           Directory containing swift_meta.json, vocab_pieces.json,
                               dec_rope_cos.bin, and dec_rope_sin.bin (defaults to --inputs)
      --compute-units <unit>   ane | all | cpuAndGPU | cpuOnly (default: ane)
      --out <path>             Output JSON report path (default: bench_out.json)
      --check-plan             Inspect MLComputePlan ANE/GPU/CPU op placement (macOS 14.4+)
      --no-warmup              Skip the initial warmup pass in batch mode
      -h, --help               Show this help message and exit
    """
    print(msg)
}

func nowMs() -> Double {
    return Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000.0
}

func loadFloat32Bin(_ path: String, count: Int) throws -> [Float] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    precondition(data.count == count * MemoryLayout<Float>.size, "Size mismatch for \(path): \(data.count) vs \(count * 4)")
    return data.withUnsafeBytes { raw in
        Array(raw.bindMemory(to: Float.self))
    }
}

func makeArrayF32(_ shape: [NSNumber], _ vals: [Float]) throws -> MLMultiArray {
    let arr = try MLMultiArray(shape: shape, dataType: .float32)
    let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
    vals.withUnsafeBufferPointer { buf in
        ptr.initialize(from: buf.baseAddress!, count: vals.count)
    }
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

func decodeTokens(_ ids: [Int], vocab: [String], specialSet: Set<Int>) -> String {
    var out = ""
    for tid in ids {
        if specialSet.contains(tid) { continue }
        if tid >= 0 && tid < vocab.count {
            out += vocab[tid]
        }
    }
    return out.replacingOccurrences(of: "\u{2581}", with: " ").trimmingCharacters(in: .whitespacesAndNewlines)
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
    let cuStr = getArg("--compute-units", defaultVal: "ane")
    let outPath = getArg("--out", defaultVal: "bench_out.json")
    let checkPlan = args.contains("--check-plan")
    let noWarmup = args.contains("--no-warmup")

    let assetsDir = !assetsArg.isEmpty ? assetsArg : inputsDir
    let isSingleMode = !singleMelPath.isEmpty

    if encPath.isEmpty || decPath.isEmpty || assetsDir.isEmpty || (!isSingleMode && inputsDir.isEmpty) {
        fputs("ERROR: Missing required arguments.\n\n", stderr)
        printUsage()
        exit(1)
    }

    let cfg = MLModelConfiguration()
    switch cuStr {
    case "ane": cfg.computeUnits = .cpuAndNeuralEngine
    case "all": cfg.computeUnits = .all
    case "cpuAndGPU": cfg.computeUnits = .cpuAndGPU
    case "cpuOnly": cfg.computeUnits = .cpuOnly
    default:
        fputs("ERROR: Unknown --compute-units '\(cuStr)'. Expected ane | all | cpuAndGPU | cpuOnly.\n", stderr)
        exit(1)
    }

    let encURL = URL(fileURLWithPath: encPath)
    let decURL = URL(fileURLWithPath: decPath)

    let t0 = nowMs()
    let encModel = try MLModel(contentsOf: encURL, configuration: cfg)
    let encLoadMs = nowMs() - t0
    print(String(format: "Loaded encoder (%@) in %.1f ms", cuStr, encLoadMs))

    let t1 = nowMs()
    let decModel = try MLModel(contentsOf: decURL, configuration: cfg)
    let decLoadMs = nowMs() - t1
    print(String(format: "Loaded decoder (%@) in %.1f ms", cuStr, decLoadMs))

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

    let ropeCos = try loadFloat32Bin("\(assetsDir)/dec_rope_cos.bin", count: meta.MAX_DEC * 128)
    let ropeSin = try loadFloat32Bin("\(assetsDir)/dec_rope_sin.bin", count: meta.MAX_DEC * 128)

    let T_MEL = meta.T_MEL
    let T_ENC = meta.T_ENC
    let MAX_DEC = meta.MAX_DEC
    let CACHE_LEN = MAX_DEC - 1
    let vocabSize = vocab.count

    // Reusable decoder buffers
    let inputIdArr = try MLMultiArray(shape: [1, 1], dataType: .int32)
    let posCosArr = try makeArrayF16([1, 1, 1, 128])
    let posSinArr = try makeArrayF16([1, 1, 1, 128])
    let selfKCache = try makeArrayF16([4, 4, NSNumber(value: CACHE_LEN), 128])
    let selfVCache = try makeArrayF16([4, 4, NSNumber(value: CACHE_LEN), 128])
    let selfAttnBias = try makeArrayF16([1, 1, 1, NSNumber(value: MAX_DEC)])
    let crossAttnBiasF16 = try makeArrayF16([1, 1, 1, NSNumber(value: T_ENC)])

    func outLen(_ L: Int) -> Int { return (L + 1 + 1 - 3) / 2 + 1 }

    func runMel(melPath: String, clip: ClipRef) throws -> ClipOut {
        let melVals = try loadFloat32Bin(melPath, count: T_MEL * 128)
        let vf = min(clip.valid_mel_frames, T_MEL)
        let l1 = outLen(vf)
        let l2 = outLen(l1)
        let l3 = outLen(l2)

        var m0 = [Float](repeating: 0, count: T_MEL)
        for i in 0..<vf { m0[i] = 1.0 }
        var m1 = [Float](repeating: 0, count: T_MEL / 2)
        for i in 0..<l1 { m1[i] = 1.0 }
        var m2 = [Float](repeating: 0, count: T_MEL / 4)
        for i in 0..<l2 { m2[i] = 1.0 }
        var m3 = [Float](repeating: 0, count: T_ENC)
        for i in 0..<l3 { m3[i] = 1.0 }
        var encBias = [Float](repeating: -1e4, count: T_ENC)
        for i in 0..<l3 { encBias[i] = 0.0 }

        let encIn = try MLDictionaryFeatureProvider(dictionary: [
            "input_features": try makeArrayF32([1, NSNumber(value: T_MEL), 128], melVals),
            "mel_mask": try makeArrayF32([1, NSNumber(value: T_MEL)], m0),
            "sub_mask1": try makeArrayF32([1, NSNumber(value: T_MEL / 2)], m1),
            "sub_mask2": try makeArrayF32([1, NSNumber(value: T_MEL / 4)], m2),
            "enc_mask": try makeArrayF32([1, NSNumber(value: T_ENC)], m3),
            "enc_attn_bias": try makeArrayF32([1, 1, 1, NSNumber(value: T_ENC)], encBias),
        ])

        let tEnc0 = nowMs()
        let encOut = try encModel.prediction(from: encIn)
        let encMs = nowMs() - tEnc0

        let crossK = encOut.featureValue(for: "cross_k")!.multiArrayValue!
        let crossV = encOut.featureValue(for: "cross_v")!.multiArrayValue!

        // Prepare cross_attn_bias in f16
        let cabPtr = crossAttnBiasF16.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<T_ENC { cabPtr[i] = i < l3 ? Float16(0.0) : Float16(-1e4) }

        // Zero self KV cache
        let cacheCount = 4 * 4 * CACHE_LEN * 128
        let skPtr = selfKCache.dataPointer.assumingMemoryBound(to: Float16.self)
        let svPtr = selfVCache.dataPointer.assumingMemoryBound(to: Float16.self)
        memset(skPtr, 0, cacheCount * MemoryLayout<Float16>.size)
        memset(svPtr, 0, cacheCount * MemoryLayout<Float16>.size)

        let idPtr = inputIdArr.dataPointer.assumingMemoryBound(to: Int32.self)
        let cosPtr = posCosArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let sinPtr = posSinArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let sabPtr = selfAttnBias.dataPointer.assumingMemoryBound(to: Float16.self)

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

        var tokens = meta.prompt_ids
        var steps = 0
        var lastLogits: MLMultiArray? = nil

        let tDec0 = nowMs()
        // Prefill prompt tokens
        for (pos, tid) in meta.prompt_ids.enumerated() {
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
        var pos = meta.prompt_ids.count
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
        let totalMs = encMs + decMs
        let rtfx = clip.duration_s / (totalMs / 1000.0)
        let hyp = decodeTokens(tokens, vocab: vocab, specialSet: specialSet)
        return ClipOut(
            idx: clip.idx, id: clip.id, group: clip.group, source: clip.source,
            duration_s: clip.duration_s,
            enc_ms: (encMs * 100).rounded() / 100,
            dec_ms: (decMs * 100).rounded() / 100,
            total_ms: (totalMs * 100).rounded() / 100,
            rtfx: (rtfx * 100).rounded() / 100,
            n_decode_steps: steps,
            ms_per_step: ((decMs / Double(max(steps, 1))) * 100).rounded() / 100,
            token_ids: tokens,
            hyp: hyp
        )
    }

    var outs: [ClipOut] = []
    if isSingleMode {
        let vf = Int(validFramesArg) ?? T_MEL
        let durS = Double(vf) * 0.01
        let singleClip = ClipRef(
            idx: 0,
            id: URL(fileURLWithPath: singleMelPath).lastPathComponent,
            group: "single",
            source: "cli",
            filename: singleMelPath,
            duration_s: durS,
            valid_mel_frames: vf,
            ref_text: nil,
            pt_hyp: nil
        )
        let r = try runMel(melPath: singleMelPath, clip: singleClip)
        outs.append(r)
        print(String(format: "[00] enc=%.1fms dec=%.1fms (%d steps, %.2fms/step) total=%.1fms RTFx=%.1fx | %@",
                     r.enc_ms, r.dec_ms, r.n_decode_steps, r.ms_per_step, r.total_ms, r.rtfx, r.hyp))
    } else {
        let fm = FileManager.default
        let manifestCandidate = "\(inputsDir)/manifest.json"
        let ptRefCandidate = "\(inputsDir)/pt_ref_results.json"
        let bundlePath = fm.fileExists(atPath: manifestCandidate) ? manifestCandidate : ptRefCandidate
        let refBundle = try JSONDecoder().decode(RefBundle.self, from: Data(contentsOf: URL(fileURLWithPath: bundlePath)))

        if !noWarmup && !refBundle.results.isEmpty {
            let first = refBundle.results[0]
            let warmMel = String(format: "%@/clip_%02d_mel.bin", inputsDir, first.idx)
            _ = try runMel(melPath: warmMel, clip: first)
            print("Warmup complete.")
        }

        for c in refBundle.results {
            let melPath = String(format: "%@/clip_%02d_mel.bin", inputsDir, c.idx)
            let r = try runMel(melPath: melPath, clip: c)
            outs.append(r)
            print(String(format: "[%02d] %@ | enc=%.1fms dec=%.1fms (%d steps, %.2fms/step) total=%.1fms RTFx=%.1fx | %@",
                         r.idx, r.group, r.enc_ms, r.dec_ms, r.n_decode_steps, r.ms_per_step, r.total_ms, r.rtfx, r.hyp))
        }
    }

    let report = BenchReport(
        compute_units: cuStr,
        enc_load_ms: (encLoadMs * 100).rounded() / 100,
        dec_load_ms: (decLoadMs * 100).rounded() / 100,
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
