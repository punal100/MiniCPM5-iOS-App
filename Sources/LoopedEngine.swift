import Foundation
import Darwin
import os
import llama

public struct MemoryTelemetry: Codable, Sendable {
    public let physFootprintMiB: Double
    public let availableHeadroomMiB: Double
    public let totalRAMGiB: Double
    public let thermalState: String
}

public struct GenerationStats: Codable, Sendable {
    public let promptID: String
    public let promptTokens: Int
    public let generatedTokens: Int
    public let prefillMs: Double
    public let decodeMs: Double
    public let prefillTokPerSec: Double
    public let decodeTokPerSec: Double
    public let peakFootprintMiB: Double
    public let availableHeadroomMiB: Double
    public let thermalState: String
    public let output: String
}

public struct LoopedConfig: Codable, Sendable {
    public var modelFilename: String = "MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"
    public var loopAdapterFilename: String = "minicpm5_loop_12_18_t2_spsa_v1.loopbin"
    public var overlayFilename: String = "ovl_set1_shexp20_27_bf16.f16ovl"
    public var slotBank: Int32 = 160
    public var useExpertPredictor: Bool = true
    public var forceMmap: Bool = false
    public var nCtx: UInt32 = 4096
    public var nBatch: UInt32 = 256
    public var thinkBudget: Int = 700
    public var decodeWindow: Int = 64
    public var enableLoop: Bool = true
    public var enableOverlay: Bool = true
    public init() {}
}

public enum LoopedEngineError: Error, LocalizedError {
    case missingModel(String)
    case modelLoadFailed(String)
    case contextInitFailed
    case decodeFailed(Int32)

    public var errorDescription: String? {
        switch self {
        case .missingModel(let p): return "Model file not found: \(p)"
        case .modelLoadFailed(let p): return "llama_model_load_from_file failed for \(p)"
        case .contextInitFailed: return "llama_init_from_model failed"
        case .decodeFailed(let rc): return "llama_decode failed with rc=\(rc)"
        }
    }
}

public func sampleMemoryTelemetry() -> MemoryTelemetry {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
        }
    }
    let footprintBytes: UInt64 = (kerr == KERN_SUCCESS) ? info.phys_footprint : 0
    let availBytes = UInt64(os_proc_available_memory())
    let totalBytes = ProcessInfo.processInfo.physicalMemory
    let thermal: String
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: thermal = "nominal"
    case .fair: thermal = "fair"
    case .serious: thermal = "serious"
    case .critical: thermal = "critical"
    @unknown default: thermal = "unknown"
    }
    return MemoryTelemetry(
        physFootprintMiB: Double(footprintBytes) / (1024.0 * 1024.0),
        availableHeadroomMiB: Double(availBytes) / (1024.0 * 1024.0),
        totalRAMGiB: Double(totalBytes) / (1024.0 * 1024.0 * 1024.0),
        thermalState: thermal
    )
}

public actor LoopedEngine {
    private var model: OpaquePointer?
    private var ctx: OpaquePointer?
    private var vocab: OpaquePointer?
    private var config: LoopedConfig
    public private(set) var loadTimeMs: Double = 0
    public private(set) var activeModelPath: String = ""
    public private(set) var activeLoopPath: String = ""
    public private(set) var activeOverlayPath: String = ""

    public init(config: LoopedConfig = LoopedConfig()) {
        self.config = config
    }

    deinit {
        if let c = ctx { llama_free(c) }
        if let m = model { llama_model_free(m) }
    }

    public static func documentsURL() -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    private func resolveFile(_ preferred: String, ext: String) -> URL? {
        let docs = Self.documentsURL()
        let exact = docs.appendingPathComponent(preferred)
        if FileManager.default.fileExists(atPath: exact.path) {
            return exact
        }
        if let items = try? FileManager.default.contentsOfDirectory(at: docs, includingPropertiesForKeys: nil) {
            if let match = items.first(where: { $0.pathExtension.lowercased() == ext.lowercased() }) {
                return match
            }
        }
        return nil
    }

    public func load(newConfig: LoopedConfig? = nil) throws -> (loadMs: Double, telemetry: MemoryTelemetry) {
        if let nc = newConfig { self.config = nc }
        unload()

        guard let modelURL = resolveFile(config.modelFilename, ext: "gguf") else {
            throw LoopedEngineError.missingModel(Self.documentsURL().appendingPathComponent(config.modelFilename).path)
        }
        activeModelPath = modelURL.path

        // Configure Looped Transformer + Set 1 BF16 overlay + Think Budget via env before model load
        unsetenv("LLAMA_MINICPM5_LOOP_ADAPTER")
        unsetenv("LLAMA_WSP_F16_OVERLAY")
        unsetenv("LLAMA_MINICPM5_THINK_BUDGET")

        if config.enableLoop, let loopURL = resolveFile(config.loopAdapterFilename, ext: "loopbin") {
            setenv("LLAMA_MINICPM5_LOOP_ADAPTER", loopURL.path, 1)
            setenv("LLAMA_MINICPM5_LOOP_HARD_EE_COS", "0.0", 1)
            setenv("LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY", "1", 1)
            activeLoopPath = loopURL.lastPathComponent
        } else {
            activeLoopPath = "none"
        }

        if config.enableOverlay, let ovlURL = resolveFile(config.overlayFilename, ext: "f16ovl") {
            setenv("LLAMA_WSP_F16_OVERLAY", ovlURL.path, 1)
            activeOverlayPath = ovlURL.lastPathComponent
        } else {
            activeOverlayPath = "none"
        }

        if config.thinkBudget > 0 {
            setenv("LLAMA_MINICPM5_THINK_BUDGET", "\(config.thinkBudget)", 1)
        }
        if config.decodeWindow > 0 {
            setenv("LLAMA_MOE_DECODE_WINDOW", "\(config.decodeWindow)", 1)
        }

        let t0 = DispatchTime.now().uptimeNanoseconds
        llama_backend_init()

        var mparams = llama_model_default_params()
        mparams.n_gpu_layers = 99
        mparams.moe_slot_bank = config.forceMmap ? 0 : config.slotBank
        mparams.moe_expert_predictor = config.forceMmap ? false : config.useExpertPredictor
        mparams.use_mmap = (mparams.moe_slot_bank == 0)
        mparams.use_direct_io = (mparams.moe_slot_bank > 0)

        guard let m = llama_model_load_from_file(modelURL.path, mparams) else {
            throw LoopedEngineError.modelLoadFailed(modelURL.path)
        }
        self.model = m
        self.vocab = llama_model_get_vocab(m)

        var cparams = llama_context_default_params()
        cparams.n_ctx = config.nCtx
        cparams.n_batch = config.nBatch
        cparams.n_ubatch = config.nBatch
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        cparams.type_k = GGML_TYPE_Q8_0
        cparams.type_v = GGML_TYPE_Q8_0
        cparams.offload_kqv = true
        let nThreads = max(2, min(6, ProcessInfo.processInfo.activeProcessorCount))
        cparams.n_threads = Int32(nThreads)
        cparams.n_threads_batch = Int32(nThreads)

        guard let c = llama_init_from_model(m, cparams) else {
            llama_model_free(m)
            self.model = nil
            throw LoopedEngineError.contextInitFailed
        }
        self.ctx = c
        let t1 = DispatchTime.now().uptimeNanoseconds
        self.loadTimeMs = Double(t1 - t0) / 1_000_000.0
        return (self.loadTimeMs, sampleMemoryTelemetry())
    }

    public func unload() {
        if let c = ctx { llama_free(c); ctx = nil }
        if let m = model { llama_model_free(m); model = nil }
        vocab = nil
    }

    private func tokenize(_ text: String, addSpecial: Bool = true) -> [llama_token] {
        guard let v = vocab else { return [] }
        let utf8Count = text.utf8.count
        let maxTokens = utf8Count + 16
        var tokens = [llama_token](repeating: 0, count: maxTokens)
        let n = text.withCString { cstr in
            llama_tokenize(v, cstr, Int32(utf8Count), &tokens, Int32(maxTokens), addSpecial, true)
        }
        if n < 0 {
            let needed = Int(-n) + 8
            tokens = [llama_token](repeating: 0, count: needed)
            let n2 = text.withCString { cstr in
                llama_tokenize(v, cstr, Int32(utf8Count), &tokens, Int32(needed), addSpecial, true)
            }
            return Array(tokens.prefix(max(0, Int(n2))))
        }
        return Array(tokens.prefix(Int(n)))
    }

    private func tokenToString(_ tok: llama_token) -> String {
        guard let v = vocab else { return "" }
        var buf = [CChar](repeating: 0, count: 128)
        let n = llama_token_to_piece(v, tok, &buf, Int32(buf.count), 0, true)
        if n < 0 {
            var big = [CChar](repeating: 0, count: Int(-n) + 16)
            let n2 = llama_token_to_piece(v, tok, &big, Int32(big.count), 0, true)
            if n2 > 0 {
                return String(decoding: big.prefix(Int(n2)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            return ""
        }
        if n == 0 { return "" }
        return String(decoding: buf.prefix(Int(n)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    public func generate(
        promptID: String,
        userPrompt: String,
        maxTokens: Int = 512,
        greedy: Bool = true,
        onToken: (@Sendable (String) -> Void)? = nil
    ) throws -> GenerationStats {
        guard let c = ctx, let v = vocab else {
            throw LoopedEngineError.contextInitFailed
        }
        if let mem = llama_get_memory(c) {
            llama_memory_clear(mem, true)
        }

        let formatted = "<|im_start|>user\n\(userPrompt)<|im_end|>\n<|im_start|>assistant\n"
        let promptTokens = tokenize(formatted, addSpecial: true)
        let nPrompt = promptTokens.count

        var batch = llama_batch_init(Int32(max(512, nPrompt + 16)), 0, 1)
        defer { llama_batch_free(batch) }

        let sparams = llama_sampler_chain_default_params()
        let smpl = llama_sampler_chain_init(sparams)
        defer { llama_sampler_free(smpl) }
        if greedy {
            llama_sampler_chain_add(smpl, llama_sampler_init_greedy())
        } else {
            llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.6))
            llama_sampler_chain_add(smpl, llama_sampler_init_dist(42))
        }

        // Prefill in n_batch chunks
        let tPrefillStart = DispatchTime.now().uptimeNanoseconds
        let chunkSize = Int(config.nBatch)
        var pos: Int32 = 0
        var idx = 0
        while idx < nPrompt {
            let end = min(idx + chunkSize, nPrompt)
            batch.n_tokens = 0
            for j in idx..<end {
                let bi = Int(batch.n_tokens)
                batch.token[bi] = promptTokens[j]
                batch.pos[bi] = pos
                batch.n_seq_id[bi] = 1
                batch.seq_id[bi]![0] = 0
                batch.logits[bi] = (j == nPrompt - 1) ? 1 : 0
                batch.n_tokens += 1
                pos += 1
            }
            let rc = llama_decode(c, batch)
            if rc != 0 { throw LoopedEngineError.decodeFailed(rc) }
            idx = end
        }
        let tPrefillEnd = DispatchTime.now().uptimeNanoseconds
        let prefillMs = Double(tPrefillEnd - tPrefillStart) / 1_000_000.0

        // Decode loop
        var output = ""
        var nGen = 0
        var peakFootprint = sampleMemoryTelemetry().physFootprintMiB
        let tDecodeStart = DispatchTime.now().uptimeNanoseconds

        while nGen < maxTokens {
            let newTok = llama_sampler_sample(smpl, c, -1)
            if llama_vocab_is_eog(v, newTok) {
                break
            }
            let piece = tokenToString(newTok)
            output += piece
            onToken?(piece)
            nGen += 1

            if nGen % 32 == 0 {
                let m = sampleMemoryTelemetry().physFootprintMiB
                if m > peakFootprint { peakFootprint = m }
            }

            batch.n_tokens = 0
            batch.token[0] = newTok
            batch.pos[0] = pos
            batch.n_seq_id[0] = 1
            batch.seq_id[0]![0] = 0
            batch.logits[0] = 1
            batch.n_tokens = 1
            pos += 1

            let rc = llama_decode(c, batch)
            if rc != 0 { throw LoopedEngineError.decodeFailed(rc) }
        }
        let tDecodeEnd = DispatchTime.now().uptimeNanoseconds
        let decodeMs = Double(tDecodeEnd - tDecodeStart) / 1_000_000.0
        let finalTel = sampleMemoryTelemetry()
        peakFootprint = max(peakFootprint, finalTel.physFootprintMiB)

        return GenerationStats(
            promptID: promptID,
            promptTokens: nPrompt,
            generatedTokens: nGen,
            prefillMs: prefillMs,
            decodeMs: decodeMs,
            prefillTokPerSec: prefillMs > 0 ? (Double(nPrompt) * 1000.0 / prefillMs) : 0,
            decodeTokPerSec: decodeMs > 0 ? (Double(nGen) * 1000.0 / decodeMs) : 0,
            peakFootprintMiB: peakFootprint,
            availableHeadroomMiB: finalTel.availableHeadroomMiB,
            thermalState: finalTel.thermalState,
            output: output
        )
    }
}
