import SwiftUI
import Foundation

@MainActor
final class AppViewModel: ObservableObject {
    @Published var statusText: String = "Idle — place Q4_K_M-LCO.gguf in Files / Documents"
    @Published var modelSummary: String = "Not loaded"
    @Published var telemetry: MemoryTelemetry = sampleMemoryTelemetry()
    @Published var userInput: String = "What is 17 * 23? Reply with just the number."
    @Published var streamedOutput: String = ""
    @Published var benchmarkResults: [GenerationStats] = []
    @Published var isBusy: Bool = false

    private let engine = LoopedEngine()
    var config = LoopedConfig()

    func loadModel() async {
        guard !isBusy else { return }
        isBusy = true
        statusText = "Loading MiniCPM5-15B-A2.5B Looped (LCO slot-bank=\(config.slotBank))..."
        do {
            let (ms, tel) = try await engine.load(newConfig: config)
            telemetry = tel
            let loopName = await engine.activeLoopPath
            let ovlName = await engine.activeOverlayPath
            modelSummary = String(
                format: "Loaded %.1fs | Loop: %@ | Ovl: %@ | Foot: %.0f MiB (Free: %.0f MiB)",
                ms / 1000.0, loopName, ovlName, tel.physFootprintMiB, tel.availableHeadroomMiB
            )
            statusText = "Ready (Metal A-Series Looped L12..17 T=2)"
            print("IOS_MODEL_LOADED load_ms=\(String(format: "%.1f", ms)) loop=\(loopName) ovl=\(ovlName) footprint_mib=\(String(format: "%.1f", tel.physFootprintMiB)) headroom_mib=\(String(format: "%.1f", tel.availableHeadroomMiB)) total_gib=\(String(format: "%.2f", tel.totalRAMGiB))")
            fflush(stdout)
        } catch {
            statusText = "Load failed: \(error.localizedDescription)"
            print("IOS_LOAD_ERROR \(error.localizedDescription)")
            fflush(stdout)
        }
        isBusy = false
    }

    func sendPrompt() async {
        guard !isBusy else { return }
        let prompt = userInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        isBusy = true
        streamedOutput = ""
        statusText = "Generating..."
        do {
            let stats = try await engine.generate(promptID: "interactive", userPrompt: prompt, maxTokens: 768, greedy: true) { piece in
                Task { @MainActor in
                    self.streamedOutput += piece
                }
            }
            telemetry = sampleMemoryTelemetry()
            statusText = String(format: "Done: %.2f tok/s decode | %.1f tok/s prefill | %d tok", stats.decodeTokPerSec, stats.prefillTokPerSec, stats.generatedTokens)
        } catch {
            statusText = "Error: \(error.localizedDescription)"
        }
        isBusy = false
    }

    struct ExternalPrompt: Codable {
        let id: String
        let prompt: String
        let max_tokens: Int?
    }

    func runAutoBenchmark(promptsFile: String? = nil, outputFile: String = "ios_bench_results.json", exitWhenDone: Bool = false) async {
        await loadModel()
        guard statusText.hasPrefix("Ready") else {
            print("IOS_BENCH_ABORTED reason=\(statusText)")
            fflush(stdout)
            if exitWhenDone { exit(2) }
            return
        }
        isBusy = true
        benchmarkResults = []

        var suite: [(id: String, prompt: String, maxTok: Int)] = [
            ("arith_smoke", "What is 17 * 23? Reply with just the number.", 256),
            ("math_reason", "A train travels 180 km in 2.5 hours, stops for 30 minutes, then travels 120 km in 2 hours. What is its average speed for the entire 5-hour trip in km/h? Give the final numeric answer.", 512),
            ("code_python", "Write a concise Python function `is_balanced(s: str) -> bool` that checks whether brackets `()[]{}` in `s` are balanced.", 512),
            ("hallu_abstain", "According to the 2024 Zephyria Maritime Accord signed in Port Valen, what is the maximum cargo tonnage permitted under Article 14? If you do not have verified knowledge of this document, say you do not know.", 384),
            ("sustained_256", "Explain step by step how a Mixture-of-Experts transformer routes tokens to experts and how a looped transformer refines hidden states across passes.", 256)
        ]

        if let pf = promptsFile {
            let pURL = LoopedEngine.documentsURL().appendingPathComponent(pf)
            if let data = try? Data(contentsOf: pURL),
               let loaded = try? JSONDecoder().decode([ExternalPrompt].self, from: data),
               !loaded.isEmpty {
                suite = loaded.map { ($0.id, $0.prompt, $0.max_tokens ?? 1024) }
                print("IOS_LOADED_PROMPTS file=\(pf) count=\(suite.count)")
                fflush(stdout)
            }
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]

        for item in suite {
            statusText = "Benchmarking \(item.id)..."
            streamedOutput = ""
            do {
                let stats = try await engine.generate(promptID: item.id, userPrompt: item.prompt, maxTokens: item.maxTok, greedy: true) { piece in
                    Task { @MainActor in
                        self.streamedOutput += piece
                    }
                }
                benchmarkResults.append(stats)
                telemetry = sampleMemoryTelemetry()
                if let data = try? encoder.encode(stats), let jsonStr = String(data: data, encoding: .utf8) {
                    print("BENCH_RESULT_JSON:\(jsonStr)")
                    fflush(stdout)
                }
            } catch {
                print("BENCH_TASK_ERROR id=\(item.id) err=\(error.localizedDescription)")
                fflush(stdout)
            }
        }

        let avgDecode = benchmarkResults.isEmpty ? 0.0 : benchmarkResults.map(\.decodeTokPerSec).reduce(0, +) / Double(benchmarkResults.count)
        let avgPrefill = benchmarkResults.isEmpty ? 0.0 : benchmarkResults.map(\.prefillTokPerSec).reduce(0, +) / Double(benchmarkResults.count)
        let maxFootprint = benchmarkResults.map(\.peakFootprintMiB).max() ?? telemetry.physFootprintMiB
        let minHeadroom = benchmarkResults.map(\.availableHeadroomMiB).min() ?? telemetry.availableHeadroomMiB

        struct Summary: Codable {
            let slotBank: Int32
            let thinkBudget: Int
            let loopAdapter: String
            let overlay: String
            let loadTimeMs: Double
            let avgPrefillTokPerSec: Double
            let avgDecodeTokPerSec: Double
            let peakFootprintMiB: Double
            let minHeadroomMiB: Double
            let totalRAMGiB: Double
            let finalThermalState: String
            let results: [GenerationStats]
        }

        let summary = Summary(
            slotBank: config.slotBank,
            thinkBudget: config.thinkBudget,
            loopAdapter: await engine.activeLoopPath,
            overlay: await engine.activeOverlayPath,
            loadTimeMs: await engine.loadTimeMs,
            avgPrefillTokPerSec: avgPrefill,
            avgDecodeTokPerSec: avgDecode,
            peakFootprintMiB: maxFootprint,
            minHeadroomMiB: minHeadroom,
            totalRAMGiB: telemetry.totalRAMGiB,
            finalThermalState: telemetry.thermalState,
            results: benchmarkResults
        )

        if let data = try? encoder.encode(summary) {
            let outURL = LoopedEngine.documentsURL().appendingPathComponent(outputFile)
            try? data.write(to: outURL)
            if let s = String(data: data, encoding: .utf8) {
                print("BENCH_SUMMARY_JSON:\(s)")
                fflush(stdout)
            }
        }

        statusText = String(format: "Benchmark complete: %.2f tok/s avg decode | Peak %.0f MiB", avgDecode, maxFootprint)
        isBusy = false
        if exitWhenDone {
            try? await Task.sleep(nanoseconds: 250_000_000)
            exit(0)
        }
    }
}

struct ContentView: View {
    @ObservedObject var vm: AppViewModel

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(vm.statusText)
                        .font(.headline)
                    Text(vm.modelSummary)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text(String(format: "RAM: %.0f MiB used | %.0f MiB free | %.1f GiB total | Thermal: %@",
                                vm.telemetry.physFootprintMiB,
                                vm.telemetry.availableHeadroomMiB,
                                vm.telemetry.totalRAMGiB,
                                vm.telemetry.thermalState))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 10))

                HStack {
                    Button("Load Model") {
                        Task { await vm.loadModel() }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(vm.isBusy)

                    Button("Run Benchmark") {
                        Task { await vm.runAutoBenchmark() }
                    }
                    .buttonStyle(.bordered)
                    .disabled(vm.isBusy)
                }

                ScrollView {
                    Text(vm.streamedOutput.isEmpty ? "Output will stream here..." : vm.streamedOutput)
                        .font(.system(.body, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                }
                .background(Color(.tertiarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 10))

                HStack {
                    TextField("Enter prompt...", text: $vm.userInput)
                        .textFieldStyle(.roundedBorder)
                    Button("Send") {
                        Task { await vm.sendPrompt() }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(vm.isBusy)
                }
            }
            .padding()
            .navigationTitle("MiniCPM5 Looped")
        }
    }
}
