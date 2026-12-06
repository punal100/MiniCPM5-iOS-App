import SwiftUI

@main
struct MiniCPM5LoopedApp: App {
    @StateObject private var vm = AppViewModel()

    var body: some Scene {
        WindowGroup {
            ContentView(vm: vm)
                .task {
                    let args = CommandLine.arguments
                    if let idx = args.firstIndex(of: "--slot-bank"), idx + 1 < args.count, let v = Int32(args[idx + 1]) {
                        vm.config.slotBank = v
                    }
                    if let idx = args.firstIndex(of: "--think-budget"), idx + 1 < args.count, let v = Int(args[idx + 1]) {
                        vm.config.thinkBudget = v
                    }
                    if let idx = args.firstIndex(of: "--decode-window"), idx + 1 < args.count, let v = Int(args[idx + 1]) {
                        vm.config.decodeWindow = v
                    }
                    if let idx = args.firstIndex(of: "--loop-adapter"), idx + 1 < args.count {
                        vm.config.loopAdapterFilename = args[idx + 1]
                    }
                    if args.contains("--mmap") {
                        vm.config.forceMmap = true
                    }
                    if args.contains("--no-loop") {
                        vm.config.enableLoop = false
                    }
                    if args.contains("--no-overlay") {
                        vm.config.enableOverlay = false
                    }
                    var promptsFile: String? = nil
                    if let idx = args.firstIndex(of: "--prompts-json"), idx + 1 < args.count {
                        promptsFile = args[idx + 1]
                    }
                    var outFile = "ios_bench_results.json"
                    if let idx = args.firstIndex(of: "--out-json"), idx + 1 < args.count {
                        outFile = args[idx + 1]
                    }
                    if args.contains("--auto-bench") {
                        await vm.runAutoBenchmark(promptsFile: promptsFile, outputFile: outFile, exitWhenDone: args.contains("--exit-after-bench"))
                    }
                }
        }
    }
}
