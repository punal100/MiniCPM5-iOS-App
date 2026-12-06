# MiniCPM5-iOS-App — Looped MiniCPM5-15B-A2.5B for iPhone 17 Pro Max (12 GB)

Native SwiftUI iOS application and automated A-Series Metal benchmark harness for **OpenBMB `MiniCPM5-15B-A2.5B`** running with our **Mandatory Looped Transformer (`L12..17`, `T=2`)**, **Lossless Set 1 BF16→F16 Coda Overlay (`+16 MiB`)**, **opt-in `think_budget=700`**, and **LCO NVMe Flash Slot-Bank Streaming** via a custom-built `llama.xcframework` (`ios-arm64`, `ARMv8.6+dotprod+i8mm+fp16`, Metal + BF16 shaders embedded).

## Key Features
- **Increased Memory Limit Entitlement (`com.apple.developer.kernel.increased-memory-limit`):** Unlocks full foreground RAM headroom on 12 GB iPhones (`iPhone 17 Pro Max` / A19 Pro) so the dense trunk, KV cache (`Q8_0`), and LCO expert slot bank stay resident without Jetsam kills.
- **Zero-Mutation Reversible Looped & Precision Stack:** Automatically discovers `MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf`, `*.loopbin`, and `ovl_set1_shexp20_27_bf16.f16ovl` in the app's `Documents/` folder (accessible via Files app / Finder / `xcrun devicectl device copy to`) and applies them via environment hooks before `llama_model_load_from_file()`.
- **Built-In Live Telemetry & Automated Benchmark Mode (`--auto-bench`):** Measures real `task_vm_info.phys_footprint`, `os_proc_available_memory()`, `ProcessInfo.thermalState`, model load latency, prompt prefill (`tok/s`), and autoregressive decode (`tok/s`), emitting structured `BENCH_RESULT_JSON` / `BENCH_SUMMARY_JSON` lines to stdout and `Documents/ios_bench_results.json`.

## Build & Deploy (macOS + Xcode 16+/26+)

1. **Build `llama.xcframework` from the patched `llama.cpp-omni` tree** (see [punal100/MiniCPM5-Jetson-Orin-Looped-512K/engines/patches](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K/tree/main/engines/patches); pre-trained `.loopbin`/`.f16ovl` artifacts at [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)):
   ```bash
   cmake -B build-ios-arm64 -G Ninja \
     -DCMAKE_SYSTEM_NAME=iOS \
     -DCMAKE_SYSTEM_PROCESSOR=arm64 \
     -DCMAKE_OSX_SYSROOT=iphoneos \
     -DCMAKE_OSX_ARCHITECTURES=arm64 \
     -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 \
     -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_SHARED_LIBS=OFF -DGGML_STATIC=ON \
     -DGGML_CPU_ARM_ARCH="armv8.6-a+dotprod+i8mm+fp16" \
     -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_METAL_USE_BF16=ON \
     -DGGML_BLAS=ON -DGGML_ACCELERATE=ON -DGGML_OPENMP=OFF \
     -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
     -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
   cmake --build build-ios-arm64 --target llama ggml ggml-base ggml-cpu ggml-metal ggml-blas -j
   ```
   Combine the `.a` archives with `libtool -static`, bundle headers + `module.modulemap` with `xcodebuild -create-xcframework`, and place `llama.xcframework` into `Frameworks/llama.xcframework`.

2. **Generate the Xcode project and build/sign with your own Apple Development Team ID:**
   ```bash
   xcodegen generate
   xcodebuild -project MiniCPM5Looped.xcodeproj -scheme MiniCPM5Looped \
     -configuration Release \
     -destination "generic/platform=iOS" \
     -allowProvisioningUpdates \
     CODE_SIGN_STYLE=Automatic \
     DEVELOPMENT_TEAM="<YOUR_TEAM_ID>" \
     PRODUCT_BUNDLE_IDENTIFIER="<YOUR_BUNDLE_ID>" \
     build
   ```

3. **Install onto USB-C connected iPhone and stage weights into `Documents/`:**
   ```bash
   xcrun devicectl device install app --device <DEVICE_ID> build/DerivedData/Build/Products/Release-iphoneos/MiniCPM5Looped.app
   xcrun devicectl device copy to --device <DEVICE_ID> \
     --domain-type appDataContainer --domain-identifier <YOUR_BUNDLE_ID> \
     MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf Documents/
   xcrun devicectl device copy to --device <DEVICE_ID> \
     --domain-type appDataContainer --domain-identifier <YOUR_BUNDLE_ID> \
     minicpm5_loop_12_18_t2_spsa_v1.loopbin Documents/
   xcrun devicectl device copy to --device <DEVICE_ID> \
     --domain-type appDataContainer --domain-identifier <YOUR_BUNDLE_ID> \
     ovl_set1_shexp20_27_bf16.f16ovl Documents/
   ```

4. **First-time Developer Profile Trust (Personal Team / Free Apple ID):**
   On iPhone: **Settings → General → VPN & Device Management → Developer App → Trust**.

5. **Run interactive UI or automated CLI benchmark:**
   ```bash
   xcrun devicectl device process launch --console --terminate-existing \
     --device <DEVICE_ID> <YOUR_BUNDLE_ID> --auto-bench --slot-bank 256 --decode-window 80 --think-budget 700
   ```
