# MiniCPM5-iOS-App — Native SwiftUI App for 15B Looped MiniCPM5 on iPhone

Native SwiftUI iOS application and automated Apple Silicon Metal benchmark runner for **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active Mixture-of-Experts). Runs a **34-effective-layer Looped Transformer** (repeating layers 12–17 twice), a **16 MB lossless 16-bit shared-expert precision overlay**, a **700-token reasoning budget**, and **on-device flash expert streaming** via a custom-built `llama.xcframework` (`ios-arm64`, Metal 4 with native BF16 & tensor ops).

> Verified iPhone 17 Pro Max benchmarks (41/42 at 7.86–10.64 tok/s in 4-bit; up to 25.77 tok/s in 2-bit): [punal100/MiniCPM5-iPhone17PM-12GB](https://github.com/punal100/MiniCPM5-iPhone17PM-12GB)  
> Engine Patches & Jetson Reference Stack: [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)  
> Pre-trained Looped Adapters & Overlays (`.loopbin`, `.f16ovl`): [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

---

## Key Features

- **Increased Memory Limit Entitlement (`com.apple.developer.kernel.increased-memory-limit`):** Unlocks full ~6.0 GiB per-app foreground RAM headroom on 12 GB iPhones (`iPhone 17 Pro Max`) so dense layers, 8-bit KV cache, and the flash expert slot bank run without iOS memory kills.
- **Zero-Mutation Reversible Model Stack:** Automatically loads base GGUF weights, `.loopbin` looped-transformer adapters, and `.f16ovl` selective 16-bit overlays from the app's `Documents/` folder without modifying the base weights on disk. Supports 4-bit (`Q4_K_M`), 3-bit (`Q3_gud`), and zero-cache memory-mapped 2-bit (`IQ2_M`) checkpoints.
- **Built-In Telemetry & Automated Benchmark Harness (`--auto-bench`):** Records real `phys_footprint`, `os_proc_available_memory()`, `ProcessInfo.thermalState`, load latency, prefill speed (`tok/s`), and decode speed (`tok/s`), saving structured JSON logs to `Documents/`.

---

## Build & Deploy (macOS + Xcode 16+)

1. **Build `llama.xcframework`** from our patched `llama.cpp-omni` sources ([engine patches](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K/tree/main/engines/patches)):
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
   Combine the `.a` archives with `libtool -static`, package headers + `module.modulemap` with `xcodebuild -create-xcframework`, and place `llama.xcframework` into `Frameworks/llama.xcframework`.

2. **Generate the Xcode project and build/sign with your own Apple Team ID:**
   ```bash
   xcodegen generate
   xcodebuild -project MiniCPM5Looped.xcodeproj -scheme MiniCPM5Looped \
     -configuration Release -destination "generic/platform=iOS" \
     -allowProvisioningUpdates CODE_SIGN_STYLE=Automatic \
     DEVELOPMENT_TEAM="<YOUR_TEAM_ID>" \
     PRODUCT_BUNDLE_IDENTIFIER="<YOUR_BUNDLE_ID>" build
   ```

3. **Install onto a USB-C connected iPhone and copy weights into `Documents/`:**
   ```bash
   xcrun devicectl device install app --device <DEVICE_ID> build/DerivedData/Build/Products/Release-iphoneos/MiniCPM5Looped.app
   xcrun devicectl device copy to --device <DEVICE_ID> \
     --domain-type appDataContainer --domain-identifier <YOUR_BUNDLE_ID> \
     MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf Documents/
   xcrun devicectl device copy to --device <DEVICE_ID> \
     --domain-type appDataContainer --domain-identifier <YOUR_BUNDLE_ID> \
     minicpm5_loop_12_18_t2_jetson_stageb_v1.loopbin Documents/
   xcrun devicectl device copy to --device <DEVICE_ID> \
     --domain-type appDataContainer --domain-identifier <YOUR_BUNDLE_ID> \
     ovl_set1_shexp20_27_bf16.f16ovl Documents/
   ```

4. **Trust the developer certificate (first launch only):**
   On iPhone: **Settings → General → VPN & Device Management → Developer App → Trust**.

5. **Run interactive chat or automated CLI benchmark:**
   ```bash
   xcrun devicectl device process launch --console --terminate-existing \
     --device <DEVICE_ID> <YOUR_BUNDLE_ID> \
     --auto-bench --slot-bank 256 --decode-window 80 --think-budget 700
   ```
