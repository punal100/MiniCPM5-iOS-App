# MiniCPM5-iOS-App — Native SwiftUI App for 15B Looped MiniCPM5 on iPhone

[![iPhone Benchmarks](https://img.shields.io/badge/Benchmarks-iPhone%2017%20Pro%20Max-0A84FF)](https://github.com/punal100/MiniCPM5-iPhone17PM-12GB)
[![Hugging Face Hub (Apache-2.0)](https://img.shields.io/badge/Hugging%20Face-MiniCPM5--Looped--15B--A2.5B%20(Apache--2.0)-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)
[![Main Core Repo](https://img.shields.io/badge/Main%20Core%20Repo-MiniCPM5--Looped--512K-1D4ED8?logo=github)](https://github.com/punal100/MiniCPM5-Looped-512K)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Native SwiftUI iOS application and automated Apple Silicon Metal benchmark runner for **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active Mixture-of-Experts). Runs a **34-effective-layer Looped Transformer** (repeating layers 12–17 twice) using our reversible `5.46 MiB` Looped `v1.1` adapter, a `16 MiB` FP16 shared-expert precision overlay, and **on-device flash expert streaming** via a custom `llama.xcframework` (`ios-arm64`, Metal 4 with native BF16 & tensor ops).

- **Detailed iPhone 17 Pro Max Benchmarks (`41/42`, `0%` loops, `7.94–10.64 tok/s` in 4-bit):** [punal100/MiniCPM5-iPhone17PM-12GB](https://github.com/punal100/MiniCPM5-iPhone17PM-12GB)
- **Engine Patches, Full Zero-Overlap Benchmarks & Training Code:** [punal100/MiniCPM5-Looped-512K](https://github.com/punal100/MiniCPM5-Looped-512K)
- **Pre-trained Looped Adapters & Overlays (~24 MB total):** [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) *(100% Apache-2.0)*

---

## Verified On-Device Results (Physical iPhone 17 Pro Max, 12 GB)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_4k_fleet_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_4k_fleet_light.png">
    <img src="assets/blind_vault_rc1_4k_fleet_light.png" alt="Extended 4K Reasoning Scaling and Cross-Silicon Portability" width="100%">
  </picture>
</p>

| App Profile | 42-Task Suite | Unseen Code & Math | Decode Speed (Peak) | Peak Footprint | Thermal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4-Bit (`Q4_K_M`, 256-slot) + Looped `v1.1` (`5.46 MiB`) — Recommended** | **`41/42` (97.6%, `0%` loops)** | **`35/48` (`0%` loops)** · RL-only: **`39/48` / `69/100`** | **`7.94 tok/s`** (`10.64`) | `5,687 MiB` (`458 MiB` free) | `nominal → fair` |
| **3-Bit (`Q3_gud`, 256-slot) + Looped** | `37/42` (88.1%, `0%` loops) | `32/48` (66.7%) | **`8.54–9.97 tok/s`** (`12.15`) | **`3,808 MiB`** (`2.3 GiB` free) | `fair` |
| *2-Bit (`IQ2_M`, zero-disk speed tier)* | *`33/42` (78.6%)* | — | *`17.16 tok/s` (`25.77`)* | *`219 MiB` dirty* | *`nominal`* |

*Why `MiniCPM5-15B-A2.5B`? In official full-precision (BF16) benchmarks, its 15B / 2.5B-active base outperforms `Qwen3.5-9B` and `Gemma 4 12B` and rivals 2× larger models (`Qwen3.5/3.6 27B & 35B`, `Gemma 4 26B & 31B`, `Qwen4-35B-A3B`) that cannot fit inside an iPhone's `6.0 GiB` app memory limit. Our `5.46 MiB` Looped `v1.1` adapter lifts 4-bit performance by `2.90×` on Olympiad math and cuts SimpleQA hallucinations by `-29.0 pp` vs. stock 4-bit ([full multi-model tables](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)).*

---

## Key Features

- **Increased Memory Limit Entitlement (`com.apple.developer.kernel.increased-memory-limit`):** Unlocks `~6.0 GiB` per-app foreground RAM headroom on 12 GB iPhones so dense layers, 8-bit KV cache, and the 256-slot flash expert cache run with zero iOS OOM kills.
- **Zero-Mutation Reversible Sidecar Stack:** Loads unmodified base GGUF weights, `.loopbin` looped adapters (`v1.1` `5.46 MiB` or `421 KB` compact), and `.f16ovl` 16-bit shared-expert overlays from `Documents/`. Supports 4-bit (`Q4_K_M`), 3-bit (`Q3_gud`), and memory-mapped 2-bit (`IQ2_M`).
- **Built-In Telemetry & Automated Benchmark Runner (`--auto-bench`):** Records `phys_footprint`, `os_proc_available_memory()`, `ProcessInfo.thermalState`, load latency, prefill speed, and decode speed, saving structured JSON logs to `Documents/`.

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

2. **Generate the Xcode project and build/sign with your Apple Team ID:**
   ```bash
   xcodegen generate
   xcodebuild -project MiniCPM5Looped.xcodeproj -scheme MiniCPM5Looped \
     -configuration Release -destination "generic/platform=iOS" \
     -allowProvisioningUpdates CODE_SIGN_STYLE=Automatic \
     DEVELOPMENT_TEAM="<YOUR_TEAM_ID>" \
     PRODUCT_BUNDLE_IDENTIFIER="<YOUR_BUNDLE_ID>" build
   ```

3. **Install onto a USB-C connected iPhone and copy weights + `v1.1` sidecars into `Documents/`:**
   ```bash
   xcrun devicectl device install app --device <DEVICE_ID> build/DerivedData/Build/Products/Release-iphoneos/MiniCPM5Looped.app
   xcrun devicectl device copy to --device <DEVICE_ID> \
     --domain-type appDataContainer --domain-identifier <YOUR_BUNDLE_ID> \
     MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf Documents/
   xcrun devicectl device copy to --device <DEVICE_ID> \
     --domain-type appDataContainer --domain-identifier <YOUR_BUNDLE_ID> \
     minicpm5_loop_rc1_opsd_r16_s400.loopbin Documents/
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

---

## Licenses & Attribution

- **Repository, Commercial-Safe Adapters (minicpm5_loop_a2_c1_s0240.loopbin, spsa_v1.loopbin), & FP16 Overlay (ovl_set1_shexp20_27_bf16.f16ovl):** [Apache License 2.0](LICENSE) — available on the main hardware-agnostic hub [**punalmanalan/MiniCPM5-Looped-15B-A2.5B**](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) and core repo [**punal100/MiniCPM5-Looped-512K**](https://github.com/punal100/MiniCPM5-Looped-512K).
- **Base Model:** [OpenBMB MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Legacy Stage 3 Research Preview (1.1, CC-BY-NC-4.0 — Non-Commercial Research Only):** Benchmarks citing 1.1 (minicpm5_loop_rc1_opsd_r16_s400.loopbin), jetson_stageb_v1, or 
lvr_v1 refer to non-commercial research-only checkpoints archived at [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters). For commercial deployments, use the 100% Apache-2.0 Stage 4 stack from [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B).
