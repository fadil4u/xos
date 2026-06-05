# 🐍 xos

Python-first, cross-platform runtime (+ iOS 📱) for native apps with built-in local AI, tensorized viewports, audio pipelines, graphics, and scientific compute kernels.

YouTube [@xlateai](https://youtube.com/@xlateai) • X/Twitter [@xlateai](https://x.com/xlateai) • Discord [xlateai](https://discord.gg/WvPaPG7DYh) • Docs [xlate.ai/docs](https://xlate.ai/docs)

## ℹ️ What xos Is

xos is an experimental application framework with a Rust core and Python bindings designed to feel familiar to NumPy/PyTorch users while staying native and cross-platform.

- Write apps in Python with `xpy` (`xos py`) or run native Rust app targets with `xrs` (`xos rs-app`)
- Build once for native desktop, iOS, Java/JNI hosts, and WASM/Web targets
- Use local AI model flows (Whisper + Llama CT2) from CLI, Python, and Rust
- Render directly to tensorized viewports (no JavaScript, HTML, or CSS stack)

## 🚧 Maturity & Release Status

- Current line: `v0.3.19-pre` releases
- Approximate maturity: **~30% toward v1.0**
- CI, packaging, and multi-target compile flows are active and improving
- APIs and behavior can still change between prereleases

## 🧠 AI Model Support (Local Inference)

Implemented today:

1. Whisper (CT2, including tiny/base/small flows)
2. Llama chat (CT2, including 1B/3B instruct variants)

In progress:

1. Expanded model backends and ergonomics
2. OCR and additional multimodal flows

Current model behavior:

1. Weights are downloaded/converted/cached on first use
2. Model paths are exposed through CLI + Python APIs
3. Equivalent functionality is available for Rust embeddings
4. WASM AI support exists in preview form and is still limited

## ✅ Progress Snapshot

- [x] Python runtime and scripting (`xpy` / `xos py`)
- [x] Multi-file Python app loading (`src/apps/<name>/`)
- [x] Headless app mode
- [x] Local chat + transcription model integrations
- [x] iOS build/deploy pipeline in repo tooling
- [x] WASM/Web compile + browser test workflows
- [ ] Platform parity and hardening across all drivers
- [ ] Expanded AI backends and model catalog
- [ ] Broader test depth and performance benchmarking
- [ ] Stabilization toward `v1.0`

## 📁 Code Examples

- Run Python examples: `xpy ./example-scripts/ball_lines.py`
- Explore more demos under `example-scripts/` and Python apps under `src/apps/`

## ⚡ Getting Started

### Prerequisites

- Rust toolchain: [rustup.rs](https://rustup.rs/)

Optional extras by target:

- Linux dependencies (build/audio stack):
  ```bash
  sudo apt-get update && sudo apt-get install -y pkg-config libasound2-dev
  ```
- WASM/Web:
  ```bash
  rustup target add wasm32-unknown-unknown
  cargo install wasm-pack
  ```
- iOS:
  - macOS
  - Xcode
  - iOS device with Developer Mode enabled

### Install

From repository root:

```bash
cargo build --release
cargo install --path src/crates/xos-cli --force
```

This installs `xos`, `xpy`, and `xrs` on your `PATH`.

## 🧰 Common Commands

```bash
xos --help
xos -v
xpy
xpy <file-path>
xos py <file-path>
xos app <python-app-name>
xrs <rust-app-subcommand>
xos rs-app <rust-app-subcommand>
xos compile
xos compile --java
xos compile --wasm
xos compile --ios
xos build
xos test
xos test --wasm
xos path
xos path --cli-exe
xos status
xos login
```

Command notes:

- `xpy <file>` is equivalent to `xos py <file>`
- `xrs <subcommand>` is equivalent to `xos rs-app <subcommand>`
- `xos app <name>` runs Python apps from `src/apps/<name>/<name>.py`
- `xos compile --java` builds the JNI host library (`xos-java`)
- `xos compile --wasm` writes the browser bundle under `target/wasm/main/`

## 📱 iOS Quick Start

1. Connect your device by USB and enable **Developer Mode**
2. In `src/crates/xos-ios`, generate/open the Xcode workspace and configure signing
3. Run an iOS target, for example: `xos rs-app ios_sensors --ios`

## 🔁 Rebuild + Troubleshooting

- After Rust changes, run `xos compile` (or `xos build`, alias)
- If CLI behavior looks stale, reinstall:
  ```bash
  cargo install --path src/crates/xos-cli --force
  ```
- Use `xos path` for repo root paths and `xos path --cli-exe` for the running CLI binary

## 🧪 Testing

- Native tests: `xos test`
- Browser/WASM tests: `xos test --wasm` (after a WASM compile flow)
- CI currently exercises Windows, macOS, Docker/Linux, and WASM lanes

## 📚 Documentation

- [https://xlate.ai/docs](https://xlate.ai/docs)

