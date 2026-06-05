# 🐍 xos

Cross-platform native runtime for Python and Rust apps with local AI, tensorized rendering, audio pipelines, and multi-target compilation (desktop, iOS, Java/JNI, WASM/Web).

YouTube [@xlateai](https://youtube.com/@xlateai) • X/Twitter [@xlateai](https://x.com/xlateai) • Discord [xlateai](https://discord.gg/WvPaPG7DYh) • Docs [xlate.ai/docs](https://xlate.ai/docs)

## 🎯 Vision

`xos` is building a serious alternative to JS-first app stacks: native performance, Python ergonomics, and one runtime surface across devices.

- No JavaScript, HTML, or CSS required for app rendering
- Rust engine core with Python-first developer experience
- Local-first AI integration directly in app/runtime workflows
- A single CLI for run, compile, test, and deploy flows

## 🧱 What Exists Today

- Python runtime with script mode (`xpy`, `xos py`) and app mode (`xos app`)
- Native Rust app targets (`xrs`, `xos rs-app`)
- Local AI model support:
  - Whisper (CT2)
  - Llama chat (CT2)
- Compile targets:
  - native desktop
  - iOS
  - Java/JNI (`xos-java`)
  - WASM/Web
- CI compiler lanes for Windows, macOS, Docker/Linux, and WASM

## 🚧 Release Status

- Current line: `v0.3.19-pre`
- Project maturity: roughly **30% toward v1.0**
- APIs are actively evolving between prereleases

## ⚡ Quick Start

### 1) Prerequisites

- Rust toolchain: [rustup.rs](https://rustup.rs/)

Optional by target:

- Linux build/audio deps:
  ```bash
  sudo apt-get update && sudo apt-get install -y pkg-config libasound2-dev
  ```
- WASM:
  ```bash
  rustup target add wasm32-unknown-unknown
  cargo install wasm-pack
  ```
- iOS: macOS + Xcode + iOS device with Developer Mode

### 2) Install CLI

```bash
cargo build --release
cargo install --path src/crates/xos-cli --force
```

Installs `xos`, `xpy`, and `xrs`.

### 3) Run Something

```bash
xpy ./example-scripts/ball_lines.py
```

## 🧰 Core Commands

```bash
xos -v
xpy <file.py>
xos app <python-app-name>
xrs <rust-app-subcommand>
xos compile
xos compile --wasm
xos compile --java
xos compile --ios
xos test
xos test --wasm
xos path
xos path --cli-exe
```

- `xpy <file>` == `xos py <file>`
- `xrs <subcommand>` == `xos rs-app <subcommand>`
- `xos compile --wasm` outputs bundle artifacts under `target/wasm/main/`

## 📱 iOS

1. Connect device by USB and enable Developer Mode
2. Configure signing in `src/crates/xos-ios`
3. Run: `xos rs-app ios_sensors --ios`

## 🧪 Testing

- Native: `xos test`
- Browser/WASM: `xos test --wasm`

## 📚 Docs

- [https://xlate.ai/docs](https://xlate.ai/docs)

