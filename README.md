# xos

Cross-platform runtime and tooling for Python and Rust apps with local AI, graphics, audio, tensors, and multi-target compile flows (desktop, iOS, Java/JNI, and WASM/Web).

YouTube [@xlateai](https://youtube.com/@xlateai) • X/Twitter [@xlateai](https://x.com/xlateai) • Discord [xlateai](https://discord.gg/WvPaPG7DYh) • Docs [xlate.ai/docs](https://xlate.ai/docs)

## Overview

xos provides:

- `xos`: main CLI for build/compile/run workflows.
- `xpy`: shortcut for running xos-reliant python files (`xos py`).
- `xrs`: shortcut for Rust app flows (`xos rs`).
- Local model support for Whisper and Llama.
- Compiler targets for Java/JNI and WASM/Web in addition to native builds.

## Status

- Python runtime and scripting
- Multi-file Python
- Headless mode
- iOS audio drivers
- Locally inferenced chat models
- Re-enabled WASM/Web support
- Tests + performance checks

## Getting Started

### Prerequisites

- Rust toolchain: [rustup.rs](https://rustup.rs/)

Optional platform extras:

- Linux audio:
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

From the repository root:

```bash
cargo build --release
cargo install --path src/crates/xos-cli --force
```

This installs `xos`, `xpy`, and `xrs` on your `PATH`.

## Common Commands

```bash
xos --help
xos -v
xpy <file-path>
xrs <app-name>
xos compile
xos compile --java
xos compile --wasm
xos build
xos path
xos path --exe
```

Notes:

- `xpy <file>` is the same as `xos py <file>`.
- `xrs <app-name>` is the same as `xos rs <app-name>`.
- `xos compile --java` builds the JNI host library (`xos-java`).
- `xos compile --wasm` writes browser output under `target/wasm/main/`.

## iOS Quick Start

1. Connect your device by USB and enable Developer Mode.
2. Open `ios/xos.xcworkspace` once and configure signing.
3. Run `xos rs <app-name> --ios`.

## Rebuild + Troubleshooting

- After Rust changes, run `xos compile` (or `xos build`).
- If CLI behavior looks stale, reinstall:
  ```bash
  cargo install --path src/crates/xos-cli --force
  ```
- Use `xos path` for repo root and `xos path --exe` for executable location.

## Documentation

Full docs, guides, and API references:

- [https://xlate.ai/docs](https://xlate.ai/docs)

