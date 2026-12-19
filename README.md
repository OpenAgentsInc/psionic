# Psionic

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**Psionic** — pure-Coax ML inference & training engine (Metal 4 / CUDA / Cloud TPU PJRT / CPU), Pylon compute-mesh protocols, local OpenAI-compatible serving (`psionic-qwen4-serve`, `psionic-inkling-serve`, `psionic-ergo-metal`), and the Psionic Book.

## Quick Start

```sh
# 1. Clone with the pinned Coax submodule
git clone --recursive https://github.com/OpenAgentsInc/psionic.git
cd psionic

# 2. Install the checked Coax compiler (fetches published build in seconds)
./coax/build.sh

# 3. Build the native macOS Apple Silicon Metal sidecars
psionic/platform/inkling-build.sh
psionic/platform/ergo-metal-build.sh

# 4. Run targeted verification suites & Psionic book checks
psionic/check.sh --only mesh
python3 psionic/tests/book.py
```

## Repository Layout

- `psionic/` — Core tensor/autodiff/training/post-training/inference/serving/mesh/robotics Coax libraries (`lib/`), GPU kernels (`kernels/`), native Metal/CUDA/TPU/CPU platform shims & build scripts (`platform/`), examples (`examples/`), tests (`tests/`), fixtures (`fixtures/`), and architecture & [post-training docs](psionic/docs/post-training/README.md) (`docs/`).
- `books/psionic/` — *The Psionic Book* (chapters, registry, capability claims ledger, and examples).
- `proto/` — Psionic protobuf schemas and descriptors (`executor.pb`, `mesh-pool-inputs.pb`, `mesh-witness.pb`, `systemone.pb`).
- `assets/registry/collections/psionic-fixtures.lock.json` — Lockfile for externalized fixture blobs (`coax/web/tool.sh assets-sync --group psionic`).
- `vendor/coax` (exposed at `coax -> vendor/coax/coax` and `coax.toml`) — Git submodule pinning public [`OpenAgentsInc/coax`](https://github.com/OpenAgentsInc/coax).

## Consuming Psionic

- **Compiled binary releases (Desktop / runtime sidecar):** Download `psionic-sidecar-<version>-<platform>.tar.gz` and verify against `SHA256SUMS.txt` from [GitHub Releases](https://github.com/OpenAgentsInc/psionic/releases).
- **Coax source submodule:** Add `OpenAgentsInc/psionic` at `vendor/psionic` and declare `psionic = "vendor/psionic/psionic/lib"` in `coax.toml`.

## History & Provenance

- The legacy Rust era is archived intact at tag [`archive/rust-2026-10-10`](https://github.com/OpenAgentsInc/psionic/tree/archive/rust-2026-10-10).
- Pure-Coax Psionic was extracted cleanly from `OpenAgentsInc/openagents@014da62ff9` on 2026-12-03.

## License

MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`) — see [LICENSE](LICENSE) and [psionic/NOTICE](psionic/NOTICE).
