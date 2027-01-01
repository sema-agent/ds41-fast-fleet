# Third-Party Notices & Attributions

`sema-agent/ds41-fast-fleet` is an independent downstream fleet distribution maintained by **[Sema Agent](https://sema-agent.com)** under the [MIT License](LICENSE). It is **not** affiliated with or endorsed by the upstream `knapcio/ds41-fast` authors, DeepSeek, or NVIDIA.

## 1. Upstream Base Engine

- **`knapcio/ds41-fast`** (base tag `v0.20.4`, commit `2dc58b28b95ed6dd900ae706dc76ae9b6d1b7564`)
  - License: MIT License
  - Repository: <https://github.com/knapcio/ds41-fast>
  - See [CREDITS.md](CREDITS.md) and [UPSTREAM.md](UPSTREAM.md) for upstream contributors, lineage, and cherry-pick provenance.

## 2. Vendored C/Header Components (Inherited from Upstream)

- **`stb_image.h`** (`front/img/`) — Public Domain / MIT dual-licensed single-file image decoder (Sean Barrett).

## 3. Rust Crates (`router/`)

`router/` builds offline/reproducibly from its pinned `router/Cargo.lock` using permissive open-source crates from crates.io (MIT / Apache-2.0 / BSD / Zlib). Direct runtime dependencies declared in `router/Cargo.toml` are:

- `tokio`, `axum`, `httparse`, `http`, `http-body`, `http-body-util`, `bytes`, `serde`, `serde_json`, `futures-util`, `tokio-stream`, `libc`, `socket2`, `memchr`, `indexmap`.

Run `cargo metadata --manifest-path router/Cargo.toml --locked --format-version 1` to inspect the full resolved transitive dependency graph and SPDX license identifiers.

## 4. Model Weights & External Services (Not Distributed)

- **DeepSeek-V4.1-Flash-1214 model weights** are NOT included in this repository and remain subject to their upstream model license on Hugging Face.
- **External vision encoder servers** and **production RDP adapter weights** are NOT included in this repository.
