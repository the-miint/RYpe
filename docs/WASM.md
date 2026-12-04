# WASM Support (wasm32-unknown-emscripten)

Rype's library crate compiles for `wasm32-unknown-emscripten`, enabling use in
WASM-based environments like DuckDB-WASM extensions.

## Prerequisites

1. **Emscripten SDK**: Install from <https://emscripten.org/docs/getting_started/downloads.html>
2. **Rust target**: `rustup target add wasm32-unknown-emscripten`

## Build

```bash
source /path/to/emsdk/emsdk_env.sh
cargo rustc --target wasm32-unknown-emscripten --no-default-features --features arrow-ffi \
  --lib --crate-type=staticlib --release
```

Static library output: `target/wasm32-unknown-emscripten/release/librype.a`

### Why `--no-default-features` and `--crate-type=staticlib`?

- **`--no-default-features`**: The default `fastx` feature enables the
  `needletail` dependency for FASTA/FASTQ parsing. Needletail's
  `crate-type = ["cdylib", "rlib"]` causes `emcc` to attempt standalone WASM
  module linking, which fails with `undefined symbol: main`. The C API and
  Arrow FFI do not need FASTX parsing — callers provide `avg_read_length`
  directly.

- **`--crate-type=staticlib`**: Rype's Cargo.toml includes `cdylib` in its
  crate-type list (for the native shared library). On emscripten, building a
  `cdylib` triggers the same standalone linker error. Overriding to `staticlib`
  produces a `.a` archive without invoking `emcc` as a linker.

## What Works

- **Classification**: All classification algorithms (merge-join, parallel row group, negative filtering)
- **Minimizer extraction**: Core k-mer and minimizer algorithms
- **Parquet index loading**: Read indices from Emscripten virtual filesystem
- **Arrow FFI**: C API works with 32-bit pointers (`size_t` = 32-bit on wasm32)
- **Batch size recommendation**: `rype_recommend_batch_size()` / `rype_calculate_batch_config()`

## Threading

Rayon degrades to single-threaded execution on wasm32. The classification code
has `num_threads <= 1` fallback paths (see `src/classify/merge_join.rs`) that
avoid thread pool overhead. Unless Emscripten pthreads are enabled, all
operations run single-threaded.

## Memory Detection

Platform-specific memory detection (cgroups, /proc/meminfo, sysctl) is not
available on wasm32. The library falls back to a capped default. Callers should
pass an explicit memory budget via `rype_recommend_batch_size()` or
`--max-memory` rather than relying on auto-detection.

## Filesystem

Standard POSIX I/O works via Emscripten's virtual filesystem (MEMFS, WORKERFS,
NODEFS). The `mmap`/`madvise` prefetch optimization is automatically disabled
on wasm32 — `advise_prefetch()` returns 0.

## Known Limitations

- **No CLI binary**: Only the library crate compiles. The binary (main.rs) depends on terminal/process features unavailable in WASM.
- **No FASTX parsing**: The `fastx` feature (needletail) is incompatible with emscripten due to needletail's cdylib crate-type. Use Parquet input or pass sequences via the C API.
- **Index creation**: Runs, but is practical only for small references: it is single-threaded and bounded by wasm32's 4 GB memory. Build real indices on a 64-bit host and load them in WASM.
- **Single-threaded**: Unless Emscripten pthreads are explicitly enabled.
- **Memory constants**: `FALLBACK_MEMORY_BYTES` (8 GB) and `MAX_CHUNK_BYTES` (4 GB) are stored as `u64` and capped to `usize::MAX` at runtime on wasm32.

## Verification

```bash
# Library compilation check (fast, no linking)
cargo check --target wasm32-unknown-emscripten --no-default-features --features arrow-ffi --lib

# Full staticlib build
source /path/to/emsdk/emsdk_env.sh
cargo rustc --target wasm32-unknown-emscripten --no-default-features --features arrow-ffi \
  --lib --crate-type=staticlib --release
```
