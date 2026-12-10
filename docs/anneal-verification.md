# Formal verification census and blockers (Anneal)

This document records the current coverage, verified units, and full-crate
blockers when running [Anneal](https://github.com/google/anneal)
(`cargo-anneal 0.2.0-alpha.17`, toolchain `463c29e117db`, scanner commit
`6707d34b5`) against `treewalker-gbdt 3.5.1`.

Anneal translates `rustc` Mid-level Intermediate Representation (MIR) under
`-Copt-level=0 -Cdebug-assertions=no -Coverflow-checks=no -Zmir-preserve-ub
-Zmir-opt-level=0` into Lean 4 data types (`Trusted.MirAst`) and checks
authored specifications and proofs against its operational semantics
(`Trusted.MirSemantics`), replaying the resulting kernel declarations through an
independent proof checker (`con-ron`) into a Receipt Schema v3 JSON artifact.

## 1. Whole-crate `anneal-corpus-scan` census

Running `anneal-corpus-scan-driver` across `treewalker-gbdt` (`anneal-crate-scan/v1`,
taxonomy `1.0.0`, `rustc 1.98.0-nightly f8a08b688`) yields:

| Configuration | Target triple | Scanned LOC | MIR functions | Handwritten | Macro-generated | `direct_admissible` (all) | `direct_admissible` (handwritten) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--lib --all-features` | `x86_64-unknown-linux-gnu` | 11,546 | 2,103 | 1,575 | 528 | **234 / 2,103 (11.1%)** | **99 / 1,575 (6.3%, 407 LOC)** |
| `--lib` (default) | `aarch64-apple-darwin` | 9,524 | 1,742 | 1,346 | 396 | **216 / 1,742 (12.4%)** | **95 / 1,346 (7.1%, 391 LOC)** |

### Reproduce the scan

With an Anneal repository clone built against its pinned `nightly-2026-05-31` sysroot:

```sh
ANNEAL_CORPUS_SCAN_OUT=/tmp/treewalker-anneal-scan \
ANNEAL_CORPUS_SCAN_CRATES=treewalker_gbdt \
ANNEAL_CORPUS_SCAN_STOP=1 \
ANNEAL_SYSROOT="$ANNEAL_SYSROOT" \
RUSTC="$ANNEAL_SYSROOT/bin/rustc" \
RUSTC_WRAPPER="$ANNEAL_DIR/tools/anneal-corpus-scan/target/release/anneal-corpus-scan-driver" \
  "$ANNEAL_SYSROOT/bin/cargo" check --lib --all-features \
  --target x86_64-unknown-linux-gnu \
  --config "build.rustflags=['--sysroot', '$ANNEAL_SYSROOT']"
```

### Representative functions already `direct_admissible`

Among the 99 handwritten `direct_admissible` functions on `x86_64-unknown-linux-gnu`:

- **Node pool layout and `unsafe` pointer addressing (`src/load/layout/mod.rs`)**:
  `load::layout::node_at` (`unsafe fn`), `node_link`, `node_index`,
  `takes_heavy`, `LayoutNode::fixed`, `LayoutNode::dummy`, and
  `load::layout::build::HeavySets::sets`.
- **Walk lane and register-spill scheduling (`src/rules/lanes.rs`, `src/predict/walk.rs`)**:
  `predict::walk::lanes_of` and its complete intra-crate call graph
  (`rules::lanes::{invariants, temporaries, spilled, one_instruction_advance, x86_issue_bound, lanes}`).
- **Scratch sizing and bit-span geometry (`src/predict/scratch.rs`, `src/predict/mask/rows.rs`)**:
  `Width::leaf_bytes` (with callees `Width::handles` and `Width::runtime`),
  `Width::of`, `tree_budget`, and `Span::first`.
- **Layout-file checksums and parser helpers (`src/layout_file/codec.rs`, `src/load/parse/`)**:
  `Checksum::word`, `Checksum::finish`, `Tabulation::hash`, `Packed::split`,
  `TempNode::leaf`, and `build_flags`.

## 2. Crate- and build-level blockers

Pointing `cargo anneal verify` directly at the unsplit crate hits five
whole-crate or build-integration gates:

1. **Workspace `[workspace.lints]` and Cargo manifest tables**:
   `cargo anneal verify --manifest-path Cargo.toml` fails closed in phase
   `cargo` because the `--manifest-path` shortcut rejects `[workspace.lints]`
   and `[profile.*]` tables (tracked upstream in
   [`google/anneal#967`](https://github.com/google/anneal/issues/967)).
2. **External normal and proc-macro dependencies (`crate_gate_external_deps_proc_macro`)**:
   `treewalker-gbdt` links `serde`, `simd-json`, `thiserror`, and (on Linux)
   `libc`. While `anneal-rustc-capture` recently added SHA-256-pinned `--extern`
   support for `--select` captures, transitive dependency resolution and
   cross-crate types/constants/calls remain open upstream
   ([`google/anneal#969`](https://github.com/google/anneal/issues/969),
   [`google/anneal#895`](https://github.com/google/anneal/issues/895)). Because
   `crate_gate_external_deps_proc_macro` is a unit-level gate in
   `anneal-corpus-scan`, it currently zeroes `transitive_admissible` across the
   full crate unless self-contained slices are extracted.
3. **`build.rs` target-feature `cfg(dispatch)` (`src/predict/isa.rs:123`)**:
   `build.rs` sets `cfg(dispatch)` when `x86_64` is compiled without static
   AVX-512 features, enforced by a compile-time `const _: () = assert!(...)` in
   `src/predict/isa.rs`. Explicit `request.json` captures of `isa.rs` must pass
   `"cfg": ["dispatch"]` when targeting baseline `x86_64-unknown-linux-gnu`.
4. **CTFE ambient location / intrinsics (`ctfe_ambient_location_and_intrinsics`)**:
   Triggered on `x86_64 --all-features` by compile-time assertions and external
   const helpers.
5. **Whole-crate declaration gates (`item_extern_ffi_and_non_rust_abi`, `item_statics_and_static_mut`, `item_unsafe_trait_or_impl`)**:
   - `src/layout_file/storage.rs` declares `unsafe extern "C" { fn mmap(...); fn munmap(...); }`,
     which lies outside the Rust Abstract Machine and must remain axiomatized or
     excluded via `--select`.
   - 27 `unsafe trait` / `unsafe impl` declarations (`Pod` in
     `src/layout_file/codec.rs`, `Words` in `src/predict/scratch.rs`, and
     `Send`/`Sync` impls on `Storage<T>` and `Mapping` in
     `src/layout_file/storage.rs`).

## 3. MIR construct blockers (line-deduplicated Pareto attribution)

Running `anneal_corpus_scan::pareto::compute_line_dedup_pareto` over the
`x86_64-unknown-linux-gnu --all-features` scan (`11,546` physical LOC,
`2,103` functions) attributes blocked code to the following MIR constructs:

| Construct ID | Blocked functions | Share of functions | Occurrence LOC | Equal-split credit (LOC) | Primary TreeWalker pattern |
| --- | ---: | ---: | ---: | ---: | --- |
| `crate_gate_external_deps_proc_macro` | unit-wide | — | 11,546 | 1,237.4 | `serde`, `simd-json`, `thiserror`, `libc` |
| `ctfe_ambient_location_and_intrinsics` | unit-wide | — | 11,546 | 1,237.4 | Const assertions / intrinsics under `--all-features` |
| `term_call_external_crate` | 1,106 | 52.6% | 10,411 | 880.0 | `std::io`, `std::fs`, `serde`, `simd_json` calls |
| `ty_struct_packed_simd_unsafecell_ref_fields_drop` | 824 | 39.2% | 9,932 | 785.1 | Borrowed-slice structs (`Pass<'_, M>`, `Rows<'_>`), `Drop` types, SIMD register structs |
| `ty_enum_with_payload_or_uninhabited_or_overaligned` | 687 | 32.7% | 9,033 | 685.3 | `Result<_, LoadError>`, `PredictError`, AST/config payload enums (in progress upstream: `google/anneal#966`) |
| `rvalue_aggregate_closure_coroutine_rawptr_union_enum` | 415 | 19.7% | 8,941 | 634.9 | Closure and enum/raw-pointer aggregate construction (`google/anneal#968`, `#982`) |
| `ty_closure_or_fnptr` | 1,013 | 48.2% | 7,978 | 527.3 | Iterator closures and `Isa` dispatch function pointers (`type List = unsafe fn(...)`) |
| `ty_param_const_generic` | 1,008 | 47.9% | 7,516 | 518.4 | Generic type/const parameters (`X: Isa`, `Wide<W, X>`, `const INLINE: bool`, `const T: usize`) |
| `ty_nested_refs_ptrs_mixed_body` | 718 | 34.1% | 7,527 | 501.7 | Bodies mixing `&[T]`/`&mut [T]` and `*const`/`*mut` (`as_ptr`, `from_raw_parts`; awaiting Profile v3 Tree Borrows, `google/anneal#981`) |
| `term_call_generic_callee` | 941 | 44.7% | 7,606 | 493.4 | Calls across generic trait methods (`Isa`, `Carrier`, `RunSink`, `Sides`, `Lefts`) |
| `term_unwind_and_cleanup_blocks` | 390 | 18.5% | 6,865 | 475.2 | Unwind cleanup blocks in fallible loader/parser code under `-Cpanic=unwind` |
| `term_call_track_caller` | 141 | 6.7% | 6,951 | 442.5 | Slice indexing and `Option`/`Result` `#[track_caller]` helpers |
| `proj_subslice_opaquecast_subtype_unwrap_binder` | 257 | 12.2% | 6,745 | 424.1 | Slice subslice patterns |
| `ty_floats` / `cast_float_numeric` | 68 / 37 | 3.2% / 1.8% | 4,527 / 3,920 | 284.3 / 230.8 | `f32`/`f64` thresholds, leaf values, and sigmoid/calibration math (`google/anneal#966`) |
| `core_ptr_ops_unmodeled` | 443 | 21.1% | — | — | Pointer/slice intrinsics outside the closed `CoreCallOp` set (e.g. `<[T]>::get_unchecked_mut`) |
| `term_call_intra_unsafe_fn_callee` | 355 | 16.9% | — | — | Intra-crate calls into `unsafe fn` helpers (recently admitted in `rustc-capture` via `google/anneal#950`; scanner taxonomy catch-up pending) |
| `std_simd_intrinsics_and_portable_simd` / `term_inline_asm` | 32 / 1 | 1.5% / <0.1% | — | — | `core::arch::x86_64` AVX2/AVX-512 intrinsics, `core::arch::aarch64` NEON intrinsics, and `asm!` in `predict::resolve::list_avx512::others` |
| `crate_gate_codegen_attrs` | 24 | 1.1% | — | — | `#[target_feature(enable = ...)]` dispatch shims in `predict::isa::{v3,v4}` and `predict::resolve` |

## 4. `unsafe fn` breakdown across `treewalker-gbdt`

On `x86_64-unknown-linux-gnu --all-features`, `treewalker-gbdt` contains **79**
`unsafe fn` definitions (`64` on default features):

| Subsystem | `unsafe fn` items | Status today | Remaining blockers for unit verification |
| --- | --- | --- | --- |
| `src/load/layout/mod.rs` (`node_at`) | 1 | **Admitted & verified** | None — machine-checked in Lean 4 (`UnitTheoremV2`, 0 `sorry`). |
| `src/exact/runs.rs` (`<[i128] as RunSink>::{add, sub}`) | 2 | Near-admissible | Blocked only on `<[T]>::get_unchecked_mut` (`CoreCallOp` models shared `get_unchecked`, not `get_unchecked_mut` yet). |
| `src/predict/mask/ops.rs` (`add_word_runs`) | 1 | Near-admissible | Concrete monomorphization of `S: RunSink` + intra-crate `unsafe fn` callee discharge. |
| `src/predict/precompute.rs` (`Lefts::set`, `Sides::left_unchecked`) | 4 | Blocked | `<[T]>::get_unchecked_mut`, const-generic `const T: usize`, and mixed ref/raw-ptr locals in `Rows<'_>`. |
| `src/exact/wide.rs` (`WideRuns::{add, sub}`, `WideLeaf::{add_to, sub_from}`, `add_in_turns`) | 5 | Blocked | Mixed `&mut` + raw-pointer bodies (`ty_nested_refs_ptrs_mixed_body`) and payload enum `WideLeaf`. |
| `src/predict/resolve.rs` (`Carrier::*`, `Slot::*`, `resolve`, `resolve_listed`, `list`, `list_scalar`, `list_avx512`) | ~40 (incl. `Wide<2..16, X>` impls) | Blocked | Generic `X: Isa` / `Wide<W, X>` monomorphizations, mixed ref/raw-pointer locals, AVX-512 intrinsics (`list_avx512`), and inline `asm!` (`list_avx512::others`). |
| `src/predict/mask/rows.rs` (`split`), `src/predict/passes.rs` (`Pass::run*`, `put`), `src/predict/walk.rs` (`step`, `walk`, `walk_at`) | 7 | Blocked | Borrowed-slice carrier structs, generic `Isa`/`Mask` parameters, and mixed ref/raw-pointer bodies. |
| `src/predict/isa.rs` (`v3::with*`, `v4::with*`) | 10 | Blocked | `#[target_feature(...)]` codegen attributes (`crate_gate_codegen_attrs`) and generic closures. |
| `src/layout_file/{mod.rs, storage.rs}` (`Forest::map_layout*`, `Mapping::new`) | 3 + test helpers | Out-of-scope FFI | Calls `libc::mmap` / `munmap` (`extern "C"` OS virtual-memory boundary). |

## 5. Upstream Anneal PRs and issues filed from this effort

- **PR [`google/anneal#985`](https://github.com/google/anneal/pull/985)**:
  Updates all eight workspace, tool, and experimental `Cargo.lock` files off
  yanked `serde` / `serde_core` / `serde_derive` `1.0.229` to `1.0.230` and
  refreshes `trusted/root-manifest.sha256`.
- **Issue [`google/anneal#986`](https://github.com/google/anneal/issues/986)**:
  `tools/anneal-mir-eval` rejects 52 Schema v5 `CoreCallOp` variants emitted by
  `anneal-rustc-capture` (including `ptr_byte_add` from `node_at` and
  `num_saturating_sub` from `rules::lanes::spilled`) during manifest
  deserialization instead of parsing them and failing closed with `Unsupported`
  only if stepped.
- **Issue [`google/anneal#987`](https://github.com/google/anneal/issues/987)**:
  `tools/anneal-mir-eval`'s Profile v1 stepper faults on compiler-emitted
  `Terminator::Assert` (`DivByZero` in `node_index`) that `Trusted.MirSemantics`
  admits.
- **Issue [`google/anneal#988`](https://github.com/google/anneal/issues/988)**:
  `aarch64-darwin` Nix `omnibus-archive` build failures (`-lz`/`-liconv` link
  inputs, host-default target in `unwind_cleanup_block_in_family_fails_closed`,
  and macOS `realpath(3)` trailing-slash behavior in `InputResolver`).
