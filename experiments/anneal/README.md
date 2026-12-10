# Formal verification units (Anneal / Lean 4)

`experiments/anneal/` holds self-contained [Anneal](https://github.com/google/anneal)
(`cargo-anneal 0.2.0-alpha.17`, Lean `4.35.0`, `x86_64-unknown-linux-gnu`)
verification units extracted verbatim from `src/` and kept byte-for-byte
synchronized by `experiments/tests/test_anneal.py`.

## Verified units

### `node_at/` — `load::layout::node_at` (`src/load/layout/mod.rs`)

- **Source slice**: `node_at/lib.rs` is an unmodified 69-line substring of
  `src/load/layout/mod.rs` covering `LayoutNode` (`#[repr(C, align(16))]`,
  16 bytes), `NODE_BYTES`, `BYTE_LINKS`, `LINK_STRIDE`, `BOUND_BIAS`,
  `MAX_NODES`, `node_link`, `node_index`, `unsafe fn node_at`, and
  `takes_heavy`.
- **Specification (`node_at/Spec.lean`, `SpecsV2`)**:
  - **Caller safety precondition (`nodeAtSafety`)**: `nodes` is a
    provenance-bearing pointer into a live caller allocation `a` and `link` is
    an unsigned 32-bit byte offset satisfying
    `nodes.offset + link <= a.bytes.length`.
  - **Theorem (`UnitTheoremV2`, `node_at/Proof.lean`)**: proves both absence
    of modeled Undefined Behavior (`WellFormedV2`) and exact functional
    return behavior (`BehaviorV2` returning `nodes + link` with unchanged
    `callerMem`), with `0` `sorry` declarations, `0` spec warnings, and
    only `[propext]` in the kernel axiom closure (`4,370` declarations
    replayed through `con-ron`).

## Reproduce

On an `x86_64-unknown-linux-gnu` host after `cargo anneal setup`:

```sh
experiments/anneal/verify.sh
```

On containerized Linux environments without unprivileged user namespaces or
Landlock ABI >= 3, pass `--allow-unsandboxed-elaboration` (which marks the
emitted Receipt v3 as tainted by `unsandboxed_elaboration` while still running
full Lean elaboration and standalone kernel replay):

```sh
experiments/anneal/verify.sh --allow-unsandboxed-elaboration
```
