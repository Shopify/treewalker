# Changelog

## 3.5.2

3.5.2 fixes two bugs in the `research` ablation path and the benchmark PMU runner.
Production prediction (`Predictor`), layout files and outputs are unchanged.

### Research and benchmarks

- Under `research`, `Ablation::lanes = Some(k)` now keeps the prefetch rule's distance
  and rate (and respects `disable_restart_prefetch`) instead of clamping forced-lane
  walks to prefetch distance 1 and rate 1, and dispatches forced lanes across the
  compiled prefetch distances and rates.
- In `experiments/benchmarks`, `perf_event` counter setup now maps each generic
  `hardware` (`PERF_COUNT_HW_*`) and `software` (`PERF_COUNT_SW_*`) event code
  explicitly and rejects unknown kinds or codes with `InvalidInput`, sizes
  `Reading::values` from `COLUMNS.len()`, and maps Intel Sapphire Rapids (model `0x8F`)
  to the shared Intel PMU event table.

## 3.5.1

3.5.1 updates `Cargo.lock` (shipped in the packaged `.crate` archive) off yanked
`serde` / `serde_core` / `serde_derive` 1.0.229 to 1.0.230 (and `pin-project-lite`
0.2.17 to 0.2.19 in the workspace lockfile), and excludes `.DS_Store` from `include`.
Library code, layout files and outputs are unchanged.

## 3.5.0

3.5.0 adds incremental sub-range prediction within one group (`Predictor::group`),
profile-guided child ordering from serving inputs (`Forest::load_calibrated`), and
load-time dead-branch pruning from declared numeric feature bounds
(`Forest::load_pruned`). Existing calls and `v2` layout files are unchanged; pruned
forests write `v2+bounds` layout files and enforce their bounds at prediction time.

### Prediction

- `Predictor::group` (and `ResearchPredictor::group`) binds one row-major group and
  evaluates arbitrary row sub-ranges (`Group::predict_range`) while computing the
  group's constant feature bins and constant tree-prefix starts once. Because leaf
  values accumulate in exact fixed-point, any partition of a group produces bit-for-bit
  identical outputs to `Predictor::predict_group`. On an Intel Xeon Platinum 8581C
  (`ALL_CORE_MAX`, SMT off), reusing constant setup across a `0..1` probe followed by
  `1..64` trims miss overhead on `experiments/layout-file`'s 800-tree public numeric
  model from +13.0% to +10.5% (saving 2.1 to 2.5 µs per miss) and on its public
  categorical model from +18.1% to +16.9%.

### Loading and layout files

- `Forest::load_calibrated`, `from_bytes_calibrated` and `from_reader_calibrated` take
  `Calibration::new(&rows)`, a row-major sample of serving inputs, and place each
  visited split's more-frequented child immediately after its parent (breaking ties by
  training weights) while keeping every output bit-for-bit identical.
- `Forest::load_pruned`, `from_bytes_pruned` and `from_reader_pruned` take declared
  numeric `FeatureBound`s (and optional `Calibration`) to fold unreachable numeric
  branches and collapse bit-identical sibling leaves before ordering surviving splits.
  `Predictor` enforces `Forest::feature_bounds` on every input row in both debug and
  release builds. Under `layout-file`, pruned forests write a `v2+bounds` layout file
  that records and validates their `FeatureBound`s across `load_layout` and
  `map_layout`, while unpruned forests continue writing `v2` unchanged; `convert` gains
  `--calibration` and repeatable `--bound` flags and checks saved layouts against an
  unpruned, uncalibrated reference forest. On the 800-tree public categorical model
  with one varying feature bounded to `[1.5, +inf]`, `load_pruned` with calibration
  shrinks the node pool from 3.09 to 2.66 MiB and predicts groups of 64 rows on an
  Intel Xeon Platinum 8581C in 52.2 µs against 55.6 µs in the default build (1.07x;
  50.9 µs against 54.8 µs, 1.08x, with `-C target-cpu=native`).
- Under `research`, `Forest::fallthrough_counts` reports constant- and varying-split
  sequential fall-through counts on a row sample.

## 3.4.0

3.4.0 loads LightGBM text in less memory and time, loads a layout file in every
build of its schema version and target, and rejects LightGBM text that was cut
short, which 3.3.0 loaded as the trees before the cut. Outputs are unchanged.

LightGBM text from a file or from memory now loads with its Treelite binary's heap
peak or less: it is decoded a tree at a time, its nodes counted first, rather than
held whole. The saving is the text, so it grows with the text's size against the
loaded model's. On a public numeric model of 800 trees, the peak falls from 39.7 to
7.0 MiB, against 7.8 MiB for its binary; on a public model with high-cardinality
categorical features, whose layout build sets its peak, from 74.2 to 68.7 MiB, its
binary's. Both load in 76% to 77% of 3.3.0's time. `experiments/layout-file`
generates these models and measures their loads.

A layout file now loads in every build of its schema version and target, and no
longer stores the mask plan that its loader rebuilds. A file of another schema
version or target is `LoadError::LayoutMismatch`, with `layout-file`: the API's
only addition.

### Layout files

- A layout file loads in every build of its schema version and target, rather than
  only in the build that wrote it: the reader compares the header's schema version,
  architecture, pointer width, endianness and link stride. The crate version and
  the hash of the sources stay in the header, for messages. Layout files committed
  for x86-64 and AArch64, which the tests load on both, fail a change to the format
  that keeps its schema version.
- A file of another schema version or target is `LoadError::LayoutMismatch` rather
  than `LoadError::Layout`, so that a server can tell a file to rebuild from its
  source model from a corrupt one. Its message gives the file's header fields and
  the reader's. A file that does not start as a layout file stays
  `LoadError::Layout`.
- The format is at schema version 2, and 3.3.0's files are a mismatch. Its trailing
  checksum is version 1's, unchanged. A file no longer stores the mask plan of its
  varying predicates: the loader built one to check the stored one, and now keeps
  it. On the public categorical model, the file goes from 37.7 to 13.2 MiB;
  `load_layout`'s heap peak from 72.9 to 48.3 MiB and its peak resident memory from
  67.9 to 44.1 MiB; `map_layout`'s from 60.8 to 36.2 MiB and from 93.3 to 45.1 MiB;
  and both load in 7% less time.
- `experiments/layout-file` gains a `convert` example, which saves a model's layout
  file, checks its predictions against the model's and then puts it in place, as
  `docs/layout-file.md` describes for serving. `load_peak` also measures a layout
  file's load, owned or mapped.

### Prediction

- A model's categorical rank fields pack once its unpacked bins pass 16 KiB, on
  every machine; for larger bins the rule asked the loading machine's L1. A layout
  now follows from the model, its configuration and the target alone, so a model
  converts to the same layout file anywhere. Nothing changes on a machine with
  16 KiB of L1 a thread. On one with more, a model whose unpacked bins lie between
  16 KiB and that share, and which the rule left unpacked, now packs: on an Apple
  M4, generated models of that kind predicted groups of 64 rows up to 10% faster
  and single rows up to 9% slower.
- The guides say what a model's first predictor costs when its nodes exceed the
  caches, where the loading guide said a few milliseconds: for 6 million nodes,
  about 20 ms on an Apple M4 Pro and 50 to 75 ms on a Zen 5 EPYC with a 32 MiB L3.
  A server that forks its workers should create a predictor before it forks.

### Memory

- LightGBM text is read and decoded one tree at a time, rather than read whole
  first. From a file or from memory it is read twice, first to count the nodes, so
  that they are allocated once, where the loaded model keeps them; from another
  reader they are decoded in segments and copied into place, as a binary reader's
  are. `max_json_bytes` still bounds every byte of the text, the lines after the
  trees included.
- A small model's text takes its 64 KiB read buffer more from a file, about 90 KiB
  at its peak against 30 KiB, and the first 256 KiB node segment more from another
  reader.
- The mask plan of a model's varying categorical features keeps no spare capacity:
  the loaded public categorical model holds 38.2 MiB rather than 46.9.

### Load time

- The LightGBM text decoder parses each array in one pass rather than counting its
  entries first, and expands a categorical split's bitset words by their set bits
  rather than by testing all 32. Counting the nodes first adds up to 12% to the
  load's time on the measured models.

### Formats

- LightGBM text that ends before `end of trees`, which LightGBM writes after the
  last tree, is `LoadError::MalformedModel`. 3.3.0 loaded text cut short after a
  tree's required fields, or inside the last number of the last of them, as the
  trees before the cut.
- LightGBM text arrays are split on ASCII whitespace, as LightGBM writes them; other
  Unicode whitespace no longer separates their entries.
- A UTF-8 error in LightGBM text gives the invalid byte's offset in the input, and
  an error in a tree's lines names the tree.

## 3.3.0

3.3.0 loads and holds models with many categorical splits in much less memory, reads
native LightGBM text models, and, behind the experimental `layout-file` feature,
saves a forest's built layout so that it loads without being rebuilt. For a large
model with many categorical splits, the loaded model's heap is 66% lower than
3.2.2's, and the heap's peak while loading from a file or a reader is under half of
3.2.2's. Outputs are unchanged. The API only gains: `ModelFormat::LightGbmText`, and
with `layout-file`, `Forest::save_layout`, `Forest::load_layout`, on 64-bit Unix the
unsafe `Forest::map_layout`, and `LoadError::Layout`.

### Layout files

- Behind the `layout-file` feature, forests can save their built layout and load it
  with validation, either into owned arrays or, on 64-bit Unix, from an immutable
  file mapping whose large arrays share file-backed pages across processes.
  Files are production-only; research builds return `LoadError::Unsupported` and
  rebuild from source. A build ID covering `build.rs` and `src/`, in addition to
  crate/target fields, rejects layouts from different source inputs. Validation
  checks kernel safety, not prediction agreement, and takes O(R log R) work plus
  temporary heap beyond the stored arrays. Production API tests run in an
  independent crate, including corruptions with recomputed checksums.

### Memory

- The rank tables' exceptions keep their slots relative to their feature, separate
  from their words: entries take 6 bytes rather than 8, or 8 throughout when a
  feature has more than 65,536 slots.
- The rank tables' exceptions are counted, then written in place in a table of
  their exact size, so the build no longer holds every (code, chain, rank) triple
  and a sorted copy, and the loaded model keeps no spare capacity. The cap on the
  rank tables is checked before they grow.
- A categorical feature's heavy sets hold each distinct category list's codes once,
  shared by its sets with and without missing, listed and complemented, rather
  than every split side's list and every set's.
- The build frees its categorical scratch sooner: the heavy sets are trimmed, the
  split sides recomputed rather than stored, the distinct categories deduplicated
  as they grow, and the splits' words allocated for the pass that writes them.
- The decoders intern category lists by their hash and pool offset rather than by
  a copy of each list.
- Production frees the category lists once a model is loaded: it tests categorical
  splits through the rank tables only. Research and the tests keep them.
- A fixed-point plan's leaf values are packed as an odd significand and a shift
  and held in their leaf nodes rather than in a table beside them: a leaf takes
  its node's 16 bytes and nothing more. Its 128-bit value is rebuilt exactly where
  it is added. Wide plans keep their table.

### Prediction

- A categorical feature's rank slots are filled only when a row's or a group's code
  differs from the last one's, and a code with many exceptions is undone by copying
  the feature's default words back rather than one exception at a time. On
  generated requests for a large model with many categorical splits, whose
  categories favor its most frequent, a request takes about 8 to 12% less time on
  AVX-512 and 14 to 19% less on an Apple M4, from one candidate to 512.

### Load time

- Where a categorical feature's categories are dense enough, the build looks their
  codes up by table and collects the distinct categories in bits, rather than by
  binary search and a sort of every split's list.

### Formats

- Load native LightGBM text models directly with `.txt` paths or
  `ModelFormat::LightGbmText`, without exporting through Treelite. The reader
  matches Treelite 4.7.2's frontend, including its NaN-as-zero routing for None
  and Zero missing types, rather than LightGBM's zero-as-missing policy. Linear
  trees and objectives outside the supported identity/sigmoid subset are rejected.

## 3.2.2

3.2.2 closes a denial of service in the loader found by a security review: a model
file could choose its thresholds, or a JSON dump its node IDs, so that they collided
in the loader's hash tables, which hashed with fixed constants, and decoding took time
quadratic in their number within the `LoadOptions` caps, which the loading guide said
bound decoding work. The tables now hash with keys drawn at random for each load.
Outputs are unchanged, and so is the serving API; `rustc-hash` leaves the library's
dependencies. GitHub Actions checks a `v*` tag, runs the release tests and creates
the GitHub release with the crate attached (`.github/workflows/release.yml`); a
maintainer then publishes from the tag, so that what crates.io holds is a tagged,
tested commit.

### Fixes

- The split table (`Splits::intern`), which every split of a binary or JSON model
  passes through, hashes with simple tabulation hashing whose 26 KiB of words are
  drawn for each table from the standard library's random hash keys. Pătrașcu and
  Thorup prove linear probing with it takes constant expected time per operation on
  any set of keys. 3.2.1 hashed with two fixed multiplies, so thresholds could be
  chosen whose hashes shared their top 32 bits: 2^18 such splits in one tree took
  26 s to decode in a release build on an M-series core, 2^19 104 s, and the table
  is forest-wide, so a model under the default caps could take days. A hash with
  secret multipliers was measured and rejected: under linear probing it clusters
  natural thresholds, such as small integers, for some of its draws. Loading costs
  the hash: 3% more time on a tree of a million nodes over a thousand distinct
  splits, 5% over a hundred thousand, and 18% where every node is a distinct split.
- The JSON reader's node ID map, the interned category lists and the lists'
  renumbering use the standard library's `HashMap`, keyed at random for each map,
  instead of `FxHashMap`, whose hash of an integer is a public bijection: node IDs
  could be chosen that probed one group of the map, before any validation of the
  tree, so that a tree of 2^18 nodes with such IDs, a 46 MB dump, took 52 s to load.
  Only the node ID map was shown floodable; the other two change for the policy.
- `tests/limits.rs` loads a tree of 2^19 such thresholds from binary and one of 2^18
  such node IDs from JSON within 20 s each, the colliding keys from
  `tests/common/flood.rs`, which inverts 3.2.1's hashes; a unit test checks that
  2^16 of the thresholds leave no run of the split table longer than 512 slots.
  `docs/treelite-loading.md` says what the caps bound.

## 3.2.1

3.2.1 fixes what the review of 3.0's and 3.1's changes found that 3.2.0 does not: the
prefix rule values the runs that a deeper group leaves as the groups' emission does,
`WorkCounters::precompute_row_evals` counts categorical predicates as documented, with
`COUNTERS_VERSION` 7, and the Treelite docs say where GTIL computes in float32. The
serving API is unchanged, and so are outputs. The release also fixes what the crate
does not ship: tests that did not reach what they named, and the experiments' assembly
comparison, spill checks, 3.x counter read-outs, kernel-suite retiming, ablation no-op
reasons and source stamp. It adds tests of the step estimator and of the sigmoid's
2-ulp bound, and a debug check that the exact sums' unchecked adds take their layout's
leaves. GitHub Actions runs the fast checks, and the release tests in a generic x86-64
build at the CPU's level, x86-64-v3 and base; the local full checks run that build's
tests too, and clippy on riscv64 and at x86-64-v3. The benchmark crate's tests no
longer take in zip 6.0.0, which Dependabot flags, and 27 other crates leave the lock;
the library's own dependencies are unchanged.

### Fixes

- Research: `WorkCounters::precompute_row_evals` counts one evaluation per row for each
  categorical predicate of a varying feature, as its documentation defines it and as
  2.x counted. 3.0 to 3.2.0 counted a row's code once, plus the code's rank
  exceptions, whatever the predicates: two predicates on N unlisted rows counted N
  rather than 2N. `COUNTERS_VERSION` is 7, rather than 6, so that recorded counters
  say which count they hold; predictions are unchanged.
- `docs/treelite-loading.md` says that Treelite GTIL, given float32 input, adds a
  model's leaves in float32 and rounds the division, the base score's addition and
  the sigmoid to float32, so that its outputs can differ from TreeWalker's, which
  finalizes in float64, even where the sum is exact. 3.0 to 3.2.0's said the two
  could differ only through the sum, which holds for float64 input.

### Performance

- The prefix rule values each run of trees that a deeper group leaves on either side
  as a group of its own, and drops the runs that do not pay, as the groups' emission
  does, so that with tree ordering the groups it chooses save at least as many steps,
  by its cost model, as any fixed prefix depth. 3.0 to 3.2.0 valued the trees left at
  a node of the trie as one group, which emission then split into runs, dropping those
  that did not pay: of nine trees sharing their first split, five of which also share
  their second, at a heavy share of 0.8, they grouped the five, saving 5.3 lane steps
  a call, rather than all nine, saving 6.1. None of the 49 models of the crate's tests
  changes its groups, and outputs are unchanged.

## 3.2.0

In 3.2, a model whose categorical splits take hundreds of thousands of distinct heavy
sets on one feature loads at the default limits, which 3.0 and 3.1 failed to (3.1's
known gap), and trees of thousands of leaves share chunks, so that their passes fill
the lanes: against 3.1.0 on Genoa, over 1,190 serving cells, that takes 0.949 of the
time, geometric mean, and 0.826 on the depth-16 models. The serving API is unchanged;
a layout holds at most 2^27 slots rather than 2^30, and the research API's
`LoadAblation` gains `pack`. Two kinds of malformed model that panicked debug builds
fail with `LoadError::MalformedModel`, a binary model past `max_binary_bytes` fails
without reserving its nodes, and a predictor whose arena would pass its 32-bit offsets
panics rather than truncating them. Outputs are unchanged.

### Changes

- The chain cover of a categorical feature's distinct heavy sets keeps no inclusion
  graph. The graph took a bit per pair of a listed and a complemented set and
  8 bytes per inclusion, so it grew faster than the sets: a model whose splits take
  hundreds of thousands of distinct heavy sets failed to load at the default
  `LoadOptions::max_rank_table_bytes`, and with it raised loaded slowly (the known
  gap of 3.0 and 3.1). The cover matches each set, largest first, to the tightest
  free strict superset that the sets' lists name, then grows the matching by
  augmenting paths in phases with a look-ahead, as Pothen and Fan's matching does,
  with the steps of a model's searches bounded; past the bound it keeps the chains
  it has, and the model packs them. It takes the fewest chains on all 554
  categorical models of the benchmark grid and on the `categorical-scale` cell's
  model cut to 1 to 20 trees; the full model takes 325,899 chains, against the
  fewest, 190,335.
- A model's categorical chains pack their rank fields several to a 32-bit word when
  its covers ran out of steps or when the packing rule says so (`rules::pack`): when
  its unpacked bins would not fit one CPU's share of L1, or when the exceptions its
  fills save outweigh the shift its walks then take at every lane step. Both sides
  are issue-bound, so the rule weighs uops: a group's expected lane slots at
  `max_group_width`, from the training weights, times the shift's uops per step,
  against the exceptions a fill saves per code, counted at load and weighted by each
  code's exceptions, times the fill's uops per exception. A chain of m sets takes a
  field of the bit length of m, and a split on a packed field shifts its word to
  bring the field to the top; the walks shift only for a model that packs, which
  packs its varying categorical features too. The shifting walk with varying stops
  takes 8 lanes on Apple's AArch64 rather than 9, at which it spilled.
- Compatibility: a layout holds at most 2^27 slots, rather than 2^30: word 0 gives a
  packed field's shift 5 bits. A model that needs more (4 per feature with numeric
  splits, one per chain or word of packed fields) is a `LoadError::Limit`.
- Research: `LoadAblation` gains `pack`, `Some(true)` or `Some(false)` to pack the
  rank fields or not instead of the rule, which code that names every field of
  `LoadAblation` must add (`..LoadAblation::default()` takes the default);
  `LayoutStats` gains `chains` and `packed`, and `chain_slots` counts the rank
  fields' slots, a word each.

### Fixes

- A tree whose splits share children fails to load with `LoadError::MalformedModel`
  in every build. Shared children double the subtree sizes at each level, which wrap,
  and 3.1 added their positions without wrapping, so that debug builds panicked with
  an overflow before the check of the children's parents rejected the tree; a chain
  of 31 pairs of nodes did it.
- A binary model whose header declares an array length that takes the trees' offset
  to within 4 bytes of `u64::MAX` fails to load with `LoadError::MalformedModel` in
  every build. 3.1's debug builds panicked with an overflow in the guess of the node
  count, before the decoder read the length; 116 bytes did it.
- A binary model longer than `LoadOptions::max_binary_bytes` fails with
  `LoadError::Limit` without reserving its nodes. 3.1 guessed the node count of a
  model whose last tree began below the limit, and reserved 16 bytes a node before
  the decoder read past the limit: a model of a million nodes took 16 MiB under a
  4 KiB limit, and one at the 2^28-node bound would take 4 GiB. Models within the
  limit load as before.
- `Forest::predictor` panics, naming `max_group_width` and the bytes, when a chunk of
  trees needs more arena for its splits' masks than the 32-bit offsets that items
  carry into it reach: 2^32 units of 16 bytes, 64 GiB. 3.1 converted the offsets to
  32 bits without a check, so that where the allocator provided the arena, splits
  could write into other masks. Only a `max_group_width` past 2,048 can need that much: at
  2^20 rows, a complete tree of depth 20 on a varying feature takes 128 GiB.

### Performance

- A tree counts at most its group's width class's rows of leaves when trees are
  chunked, so that trees of more leaves than that can share chunks. The scratch
  budgeted an item for every leaf of a tree, while a walk, which drops sides without
  rows, holds in a tree at most one item or leaf entry per row of the group: a tree
  of thousands of leaves took a chunk alone, and its passes walked one or two items
  in eight lanes, with the restart prefetch off. The cap is 32 for groups of up to
  32 rows; arena slots, which runtime-width masks can take more of than the rows,
  keep their count, and the research ablation `disable_unsplit`, which keeps sides
  without rows, keeps chunks sized for every leaf. On Genoa (c3d-standard-90, SMT
  on), groups of 16 rows took 0.34 of their time per group on the
  `categorical-scale` cell's model, 600 LightGBM trees of 4,096 leaves on Expedia
  searches, with `max_rank_table_bytes` raised to load it, and 0.61 on Expedia's
  2,000-tree depth-16 LightGBM model. On the 1,190 serving cells of the factorial,
  validation and kernel manifests, timed against 3.1.0 in alternation on the same
  machine, the geometric mean is 0.949: 0.826 on the depth-16 models (Expedia's
  LightGBM cohorts of 4 rows 0.45 to 0.50), 0.970 at depth 8, and 0.998 at depths 2
  and 4, whose trees the cap cannot bind; 0.955 on the 86 batch cells. Trees of up
  to 32 leaves chunk as before. Outputs are unchanged.
- Models with a categorical feature of hundreds of thousands of distinct heavy sets
  load at the default limits, and their fills take fewer writes. On Genoa
  (c3d-standard-90), against the code before with the cap raised to 4 GiB, the
  `categorical-scale` cell's model, 600 LightGBM trees of 4,096 leaves on Expedia
  searches in groups of 16 whose `srch_destination_id` splits take 265,406 sets,
  loads in 1.1 s rather than 4.6, at a peak of 0.33 GB rather than 1.46 and with
  25 MB of rank tables against 31 MB, and takes 0.85 of the time per group at one
  group per call and in batch on one core, and 0.86 on 45 threads. Its cuts to 1 to
  20 trees, packed against unpacked, took 1.000 to 0.897 of the time per group at
  one group per call on Genoa and 1.029 to 0.899 in batch, the rule packing them
  from 2 trees, and 0.932 to 0.821 on an M4 Pro, every cut packed. Of the grid's 554
  categorical models the rule packs 4 on Genoa, which took 0.988 to 1.017 of their
  time unpacked, and 14 on the M4, 0.895 to 0.995. On the 1,190 serving cells of the
  factorial, validation and kernel manifests, timed against the code before in
  alternation on Genoa, the geometric mean is 0.999 at the default function
  alignment and 1.001 at 64 bytes; loads take 1.01 of the time for the models with
  categorical features and 0.99 for the rest. Outputs are unchanged.

## 3.1.0

In 3.1, default x86-64 builds run the kernel at the CPU's instruction-set level, and
predictions take less time than 3.0's on every machine measured: 0.894 to 0.921 of
3.0's time on five x86-64 families and 0.950 to 0.970 on two Arm ones, geometric means
over 90 cells, with the large panels at 0.72 to 0.83. The serving API is unchanged,
and the research API adds `ResearchPredictor::isa()` and `research::sigmoid`. Outputs
are the same at every level, and bit-identical to 3.0 except for models with a
sigmoid link, which now computes its own `e^-m` rather than calling the platform's
libm.

### Changes

- On x86-64, a build that enables AVX2 and FMA (`-C target-cpu=x86-64-v3` or a CPU that
  has them) compiles the kernel for its own features, as 3.0 did. Other x86-64 builds,
  the default `x86-64` among them, also compile it for x86-64-v3 and for x86-64-v4 with
  VPOPCNTDQ, BITALG and BF16 (Sapphire Rapids and Zen 4 on), and each predictor runs
  the highest the CPU has; `TREEWALKER_ISA=base`, `v3` or `v4` asks for a lower one.
  Outputs are the same at every level. The kernel uses no BF16 instruction: requiring
  it keeps Ice Lake, Tiger Lake and Rocket Lake at x86-64-v3, which ran faster than
  x86-64-v4 on Ice Lake.
- The sigmoid computes `1 / (1 + e^-m)` with the `e^t` of Arm's optimized routines,
  which glibc's `exp` is, in a loop that vectorizes, and gives the same bits on every
  platform; 3.0's last bits came from the platform's libm. Against 3.0 with Apple's
  libm, 99.92% of outputs are unchanged and the rest move by at most 4 ulp; both are
  within 2 ulp of the correctly rounded sigmoid for `|m| <= 40`.
- Compatibility: a model of more than 2^28 − 2 nodes in all (268,435,454) fails to
  load with `LoadError::Limit` on every target, where 3.0 loaded up to 2^32 − 2. On
  x86-64 the walks now step from node to node by byte offset into the node pool, so
  that a node's address takes no shift, and the offsets are 32-bit: a pool below
  4 GiB. AArch64 and the other targets keep node indices and take the same limit, so
  that a model loads, or fails to, alike everywhere. Only a model loaded with
  `LoadOptions` caps raised past their defaults can have that many nodes: a binary
  model takes at least 40 bytes per node.
- Debug builds check the predictor's contract that a group's constant features are
  equal in every row, on the features that constant splits read, and panic naming
  the feature and the row; a missing value equals a missing one. Release builds do
  not check it, as before.

### Fixes

- A `WalkerConfig` takes memory in proportion to the features it declares. 3.0 kept
  each role as a bitset up to its largest index, so a 120-byte configuration that
  declared feature 2,147,483,646 varying took about 768 MiB while it was built and
  256 MiB after.
- `WalkerConfig::from_json` and `from_file`, and their `_with` forms, return
  `LoadError::Limit` for a configuration nested deeper than
  `LoadOptions::max_json_nesting`, as they do for one past `max_config_bytes` and as
  the model loaders do for nesting. 3.0 returned `MalformedConfig`, with the limit's
  message inside its own.
- A model whose category lists take more than `u32::MAX` entries in all, or whose
  categorical features' codebooks do, fails to load with `LoadError::Limit`, as one
  past the other 32-bit index tables does. 3.0 converted the offsets past them to 32
  bits without a check, and so read the wrong lists. Only a model loaded with
  `LoadOptions` caps raised far past their defaults can have that many: the lists
  take at least 4 bytes of a binary model per entry.
- The JSON reader validates a node's statistics as the binary reader does: only the
  one it takes as the training weight, the data count if present, else the hessian
  sum, which must be finite and not negative, with the binary reader's error; `gain`
  is not read. 3.0 rejected a JSON model with any invalid `gain`, `sum_hess` or
  `data_count`, which the same model in binary loaded with.
- When the latency probe times L1 at 0 ns, as a clock too coarse to time it can, or
  `TREEWALKER_LATENCY_NS` gives latencies whose ratios overflow, the prefetch rule
  takes the assumed latency ratios. In 3.0 the infinite ratio overflowed the
  restart prefetch distance in `Forest::predictor`: a panic in builds with overflow
  checks, and no restart prefetch in others.
- A split whose children's training weights are finite but sum past `f64::MAX`
  gives its heavy child the share of their weight it has, which the research API's
  `Node::heavy` reports, rather than 0. The share guides layout choices only, so
  outputs are unchanged.
- Debug builds load a binary checkpoint whose node count, guessed from its trees'
  headers before decoding, is wrong, as release builds do, by copying the nodes.
  Only a crafted checkpoint can make the guess wrong and still decode; 3.0's debug
  builds panicked on it.

### Performance

Measured on seven Google Cloud machine types on 2026-10-23, one per CPU family
(Ubuntu 26.04, SMT off, rustc 1.97.1, fat LTO): serving time per row on 90 cells, the
four datasets' models (SUPPORT, FLCHAIN, credit and Expedia) as single rows, panels,
sessions, what-ifs and what-if grids. Each comparison timed its two builds in
alternation (A, B, B, A), 3 rounds, at the default function alignment and at 64
bytes. A value is the geometric mean over the cells of 3.1's time over the other
build's, at the default alignment / at 64 bytes. Native builds take
`-C target-cpu=native`. Default builds take the targets' default CPUs, `x86-64`, where
3.0 ran SSE2 code and 3.1 runs the CPU's level, and AArch64's `generic`. 2.x ran
natively, with its production defaults.

| Family | Machine type, CPU | Against 3.0, native | Against 3.0, default builds | Against 2.x, native |
|---|---|---:|---:|---:|
| Emerald Rapids | c4-standard-32, Xeon Platinum 8581C | 0.903 / 0.901 | 0.891 / 0.892 | 0.439 / 0.441 |
| Ice Lake | n2-standard-32, Xeon at 2.60 GHz | 0.904 / 0.894 | 0.886 / 0.885 | 0.497 / 0.500 |
| Milan | c2d-standard-32, EPYC 7B13 | 0.918 / 0.921 | 0.897 / 0.901 | 0.550 / 0.551 |
| Genoa | c3d-standard-30, EPYC 9B14 | 0.914 / 0.910 | 0.899 / 0.901 | 0.545 / 0.547 |
| Turin | c4d-standard-32, EPYC 9B45 | 0.896 / 0.919 | 0.906 / 0.914 | 0.475 / 0.481 |
| Axion | c4a-highmem-16, Neoverse V2 | 0.970 / 0.959 | 0.958 / 0.962 | 0.543 / 0.543 |
| Altra | t2a-standard-32, Neoverse N1 | 0.959 / 0.950 | 0.953 / 0.960 | 0.692 / 0.692 |

Against 3.0, 83 to 89 of the 90 cells were faster at both alignments on each x86-64
family natively, and 83 to 90 in default builds; on Axion and Altra, 34 to 45.
Against 2.x, every cell was faster at both on six families, and 86 on Altra.

Against 3.0 natively, by cell group, over both alignments:

| Family | Single rows (12) | Panels of 1-row groups (2) | 4 to 64 rows (46) | 104 to 1,008 rows (12) | What-ifs and grids (14) | Sessions (4) |
|---|---:|---:|---:|---:|---:|---:|
| Emerald Rapids | 0.927 | 0.966 | 0.940 | 0.719 | 0.913 | 0.941 |
| Ice Lake | 0.893 | 0.968 | 0.906 | 0.832 | 0.929 | 0.913 |
| Milan | 0.979 | 0.994 | 0.939 | 0.771 | 0.923 | 0.966 |
| Genoa | 0.950 | 0.978 | 0.936 | 0.750 | 0.933 | 0.958 |
| Turin | 0.934 | 0.959 | 0.930 | 0.757 | 0.935 | 0.956 |
| Axion | 0.982 | 0.989 | 1.000 | 0.804 | 0.976 | 1.004 |
| Altra | 0.980 | 0.990 | 0.988 | 0.799 | 0.960 | 0.979 |

The large panels, where the precompute took most of 3.0's time, gain the most: 0.72
to 0.83, and FLCHAIN's XGBoost panel of 1,008-row groups 0.54 to 0.66. On x86-64 the
single rows and the smaller panels, where the walks took the largest share of 3.0's
time, take 0.89 to 0.98 and 0.91 to 0.94. Most of that gain, and about half on Ice
Lake's smaller panels, is the walks' byte offsets and one-flag split test; on
AArch64, which keeps node indices, those groups stay within 2% of 3.0. Default builds
gain about as much against 3.0's default builds, whose x86-64 kernel had only SSE2.

A default build against a native one of 3.1: 1.007 / 1.006 on Emerald Rapids, 0.975 /
0.977 on Ice Lake, 1.020 / 1.023 on Milan, 1.020 / 1.022 on Genoa, 1.019 / 1.035 on
Turin, 1.009 / 1.006 on Axion and 0.990 / 0.992 on Altra. The default build runs V4
on Emerald Rapids, Genoa and Turin and V3 on Ice Lake, whose AVX-512 lacks BF16, and
on Milan.

### Known gaps

- Default builds on Milan, Genoa and Turin take 1.9 to 3.5% longer than native ones,
  single rows 4.3% on Genoa and 3.4% on Turin. The dispatched V3 and V4 code has the
  level's features but LLVM's generic tuning, which orders the same instructions and
  assigns their registers differently: tuned for `znver3` or `znver4`, the dispatched
  walk loops are instruction for instruction the native ones. Which property of the
  Zen cores the generic order costs on is not established; on Emerald Rapids the same
  V4 code is within 1% of native. The CPU a build tunes for is a setting of the whole
  build, which a library cannot choose for its own functions, so on AMD build with
  `-C target-cpu=native` for the best speed (see the README).
- Natively, 5 cells were slower than 3.0 at both alignments, all on Arm, by 0.3 to
  2.7%. On Axion: credit's 500-tree depth-8 LightGBM what-if grid of 4,096-row
  groups, 1.018 / 1.012, and SUPPORT's 500-tree depth-8 panels of 16-row groups with
  extra features declared varying, LightGBM's with 55% and 60% of splits on varying
  features, 1.009 / 1.005 and 1.014 / 1.008, and XGBoost's with 50%, 1.008 / 1.003.
  On Altra, FLCHAIN's 500-tree depth-8 XGBoost panel of 4-row groups, 1.027 / 1.013.
  Three of the Axion cells were slower at both in an earlier survey too, which
  measured these changes before the x86-64 walk change, with the same AArch64 kernel;
  no mechanism is established. In default builds 4 cells were slower than 3.0's at
  both, by 0.6 to 1.5%: those two LightGBM panels on Axion, a single-row cell on Genoa
  and a what-if on Altra.
- Against 2.x, one cell was slower at both alignments: Altra's Expedia LightGBM
  sessions of 1,000 trees of depth 16, 1.057 / 1.060.
- A model whose categorical splits take many distinct heavy sets, some 100,000 or
  more on one feature, can fail to load at the default limits: its chain cover's
  inclusion graph passes `LoadOptions::max_rank_table_bytes`. With the cap raised it
  loads slowly. 3.0 has the gap too: the chain cover (`src/load/layout/chains.rs`)
  and `max_rank_table_bytes` shipped in it. The graph keeps a bit per pair of a
  listed and a complemented set and 8 bytes per inclusion between sets of one kind,
  so it grows faster than the sets. The `categorical-scale` cell
  (`docs/categorical-scale.md`) reproduces it on public data: on Genoa
  (c3d-standard-90) its model, 600 LightGBM trees of 4,096 leaves on Expedia
  searches with 265,406 distinct sets on `srch_destination_id`, fails with
  `LoadError::Limit` in 1.3 s, and with the cap raised its 190,335 chains load in
  4.7 s at a peak of 1.5 GB.

## 3.0.0

3.0 replaces the prediction kernel. The new one walks several trees at once on
integer bins, resolves splits on varying features in separate passes, and sums every
model's leaves exactly. The serving API is unchanged except for the removal of
`Forest::exact_sums`, and the research API changes. Outputs are bit-identical to 2.0 for every model
that 2.0 summed exactly, and change only for models that 2.0 added in `f64` in tree
order.

### Migrating from 2.x

The loaders, `WalkerConfig`'s builder and readers, the three `Predictor` calls and
their panics, `Forest`'s `Send + Sync` and `Predictor`'s `Send` are unchanged.
`LoadOptions` loses its four optimization fields (`disable_tree_ordering`,
`disable_bitset_intern`, `prefix_depth`, `disable_predicate_dedup`): the library
makes those choices, and the research module's `LoadAblation` turns them off to
measure them. It gains the input caps instead, so a 2.x struct literal that set an
optimization field no longer compiles, and one that set none still does with
`..LoadOptions::default()`. `Forest::exact_sums()` is removed: every model sums
exactly, so it could only return true, and a 2.x call to it no longer compiles;
code that branched on it keeps its exact branch. Everything else that changed is
behind the `research` feature:

| 2.x | 3.0 |
|---|---|
| `forest.exact_sums()`, false for leaf exponents too far apart | removed: every model sums exactly |
| `Ablation::disable_exact_sums` | removed: every model sums exactly |
| `Ablation::disable_varying_precompute` | kept: each varying event scans its rows for its predicate's mask |
| `Ablation::disable_monotonic` | kept: those scans do not stop at the first row past a monotonic threshold |
| `Ablation::disable_unsplit` | kept: the sides of varying events that have no rows are passed on as items |
| `Ablation::disable_predicate_sweep` | kept |
| — | new `Ablation` fields: `lanes` (`Some(1..=12)`, for every walk), `disable_g1_constant`, `disable_width_dispatch`, `disable_restart_prefetch` |
| variant names built by the caller | `Ablation::tokens()`, `id()` (`all-on`, or the tokens joined by `+`), `from_id(id)` and `with(token)`; a token is a flag's name or `lanes=N` |
| `LoadOptions::{disable_tree_ordering, disable_bitset_intern, prefix_depth, disable_predicate_dedup}` | `LoadAblation`'s fields of the same names, with `prefix_depth: Option<usize>` (`None` for the rule's groups), passed to `Forest::load_ablated`, `from_bytes_ablated` or `from_reader_ablated` |
| `WorkCounters`, `COUNTERS_VERSION` 2: `constant_steps`, `varying_splits`, `unsplit_skips`, `recursive_calls`, `leaf_hits`, `leaf_adds`, `partition_row_evals`, `scan_row_evals`, `scan_compares`, `scan_missing_checks` | `COUNTERS_VERSION` 6: `groups`, `single_rows`, `bins_computed`, `scan_rows`, `scan_evals`, `prefix_steps`, `walk_steps`, `lane_slots`, `passes`, `varying_events`, `splits`, `empty_sides`, `leaf_events`, `runs_written`, `arena_slots`; `WorkCounters::fields()` lists every counter by name |
| `precompute_row_evals`, `precompute_sort_compares`, `precompute_sweep_compares`, `precompute_mask_writes` | the same meaning |
| — | `ResearchPredictor::take_phases()` returns the counted calls' time per phase as `Phases`: `bins`, `precompute`, `prefix`, `walk`, `resolve`, `leaf_pass`, `finish` |
| — | `Forest::layout_stats()` returns `LayoutStats`: the rules' choices on this machine (lanes per walk, chunk budget, prefetch distances, prefix groups) with their inputs (registers, cache sizes, probed latency, expected walk steps), the share of internal nodes on varying features, the bytes of the node pool, leaf table, categorical rank tables and varying categorical features' flip lists, the categorical chain slots and the heavy sets they cover, and the wide accumulator's slots |
| `predict_full_walk`, which added in `f64` in tree order | sums exactly, so production matches it bit for bit |
| `Node::varying_type()`, `Node::is_walkable()` | removed; `Node::is_constant()` remains, and flag bit 4 marks a varying split |
| `Node`: 16 bytes, `skip: i16` (-1 for a leaf), `varying_pred_id: u16`, `feature: u16`, `cat_n_words: u8` | 24 bytes, `skip: u32` (`u32::MAX` for a leaf), `varying_pred_id: u32` (`u32::MAX` for none), `feature: u32`, `heavy: u16` (the heavy child's share of the training weight); a categorical split with a category of 32 or more holds the offset of its category list instead of a bitset, and `cat_n_words` is gone |
| `Tree::bitset_start`, `Forest::bitset_bytes()` over the parsed bitsets | `Tree::category_start`; `bitset_bytes()` counts the parsed category lists |

`WorkCounters`, `Phases` and `LayoutStats` are `#[non_exhaustive]`.

### Limits

Representation limits are now what the types and memory allow, and the caps that
protect against hostile files are `LoadOptions` fields with the old values as
defaults (`max_binary_bytes` 4 GiB, `max_binary_array_bytes` 64 MiB,
`max_json_bytes` 64 MiB, `max_attributes_bytes` 16 MiB, `max_json_nesting` 64,
`max_config_bytes` 64 KiB, and `max_rank_table_bytes` 256 MiB for the
categorical rank tables built at load). `WalkerConfig::from_json_with` and
`from_file_with` read configurations within a `LoadOptions`' caps.

| Limit | 2.x | 3.0 |
|---|---:|---|
| Features | 64 | `i32::MAX`, Treelite's `num_feature`; feature roles are bitsets |
| Trees | 1,000,000 | the input; fewer than 2^32 − 1 nodes in all |
| Nodes in all | 32,000,000 | 2^32 − 2, the 32-bit node indices |
| Nodes per tree | 32,767 | the input and the total |
| Depth | 256 | the input; every pass over a tree is iterative |
| Category IDs | 8,159 | any `u32`: rank tables cover each feature's codebook of the categories its splits name |
| Category-list entries per binary tree | 16,777,216 | the `category_list` array; overlapping segments are rejected |
| Pooled bitset bytes | 256 MiB | none: no bitsets; the rank tables take `max_rank_table_bytes`, 256 MiB by default |
| Varying predicates | 65,535 | 2^29 − 1 |
| Prefix depth | 256 | any |

Every split is now one test, `rank <= k` on a slot: a categorical feature's splits
no longer read bitsets, inline or pooled, so the number and IDs of its categories
do not change how its splits are walked. A binary model whose category segments
overlap, which Treelite never writes, is rejected.

Before release, the 3.0 development branch named the cap `max_category_pool_bytes`,
for the pooled categorical bitsets; with the bitsets gone it is
`max_rank_table_bytes`, with the same default and role (code that set the old field
sets the new one), and `LayoutStats::category_bytes` is `rank_table_bytes`, beside
the new `chain_slots` and `chain_sets`. The bytes it bounds differ: a feature with
C categories and W chains takes 4 × (W + C + 3) bytes and 8 per exception (at most
one per listed category of each distinct heavy set), where its bitsets took a bit
per category for each pooled split, so a model near the old cap may land on
either side of the new one.

### The kernel

- At load, every split becomes `rank[slot] <= k`, and the nodes a 16-byte
  pre-oriented layout with the heavy child next. A slot is a chain of nested sets
  over a feature's values, a row's rank in it the first set that holds its value:
  a numeric feature's thresholds give four slots (missing sent left or right,
  plain or inverted), and a categorical feature's distinct heavy sets (missing and
  unknown categories being ordinary values) a minimum chain cover, by Hopcroft–Karp
  on their strict-inclusion graph, which an index of the sets by the categories
  they list builds. A category's rank differs from an unlisted one's only in the
  chains of sets that list it, so the rank tables hold an unlisted category's rank
  in each chain and each code's exceptions, and grow with the model's category
  lists rather than its categories times its chains; a fill restores the previous
  code's exceptions and writes the new one's. A group's constant features are
  binned once from its first row.
- The walk steps several trees at a time, each lane's state in registers, without
  data-dependent branches on constant splits. A leaf or a varying
  split ends a lane's item, and each step writes the lane's node at its item's
  position, so the walk keeps no event queue.
- A piece's varying predicates' masks come from a sweep of each feature's rows,
  sorted by value with 32-bit row indices (2.x: 16-bit), against its numeric
  thresholds in order; rows already in order take the sort one pass. Categorical
  predicates are rank tests on the feature's chains: each row's code is computed
  once per row and feature, every row starts in the mask of the first predicate at
  or past an unlisted category's rank, each of its code's exceptions moves it to its
  own (the masks each code flips are listed at load), and a running union turns
  those masks into every predicate's, instead of evaluating every predicate on each
  row's value.
- Resolve passes read the stops in item order, split each varying stop's rows with
  the precomputed mask of its heavy side (each predicate's mask is written with its
  complement), and a leaf pass adds each leaf to its runs of
  rows in two alternating difference arrays.
- A single row runs through the same walk, its varying splits stepped as
  constants, so it needs no masks and stops only at leaves. Its pass walks the
  trees' roots in place, and its leaf values are summed in a register from the walk's
  words. Leaf entries of a group's first pass carry all rows and are summed in
  registers too. Groups run at the
  narrowest mask width that holds them: 32 and 64 bits by value, 128 to 1,024 bits in an arena. 2.x
  chose one width per predictor from `max_group_width`. Groups wider than 1,024 rows
  run whole, on masks of a runtime width.
- Trees run in chunks whose working set fits one CPU's share of L2 at the group's
  mask width, so a predictor's scratch scales with a chunk, not the model. It is
  still allocated once per predictor, and calls never allocate.
- The kernel's constants come from the target, the machine and the forest, not
  from tuning (`src/rules/`): the lanes per walk, among the counts whose cursor
  advance is one instruction, are on AArch64 the most whose state fits the registers
  beside the loop's invariants and a step's temporaries, since a spilled lane
  lengthens its chain (9 for groups and 8 for single rows), and on x86-64 the fewest
  that fill the issue width over a step's chain with its node in L2, spilled values
  counted (8 and 8); the chunk budget is L2's share per
  CPU from `sysctl`, sysfs or CPUID; the restart prefetch distance covers the
  latency of the cache level holding the nodes, which a pointer chase measures once
  per process, or of the node pool itself, which a random walk over it measures once
  per model when it passes the last cache; and prefix groups and their depths maximize the walk steps saved net
  of the prefix work, from each split's training weights. Prefix groups are runs of
  consecutive trees, whose starts move with a vector add.
- Production keeps only the prediction layout; the parsed nodes stay with the
  `research` feature, for introspection and the full walk.
- NEON on AArch64, SSE2 on x86-64 (AVX2 when the build enables it), and plain words on
  other targets.

### Exact sums

Every model's leaves are added as exact fixed-point integers and rounded once, so a
row's `tree_sum` is the `f64` nearest to the true sum whatever the tree order,
layout, lanes, group width or platform. Leaves whose scaled sums fit in 126 bits add
as `i128`, as in 2.0. Leaves whose exponents span too wide a range, which 2.0 added
in `f64` in tree order, now add in a wide fixed-point accumulator of 29-bit digits
in 64-bit slots, which holds any finite `f64` leaves with any tree count. A leaf
adds three digits and carries nothing, so its cost does not depend on the span;
each row carries once when it is rounded. Those models' outputs change by their old
rounding error, and they predict 10–17% slower than ordinary models in groups of 16
rows and 11–16% slower for single rows, for spans of 137 to 1,968 bits (support, 500
trees, measured on the M4, 2026-10-10). A zero sum is +0.0. The base score, averaging and
the link function round as before.

### Measured gains

On an Apple M4 Pro (2026-10-08, rustc 1.97.1, `-C target-cpu=native`, fat LTO), total
time per group, median over rounds, against 2.x's kernel with `prefix_depth = 0`. 2.x's
default `prefix_depth = 2` is 0.4–2.5% faster than that on these cells.

| Cell | 2.x | 3.0 | Change |
|---|---:|---:|---:|
| SUPPORT LightGBM, 500 trees, depth 8, horizon 16 | 31,357 ns | 14,760 ns | −52.9% |
| Expedia LightGBM, 500 trees, depth 8 | 89,059 ns | 40,085 ns | −55.0% |
| Credit what-if, k = 4, G = 64 | 33,104 ns | 20,112 ns | −39.2% |
| FLCHAIN, 1,008-row groups | 149,397 ns | 108,492 ns | −27.4% |
| SUPPORT, single independent rows | 10,442 ns | 4,959 ns | −52.5% |
| Expedia, single independent rows | 10,223 ns | 4,586 ns | −55.1% |

Against 2.x's production defaults, the prototype of this kernel measured (same
machine, 2026-10-07 and 2026-10-08):
- Groups: −49.3% on SUPPORT, −38.8% on credit k4_G64, −53.3% on Expedia and −47.1%
  on FLCHAIN's 1,008-row groups.
- Single rows, 20,000 independent rows (a fixed-seed shuffle): −30.5% to −36.3% on
  the panels, −34.5% on credit and −43.9% to −46.2% on Expedia.
- Single rows in file order, where consecutive rows come from one subject and 2.x's
  branch predictor learns their paths: −3.8% to −9.4% on the panels, +6.9% on credit
  and −41.7% to −43.3% on Expedia.
- A predictor configured for groups and fed single rows costs about 2% over one with
  no varying features, against 21–43% in 2.x.

On Google Cloud's benchmark machines (Ubuntu 26.04, SMT off, rustc 1.97.1,
`-C target-cpu=native`), serving time against 2.x's production defaults on 90 cells:
the four datasets' models (SUPPORT, FLCHAIN, credit and Expedia) as single rows,
panels, sessions, what-ifs and what-if grids, 6 processes per side. The geometric mean
of 3.0's time over 2.x's was 0.476 on Emerald Rapids (c4-standard-32, 2026-10-16) and
0.564 on Axion (Neoverse V2, c4a-highmem-16, 2026-10-14); with 64-byte function
alignment, 0.479 and 0.562. No cell was slower at either alignment. By workload, over
both alignments:

| Workload | Cells | Emerald Rapids | Axion |
|---|---:|---:|---:|
| Single rows | 12 | 0.393 | 0.444 |
| Panels | 60 | 0.461 | 0.556 |
| Sessions | 4 | 0.538 | 0.665 |
| What-ifs | 6 | 0.560 | 0.666 |
| What-if grids | 8 | 0.689 | 0.715 |
| Per cell | | 0.327–0.981 | 0.386–0.960 |

Both machines ran release candidates. On x86-64 the candidate loaded each lane's next
item a step early, and its varying walks over 8-byte items held their nodes in 64 bits.
3.0.0 drops both: at 8 lanes the early load costs more instructions than it saves in
latency in the larger varying walks, and without it the 64-bit nodes lengthen the loop
on Emerald Rapids. It keeps the candidate's 64-bit cursors; 3.0.0's x86-64 walk was not
timed itself. On AArch64 the candidate differs from 3.0.0 only in a few stores per call
that cleared unused work counters.

## 2.0.0

2.0 predicts through a reusable `Predictor`, loads with `Result` everywhere, and
moves ablations, work counters and introspection behind a `research` feature. It
ships with the 1.x branch's validated Treelite loading and exact leaf sums, so it
also breaks the 1.x names those changes had replaced. Predictions change by
rounding; see "Predictions" for what is exact and what was measured.

### Migrating from 1.x

| 1.x | 2.0 |
|---|---|
| `Forest::load(model, config)`, which panicked | `Forest::load(model, config)?` |
| `Forest::load_with_config(model, config, &ParseConfig)` | `Forest::load_with(model, config, &LoadOptions)?` |
| `ParseConfig` | `LoadOptions`, with the same fields |
| `WalkerConfig::from_file(path)`, which panicked | `WalkerConfig::from_file(path)?`, or `WalkerConfig::from_json(bytes)?` |
| a `WalkerConfig` built from its public fields | `WalkerConfig::builder(n_features).max_group_width(w).varying(..).increasing(..).decreasing(..).build()?` |
| `config.n_features`, `config.max_group_width` | `config.n_features()`, `config.max_group_width()` |
| `config.varying_mask`, `is_mono_inc(f)`, `is_mono_dec(f)` | `is_varying(f)`, `is_increasing(f)`, `is_decreasing(f)` |
| `forest.config` | `forest.config()`, read-only |
| `forest.predict(&data, &mut out, start, end)` on a `&mut Forest` | `let mut p = forest.predictor();` once, then `p.predict_group(&data[start * nf..end * nf], &mut out[start..end])` |
| a loop of `predict` calls over groups | `p.predict_groups(&data, &offsets, &mut out)` or `p.predict_fixed(&data, width, &mut out)` |
| `predict_full(&data, &mut out, start, end)` | `forest.predict_full_walk(rows, out)`, with `research` |
| `config.ablation = AblationMode { .. }; predict_with_stats(..)` | `forest.research_predictor(Ablation { .. }).predict_group_counted(rows, out)`, with `research` |
| `AblationMode`, `PredictStats` | `research::Ablation`, `research::WorkCounters` |
| `nodes()`, `trees()`, `tree_nodes()`, `bitset_bytes()`, `threshold_type()` | the same, with `research` |
| `precompute_sweep`, `precompute_bruteforce` (`test-helpers`) | `forest.predicate_masks(rows, sweep)`, with `research` |
| feature `test-helpers` | feature `research` |
| `treewalker_gbdt::{config, forest, mask, parser, predict}::*` | the root exports, or `treewalker_gbdt::research::*` |
| `parser::parse_model` | `Forest::load`; the model keeps its own base score and averaging |
| `predict::MAX_GROUP_WIDTH` (128) | none: `max_group_width` takes any positive width |
| `mask::RowMask` for `u32`, `u64`, `u128` | private; masks are `u16` to `u64` and multi-word above 64 rows |
| `cat_test(node, category, default_left)` | private |

Names introduced on the way to 2.0 and never released also changed:
`Forest::try_load` is `load`, `try_load_with_config` is `load_with`,
`WalkerConfig::try_new` is the builder, and `try_from_file` and `try_from_json`
are `from_file` and `from_json`.

### Model and predictor

- `Forest` is a cheap handle on the immutable model: `Clone + Send + Sync`.
  Clone it to share a model between threads.
- `Forest::predictor()` creates a `Predictor`, which is `Send` and owns the
  scratch space for the widest group. Create one per worker and reuse it: calls
  never allocate.
- `predict_group(rows, out)` predicts one group, `predict_groups(data, offsets,
  out)` the groups between consecutive offsets, and `predict_fixed(data, width,
  out)` consecutive groups of one width, the last of which may be shorter.
- Every call checks its input before writing any output, and panics if a length,
  an offset or a group width is invalid. Empty input is a no-op. 1.x also
  panicked on bad ranges, and on a configuration changed after loading, which
  2.0 makes impossible.
- A group can have any number of rows up to the configured `max_group_width`.
  1.x capped groups at 128 rows.

### Configuration and loading

- `WalkerConfig::builder` requires `varying(..)` or `all_varying()`. 1.x treated
  every feature not listed as varying as constant, so a caller who forgot the list
  got wrong predictions for an ordinary matrix.
- `increasing(..)` and `decreasing(..)` imply varying, and a feature declared both
  is rejected. `walker_config.json` is validated by the same builder, so a
  monotonic feature missing from `varying_features` is now accepted as varying.
- `LoadError` is returned by every loader, derives `thiserror::Error`, and is
  `#[non_exhaustive]`, as is `ModelFormat`.

### Research feature

`research` replaces `test-helpers`. It adds:

- `forest.research_predictor(Ablation)`. Its flags are fixed when it is created.
  `predict_group` and `predict_groups` run the research timed build of the kernel
  and `predict_group_counted` the counted build; all use the flags. In 1.x,
  `predict()` ignored `config.ablation`, so ablations timed through it measured
  the production path.
- `predict_group_stages`, which returns each row's `tree_sum`, `raw_margin` and
  `output`.
- A new flag, `disable_exact_sums`: leaves add in `f64` in tree order.
- `WorkCounters` counting actual work, versioned by `COUNTERS_VERSION` (2).
  `leaf_adds` and the `scan_*` and `precompute_*` counters are new.
  `precompute_row_evals` now counts the brute force's predicate × row evaluations;
  the other counters keep their 1.x meaning.
- `predict_full_walk`, the introspection calls and `predicate_masks`.

Production prediction is compiled without ablation flags or counters, with or
without the feature.

### Predictions

A prediction has three stages, and only the first can be exact:

- `tree_sum`, the sum of the row's leaf values. When `Forest::exact_sums()` is
  true, the leaves are added as exact fixed-point integers and rounded once, so
  `tree_sum` is the `f64` nearest to the true sum, whatever the tree order,
  layout or group width. Otherwise, for a model with a non-finite leaf or leaf
  exponents too far apart, the leaves add in `f64` in tree order. The 12 models
  measured below all have exact sums.
- `raw_margin`, `tree_sum / divisor + base_score`, and the output, after the
  identity or the sigmoid, are ordinary `f64` operations, each rounded.

1.x added the leaves in `f64` in tree order and spread the base score across the
leaves. A sequential sum can be arbitrarily far from the exact one: leaves of
1e16, 1 and -1e16 sum to 1 exactly and to 0 in order, and after a sigmoid that
is 0.731 against 0.5. On the benchmark artifacts, 2.0's outputs differ from the
same model's sequential `f64` sums (`disable_exact_sums`, measured 2026-10-04)
by at most 2.2e-15 on the four survival cells at horizons 16 and 128 (FLCHAIN
and SUPPORT, LightGBM), 7.2e-16 on Expedia, and 1.1e-14 on FLCHAIN at horizon
1,024. The XGBoost models gave bit-identical outputs in all of these cells.

1.x also applied a sigmoid to every model and ignored averaging. 2.0 reads the
model's output metadata: identity or sigmoid output with its alpha, and sum or
average aggregation.

### Loading

The Treelite importer validates a scalar subset, returns errors instead of
panicking, and accepts binary checkpoints from Treelite 4.0 to 4.7 and Treelite
JSON. See `docs/treelite-loading.md`.
