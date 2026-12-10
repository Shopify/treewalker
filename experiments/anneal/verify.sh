#!/usr/bin/env bash
# Run Anneal formal verification (and a negative specification-mutation check)
# on the extracted TreeWalker proof units under experiments/anneal/.
#
# Usage:
#   experiments/anneal/verify.sh [--allow-unsandboxed-elaboration] [extra cargo-anneal verify flags...]
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
UNIT_DIR="$ROOT/experiments/anneal/node_at"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "=== 1. Verifying load::layout::node_at (UnitTheoremV2) ==="
cargo anneal verify "$@" \
  --request "$UNIT_DIR/request.json" \
  --receipt-out "$WORK/node_at.receipt.json"

echo "=== 2. Negative mutation check (dropping in-bounds precondition must fail closed) ==="
mkdir -p "$WORK/mutant"
cp "$UNIT_DIR/lib.rs" "$UNIT_DIR/Proof.lean" "$UNIT_DIR/request.json" "$WORK/mutant/"
python3 - "$UNIT_DIR/Spec.lean" "$WORK/mutant/Spec.lean" <<'PY'
from pathlib import Path
import sys

src = Path(sys.argv[1]).read_text()
needle = "pv.offsetBytes.toNat + linkSv.bits.toNat ≤ a.bytes.length"
assert needle in src, f"missing bounds clause in {sys.argv[1]}"
Path(sys.argv[2]).write_text(src.replace(needle, "True", 1))
PY

set +e
cargo anneal verify "$@" \
  --request "$WORK/mutant/request.json" \
  --receipt-out "$WORK/mutant.receipt.json" >/dev/null 2>&1
rc=$?
set -e
if [ "$rc" -ne 1 ]; then
  echo "error: weakened safety precondition expected exit code 1 (proof_failed), got $rc" >&2
  exit 1
fi
echo "Mutant check passed: weakened safety precondition rejected (exit 1)."
