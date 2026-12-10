"""Synchronization and hygiene checks for Anneal Lean 4 verification units."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UNIT_DIR = ROOT / "experiments" / "anneal" / "node_at"

FORBIDDEN_LEAN_TOKENS = re.compile(
    r"\b(sorry|admit|axiom|native_decide|decide!|bv_decide|trustCompiler)\b"
)


def _strip_lean_comments(source: str) -> str:
    without_block = re.sub(r"/-.*?-/", "", source, flags=re.S)
    return re.sub(r"--[^\n]*", "", without_block)


def test_node_at_slice_is_verbatim_substring_of_layout_mod() -> None:
    layout_mod = (ROOT / "src" / "load" / "layout" / "mod.rs").read_text(encoding="utf-8")
    slice_rs = (UNIT_DIR / "lib.rs").read_text(encoding="utf-8")
    assert "pub(crate) const unsafe fn node_at(" in slice_rs
    assert slice_rs in layout_mod, (
        "experiments/anneal/node_at/lib.rs drifted from src/load/layout/mod.rs"
    )


def test_node_at_request_and_lean_proof_hygiene() -> None:
    req = json.loads((UNIT_DIR / "request.json").read_text(encoding="utf-8"))
    assert req["schema_version"] == 1
    assert req["compilation"]["target"] == "x86_64-unknown-linux-gnu"
    assert req["scope"] == {"kind": "selected_unit", "roots": ["node_at"]}

    for src_file in req["compilation"]["source_files"]:
        assert (UNIT_DIR / src_file).is_file()

    roles = {}
    for entry in req["proof"]["sources"]:
        lean_path = UNIT_DIR / entry["path"]
        assert lean_path.is_file()
        roles[entry["module"]] = entry["role"]
        cleaned = _strip_lean_comments(lean_path.read_text(encoding="utf-8"))
        match = FORBIDDEN_LEAN_TOKENS.search(cleaned)
        assert match is None, f"forbidden token {match.group(0)!r} in {lean_path}"

    assert roles == {"Spec": "specification", "Proof": "proof"}
