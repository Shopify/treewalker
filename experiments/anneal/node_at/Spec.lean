module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def nodeAtIdentity : String := "rust-path-v1::node_at"

/-- Caller `# Safety` precondition for TreeWalker's `load::layout::node_at(nodes, link)`:
`nodes` is a provenance-bearing pointer into a live allocation `a` in `callerMem`,
`link` is a `u32` byte offset, and `nodes.offset + link <= a.bytes.length`. -/
def nodeAtSafety (q : Query) : Prop :=
  match q.args with
  | [.ptr pv, .scalar linkSv] =>
    linkSv.width = .i32 ∧
    linkSv.signed = false ∧
    match pv.allocId with
    | none => False
    | some aid =>
      ∃ a : Allocation,
        findAllocation aid q.callerMem.allocations = some a ∧
        a.live = true ∧
        pv.offsetBytes.toNat + linkSv.bits.toNat ≤ a.bytes.length
  | _ => False

def safetyPre (identity : String) (q : Query) : Prop :=
  if identity = nodeAtIdentity then nodeAtSafety q else False

noncomputable def nodeAtPost (p : Program) : Prop :=
  match Trusted.MirSemantics.getElem? p.bodies 0 with
  | none => False
  | some body =>
    ∀ (q : Query),
      ValidEntryArgsV2 body q →
      nodeAtSafety q →
      match q.args with
      | [.ptr pv, .scalar linkSv] =>
        BehaviorV2 (entryProgForBody p 0) q
          (TerminalOut.returned
            ⟨.ptr { pv with offsetBytes := UInt64.ofNat (pv.offsetBytes.toNat + linkSv.bits.toNat) },
             q.callerMem⟩)
      | _ => False

noncomputable def specs : SpecsV2 := ⟨safetyPre, nodeAtPost⟩

end Spec

end
