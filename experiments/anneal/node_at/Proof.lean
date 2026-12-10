module
prelude
import Init.SimpLemmas
import Init.Data.BitVec.Lemmas
import Init.Data.Nat.Lemmas
import Init.Data.List.Lemmas
import Spec
public import Expected
import Anneal.MirWp
import Anneal.MirWp.V2Memory
import Anneal.MirWp.V2ReturnMem
import Anneal.MirWp.V2StepShield
import Anneal.MirWp.ProofErgonomics

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp

private theorem nat_max_zero (n : Nat) : Nat.max n 0 = n := by
  change (if n ≤ 0 then 0 else n) = n
  cases n with
  | zero => rfl
  | succ k =>
    have hGt : ¬ (k + 1 ≤ 0) := fun h => nomatch h
    change (if k + 1 ≤ 0 then 0 else k + 1) = k + 1
    exact ite_eq_right hGt

private theorem initLocals_nodeAt (pv : PtrVal) (linkSv : ScalarVal) :
    initLocalsLoop Captured.body_0 [.ptr pv, .scalar linkSv] 0 Captured.body_0.locals =
    [.immediate none,
     .immediate (some (.ptr pv)),
     .immediate (some (.scalar linkSv)),
     .dead, .dead, .dead, .dead, .dead, .dead, .dead] := rfl

private theorem nodeAt_exec (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_0 q)
    (hSafe : Spec.nodeAtSafety q) :
    match q.args with
    | [.ptr pv, .scalar linkSv] =>
      execProgV2 (entryProgForBody Captured.program 0) 20 q
        (fun out =>
          out = .returned
            ⟨.ptr { pv with offsetBytes := UInt64.ofNat (pv.offsetBytes.toNat + linkSv.bits.toNat) },
             q.callerMem⟩)
    | _ => False := by
  have hCM := hValid.1
  have hMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    dsimp only at hCM hMatch hRefs hDisj
    unfold Spec.nodeAtSafety at hSafe
    cases args with
    | nil => exact False.elim hSafe
    | cons a0 rest =>
      cases a0 <;> try exact False.elim hSafe
      case ptr pv =>
        cases rest with
        | nil => exact False.elim hSafe
        | cons a1 rest2 =>
          cases a1 <;> try exact False.elim hSafe
          case scalar linkSv =>
            cases rest2 with
            | cons _ _ => exact False.elim hSafe
            | nil =>
              dsimp only at hSafe ⊢
              let ⟨hLW, hLS, hSafePtr⟩ := hSafe
              cases hAid : pv.allocId with
              | none => rw [hAid] at hSafePtr; exact False.elim hSafePtr
              | some aid =>
                rw [hAid] at hSafePtr
                let ⟨alloc, hFind, hLive, hInB⟩ := hSafePtr
                -- Extract pv.width = .isize and linkSv.wf from hMatch
                change (checkValV2 (.ptr pv) (.rawPtr .shared Captured.ty_0) &&
                  (checkValV2 (.scalar linkSv) (.int .i32 false) && true)) = true at hMatch
                have hPvOk : checkValV2 (.ptr pv) (.rawPtr .shared Captured.ty_0) = true := by
                  cases h1 : checkValV2 (.ptr pv) (.rawPtr .shared Captured.ty_0) with
                  | false => rw [h1] at hMatch; cases hMatch
                  | true => rfl
                have hLinkOk : checkValV2 (.scalar linkSv) (.int .i32 false) = true := by
                  rw [hPvOk] at hMatch
                  cases h2 : checkValV2 (.scalar linkSv) (.int .i32 false) with
                  | false => rw [h2] at hMatch; cases hMatch
                  | true => rfl
                have hPvW : pv.width = .isize := by
                  unfold checkValV2 at hPvOk
                  cases hW : pv.width with
                  | isize => rfl
                  | i8 | i16 | i32 | i64 | i128 => rw [hW] at hPvOk; cases hPvOk
                have hLinkV1 : checkVal (.scalar linkSv) (.int .i32 false) = true := hLinkOk
                let ⟨bits32, hSvEq, hTr32⟩ := (checkVal_int_iff.mp hLinkV1)
                have hBitsEq : linkSv.bits = bits32 := by injection hSvEq with h1; rw [h1]
                have hLinkLt32 : linkSv.bits.toNat < Nat.pow 2 32 := by
                  rw [hBitsEq, ← hTr32, toNat_truncateBits]
                  exact Nat.mod_lt _ (by decide)
                have hLinkLt64 : linkSv.bits.toNat < Nat.pow 2 64 :=
                  Nat.lt_trans hLinkLt32 (by decide)
                have hLinkLtIsize : linkSv.bits.toNat * 1 < isizeMaxBytes := by
                  rw [Nat.mul_one]
                  exact Nat.lt_trans hLinkLt32 (by decide)
                have hTrIsize : truncateBits .isize linkSv.bits = linkSv.bits :=
                  truncateBits_of_toNat_lt hLinkLt64
                have hCastOk : evalIntToIntCast (.scalar linkSv) (.int .isize false) =
                    Except.ok (.scalar ⟨.isize, false, linkSv.bits⟩) := by
                  cases linkSv with
                  | mk w s bits =>
                    dsimp only at hLW hLS hLinkLt32 hLinkLt64 ⊢
                    subst hLW; subst hLS
                    rw [evalIntToIntCast_unsigned .i32 .isize false bits]
                    have hMod32 : bits.toNat.mod (intWidthModulus .i32) = bits.toNat :=
                      Nat.mod_eq_of_lt hLinkLt32
                    have hMod64 : bits.toNat.mod (intWidthModulus .isize) = bits.toNat :=
                      Nat.mod_eq_of_lt hLinkLt64
                    rw [hMod32, hMod64]
                    have hBvEq : BitVec.ofNat 128 bits.toNat = bits :=
                      bitVec_eq_of_toNat_eq (toNat_bvOfNat_128 (Nat.lt_trans hLinkLt32 (by decide)))
                    rw [hBvEq]
                have hWfIsize : checkValV2 (.scalar ⟨.isize, false, linkSv.bits⟩) (.int .isize false) = true := by
                  unfold checkValV2 checkVal Val.ty? ScalarVal.wf
                  dsimp only
                  rw [hTrIsize, beq_self_eq_true]
                  rfl
                let outPtr : PtrVal := { pv with offsetBytes := UInt64.ofNat (pv.offsetBytes.toNat + linkSv.bits.toNat) }
                have hWfOutPtr : checkValV2 (.ptr outPtr) (.rawPtr .shared Captured.ty_0) = true := by
                  unfold checkValV2
                  dsimp only [outPtr]
                  rw [hPvW]
                  rfl
                let m := entryMemoryWithCaller cm
                have hEntryEq : entryMemoryForArgsV2 cm
                    ((Captured.body_0.locals.drop 1).take Captured.body_0.argumentCount)
                    [.ptr pv, .scalar linkSv] = m := by
                  apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
                  dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
                  rw [hAid]
                  dsimp only [Option.getD]
                  rw [nat_max_zero 0, nat_max_zero aid]
                  exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
                have hStep0 : initStateV2 (entryProgForBody Captured.program 0) ⟨[.ptr pv, .scalar linkSv], cm⟩ =
                    .ok (State.mk [FrameState.mk 0 0 0
                      [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar linkSv)),
                       .dead, .dead, .dead, .dead, .dead, .dead, .dead]
                      none none none] cm m) := by
                  rw [← initLocals_nodeAt pv linkSv, ← hEntryEq]
                  exact initStateV2_ok_of (p := entryProgForBody Captured.program 0)
                    (q := ⟨[.ptr pv, .scalar linkSv], cm⟩) (body := Captured.body_0)
                    rfl rfl hCM rfl rfl rfl rfl rfl rfl rfl rfl hMatch hRefs hDisj
                unfold execProgV2
                rw [hStep0]
                -- bb0 stmt 0: storageLive 3
                apply execOutcomeStateV2_step (by rfl)
                -- bb0 stmt 1: _3 = const true
                apply execOutcomeStateV2_step (by
                  dsimp only [evalStepV2, activeFrameBody, attachCallers, entryProgForBody, Captured.program, Captured.body_0,
                    evalStatementV2, resolvePlaceDestV2, placeStaticTyV2, checkAssignCopyHazardV2, evalRvalueV2,
                    evalOperandToSlotV2, evalConstLit, writePlaceDestV2, checkValV2,
                    Trusted.MirSemantics.getElem?, Trusted.MirSemantics.setElem?]
                  rw [ite_bool_false (by decide), ite_bool_false (by decide), ite_bool_true (by decide)]
                  rfl)
                -- bb0 term: switchInt(move _3) -> bb1
                apply execOutcomeStateV2_step (by rfl)
                -- bb1 stmt 0: storageLive 4
                apply execOutcomeStateV2_step (by rfl)
                -- bb1 stmt 1: _4 = copy _1
                apply execOutcomeStateV2_step (by
                  dsimp only [evalStepV2, activeFrameBody, attachCallers, entryProgForBody, Captured.program, Captured.body_0,
                    evalStatementV2, resolvePlaceDestV2, placeStaticTyV2, checkAssignCopyHazardV2,
                    isMemoryCopyReprTyV2, copyReprOfTyV2, evalRvalueV2, evalOperandToSlotV2,
                    Trusted.MirSemantics.getElem?]
                  rw [readPlaceV2_copy_local (by rfl) (by rfl) (by rfl)]
                  dsimp only
                  rw [ite_bool_false (by decide : (!(MirTy.rawPtr .shared Captured.ty_0).beq (.rawPtr .shared Captured.ty_0)) = false)]
                  dsimp only
                  rw [writePlaceDestV2_immediate_ok hPvOk (by rfl) (by rfl)]
                  rfl)
                -- bb1 stmt 2: storageLive 5
                apply execOutcomeStateV2_step (by rfl)
                -- bb1 stmt 3: storageLive 6
                apply execOutcomeStateV2_step (by rfl)
                -- bb1 stmt 4: _6 = copy _2
                apply execOutcomeStateV2_step (by
                  dsimp only [evalStepV2, activeFrameBody, attachCallers, entryProgForBody, Captured.program, Captured.body_0,
                    evalStatementV2, resolvePlaceDestV2, placeStaticTyV2, checkAssignCopyHazardV2,
                    isMemoryCopyReprTyV2, copyReprOfTyV2, evalRvalueV2, evalOperandToSlotV2,
                    Trusted.MirSemantics.getElem?]
                  rw [readPlaceV2_copy_local (by rfl) (by rfl) (by rfl)]
                  dsimp only
                  rw [ite_bool_false (by decide : (!(MirTy.int .i32 false).beq (.int .i32 false)) = false)]
                  dsimp only
                  rw [writePlaceDestV2_immediate_ok hLinkOk (by rfl) (by rfl)]
                  rfl)
                -- bb1 stmt 5: _5 = move _6 as usize
                apply execOutcomeStateV2_step (by
                  dsimp only [evalStepV2, activeFrameBody, attachCallers, entryProgForBody, Captured.program, Captured.body_0,
                    evalStatementV2, resolvePlaceDestV2, placeStaticTyV2, checkAssignCopyHazardV2,
                    evalRvalueV2, evalOperandToSlotV2,
                    Trusted.MirSemantics.getElem?]
                  rw [readPlaceV2_move_local (by rfl) (by rfl) (by rfl) (by rfl)]
                  dsimp only
                  rw [ite_bool_false (by decide : (!isIntLikeTy (.int .i32 false) || !MirTy.beq (.int .isize false) (.int .isize false)) = false)]
                  rw [hCastOk]
                  dsimp only
                  rw [writePlaceDestV2_immediate_ok hWfIsize (by rfl) (by rfl)])
                -- bb1 stmt 6: storageDead 6
                apply execOutcomeStateV2_step (by rfl)
                -- bb1 term: _0 = ptrByteAdd(move _4, move _5) -> bb2
                have hPtrAdd : ptrAddInMem m 1 pv linkSv.bits.toNat = .ok outPtr := by
                  cases pv with
                  | mk aId off w =>
                    dsimp only at hAid hPvW hInB ⊢
                    subst hAid; subst hPvW
                    have hInB1 : off.toNat + linkSv.bits.toNat * 1 ≤ alloc.bytes.length := by
                      rw [Nat.mul_one]; exact hInB
                    have hFindM : findAllocation aid m.allocations = some alloc := by
                      unfold m entryMemoryWithCaller; exact hFind
                    unfold ptrAddInMem
                    dsimp only
                    have hBlt : Nat.blt (linkSv.bits.toNat * 1) isizeMaxBytes = true :=
                      Nat.blt_eq.mpr hLinkLtIsize
                    have hBle : Nat.ble (off.toNat + linkSv.bits.toNat * 1) alloc.bytes.length = true :=
                      Nat.ble_eq.mpr hInB1
                    rw [hBlt, Bool.not_true, ite_bool_false rfl, hFindM]
                    dsimp only
                    rw [hLive, hBle, Bool.not_true, Bool.false_or, ite_bool_false rfl]
                    rw [Nat.mul_one]
                let preLocs : List LocalSlot :=
                  [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar linkSv)),
                   liveUninitSlot .bool, .immediate (some (.ptr pv)),
                   .immediate (some (.scalar ⟨.isize, false, linkSv.bits⟩)),
                   .dead, .dead, .dead, .dead]
                let midLocs : List LocalSlot :=
                  [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar linkSv)),
                   liveUninitSlot .bool, liveUninitSlot (.rawPtr .shared Captured.ty_0),
                   liveUninitSlot (.int .isize false),
                   .dead, .dead, .dead, .dead]
                let postLocs : List LocalSlot :=
                  [.immediate (some (.ptr outPtr)), .immediate (some (.ptr pv)), .immediate (some (.scalar linkSv)),
                   liveUninitSlot .bool, liveUninitSlot (.rawPtr .shared Captured.ty_0),
                   liveUninitSlot (.int .isize false),
                   .dead, .dead, .dead, .dead]
                have hArgsCall : evalArgOperandsV2 Captured.body_0.locals preLocs m
                    [.move ⟨4, []⟩, .move ⟨5, []⟩] =
                    .ok ([(.rawPtr .shared Captured.ty_0, .ptr pv),
                          (.int .isize false, .scalar ⟨.isize, false, linkSv.bits⟩)],
                         midLocs, m) := by
                  dsimp only [evalArgOperandsV2, evalOperandToSlotV2, preLocs, midLocs]
                  rw [readPlaceV2_move_local (by rfl) (by rfl) (by rfl) (by rfl)]
                  dsimp only
                  rw [readPlaceV2_move_local (by rfl) (by rfl) (by rfl) (by rfl)]
                have hExecCall : execCoreCallOpWithMemOutcome m (.ptrByteAdd .shared Captured.ty_0)
                    [(.rawPtr .shared Captured.ty_0, .ptr pv),
                     (.int .isize false, .scalar ⟨.isize, false, linkSv.bits⟩)]
                    (.rawPtr .shared Captured.ty_0) = .ok (.ptr outPtr) m := by
                  unfold execCoreCallOpWithMemOutcome execAllocCoreCallOutcome execAllocCoreCallInfallible execCoreCallWithMemOutcome execCoreCallOp execPtrByteArith
                  have hCond : (!Mutability.beq .shared .shared || !MirTy.beq Captured.ty_0 Captured.ty_0 ||
                      !MirTy.beq (.rawPtr .shared Captured.ty_0) (.rawPtr .shared Captured.ty_0) ||
                      !isSupportedV2LocalTy (.rawPtr .shared Captured.ty_0) ||
                      (false != false) || !IntWidth.beq .isize .isize || (false != false)) = false := by decide
                  dsimp only
                  rw [ite_bool_false hCond]
                  dsimp only [isUnsizedTy]
                  rw [hPvW, ite_bool_false (by decide : (!IntWidth.isize.beq IntWidth.isize) = false), hTrIsize, hPtrAdd]
                have hWrCall : writePlaceV2 Captured.body_0.locals midLocs m ⟨0, []⟩
                    (.rawPtr .shared Captured.ty_0) (.ptr outPtr) = .ok (postLocs, m) := by
                  unfold writePlaceV2 resolvePlaceDestV2
                  dsimp only [Trusted.MirSemantics.getElem?, midLocs, postLocs]
                  exact writePlaceDestV2_immediate_ok hWfOutPtr (by rfl) (by rfl)
                apply execOutcomeStateV2_step (by
                  exact evalStepV2_coreCall_ok (callers := []) rfl rfl rfl rfl rfl rfl rfl hArgsCall hExecCall hWrCall)
                -- bb2 stmt 0: storageDead 5
                apply execOutcomeStateV2_step (by rfl)
                -- bb2 stmt 1: storageDead 4
                apply execOutcomeStateV2_step (by rfl)
                -- bb2 term: goto 5
                apply execOutcomeStateV2_step (by rfl)
                -- bb5 stmt 0: storageDead 3
                apply execOutcomeStateV2_step (by rfl)
                -- bb5 term: return_
                have hNoRodata : hasEscapingRodataPtr cm m (.rawPtr .shared Captured.ty_0) (.ptr outPtr) = false :=
                  hasEscapingRodataPtr_false_of_allocations_eq rfl (.rawPtr .shared Captured.ty_0) (.ptr outPtr)
                apply execOutcomeStateV2_done
                · let endLocs : List LocalSlot :=
                    [.immediate (some (.ptr outPtr)), .immediate (some (.ptr pv)), .immediate (some (.scalar linkSv)),
                     .dead, .dead, .dead, .dead, .dead, .dead, .dead]
                  have hR := evalStepV2_return_ok_of_noRodata
                    (p := entryProgForBody Captured.program 0) (body := Captured.body_0)
                    (defId := 0) (b := 5) (i := 1) (l := endLocs) (cm := cm) (m := m)
                    (retTy := .rawPtr .shared Captured.ty_0) (retVal := .ptr outPtr)
                    rfl rfl rfl rfl rfl rfl rfl rfl hNoRodata rfl rfl rfl
                  rw [extractReturnMemoryV2_entry_eq _ hCM] at hR
                  exact hR
                · dsimp only [outPtr]
                  rw [hAid]

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro defId body hFound
    cases defId with
    | zero =>
      have hEq : Captured.body_0 = body := Option.some.inj hFound
      subst hEq
      refine ⟨hFound, rfl, fun q hValid hSafe => ?_⟩
      have hSafe' : Spec.nodeAtSafety q := hSafe rfl
      have hExec := nodeAt_exec q hValid hSafe'
      unfold Spec.nodeAtSafety at hSafe'
      cases hArgs : q.args with
      | nil => rw [hArgs] at hSafe'; exact False.elim hSafe'
      | cons a0 rest =>
        cases a0 <;> (rw [hArgs] at hSafe' hExec; try exact False.elim hSafe')
        case ptr pv =>
          cases rest with
          | nil => exact False.elim hSafe'
          | cons a1 rest2 =>
            cases a1 <;> try exact False.elim hSafe'
            case scalar linkSv =>
              cases rest2 with
              | cons _ _ => exact False.elim hSafe'
              | nil =>
                dsimp only at hExec
                exact (wellFormed_and_spec_of_execV2 (entryProgForBody Captured.program 0) q 20 _ hExec).1.1
    | succ _ => cases hFound
  · intro q hValid hSafe
    have hExec := nodeAt_exec q hValid hSafe
    unfold Spec.nodeAtSafety at hSafe
    cases hArgs : q.args with
    | nil => rw [hArgs] at hSafe; exact False.elim hSafe
    | cons a0 rest =>
      cases a0 <;> (rw [hArgs] at hSafe hExec; try exact False.elim hSafe)
      case ptr pv =>
        cases rest with
        | nil => exact False.elim hSafe
        | cons a1 rest2 =>
          cases a1 <;> try exact False.elim hSafe
          case scalar linkSv =>
            cases rest2 with
            | cons _ _ => exact False.elim hSafe
            | nil =>
              dsimp only at hExec ⊢
              have ⟨_, _, out, hBeh, hEqOut⟩ :=
                wellFormed_and_spec_of_execV2 (entryProgForBody Captured.program 0) q 20 _ hExec
              rw [hEqOut] at hBeh
              exact hBeh

end Proof
