"""Stage 1-3 gate: validator + VM against the Section 20 test vectors."""
import pytest

from genome import (ArrayOp, Compare, Const, Counter, If, Load, Loop, Program,
                    RegOp, Store, Swap, serialize)
from programs import bubble, nested_loops, swap_const
from validator import validate, program_size
from vm import VM, EngineError, correctness, case_fitness, STATUS_BUDGET, STATUS_OOB

A = [8, 3, 5, 1, 9, 2]
SORTED_A = [1, 2, 3, 5, 8, 9]


def run(prog, arr, **kw):
    r = VM(**kw).run(prog, arr)
    return r, correctness(r, arr)


# ---- sizes ----
def test_program_sizes():
    assert program_size(bubble()) == 6
    assert program_size(Program(())) == 1


# ---- T1 ----
def test_T1_p1_on_mixed():
    r, c = run(bubble(), A)
    assert r.normal and r.array == SORTED_A and r.soft_faults == 0 and c == 1.0
    # NOTE: spec says 97 ops / fitness 98.43. Cost table (8.1) gives 96 / 98.44.
    # See the discrepancy note in the build report.
    assert r.ops == 96
    assert round(case_fitness(c, r.ops, 6), 2) == 98.44


# ---- T2 ----
def test_T2_p1_on_all_ones():
    r, c = run(bubble(), [1] * 6)
    assert r.normal and r.array == [1] * 6 and r.soft_faults == 0 and c == 1.0
    assert r.ops == 87
    assert round(case_fitness(c, r.ops, 6), 2) == 98.53


# ---- T3 ----
def test_T3_p2_on_mixed():
    r, c = run(bubble(5, 8), A)
    assert r.normal and r.array == SORTED_A and c == 1.0
    assert r.soft_faults == 15
    # spec says 142 ops / 97.98; cost table gives 141 / 97.99 (same +1 as T1)
    assert r.ops == 141
    assert round(case_fitness(c, r.ops, 6), 2) == 97.99


# ---- T4 ----
def test_T4_p2_terminate():
    r, c = run(bubble(5, 8), A, oob_policy="terminate")
    assert r.status == STATUS_OOB and not r.normal
    assert r.ops == 25 and c == 0.0


# ---- T5 ----
def test_T5_budget_exhausted():
    p = nested_loops(3, 16, swap_const())
    assert validate(p)
    r, c = run(p, A)
    assert r.status == STATUS_BUDGET and r.ops == 500 and c == 0.0


# ---- T6 / T7 ----
def test_T6_depth_6_ok():
    assert validate(nested_loops(5, 2, swap_const()))


def test_T7_depth_7_rejected():
    v = validate(nested_loops(6, 2, swap_const()))
    assert not v and v.check == "depth"


# ---- T8 ----
def test_T8_counter_out_of_scope():
    p = Program((Swap(Counter(1, 0), Counter(1, 1)),))
    v = validate(p)
    assert not v and v.check == "scope"


# ---- T9 ----
def test_T9_empty_loop_body():
    v = validate(Program((Loop(3, ()),)))
    assert not v and v.check == "grammar"


# ---- T10 ----
def test_T10_store_rejected_when_off():
    p = Program((Store(0, Const(0)),))
    v = validate(p, allow_store=False)
    assert not v and v.check == "allow_store"
    assert validate(p, allow_store=True)


# ---- extra checks ----
def test_scope_uses_enclosing_counters():
    # i inside two loops is fine; k inside two loops is not
    ok = Program((Loop(2, (Loop(2, (Swap(Counter(0), Counter(1)),)),)),))
    bad = Program((Loop(2, (Loop(2, (Swap(Counter(2), Counter(1)),)),)),))
    assert validate(ok)
    assert validate(bad).check == "scope"


def test_if_does_not_open_scope():
    p = Program((If(Compare(ArrayOp(Const(0)), ">", ArrayOp(Const(1))),
                    (Swap(Counter(0), Const(1)),)),))
    assert validate(p).check == "scope"


def test_size_cap():
    big = Program(tuple(Swap(Const(0), Const(1)) for _ in range(60)))
    assert program_size(big) == 61
    assert validate(big).check == "size"
    assert validate(Program(big.body[:59]))


def test_bad_grammar():
    assert validate(Program((Loop(17, (Swap(Const(0), Const(1)),)),))).check == "grammar"
    assert validate(Program((Swap(Const(6), Const(1)),))).check == "grammar"
    assert validate(Program((Load(4, Const(0)),))).check == "grammar"
    assert validate(Program((Swap(Counter(0, 2), Const(1)),))).check == "grammar"


def test_invalid_genome_never_runs():
    with pytest.raises(EngineError):
        VM().run(Program((Loop(3, ()),)), A)


def test_load_reg_compare():
    # LOAD R0, A[0]; IF (R0 > A[1]) SWAP(0,1)
    p = Program((Load(0, Const(0)),
                 If(Compare(RegOp(0), ">", ArrayOp(Const(1))), (Swap(Const(0), Const(1)),))))
    r, _ = run(p, [5, 2, 1, 1, 1, 1])
    assert r.array[:2] == [2, 5]


def test_store_permutation_check():
    # STORE overwrites A[0] with R0 (=0): not a permutation, so correctness 0.0
    p = Program((Store(0, Const(0)),))
    r, c = run(p, A, allow_store=True)
    assert r.normal and c == 0.0


def test_all_operators():
    ops = {"<": [1, 0, 0], ">": [0, 1, 0], "<=": [1, 0, 1],
           ">=": [0, 1, 1], "==": [0, 0, 1], "!=": [1, 1, 0]}
    for op, (lt, gt, eq) in ops.items():
        for a, b, want in ((1, 2, lt), (2, 1, gt), (3, 3, eq)):
            p = Program((If(Compare(ArrayOp(Const(0)), op, ArrayOp(Const(1))),
                            (Swap(Const(2), Const(3)),)),))
            r, _ = run(p, [a, b, 7, 9, 1, 1])
            assert (r.array[2] == 9) == bool(want), (op, a, b)


def test_registers_and_array_reset_per_case():
    vm = VM()
    p = Program((Load(0, Const(0)),))
    r1 = vm.run(p, [9, 1, 1, 1, 1, 1])
    r2 = vm.run(Program(()), [1, 2, 3, 4, 5, 6])
    assert r1.registers[0] == 9 and r2.registers == [0, 0, 0, 0]


def test_serialization_is_stable():
    assert serialize(bubble()) == (
        "LOOP 5 { LOOP 5 { IF (A[j] > A[j+1]) { SWAP A[j] A[j+1] } } }; HALT")
