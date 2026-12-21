"""Five-step validator (spec V1.7, Section 7.3).

Order: grammar, allow_store, depth (7.1), counter scope (7.2), size (7.3).
The first failing check is reported.
"""
from dataclasses import dataclass

from genome import (
    ArrayOp, Compare, Const, Counter, If, Load, Loop, Program, RegOp, Store,
    Swap, N, NUM_REGISTERS, MAX_LOOP_COUNT, MAX_COUNTER_LEVELS, OPERATORS,
)

MAX_DEPTH = 6
MAX_PROGRAM_SIZE = 60


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    check: str = ""
    message: str = ""

    def __bool__(self):
        return self.ok


OK = ValidationResult(True)


class _Fail(Exception):
    def __init__(self, check, message):
        self.check, self.message = check, message


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


# ---- 1. grammar ----
def _grammar_loc(loc):
    if isinstance(loc, Const):
        if not _is_int(loc.index) or not (0 <= loc.index <= N - 1):
            raise _Fail("grammar", f"constant index out of range: {loc.index!r}")
    elif isinstance(loc, Counter):
        if not _is_int(loc.level) or not (0 <= loc.level < MAX_COUNTER_LEVELS):
            raise _Fail("grammar", f"bad counter level: {loc.level!r}")
        if loc.offset not in (-1, 0, 1) or not _is_int(loc.offset):
            raise _Fail("grammar", f"bad counter offset: {loc.offset!r}")
    else:
        raise _Fail("grammar", f"not a location: {loc!r}")


def _grammar_reg(r):
    if not _is_int(r) or not (0 <= r < NUM_REGISTERS):
        raise _Fail("grammar", f"bad register: {r!r}")


def _grammar_operand(o):
    if isinstance(o, ArrayOp):
        _grammar_loc(o.loc)
    elif isinstance(o, RegOp):
        _grammar_reg(o.reg)
    else:
        raise _Fail("grammar", f"not an operand: {o!r}")


def _grammar_block(body, must_be_nonempty):
    if not isinstance(body, tuple):
        raise _Fail("grammar", "block must be a tuple")
    if must_be_nonempty and len(body) == 0:
        raise _Fail("grammar", "empty LOOP/IF body")
    for s in body:
        if isinstance(s, Load) or isinstance(s, Store):
            _grammar_reg(s.reg)
            _grammar_loc(s.loc)
        elif isinstance(s, Swap):
            _grammar_loc(s.a)
            _grammar_loc(s.b)
        elif isinstance(s, If):
            if not isinstance(s.cond, Compare):
                raise _Fail("grammar", "IF condition must be a COMPARE")
            _grammar_operand(s.cond.left)
            _grammar_operand(s.cond.right)
            if s.cond.op not in OPERATORS:
                raise _Fail("grammar", f"bad operator: {s.cond.op!r}")
            _grammar_block(s.body, True)
        elif isinstance(s, Loop):
            if not _is_int(s.count) or not (1 <= s.count <= MAX_LOOP_COUNT):
                raise _Fail("grammar", f"LOOP count out of range: {s.count!r}")
            _grammar_block(s.body, True)
        else:
            raise _Fail("grammar", f"not a statement: {s!r}")


# ---- 2. allow_store ----
def _has_store(body):
    for s in body:
        if isinstance(s, Store):
            return True
        if isinstance(s, (If, Loop)) and _has_store(s.body):
            return True
    return False


# ---- 3. depth ----
def _check_depth(body, depth=1):
    for s in body:
        if depth > MAX_DEPTH:
            raise _Fail("depth", f"statement at depth {depth} (max {MAX_DEPTH})")
        if isinstance(s, (If, Loop)):
            _check_depth(s.body, depth + 1)


# ---- 4. counter scope ----
def _loc_counter_ok(loc, loop_depth):
    # A counter may be used only if its owning LOOP encloses the statement.
    # Level L is owned by the (L+1)-th enclosing loop, so we need loop_depth > L.
    return not isinstance(loc, Counter) or loc.level < loop_depth


def _check_scope(body, loop_depth=0):
    for s in body:
        locs = []
        if isinstance(s, (Load, Store)):
            locs = [s.loc]
        elif isinstance(s, Swap):
            locs = [s.a, s.b]
        elif isinstance(s, If):
            for o in (s.cond.left, s.cond.right):
                if isinstance(o, ArrayOp):
                    locs.append(o.loc)
        for loc in locs:
            if not _loc_counter_ok(loc, loop_depth):
                raise _Fail("scope", f"counter {loc!r} used outside its LOOP")
        if isinstance(s, If):
            _check_scope(s.body, loop_depth)
        elif isinstance(s, Loop):
            _check_scope(s.body, loop_depth + 1)


# ---- 5. size ----
def program_size(program: Program) -> int:
    """Instruction nodes: LOAD, STORE, COMPARE, SWAP, IF, LOOP, HALT (Section 11.1)."""
    def count(body):
        total = 0
        for s in body:
            if isinstance(s, If):
                total += 2 + count(s.body)      # IF + its COMPARE
            elif isinstance(s, Loop):
                total += 1 + count(s.body)
            else:
                total += 1
        return total
    return count(program.body) + 1              # + HALT


def validate(program, allow_store=False) -> ValidationResult:
    try:
        if not isinstance(program, Program):
            raise _Fail("grammar", "not a Program")
        _grammar_block(program.body, False)
        if not allow_store and _has_store(program.body):
            raise _Fail("allow_store", "STORE present but allow_store = false")
        _check_depth(program.body)
        _check_scope(program.body)
        size = program_size(program)
        if size > MAX_PROGRAM_SIZE:
            raise _Fail("size", f"program size {size} > {MAX_PROGRAM_SIZE}")
    except _Fail as f:
        return ValidationResult(False, f.check, f.message)
    return OK
