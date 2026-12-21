"""Genome node types and canonical serialization (spec V1.7, Sections 4, 7)."""
from dataclasses import dataclass
from typing import Tuple, Union

N = 6
NUM_REGISTERS = 4
MAX_LOOP_COUNT = 16
MAX_COUNTER_LEVELS = 5
COUNTER_NAMES = ("i", "j", "k", "l", "m")
OPERATORS = ("<", ">", "<=", ">=", "==", "!=")


# ---- location expressions (Section 4.3) ----
@dataclass(frozen=True)
class Const:
    index: int


@dataclass(frozen=True)
class Counter:
    level: int          # 0 = i (outermost loop), 1 = j, ...
    offset: int = 0     # -1, 0, +1


Loc = Union[Const, Counter]


# ---- value operands (Section 4.1) ----
@dataclass(frozen=True)
class ArrayOp:
    loc: Loc


@dataclass(frozen=True)
class RegOp:
    reg: int


Operand = Union[ArrayOp, RegOp]


@dataclass(frozen=True)
class Compare:
    left: Operand
    op: str
    right: Operand


# ---- statements ----
@dataclass(frozen=True)
class Load:
    reg: int
    loc: Loc


@dataclass(frozen=True)
class Store:
    reg: int
    loc: Loc


@dataclass(frozen=True)
class Swap:
    a: Loc
    b: Loc


@dataclass(frozen=True)
class If:
    cond: Compare
    body: Tuple


@dataclass(frozen=True)
class Loop:
    count: int
    body: Tuple


@dataclass(frozen=True)
class Program:
    """Root BLOCK. HALT is implicit and attached by the Program itself."""
    body: Tuple = ()


# ---- canonical serialization ----
def ser_loc(loc) -> str:
    if isinstance(loc, Const):
        return str(loc.index)
    name = COUNTER_NAMES[loc.level]
    if loc.offset == 0:
        return name
    return f"{name}{'+' if loc.offset > 0 else '-'}{abs(loc.offset)}"


def ser_operand(op) -> str:
    if isinstance(op, ArrayOp):
        return f"A[{ser_loc(op.loc)}]"
    return f"R{op.reg}"


def ser_stmt(s) -> str:
    if isinstance(s, Load):
        return f"LOAD R{s.reg} A[{ser_loc(s.loc)}]"
    if isinstance(s, Store):
        return f"STORE R{s.reg} A[{ser_loc(s.loc)}]"
    if isinstance(s, Swap):
        return f"SWAP A[{ser_loc(s.a)}] A[{ser_loc(s.b)}]"
    if isinstance(s, If):
        c = s.cond
        return (f"IF ({ser_operand(c.left)} {c.op} {ser_operand(c.right)}) "
                f"{{ {ser_block(s.body)} }}")
    if isinstance(s, Loop):
        return f"LOOP {s.count} {{ {ser_block(s.body)} }}"
    raise TypeError(f"not a statement: {s!r}")


def ser_block(body) -> str:
    return "; ".join(ser_stmt(s) for s in body)


def serialize(program: Program) -> str:
    parts = [ser_stmt(s) for s in program.body] + ["HALT"]
    return "; ".join(parts)


def pretty(program: Program) -> str:
    """Indented tree for logs and the UI."""
    lines = []

    def walk(body, depth):
        pad = "  " * depth
        for s in body:
            if isinstance(s, Loop):
                lines.append(f"{pad}LOOP {s.count}")
                walk(s.body, depth + 1)
            elif isinstance(s, If):
                c = s.cond
                lines.append(f"{pad}IF {ser_operand(c.left)} {c.op} {ser_operand(c.right)}")
                walk(s.body, depth + 1)
            else:
                lines.append(pad + ser_stmt(s))

    walk(program.body, 0)
    lines.append("HALT")
    return "\n".join(lines)
