"""Interpreter / VM (spec V1.7, Sections 4, 8, 9) plus per-case scoring (Sections 10, 11)."""
from dataclasses import dataclass, field
from typing import List

from genome import (
    ArrayOp, Const, Counter, If, Load, Loop, Program, RegOp, Store, Swap,
    N, NUM_REGISTERS, MAX_COUNTER_LEVELS,
)
from validator import validate, program_size

MAX_OPS = 500

STATUS_HALT = "HALT"
STATUS_BUDGET = "BUDGET_EXHAUSTED"
STATUS_OOB = "OUT_OF_BOUNDS"


class EngineError(Exception):
    """An invalid genome reached the VM, or an internal invariant failed."""


class _Abort(Exception):
    def __init__(self, status):
        self.status = status


@dataclass
class ExecResult:
    status: str
    ops: int
    soft_faults: int
    array: List[int]
    registers: List[int]

    @property
    def normal(self) -> bool:
        return self.status == STATUS_HALT


class VM:
    def __init__(self, allow_store=False, oob_policy="noop", max_ops=MAX_OPS):
        if oob_policy not in ("noop", "terminate"):
            raise ValueError("oob_policy must be 'noop' or 'terminate'")
        self.allow_store = allow_store
        self.oob_policy = oob_policy
        self.max_ops = max_ops

    # -- public --
    def run(self, program: Program, input_array) -> ExecResult:
        check = validate(program, allow_store=self.allow_store)
        if not check:
            raise EngineError(f"invalid genome reached VM: [{check.check}] {check.message}")
        if len(input_array) != N:
            raise EngineError(f"input length {len(input_array)} != {N}")

        self._arr = list(input_array)           # fresh copy per case
        self._regs = [0] * NUM_REGISTERS        # reset per case
        self._counters = [0] * MAX_COUNTER_LEVELS
        self._ops = 0
        self._faults = 0

        status = STATUS_HALT
        try:
            self._block(program.body, 0)
            self._tick()                        # HALT
        except _Abort as a:
            status = a.status
        return ExecResult(status, self._ops, self._faults, self._arr, self._regs)

    # -- helpers --
    def _tick(self):
        if self._ops >= self.max_ops:
            raise _Abort(STATUS_BUDGET)
        self._ops += 1

    def _resolve(self, loc):
        """Return a valid index, or None if out of bounds."""
        if isinstance(loc, Const):
            idx = loc.index
        else:
            idx = self._counters[loc.level] + loc.offset
        return idx if 0 <= idx < N else None

    def _fault(self):
        """Called when an instruction hit an invalid location. Cost already paid."""
        self._faults += 1
        if self.oob_policy == "terminate":
            raise _Abort(STATUS_OOB)

    def _block(self, body, loop_depth):
        for s in body:
            if isinstance(s, Load):
                self._tick()
                idx = self._resolve(s.loc)
                if idx is None:
                    self._fault()
                else:
                    self._regs[s.reg] = self._arr[idx]
            elif isinstance(s, Store):
                self._tick()
                idx = self._resolve(s.loc)
                if idx is None:
                    self._fault()
                else:
                    self._arr[idx] = self._regs[s.reg]
            elif isinstance(s, Swap):
                self._tick()
                a, b = self._resolve(s.a), self._resolve(s.b)
                if a is None or b is None:
                    self._fault()
                else:
                    self._arr[a], self._arr[b] = self._arr[b], self._arr[a]
            elif isinstance(s, If):
                self._tick()                    # the IF
                self._tick()                    # its COMPARE
                if self._eval(s.cond):
                    self._block(s.body, loop_depth)
            elif isinstance(s, Loop):
                self._tick()                    # entry
                for it in range(s.count):
                    self._tick()                # start of each iteration
                    self._counters[loop_depth] = it
                    self._block(s.body, loop_depth + 1)
            else:
                raise EngineError(f"unknown node {s!r}")

    def _value(self, operand):
        if isinstance(operand, RegOp):
            return self._regs[operand.reg]
        idx = self._resolve(operand.loc)
        return None if idx is None else self._arr[idx]

    def _eval(self, c) -> bool:
        a, b = self._value(c.left), self._value(c.right)
        if a is None or b is None:
            self._fault()                       # one soft fault per instruction
            return False
        return {
            "<": a < b, ">": a > b, "<=": a <= b,
            ">=": a >= b, "==": a == b, "!=": a != b,
        }[c.op]


# ---- scoring ----
def correctness(result: ExecResult, input_array) -> float:
    """Section 10. Abnormal termination or a non-permutation scores 0.0."""
    if not result.normal:
        return 0.0
    if sorted(result.array) != sorted(input_array):
        return 0.0
    out = result.array
    good = sum(1 for k in range(N - 1) if out[k] <= out[k + 1])
    return good / (N - 1)


def case_fitness(correct: float, ops: float, size: int) -> float:
    """Section 11 formula applied to a single case."""
    reward = correct * 100
    penalty = min(ops * 0.01 + size * 0.1, reward)
    return reward - penalty
