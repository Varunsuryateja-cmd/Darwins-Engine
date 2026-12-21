"""Hand-written reference programs (spec Sections 4.2 and 20)."""
from genome import ArrayOp, Compare, Counter, If, Loop, Program, Swap, Const


def bubble(outer=5, inner=5) -> Program:
    """P1 is bubble(5, 5). P2 is bubble(5, 8)."""
    j, j1 = Counter(1, 0), Counter(1, 1)
    cmp_ = Compare(ArrayOp(j), ">", ArrayOp(j1))
    inner_loop = Loop(inner, (If(cmp_, (Swap(j, j1),)),))
    return Program((Loop(outer, (inner_loop,)),))


def nested_loops(depth: int, count: int, body) -> Program:
    """`depth` nested LOOP(count) wrapped around `body` (a tuple of statements)."""
    block = tuple(body)
    for _ in range(depth):
        block = (Loop(count, block),)
    return Program(block)


def swap_const() -> tuple:
    return (Swap(Const(0), Const(1)),)
