"""Turn a genome into things a person can read.

    tree_json(program)      nested dict for the tree view
    pseudo_code(program)    C-like text
    program_depth(program)  spec V1.7 Section 7.1 depth
    case_rows(...)          one row per test case: input, expected, output, ops, faults, status
    best_view(...)          everything the "Best Individual" tab shows

Nothing here changes a program or touches the random number generator.
"""
from genome import COUNTER_NAMES, If, Load, Loop, Store, Swap, ser_loc, ser_operand
from vm import correctness


def _loc(loc):
    return f"A[{ser_loc(loc)}]"


def _cond(c):
    return f"{ser_operand(c.left)} {c.op} {ser_operand(c.right)}"


# ---------------------------------------------------------------- tree view
def _node(kind, text, children=()):
    return {"kind": kind, "text": text, "children": list(children)}


def _stmt_node(s, level):
    if isinstance(s, Loop):
        name = COUNTER_NAMES[level]
        return _node("loop", f"LOOP {s.count} times  (counter {name})",
                     [_stmt_node(c, level + 1) for c in s.body])
    if isinstance(s, If):
        return _node("if", f"IF {_cond(s.cond)}", [_stmt_node(c, level) for c in s.body])
    if isinstance(s, Swap):
        return _node("swap", f"SWAP {_loc(s.a)} <-> {_loc(s.b)}")
    if isinstance(s, Load):
        return _node("load", f"LOAD R{s.reg} <- {_loc(s.loc)}")
    if isinstance(s, Store):
        return _node("store", f"STORE {_loc(s.loc)} <- R{s.reg}")
    raise TypeError(f"not a statement: {s!r}")


def tree_json(program):
    kids = [_stmt_node(s, 0) for s in program.body] + [_node("halt", "HALT")]
    return _node("program", "PROGRAM", kids)


# -------------------------------------------------------------- pseudo code
def pseudo_code(program):
    lines = []

    def block(body, level, indent):
        pad = "    " * indent
        for s in body:
            if isinstance(s, Loop):
                n = COUNTER_NAMES[level]
                lines.append(f"{pad}for ({n} = 0; {n} < {s.count}; {n}++) {{")
                block(s.body, level + 1, indent + 1)
                lines.append(f"{pad}}}")
            elif isinstance(s, If):
                lines.append(f"{pad}if ({_cond(s.cond)}) {{")
                block(s.body, level, indent + 1)
                lines.append(f"{pad}}}")
            elif isinstance(s, Swap):
                lines.append(f"{pad}swap({_loc(s.a)}, {_loc(s.b)});")
            elif isinstance(s, Load):
                lines.append(f"{pad}R{s.reg} = {_loc(s.loc)};")
            elif isinstance(s, Store):
                lines.append(f"{pad}{_loc(s.loc)} = R{s.reg};")
            else:
                raise TypeError(f"not a statement: {s!r}")

    block(program.body, 0, 0)
    lines.append("halt;")
    return "\n".join(lines)


# -------------------------------------------------------------------- depth
def program_depth(program):
    """1 + the number of LOOP and IF statements around the deepest statement.
    An empty program (only HALT) has depth 0."""
    def walk(body, d):
        deepest = 0
        for s in body:
            deepest = max(deepest, d)
            if isinstance(s, (If, Loop)):
                deepest = max(deepest, walk(s.body, d + 1))
        return deepest

    return walk(program.body, 1)


# --------------------------------------------------------------- test cases
def case_rows(program, cases, vm):
    """Run the program on every case and describe each run."""
    rows = []
    for arr in cases:
        r = vm.run(program, arr)
        c = correctness(r, arr)
        rows.append({
            "input": list(arr),
            "expected": sorted(arr),
            "output": list(r.array),
            "ops": r.ops,
            "soft_faults": r.soft_faults,
            "status": r.status,
            "correctness": c,
            "passed": r.normal and r.array == sorted(arr),
        })
    return rows


def best_view(ev, algo_id, generation, train, vm):
    """What the Best Individual tab needs for one evaluated program."""
    program = ev.program
    return {
        "algo_id": algo_id,
        "generation": generation,
        "genome": ev.genome,
        "tree": tree_json(program),
        "pseudo": pseudo_code(program),
        "size": ev.size,
        "depth": program_depth(program),
        "fitness": ev.fitness,
        "avg_correctness": ev.avg_correctness,
        "avg_ops": ev.avg_ops,
        "soft_faults": sum(ev.soft_faults),
        "train_cases": case_rows(program, train, vm),
        "held_cases": None,                     # filled in after the run ends
    }
