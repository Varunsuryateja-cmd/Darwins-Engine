"""Mutation and crossover (spec V1.7, Sections 14, 15).

Both operators build a child, check it with the validator, and retry if it is
invalid. After MAX_CHILD_TRIES failures the child is a clone of the parent.
All randomness comes from the rng you pass in.
"""
from genome import (
    Compare, If, Load, Loop, Program, Store, Swap, NUM_REGISTERS,
    MAX_LOOP_COUNT, OPERATORS,
)
from generator import random_loc, random_operand, random_statement
from validator import validate

MAX_CHILD_TRIES = 10


# ---------- helpers: finding and editing nodes by path ----------
# A "path" is a tuple of indexes. (2,) = third statement of the program.
# (2, 0) = first statement inside the body of that third statement.

def collect(body, loop_depth=0, depth=1, prefix=()):
    """List every statement as (path, loops_around_it, depth)."""
    out = []
    for i, s in enumerate(body):
        path = prefix + (i,)
        out.append((path, loop_depth, depth))
        if isinstance(s, If):
            out += collect(s.body, loop_depth, depth + 1, path)
        elif isinstance(s, Loop):
            out += collect(s.body, loop_depth + 1, depth + 1, path)
    return out


def get_stmt(body, path):
    s = body[path[0]]
    return s if len(path) == 1 else get_stmt(s.body, path[1:])


def update_at(body, path, fn):
    """Rebuild `body` with the statement at `path` replaced by fn(statement).

    fn returns a tuple of statements: () deletes, (x,) replaces,
    (s, x) inserts x after s.
    """
    i = path[0]
    s = body[i]
    if len(path) == 1:
        return body[:i] + tuple(fn(s)) + body[i + 1:]
    inner = update_at(s.body, path[1:], fn)
    if isinstance(s, If):
        s = If(s.cond, inner)
    else:
        s = Loop(s.count, inner)
    return body[:i] + (s,) + body[i + 1:]


# ---------- mutation ----------
def _new_count(rng, old):
    if rng.random() < 0.5:
        return rng.randint(1, MAX_LOOP_COUNT)
    return max(1, min(MAX_LOOP_COUNT, old + rng.choice((-2, -1, 1, 2))))


def _point(rng, s, loop_depth):
    """Change one small thing inside a statement."""
    if isinstance(s, Loop):
        return Loop(_new_count(rng, s.count), s.body)
    if isinstance(s, If):
        c = s.cond
        which = rng.randrange(3)
        if which == 0:
            c = Compare(c.left, rng.choice(OPERATORS), c.right)
        elif which == 1:
            c = Compare(random_operand(rng, loop_depth), c.op, c.right)
        else:
            c = Compare(c.left, c.op, random_operand(rng, loop_depth))
        return If(c, s.body)
    if isinstance(s, Swap):
        if rng.random() < 0.5:
            return Swap(random_loc(rng, loop_depth), s.b)
        return Swap(s.a, random_loc(rng, loop_depth))
    # Load or Store
    if rng.random() < 0.5:
        return type(s)(rng.randrange(NUM_REGISTERS), s.loc)
    return type(s)(s.reg, random_loc(rng, loop_depth))


def _mutate_once(rng, program, allow_store):
    slots = collect(program.body)
    if not slots:                                   # empty program: grow it
        return Program((random_statement(rng, 1, 0, allow_store),))
    path, loop_depth, depth = rng.choice(slots)
    kind = rng.choices(("point", "replace", "insert", "delete"),
                       weights=(5, 2, 2, 1))[0]
    if kind == "point":
        fn = lambda s: (_point(rng, s, loop_depth),)
    elif kind == "replace":
        fn = lambda s: (random_statement(rng, depth, loop_depth, allow_store),)
    elif kind == "insert":
        fn = lambda s: (s, random_statement(rng, depth, loop_depth, allow_store))
    else:
        fn = lambda s: ()
    return Program(update_at(program.body, path, fn))


def mutate(rng, program, allow_store=False):
    """A valid mutated copy of `program`, or `program` itself if all tries fail."""
    for _ in range(MAX_CHILD_TRIES):
        child = _mutate_once(rng, program, allow_store)
        if child != program and validate(child, allow_store):
            return child
    return program


# ---------- crossover ----------
def crossover(rng, a, b, allow_store=False):
    """Copy parent A, replacing one subtree with a same-type subtree from B.

    Same type means Loop for Loop, If for If, Swap for Swap, and so on.
    HALT is never exchanged (it is not a statement).
    """
    slots_a = collect(a.body)
    slots_b = collect(b.body)
    if not slots_a or not slots_b:
        return a
    for _ in range(MAX_CHILD_TRIES):
        path_a, _, _ = rng.choice(slots_a)
        kind = type(get_stmt(a.body, path_a))
        matches = [p for p, _, _ in slots_b
                   if type(get_stmt(b.body, p)) is kind]
        if not matches:
            continue
        path_b = rng.choice(matches)
        piece = get_stmt(b.body, path_b)
        child = Program(update_at(a.body, path_a, lambda s: (piece,)))
        if validate(child, allow_store):
            return child
    return a
