"""Random program generation (spec V1.7, Sections 14, 15).

All randomness comes from the `rng` you pass in (a random.Random instance).
Never use the global `random` module here, or runs stop being reproducible.

Programs are built so they are valid by construction, then checked with the
validator anyway. If a program still fails (for example, too big), we retry.
"""
from genome import (
    ArrayOp, Compare, Const, Counter, If, Load, Loop, Program, RegOp, Store,
    Swap, N, NUM_REGISTERS, OPERATORS,
)
from validator import validate, MAX_DEPTH

MAX_TRIES = 100


def random_loc(rng, loop_depth):
    """A location: a constant 0-5, or a counter of an enclosing loop (+/- 1)."""
    if loop_depth > 0 and rng.random() < 0.8:
        level = rng.randrange(loop_depth)          # only counters that are in scope
        offset = rng.choice((-1, 0, 0, 1))
        return Counter(level, offset)
    return Const(rng.randrange(N))


def random_operand(rng, loop_depth):
    if rng.random() < 0.8:
        return ArrayOp(random_loc(rng, loop_depth))
    return RegOp(rng.randrange(NUM_REGISTERS))


def random_compare(rng, loop_depth):
    return Compare(random_operand(rng, loop_depth),
                   rng.choice(OPERATORS),
                   random_operand(rng, loop_depth))


def random_statement(rng, depth, loop_depth, allow_store):
    """depth = depth of this statement (1 = top level)."""
    kinds = ["SWAP", "SWAP", "SWAP", "SWAP", "LOAD", "LOAD"]
    if allow_store:
        kinds.append("STORE")
    if depth < MAX_DEPTH:                          # room for a body one level deeper
        kinds += ["IF", "IF", "IF", "LOOP", "LOOP", "LOOP"]
    kind = rng.choice(kinds)

    if kind == "SWAP":
        return Swap(random_loc(rng, loop_depth), random_loc(rng, loop_depth))
    if kind == "LOAD":
        return Load(rng.randrange(NUM_REGISTERS), random_loc(rng, loop_depth))
    if kind == "STORE":
        return Store(rng.randrange(NUM_REGISTERS), random_loc(rng, loop_depth))
    if kind == "IF":
        cond = random_compare(rng, loop_depth)
        body = random_block(rng, depth + 1, loop_depth, allow_store, nonempty=True)
        return If(cond, body)
    count = rng.randint(1, 8)                      # small loops keep programs cheap
    body = random_block(rng, depth + 1, loop_depth + 1, allow_store, nonempty=True)
    return Loop(count, body)


def random_block(rng, depth, loop_depth, allow_store, nonempty):
    # Deeper blocks get shorter, so programs stay small.
    max_len = 3 if depth <= 2 else 2
    low = 1 if nonempty else 0
    n = rng.randint(low, max_len)
    return tuple(random_statement(rng, depth, loop_depth, allow_store)
                 for _ in range(n))


def random_program(rng, allow_store=False):
    """One random program. Might be invalid (too big); use generate_valid."""
    return Program(random_block(rng, 1, 0, allow_store, nonempty=False))


def generate_valid(rng, allow_store=False):
    """A random program that passes every validator check.

    Retries up to MAX_TRIES times. Each try uses the rng, so the result is
    still fully determined by the seed.
    """
    for _ in range(MAX_TRIES):
        p = random_program(rng, allow_store)
        if validate(p, allow_store):
            return p
    return Program(())                             # fallback: just HALT


def initial_population(rng, size, allow_store=False):
    """The starting crowd, generated in index order (spec Section 14)."""
    return [generate_valid(rng, allow_store) for _ in range(size)]
