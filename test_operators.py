"""Stage 4b: mutation and crossover must always give valid, reproducible children."""
import random

from genome import Program, Store, If, Loop, serialize
from generator import generate_valid
from operators import mutate, crossover, collect
from programs import bubble
from validator import validate
from vm import VM

A = [8, 3, 5, 1, 9, 2]


def has_store(body):
    return any(isinstance(s, Store) or
               (isinstance(s, (If, Loop)) and has_store(s.body)) for s in body)


def test_mutants_always_valid():
    rng = random.Random(1)
    for _ in range(3000):
        parent = generate_valid(rng)
        assert validate(mutate(rng, parent))


def test_mutants_mostly_differ_from_parent():
    rng = random.Random(2)
    changed = 0
    for _ in range(1000):
        parent = generate_valid(rng)
        changed += mutate(rng, parent) != parent
    assert changed > 900


def test_mutation_works_on_bubble_sort():
    rng = random.Random(3)
    for _ in range(500):
        child = mutate(rng, bubble())
        assert validate(child)
        VM().run(child, A)                     # must run without engine errors


def test_mutate_empty_program():
    child = mutate(random.Random(4), Program(()))
    assert validate(child) and len(child.body) == 1


def test_mutation_is_deterministic():
    p = bubble()
    a = [serialize(mutate(random.Random(7), p)) for _ in range(3)]
    assert len(set(a)) == 1
    r1, r2 = random.Random(8), random.Random(8)
    assert [serialize(mutate(r1, p)) for _ in range(20)] == \
           [serialize(mutate(r2, p)) for _ in range(20)]


def test_crossover_always_valid():
    rng = random.Random(5)
    for _ in range(3000):
        a, b = generate_valid(rng), generate_valid(rng)
        assert validate(crossover(rng, a, b))


def test_crossover_is_deterministic():
    pool = random.Random(6)
    a, b = generate_valid(pool), generate_valid(pool)
    r1, r2 = random.Random(9), random.Random(9)
    assert [serialize(crossover(r1, a, b)) for _ in range(20)] == \
           [serialize(crossover(r2, a, b)) for _ in range(20)]


def test_crossover_with_empty_parent_clones_a():
    a = bubble()
    assert crossover(random.Random(1), a, Program(())) == a
    assert crossover(random.Random(1), Program(()), a) == Program(())


def test_crossover_changes_something_often():
    rng = random.Random(10)
    changed = 0
    for _ in range(500):
        a, b = generate_valid(rng), generate_valid(rng)
        changed += crossover(rng, a, b) != a
    assert changed > 100


def test_no_store_when_disabled():
    rng = random.Random(11)
    for _ in range(1500):
        a, b = generate_valid(rng), generate_valid(rng)
        assert not has_store(mutate(rng, a).body)
        assert not has_store(crossover(rng, a, b).body)


def test_collect_counts_nested_statements():
    # P1 = LOOP > LOOP > IF > SWAP : four statements
    assert len(collect(bubble().body)) == 4
