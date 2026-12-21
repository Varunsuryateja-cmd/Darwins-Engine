"""Stage 4a: random generation must always be valid and reproducible."""
import random

from genome import Store, If, Loop, Swap, serialize
from generator import generate_valid, initial_population
from validator import validate
from vm import VM

A = [8, 3, 5, 1, 9, 2]


def has_node(body, kind):
    for s in body:
        if isinstance(s, kind):
            return True
        if isinstance(s, (If, Loop)) and has_node(s.body, kind):
            return True
    return False


def test_random_programs_always_valid():
    rng = random.Random(1)
    for _ in range(5000):
        p = generate_valid(rng)
        assert validate(p), serialize(p)


def test_random_programs_always_run():
    # Valid programs must never crash the VM (no EngineError).
    rng = random.Random(2)
    vm = VM()
    for _ in range(2000):
        r = vm.run(generate_valid(rng), A)
        assert r.ops <= 500


def test_same_seed_same_programs():
    a = [serialize(p) for p in initial_population(random.Random(42), 50)]
    b = [serialize(p) for p in initial_population(random.Random(42), 50)]
    assert a == b


def test_different_seed_different_programs():
    a = [serialize(p) for p in initial_population(random.Random(1), 50)]
    b = [serialize(p) for p in initial_population(random.Random(2), 50)]
    assert a != b


def test_no_store_when_disabled():
    rng = random.Random(3)
    for _ in range(3000):
        assert not has_node(generate_valid(rng, allow_store=False).body, Store)


def test_store_appears_when_enabled():
    rng = random.Random(4)
    assert any(has_node(generate_valid(rng, allow_store=True).body, Store)
               for _ in range(500))


def test_population_has_variety():
    pop = initial_population(random.Random(5), 200)
    assert any(has_node(p.body, Loop) for p in pop)
    assert any(has_node(p.body, If) for p in pop)
    assert any(has_node(p.body, Swap) for p in pop)
    assert len({serialize(p) for p in pop}) > 100
