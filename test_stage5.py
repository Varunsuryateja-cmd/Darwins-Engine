"""Stage 5: datasets, fitness, tournament selection, elitism."""
import random
from dataclasses import replace

import pytest

from datasets import make_datasets, dataset_hash, FIXED_TRAIN, FIXED_HELD
from fitness import evaluate, evaluate_population, rank, best
from generator import generate_valid, initial_population
from genome import Program, Swap, Const
from programs import bubble, nested_loops, swap_const
from selection import tournament, elites
from vm import VM

A = [8, 3, 5, 1, 9, 2]
ONES = [1] * 6


# ---------- datasets ----------
def test_dataset_sizes_and_values():
    train, held = make_datasets(7)
    assert len(train) == 40 and len(held) == 100
    for arr in train + held:
        assert len(arr) == 6 and all(1 <= v <= 10 for v in arr)


def test_fixed_cases_present():
    train, held = make_datasets(7)
    assert train[:4] == FIXED_TRAIN
    assert held[:2] == FIXED_HELD


def test_held_out_never_matches_training():
    for seed in range(20):
        train, held = make_datasets(seed)
        assert not {tuple(a) for a in train} & {tuple(a) for a in held}


def test_dataset_seed_reproducible():
    t1, h1 = make_datasets(123)
    t2, h2 = make_datasets(123)
    assert (t1, h1) == (t2, h2)
    assert dataset_hash(t1, h1) == dataset_hash(t2, h2)


def test_different_dataset_seed_differs():
    a, b = make_datasets(1), make_datasets(2)
    assert dataset_hash(*a) != dataset_hash(*b)


# ---------- fitness ----------
def test_fitness_matches_section_11_formula():
    e = evaluate(bubble(), [A, ONES], VM())
    # ops: 96 and 87 -> average 91.5. size 6. correctness 1.0 on both.
    assert e.avg_ops == pytest.approx(91.5)
    assert e.avg_correctness == 1.0
    assert e.fitness == pytest.approx(100 - (91.5 * 0.01 + 6 * 0.1))


def test_single_case_matches_t1():
    e = evaluate(bubble(), [A], VM())
    assert round(e.fitness, 2) == 98.44          # 96 ops (see the T1 note)


def test_abnormal_case_scores_zero_and_fitness_not_negative():
    p = nested_loops(3, 16, swap_const())        # T5: budget exhausted
    e = evaluate(p, [A, ONES], VM())
    assert e.correctness == (0.0, 0.0)
    assert e.statuses == ("BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED")
    assert e.fitness == 0.0


def test_penalty_cap_never_makes_fitness_negative():
    rng = random.Random(1)
    vm = VM()
    cases = make_datasets(1)[0]
    for p in initial_population(rng, 200):
        assert evaluate(p, cases, vm).fitness >= 0.0


def test_sorter_beats_random_programs():
    train, _ = make_datasets(1)
    vm = VM()
    good = evaluate(bubble(), train, vm)
    rng = random.Random(5)
    rand = evaluate_population(initial_population(rng, 300), train, vm)
    assert good.fitness > best(rand).fitness
    assert good.avg_correctness == 1.0


def test_evaluation_is_deterministic():
    train, _ = make_datasets(1)
    a = evaluate(bubble(), train, VM())
    b = evaluate(bubble(), train, VM())
    assert a == b


# ---------- tie-breaks ----------
def _fake(base, **changes):
    return replace(base, **changes)


def test_tie_break_order():
    base = evaluate(bubble(), [A], VM())
    small = _fake(base, fitness=50.0, size=5, avg_ops=9.0, genome="b")
    big = _fake(base, fitness=50.0, size=9, avg_ops=1.0, genome="a")
    assert rank([big, small])[0] is small                      # size first
    fast = _fake(base, fitness=50.0, size=5, avg_ops=3.0, genome="z")
    assert rank([small, fast])[0] is fast                      # then ops
    first = _fake(base, fitness=50.0, size=5, avg_ops=3.0, genome="a")
    assert rank([fast, first])[0] is first                     # then genome text
    higher = _fake(base, fitness=60.0, size=99, avg_ops=99.0, genome="zzz")
    assert rank([small, higher])[0] is higher                  # fitness beats all


# ---------- selection ----------
def _pop(n=20, seed=3):
    train, _ = make_datasets(1)
    progs = initial_population(random.Random(seed), n)
    return evaluate_population(progs, train, VM())


def test_tournament_returns_population_member():
    pop = _pop()
    rng = random.Random(1)
    for _ in range(100):
        assert tournament(rng, pop) in pop


def test_tournament_is_deterministic():
    pop = _pop()
    r1, r2 = random.Random(9), random.Random(9)
    assert [tournament(r1, pop).genome for _ in range(50)] == \
           [tournament(r2, pop).genome for _ in range(50)]


def test_tournament_favors_better_programs():
    pop = _pop(30)
    ranked = rank(pop)
    rng = random.Random(4)
    wins = {}
    for _ in range(3000):
        w = tournament(rng, pop)
        wins[w.genome] = wins.get(w.genome, 0) + 1
    top = sum(wins.get(e.genome, 0) for e in ranked[:5])
    bottom = sum(wins.get(e.genome, 0) for e in ranked[-5:])
    assert top > bottom


def test_tournament_uses_exactly_k_draws():
    pop = _pop()
    r1, r2 = random.Random(5), random.Random(5)
    tournament(r1, pop, k=3)
    for _ in range(3):
        r2.randrange(len(pop))
    assert r1.random() == r2.random()


def test_elites_are_the_best_two_in_order():
    pop = _pop(30)
    top = elites(pop, 2)
    assert top == rank(pop)[:2]
    assert top[0].fitness >= top[1].fitness
