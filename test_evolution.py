"""Stage 6: the loop must run, improve safely, and be exactly reproducible."""
from dataclasses import replace

from evolution import Config, run
from validator import validate

SMALL = Config(evolution_seed=1, dataset_seed=1, population_size=20, max_generations=8)


def test_same_seeds_same_trajectory():
    a, b = run(SMALL), run(SMALL)
    assert a.trajectory_hash == b.trajectory_hash
    assert [s.best_fitness for s in a.history] == [s.best_fitness for s in b.history]
    assert [s.best_genome for s in a.history] == [s.best_genome for s in b.history]


def test_different_evolution_seed_different_trajectory():
    a = run(SMALL)
    b = run(replace(SMALL, evolution_seed=2))
    assert a.trajectory_hash != b.trajectory_hash


def test_dataset_seed_changes_data_hash():
    a = run(replace(SMALL, max_generations=1))
    b = run(replace(SMALL, max_generations=1, dataset_seed=2))
    assert a.dataset_hash != b.dataset_hash


def test_best_fitness_never_goes_down():
    # Elitism keeps the best programs, so the best score can only hold or rise.
    r = run(replace(SMALL, max_generations=15))
    fits = [s.best_fitness for s in r.history]
    assert all(b >= a for a, b in zip(fits, fits[1:]))


def test_history_length_and_best_valid():
    r = run(SMALL)
    assert len(r.history) == SMALL.max_generations + 1       # generation 0 plus 8
    assert validate(r.best.program)


def test_held_out_is_evaluated_after_the_run():
    r = run(SMALL)
    assert len(r.held_out.correctness) == 100
    assert r.held_out.program == r.best.program


def test_manual_stop():
    r = run(SMALL, progress=lambda s: s.generation >= 3)
    assert r.stopped_early and len(r.history) == 4


def test_store_ablation_runs_from_config_alone():
    r = run(replace(SMALL, allow_store=True, max_generations=4))
    assert validate(r.best.program, allow_store=True)


def test_terminate_policy_runs_from_config_alone():
    r = run(replace(SMALL, oob_policy="terminate", max_generations=4))
    assert len(r.history) == 5
