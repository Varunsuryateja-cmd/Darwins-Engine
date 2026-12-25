"""Reproducibility regression test (spec V1.7, Section 14).

Each number below is the trajectory hash of a small run, recorded before Stage 8
was added. If one of these tests fails, a change you made altered the results of
evolution. Either undo the change, or (if you meant to change evolution) update
the hash and raise ENGINE_VERSION in evolution.py so old experiments are not
mistaken for new ones.

These hashes were recorded on Python 3.13. If one fails on a different Python
version while the code is untouched, Python's random module behaves differently
there. That is worth knowing, so do not just edit the number.
"""
from dataclasses import replace

import pytest

from evolution import Config, run

BASE = Config(evolution_seed=1, dataset_seed=1, population_size=20, max_generations=8)

PINNED = {
    "baseline": (BASE, "bffd8aab61de6c38"),
    "store_on": (replace(BASE, allow_store=True), "98a9f42b1e8b70e0"),
    "terminate": (replace(BASE, oob_policy="terminate"), "56bb552346d7851c"),
    "seed7_pop30": (replace(BASE, evolution_seed=7, population_size=30,
                            max_generations=12), "b8733a9271b270f1"),
}


@pytest.mark.parametrize("name", list(PINNED))
def test_trajectory_hash_is_pinned(name):
    config, expected = PINNED[name]
    assert run(config).trajectory_hash == expected
