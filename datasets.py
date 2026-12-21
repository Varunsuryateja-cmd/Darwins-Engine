"""Training and held-out datasets (spec V1.7, Section 6.4).

Everything comes from dataset_seed through its OWN random.Random instance,
separate from the evolution RNG.
"""
import hashlib
import json
import random

from genome import N

TRAIN_SIZE = 40
HELD_SIZE = 100

FIXED_TRAIN = [[8, 3, 5, 1, 9, 2], [10, 2, 9, 4, 7, 1],
               [1, 1, 1, 1, 1, 1], [9, 8, 7, 6, 5, 4]]
FIXED_HELD = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]


def _random_array(rng):
    return [rng.randint(1, 10) for _ in range(N)]     # duplicates allowed


def make_datasets(dataset_seed):
    """Return (train, held_out), each a list of arrays."""
    rng = random.Random(dataset_seed)

    train = [list(a) for a in FIXED_TRAIN]
    while len(train) < TRAIN_SIZE:
        train.append(_random_array(rng))

    seen = {tuple(a) for a in train}
    held = [list(a) for a in FIXED_HELD]
    for a in held:
        if tuple(a) in seen:
            raise ValueError("a fixed held-out array appears in the training set")
    while len(held) < HELD_SIZE:
        a = _random_array(rng)
        if tuple(a) in seen:                          # redraw: never reuse a training array
            continue
        held.append(a)
    return train, held


def dataset_hash(train, held):
    """Short fingerprint so 'same training data' can be checked."""
    text = json.dumps([train, held], separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]
