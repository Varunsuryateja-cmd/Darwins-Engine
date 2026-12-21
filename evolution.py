"""The evolution loop (spec V1.7, Sections 12-15).

Draw order from the evolution RNG, fixed by the spec:
  1. the initial population, in index order
  then for every generation, for every offspring in index order:
  2. tournament for parent A
  3. tournament for parent B
  4. crossover decision
  5. crossover point selection (inside crossover())
  6. mutation decision
  7. mutation selection (inside mutate())
Nothing else may touch this RNG. Do not add random calls anywhere in this loop
without updating this list and the regression test.
"""
import hashlib
import random
from dataclasses import dataclass, field
from typing import List, Optional

from datasets import make_datasets, dataset_hash
from fitness import Evaluation, evaluate, rank
from generator import initial_population
from operators import crossover, mutate
from selection import tournament, elites
from vm import VM

ENGINE_VERSION = "0.6"


@dataclass(frozen=True)
class Config:
    evolution_seed: int = 1
    dataset_seed: int = 1
    population_size: int = 100
    max_generations: int = 200
    tournament_size: int = 3
    elitism: int = 2
    crossover_rate: float = 0.7
    mutation_rate: float = 0.3
    allow_store: bool = False
    oob_policy: str = "noop"


@dataclass(frozen=True)
class GenStats:
    generation: int
    best_fitness: float
    mean_fitness: float
    best_correctness: float
    best_size: int
    best_genome: str


@dataclass
class RunResult:
    config: Config
    dataset_hash: str
    history: List[GenStats] = field(default_factory=list)
    best: Optional[Evaluation] = None            # best program of the whole run
    held_out: Optional[Evaluation] = None        # best program on the held-out set
    stopped_early: bool = False

    @property
    def trajectory_hash(self) -> str:
        """Fingerprint of the whole run. Same seeds + config must give the same hash."""
        text = "|".join(f"{s.generation}:{s.best_fitness!r}:{s.best_genome}"
                        for s in self.history)
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def _stats(generation, evals):
    top = rank(evals)[0]
    mean = sum(e.fitness for e in evals) / len(evals)
    return GenStats(generation, top.fitness, mean, top.avg_correctness,
                    top.size, top.genome)


def run(config: Config, progress=None) -> RunResult:
    """Run one experiment.

    progress(stats) is called after every generation. If it returns True,
    the run stops early (this is the manual Stop control).
    """
    train, held = make_datasets(config.dataset_seed)
    rng = random.Random(config.evolution_seed)       # the ONE evolution stream
    vm = VM(allow_store=config.allow_store, oob_policy=config.oob_policy)
    result = RunResult(config=config, dataset_hash=dataset_hash(train, held))

    # Same program text always scores the same, so scores can be reused.
    # Looking up a score never touches the RNG, so this cannot change results.
    cache = {}

    def score(programs):
        out = []
        for p in programs:
            key = repr(p)
            if key not in cache:
                cache[key] = evaluate(p, train, vm)
            out.append(cache[key])
        return out

    programs = initial_population(rng, config.population_size, config.allow_store)
    evals = score(programs)

    def record(gen):
        stats = _stats(gen, evals)
        result.history.append(stats)
        top = rank(evals)[0]
        if result.best is None or top.key < result.best.key:
            result.best = top
        return progress(stats) if progress else False

    if record(0):
        result.stopped_early = True
    else:
        for gen in range(1, config.max_generations + 1):
            nxt = [e.program for e in elites(evals, config.elitism)]
            while len(nxt) < config.population_size:
                a = tournament(rng, evals, config.tournament_size).program
                b = tournament(rng, evals, config.tournament_size).program
                child = a
                if rng.random() < config.crossover_rate:
                    child = crossover(rng, a, b, config.allow_store)
                if rng.random() < config.mutation_rate:
                    child = mutate(rng, child, config.allow_store)
                nxt.append(child)
            evals = score(nxt)
            if record(gen):
                result.stopped_early = True
                break

    # Held-out check happens once, after evolution. It never influenced selection.
    result.held_out = evaluate(result.best.program, held, vm)
    return result
