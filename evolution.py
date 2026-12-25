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

Lineage (ids, parents, origin) is bookkeeping only. It never draws from the RNG,
so recording it cannot change a run.
"""
import hashlib
import random
from dataclasses import dataclass, field
from typing import List, Optional

from datasets import make_datasets, dataset_hash
from fitness import Evaluation, evaluate
from generator import initial_population
from genome import Program
from operators import crossover, mutate
from selection import tournament_index, elite_indexes
from vm import VM

ENGINE_VERSION = "0.8"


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
class Individual:
    """One genome with its family record.

    algo_id is unique inside one experiment. Elites keep their id when they are
    copied into the next generation, because they are the same program.
    origin: initial | clone | crossover | mutation | crossover+mutation
    (these are the operators that were applied, even if a retry ended in a no-change).
    """
    algo_id: int
    program: Program
    birth_generation: int
    parent_a: Optional[int] = None
    parent_b: Optional[int] = None          # set only when crossover was applied
    origin: str = "initial"
    same_as_parent_a: bool = False


@dataclass(frozen=True)
class GenStats:
    generation: int
    best_fitness: float
    mean_fitness: float
    best_correctness: float
    best_size: int
    best_genome: str
    best_algo_id: int = -1


@dataclass
class RunResult:
    config: Config
    dataset_hash: str
    history: List[GenStats] = field(default_factory=list)
    best: Optional[Evaluation] = None            # best program of the whole run
    best_individual: Optional[Individual] = None
    held_out: Optional[Evaluation] = None        # best program on the held-out set
    stopped_early: bool = False
    experiment_id: Optional[int] = None          # set when a recorder was used

    @property
    def trajectory_hash(self) -> str:
        """Fingerprint of the whole run. Same seeds + config must give the same hash."""
        text = "|".join(f"{s.generation}:{s.best_fitness!r}:{s.best_genome}"
                        for s in self.history)
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def run(config: Config, progress=None, recorder=None) -> RunResult:
    """Run one experiment.

    progress(stats) is called after every generation. If it returns True,
    the run stops early (this is the manual Stop control).

    recorder, if given, is an object with begin / generation / finish / abort
    methods (see storage.RunRecorder). It only watches; it never changes the run.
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

    try:
        if recorder:
            recorder.begin(config, train, held, result.dataset_hash)
            result.experiment_id = getattr(recorder, "experiment_id", None)

        programs = initial_population(rng, config.population_size, config.allow_store)
        pop = [Individual(i, p, 0) for i, p in enumerate(programs)]
        next_id = len(pop)
        evals = score(programs)

        def record(gen):
            order = elite_indexes(evals, len(evals))       # full ranking, best first
            top_i = order[0]
            top = evals[top_i]
            mean = sum(e.fitness for e in evals) / len(evals)
            stats = GenStats(gen, top.fitness, mean, top.avg_correctness,
                             top.size, top.genome, pop[top_i].algo_id)
            result.history.append(stats)
            if result.best is None or top.key < result.best.key:
                result.best = top
                result.best_individual = pop[top_i]
            if recorder:
                recorder.generation(gen, pop, evals, stats)
            return progress(stats) if progress else False

        if record(0):
            result.stopped_early = True
        else:
            for gen in range(1, config.max_generations + 1):
                nxt = [pop[i] for i in elite_indexes(evals, config.elitism)]
                while len(nxt) < config.population_size:
                    ia = tournament_index(rng, evals, config.tournament_size)
                    ib = tournament_index(rng, evals, config.tournament_size)
                    a, b = pop[ia], pop[ib]
                    child = a.program
                    did_cross = rng.random() < config.crossover_rate
                    if did_cross:
                        child = crossover(rng, a.program, b.program, config.allow_store)
                    did_mut = rng.random() < config.mutation_rate
                    if did_mut:
                        child = mutate(rng, child, config.allow_store)
                    if did_cross and did_mut:
                        origin = "crossover+mutation"
                    elif did_cross:
                        origin = "crossover"
                    elif did_mut:
                        origin = "mutation"
                    else:
                        origin = "clone"
                    nxt.append(Individual(
                        next_id, child, gen, a.algo_id,
                        b.algo_id if did_cross else None,
                        origin, child == a.program))
                    next_id += 1
                pop = nxt
                evals = score([ind.program for ind in pop])
                if record(gen):
                    result.stopped_early = True
                    break

        # Held-out check happens once, after evolution. It never influenced selection.
        result.held_out = evaluate(result.best.program, held, vm)
        if recorder:
            recorder.finish(result)
        return result
    except BaseException as exc:
        if recorder:
            recorder.abort(f"{type(exc).__name__}: {exc}")
        raise
