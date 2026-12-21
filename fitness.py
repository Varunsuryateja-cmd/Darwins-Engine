"""Fitness across many cases (spec V1.7, Sections 10, 11).

    reward  = average_correctness * 100
    penalty = min(average_operations * 0.01 + program_size * 0.1, reward)
    fitness = reward - penalty          (never negative)

Tie-break between equal fitness: lower size, then lower average operations,
then the lexicographically smaller canonical genome string.
"""
from dataclasses import dataclass

from genome import Program, serialize
from validator import program_size
from vm import correctness


@dataclass(frozen=True)
class Evaluation:
    program: Program
    genome: str                 # canonical serialization
    size: int
    fitness: float
    avg_correctness: float
    avg_ops: float
    correctness: tuple          # per case
    ops: tuple                  # per case
    soft_faults: tuple          # per case
    statuses: tuple             # per case: "HALT" or the abnormal reason

    @property
    def key(self):
        """Sort key: smaller is better. Used everywhere fitness is compared."""
        return (-self.fitness, self.size, self.avg_ops, self.genome)


def evaluate(program, cases, vm):
    """Run `program` on every case and aggregate (equal weight per case)."""
    corr, ops, faults, statuses = [], [], [], []
    for arr in cases:
        r = vm.run(program, arr)
        corr.append(correctness(r, arr))
        ops.append(r.ops)
        faults.append(r.soft_faults)
        statuses.append(r.status)

    n = len(cases)
    avg_corr = sum(corr) / n
    avg_ops = sum(ops) / n
    size = program_size(program)

    reward = avg_corr * 100
    penalty = min(avg_ops * 0.01 + size * 0.1, reward)
    return Evaluation(
        program=program, genome=serialize(program), size=size,
        fitness=reward - penalty, avg_correctness=avg_corr, avg_ops=avg_ops,
        correctness=tuple(corr), ops=tuple(ops), soft_faults=tuple(faults),
        statuses=tuple(statuses),
    )


def evaluate_population(programs, cases, vm):
    return [evaluate(p, cases, vm) for p in programs]


def rank(evals):
    """Best first, with the deterministic tie-break."""
    return sorted(evals, key=lambda e: e.key)


def best(evals):
    return min(evals, key=lambda e: e.key)
