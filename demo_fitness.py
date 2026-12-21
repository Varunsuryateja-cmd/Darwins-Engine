"""See fitness and selection on real numbers. Still no evolution."""
import random

from datasets import make_datasets, dataset_hash
from fitness import evaluate, evaluate_population, rank
from generator import initial_population
from programs import bubble
from selection import tournament, elites
from vm import VM

train, held = make_datasets(dataset_seed=1)
print(f"Training arrays: {len(train)}, held-out arrays: {len(held)}")
print(f"Dataset hash: {dataset_hash(train, held)}")
print("First 5 training arrays:", train[:5])

vm = VM()

sorter = evaluate(bubble(), train, vm)
print("\nHand-written bubble sort on the training set:")
print(f"  correctness {sorter.avg_correctness:.2f}, avg ops {sorter.avg_ops:.1f}, "
      f"size {sorter.size}, FITNESS {sorter.fitness:.2f}")

rng = random.Random(123)
programs = initial_population(rng, 100)
evals = evaluate_population(programs, train, vm)
ordered = rank(evals)

print("\n100 random programs:")
print(f"  best fitness  {ordered[0].fitness:.2f}")
print(f"  median fitness {ordered[50].fitness:.2f}")
print(f"  worst fitness {ordered[-1].fitness:.2f}")

print("\nElites (copied unchanged into the next generation):")
for e in elites(evals):
    print(f"  fitness {e.fitness:.2f}, size {e.size}")

wins = {}
for _ in range(1000):
    w = tournament(rng, evals)
    wins[w.genome] = wins.get(w.genome, 0) + 1
best_wins = wins.get(ordered[0].genome, 0)
worst_wins = wins.get(ordered[-1].genome, 0)
print("\n1000 tournaments (pick 3 at random, best wins):")
print(f"  best program was chosen as a parent  {best_wins} times")
print(f"  worst program was chosen as a parent {worst_wins} times")
print("  (fair share would be 10 each. Better programs get more children.)")
