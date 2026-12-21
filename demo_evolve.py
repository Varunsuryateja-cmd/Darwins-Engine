"""Run one evolution experiment and watch the best fitness climb.

Usage:
    python demo_evolve.py                       (seed 1, 200 generations)
    python demo_evolve.py 5                     (seed 5)
    python demo_evolve.py 5 50                  (seed 5, 50 generations)
    python demo_evolve.py 5 50 60               (seed 5, 50 generations, population 60)
"""
import sys
import time

from evolution import Config, run
from genome import pretty

args = [int(a) for a in sys.argv[1:]]
seed = args[0] if len(args) > 0 else 1
gens = args[1] if len(args) > 1 else 200
pop = args[2] if len(args) > 2 else 100

config = Config(evolution_seed=seed, max_generations=gens, population_size=pop)
print(f"Seed {seed}, {gens} generations, population {pop}")
print("(the bubble sort you wrote by hand scores about 98.5)\n")

start = time.time()


def show(stats):
    if stats.generation % 10 == 0 or stats.generation == gens:
        print(f"gen {stats.generation:4d}  best {stats.best_fitness:6.2f}  "
              f"mean {stats.mean_fitness:6.2f}  correctness {stats.best_correctness:.2f}  "
              f"size {stats.best_size}")
    return False


result = run(config, progress=show)
print(f"\nDone in {time.time() - start:.1f} seconds.")
print(f"Trajectory hash: {result.trajectory_hash}  (same seed gives the same hash)")

b = result.best
print(f"\nBest program: fitness {b.fitness:.2f}, size {b.size}, "
      f"training correctness {b.avg_correctness:.2f}")
print(pretty(b.program))

h = result.held_out
print(f"\nHeld-out test (100 arrays never used in selection):")
print(f"  correctness {h.avg_correctness:.2f}, fitness {h.fitness:.2f}")
