"""Make 1000 random programs, score each one, show the best.

This is NOT evolution. It is pure luck. Later, evolution has to beat this.
"""
import random

from generator import initial_population
from genome import pretty, serialize
from validator import program_size
from vm import VM, correctness

TRAIN = [[8, 3, 5, 1, 9, 2], [10, 2, 9, 4, 7, 1], [1, 1, 1, 1, 1, 1],
         [9, 8, 7, 6, 5, 4], [3, 1, 2, 6, 5, 4]]

rng = random.Random(123)          # change this number to get different programs
population = initial_population(rng, 1000)
vm = VM()

scored = []
for prog in population:
    total = 0.0
    for arr in TRAIN:
        total += correctness(vm.run(prog, arr), arr)
    scored.append((total / len(TRAIN), prog))

scored.sort(key=lambda t: -t[0])
best_score, best = scored[0]

print(f"Best of 1000 random programs: correctness {best_score:.2f} (1.00 = perfect)")
print(f"Size: {program_size(best)}")
print(best and pretty(best))
perfect = sum(1 for s, _ in scored if s == 1.0)
print(f"\nPrograms that sort every case perfectly: {perfect}")
avg = sum(s for s, _ in scored) / len(scored)
print(f"Average correctness of all 1000: {avg:.2f}")
