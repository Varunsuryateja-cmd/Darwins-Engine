"""Mutate the hand-written bubble sort a few times and see what changes."""
import random

from genome import serialize
from operators import mutate, crossover
from programs import bubble
from vm import VM, correctness

TEST = [[8, 3, 5, 1, 9, 2], [9, 8, 7, 6, 5, 4], [3, 1, 2, 6, 5, 4]]


def score(prog):
    vm = VM()
    return sum(correctness(vm.run(prog, a), a) for a in TEST) / len(TEST)


rng = random.Random(2026)        # change this number to see different mutants
parent = bubble()
print("PARENT   ", f"score {score(parent):.2f}")
print("         ", serialize(parent))

print("\n--- 5 mutants ---")
for k in range(5):
    child = mutate(rng, parent)
    print(f"MUTANT {k + 1}", f"score {score(child):.2f}")
    print("         ", serialize(child))

other = bubble(2, 7)
print("\n--- crossover: bubble(5,5) x bubble(2,7) ---")
print("(about half of all crossovers copy an identical piece, so the child equals")
print(" the parent. Showing only children that differ.)")
shown = 0
for _ in range(100):
    child = crossover(rng, parent, other)
    if child == parent:
        continue
    shown += 1
    print(f"CHILD {shown} ", f"score {score(child):.2f}")
    print("         ", serialize(child))
    if shown == 4:
        break
