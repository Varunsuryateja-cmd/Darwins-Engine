"""Run one experiment, save it to SQLite, then read it back from the database.

Usage:
    python demo_store.py                 (seed 6, 200 generations, population 100)
    python demo_store.py 5 60 50         (seed 5, 60 generations, population 50)

Every run adds one experiment to the file darwins_engine.db in this folder.
Run it twice and you will see two experiments in the list.
"""
import sys

from evolution import Config, run
from genome_parser import parse_genome
from genome import pretty
from storage import ExperimentStore

args = [int(a) for a in sys.argv[1:]]
seed = args[0] if len(args) > 0 else 6
gens = args[1] if len(args) > 1 else 200
pop = args[2] if len(args) > 2 else 100

store = ExperimentStore("darwins_engine.db")
config = Config(evolution_seed=seed, max_generations=gens, population_size=pop)

print(f"Running seed {seed}, {gens} generations, population {pop} ...")
result = run(config, recorder=store.recorder())
eid = result.experiment_id
print(f"Saved as experiment #{eid}. Trajectory hash {result.trajectory_hash}")

print("\nAll experiments in the database (newest first):")
print(f"  {'id':>3}  {'seed':>4}  {'gens':>4}  {'status':<10} {'best fitness':>12}")
for e in store.list_experiments():
    fit = "-" if e["best_fitness"] is None else f"{e['best_fitness']:.2f}"
    print(f"  {e['experiment_id']:>3}  {e['evolution_seed']:>4}  "
          f"{e['generations_completed']:>4}  {e['status']:<10} {fit:>12}")

best = store.best(eid)
print(f"\nBest genome of experiment #{eid}, read back from the database:")
print(pretty(parse_genome(best["individual"]["genome"])))
t, h = best["train"], best["held_out"]
print(f"\nTraining : fitness {t['fitness']:.2f}, correctness {t['avg_correctness']:.2f}, "
      f"soft faults {t['soft_fault_total']}")
print(f"Held-out : fitness {h['fitness']:.2f}, correctness {h['avg_correctness']:.2f}")

line = list(reversed(store.lineage(eid, best["individual"]["algo_id"])))   # oldest first
print(f"\nFamily line of the best genome: {len(line)} ancestors, back to a random start.")
print("Steps where fitness went up (oldest first):")
previous = None
for step in line:
    if previous is None or step["fitness"] > previous + 1e-9:
        print(f"  generation {step['birth_generation']:>3}  {step['origin']:<19} "
              f"fitness {step['fitness']:6.2f}")
    previous = step["fitness"] if previous is None else max(previous, step["fitness"])

problems = store.audit(eid)
print("\nAudit (reload genome, rerun it, compare every stored number):",
      "CLEAN" if not problems else problems)

print("Verify (rerun the whole experiment from its stored settings)...")
ok, stored, rerun = store.verify(eid)
print(f"  stored {stored}  rerun {rerun}  ->", "IDENTICAL" if ok else "DIFFERENT")
store.close()
