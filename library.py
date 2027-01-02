"""Read-only views of saved experiments, for the screen (Stage 9, step 3).

Everything here only reads the database (and reruns saved genomes). Nothing here
touches the random number generator or changes a saved experiment.
"""
import datetime
from contextlib import closing

import ablation
from evolution import Config
from fitness import evaluate
from genome_parser import parse_genome
from render import best_view, case_rows, program_depth, pseudo_code, tree_json
from storage import ExperimentStore
from vm import VM

HIST_BINS = 20
FINISHED = ("completed", "stopped")


def list_experiments(db_path):
    with closing(ExperimentStore(db_path)) as store:
        out = []
        for e in store.list_experiments():
            out.append({
                "experiment_id": e["experiment_id"],
                "status": e["status"],
                "created_at": e["created_at"],
                "evolution_seed": e["evolution_seed"],
                "dataset_seed": e["dataset_seed"],
                "population_size": e["population_size"],
                "max_generations": e["max_generations"],
                "generations_completed": e["generations_completed"],
                "allow_store": bool(e["allow_store"]),
                "oob_policy": e["oob_policy"],
                "best_fitness": e["best_fitness"],
            })
        return out


def _elapsed(e):
    try:
        a = datetime.datetime.fromisoformat(e["created_at"])
        b = datetime.datetime.fromisoformat(e["finished_at"])
        return max(0.0, (b - a).total_seconds())
    except (TypeError, ValueError):
        return 0.0


def saved_view(db_path, experiment_id):
    """The same data the live screen uses, rebuilt from the database."""
    with closing(ExperimentStore(db_path)) as store:
        e = store.get_experiment(experiment_id)
        cfg = store.config(experiment_id)
        train, held = store.datasets(experiment_id)
        hist = store.history(experiment_id)
        history = [[g["generation"], g["best_fitness"], g["mean_fitness"],
                    g["best_correctness"], g["best_size"]] for g in hist]

        bins = [0] * HIST_BINS
        if hist:
            for row in store.population(experiment_id, hist[-1]["generation"]):
                bins[min(HIST_BINS - 1, max(0, int(row["fitness"] // 5)))] += 1
        else:
            bins = None

        best, view, summary = store.best(experiment_id), None, None
        if best is not None:
            ind = best["individual"]
            program = parse_genome(ind["genome"])
            vm = VM(allow_store=cfg.allow_store, oob_policy=cfg.oob_policy)
            ev = evaluate(program, train, vm)
            view = best_view(ev, ind["algo_id"], ind["birth_generation"], train, vm)
            if best["held_out"] is not None:
                view["held_cases"] = case_rows(program, held, vm)
                summary = {
                    "experiment_id": experiment_id,
                    "trajectory_hash": e["trajectory_hash"],
                    "best_fitness": best["train"]["fitness"],
                    "held_out_correctness": best["held_out"]["avg_correctness"],
                    "held_out_fitness": best["held_out"]["fitness"],
                }

        last = history[-1] if history else None
        log = [
            f"Opened experiment #{experiment_id} from the database (read only).",
            f"Status: {e['status']}.  Created: {e['created_at']}",
            f"Evolution seed {e['evolution_seed']}, dataset seed {e['dataset_seed']}, "
            f"Python {e['python_version']}, engine {e['engine_version']}.",
            f"Generations completed: {e['generations_completed']} of {e['max_generations']}.",
        ]
        if e["trajectory_hash"]:
            log.append(f"Trajectory hash: {e['trajectory_hash']}")
        if e["failure_reason"]:
            log.append(f"ERROR: {e['failure_reason']}")
        snap = {
            "state": "saved", "saved": True, "status": e["status"],
            "run_serial": -experiment_id,
            "experiment_id": experiment_id,
            "config": {
                "population_size": cfg.population_size, "max_generations": cfg.max_generations,
                "mutation_rate_pct": round(cfg.mutation_rate * 100, 6),
                "crossover_rate_pct": round(cfg.crossover_rate * 100, 6),
                "evolution_seed": cfg.evolution_seed, "dataset_seed": cfg.dataset_seed,
                "allow_store": cfg.allow_store, "oob_policy": cfg.oob_policy,
            },
            "population_size": cfg.population_size,
            "max_generations": e["generations_completed"] or cfg.max_generations,
            "generation": None if last is None else last[0],
            "best_fitness": None if last is None else last[1],
            "mean_fitness": None if last is None else last[2],
            "best_correctness": None if last is None else last[3],
            "best_size": None if last is None else last[4],
            "best_depth": None if view is None else view["depth"],
            "best_ops": None if view is None else view["avg_ops"],
            "best_faults": None if view is None else view["soft_faults"],
            "best_cases": None if view is None else len(view["train_cases"]),
            "best_version": 1 if view is not None else 0,
            "hist_bins": bins,
            "history": history,
            "log": log,
            "elapsed": _elapsed(e),
            "error": e["failure_reason"],
            "summary": summary,
        }
        return {"snap": snap, "best": view}


def population_rows(db_path, experiment_id, generation):
    with closing(ExperimentStore(db_path)) as store:
        store.get_experiment(experiment_id)            # KeyError if there is no such run
        rows = store.population(experiment_id, generation)
        return [{
            "rank": i + 1, "algo_id": r["algo_id"], "fitness": r["fitness"],
            "correctness": r["avg_correctness"], "avg_ops": r["avg_ops"],
            "size": r["size"], "soft_faults": r["soft_fault_total"],
            "origin": r["origin"], "parent_a": r["parent_a"], "parent_b": r["parent_b"],
        } for i, r in enumerate(rows)]


def individual_view(db_path, experiment_id, algo_id):
    with closing(ExperimentStore(db_path)) as store:
        ind = store.individual(experiment_id, algo_id)
        if ind is None:
            raise KeyError(f"no individual {algo_id} in experiment {experiment_id}")
        program = parse_genome(ind["genome"])
        ev = store.evaluation(experiment_id, algo_id, "train")
        return {
            "algo_id": algo_id, "genome": ind["genome"], "size": ind["size"],
            "depth": program_depth(program), "origin": ind["origin"],
            "parent_a": ind["parent_a"], "parent_b": ind["parent_b"],
            "birth_generation": ind["birth_generation"],
            "fitness": None if ev is None else ev["fitness"],
            "pseudo": pseudo_code(program), "tree": tree_json(program),
        }


def verify(db_path, experiment_id):
    with closing(ExperimentStore(db_path)) as store:
        e = store.get_experiment(experiment_id)
        if e["status"] not in FINISHED:
            raise ValueError("Only finished experiments can be verified.")
        ok, stored, rerun = store.verify(experiment_id)
        return {"matches": ok, "stored_hash": stored, "rerun_hash": rerun,
                "python": e["python_version"]}


def audit(db_path, experiment_id):
    with closing(ExperimentStore(db_path)) as store:
        e = store.get_experiment(experiment_id)
        if e["status"] not in FINISHED:
            raise ValueError("Only finished experiments can be audited.")
        return {"problems": store.audit(experiment_id)}


def list_ablations(db_path):
    with closing(ExperimentStore(db_path)) as store:
        return ablation.list_all(store)


def ablation_result(db_path, ablation_id):
    with closing(ExperimentStore(db_path)) as store:
        return ablation.result(store, ablation_id)
