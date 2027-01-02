"""Ablation experiments (spec V1.7, Sections 6.3, 8.2, 21 criterion 18).

An ablation runs the same experiment under different rules and compares the results.
Every variant runs on the same list of evolution seeds and the same dataset, so the
only difference between the groups is the rule being tested.

Variants:
    baseline    STORE off, out-of-bounds instructions are skipped (soft fault)
    store_on    STORE allowed
    terminate   the first out-of-bounds access ends the run of that case (V1.6 behavior)

Each run is a normal experiment saved in the database, so it can be opened, verified
and audited like any other. This file only decides which runs to make and in what order.
It never touches the engine's random numbers.
"""
import json
import statistics
import threading
import time

from evolution import Config, run
from storage import ExperimentStore, _now

VARIANTS = {
    "baseline": {"label": "Baseline (STORE off, soft faults)", "allow_store": False, "oob_policy": "noop"},
    "store_on": {"label": "STORE allowed", "allow_store": True, "oob_policy": "noop"},
    "terminate": {"label": "Out-of-bounds terminates", "allow_store": False, "oob_policy": "terminate"},
}
RUNNING = ("running", "stopping")
EPS = 1e-9


class AblationBusy(Exception):
    """An ablation is already running."""


class AblationRunner:
    def __init__(self, db_path):
        self.db_path = db_path
        self.lock = threading.Lock()
        self.state = "idle"             # idle | running | stopping | finished | stopped | failed
        self.thread = None
        self.stop_requested = False
        self._reset()

    def _reset(self):
        self.ablation_id = None
        self.plan = []
        self.done = 0
        self.current = None
        self.error = None
        self.t_start = None
        self.t_end = None

    def running(self):
        with self.lock:
            return self.state in RUNNING

    # ------------------------------------------------------------------ controls
    def start(self, seeds, variants, population_size, max_generations, dataset_seed):
        with self.lock:
            if self.state in RUNNING:
                raise AblationBusy("An ablation is already running.")
            self._reset()
            self.stop_requested = False
            self.plan = [(v, s) for v in variants for s in seeds]
            self.state = "running"
            self.t_start = time.time()
            base = dict(seeds=list(seeds), variants=list(variants), population_size=population_size,
                        max_generations=max_generations, dataset_seed=dataset_seed)
            self.thread = threading.Thread(target=self._worker, args=(list(self.plan), base), daemon=True)
            self.thread.start()

    def stop(self):
        with self.lock:
            if self.state == "running":
                self.state = "stopping"
                self.stop_requested = True

    # ------------------------------------------------------------------- worker
    def _worker(self, plan, base):
        store = None
        status = "completed"
        try:
            store = ExperimentStore(self.db_path)        # the connection lives in this thread
            aid = store.conn.execute(
                """INSERT INTO ablations (created_at, status, population_size, max_generations,
                                          dataset_seed, seeds_json, variants_json)
                   VALUES (?, 'running', ?, ?, ?, ?, ?)""",
                (_now(), base["population_size"], base["max_generations"], base["dataset_seed"],
                 json.dumps(base["seeds"]), json.dumps(base["variants"]))).lastrowid
            store.conn.commit()
            with self.lock:
                self.ablation_id = aid
            for variant, seed in plan:
                with self.lock:
                    if self.stop_requested:
                        break
                    self.current = {"variant": variant, "seed": seed, "generation": 0,
                                    "max_generations": base["max_generations"]}
                v = VARIANTS[variant]
                cfg = Config(evolution_seed=seed, dataset_seed=base["dataset_seed"],
                             population_size=base["population_size"],
                             max_generations=base["max_generations"],
                             allow_store=v["allow_store"], oob_policy=v["oob_policy"])
                result = run(cfg, progress=self._progress, recorder=store.recorder())
                store.conn.execute("INSERT INTO ablation_runs VALUES (?,?,?,?)",
                                   (aid, variant, seed, result.experiment_id))
                store.conn.commit()
                with self.lock:
                    self.done += 1
                    if result.stopped_early:
                        break
            with self.lock:
                if self.stop_requested:
                    status = "stopped"
            store.conn.execute("UPDATE ablations SET status = ? WHERE ablation_id = ?", (status, aid))
            store.conn.commit()
            with self.lock:
                self.state = "stopped" if status == "stopped" else "finished"
        except Exception as exc:                          # noqa: BLE001 - shown to the user
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.state = "failed"
            try:
                if store is not None and self.ablation_id is not None:
                    store.conn.execute("UPDATE ablations SET status = 'failed' WHERE ablation_id = ?",
                                       (self.ablation_id,))
                    store.conn.commit()
            except Exception:                             # noqa: BLE001
                pass
        finally:
            with self.lock:
                self.t_end = time.time()
                self.current = None
            if store is not None:
                store.close()

    def _progress(self, stats):
        with self.lock:
            if self.current is not None:
                self.current["generation"] = stats.generation
            return self.stop_requested

    # ----------------------------------------------------------------- snapshot
    def snapshot(self):
        with self.lock:
            end = self.t_end if self.t_end is not None else time.time()
            return {
                "state": self.state,
                "ablation_id": self.ablation_id,
                "total": len(self.plan),
                "done": self.done,
                "current": None if self.current is None else dict(self.current),
                "error": self.error,
                "elapsed": 0.0 if self.t_start is None else max(0.0, end - self.t_start),
                "variants": [{"key": k, "label": v["label"]} for k, v in VARIANTS.items()],
            }


# ---------------------------------------------------------------------- results
def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def result(store, ablation_id):
    """Per-run rows and per-variant summary for one saved ablation."""
    row = store.conn.execute("SELECT * FROM ablations WHERE ablation_id = ?", (ablation_id,)).fetchone()
    if row is None:
        raise KeyError(f"no ablation {ablation_id}")
    meta = dict(row)
    variants = json.loads(meta.pop("variants_json"))
    meta["seeds"] = json.loads(meta.pop("seeds_json"))
    meta["variants"] = variants

    runs = []
    for r in store.conn.execute(
            "SELECT * FROM ablation_runs WHERE ablation_id = ? ORDER BY rowid", (ablation_id,)):
        e = store.get_experiment(r["experiment_id"])
        best = store.best(r["experiment_id"]) if e["status"] == "completed" else None
        item = {"variant": r["variant"], "seed": r["evolution_seed"],
                "experiment_id": r["experiment_id"], "status": e["status"],
                "best_fitness": None, "train_correctness": None, "held_correctness": None,
                "held_fitness": None, "size": None}
        if best is not None:
            item.update(best_fitness=best["train"]["fitness"],
                        train_correctness=best["train"]["avg_correctness"],
                        size=best["train"]["size"])
            if best["held_out"] is not None:
                item.update(held_correctness=best["held_out"]["avg_correctness"],
                            held_fitness=best["held_out"]["fitness"])
        runs.append(item)

    summary = []
    for v in variants:
        done = [r for r in runs if r["variant"] == v and r["status"] == "completed"
                and r["best_fitness"] is not None]
        fit = [r["best_fitness"] for r in done]
        held = [r["held_correctness"] for r in done if r["held_correctness"] is not None]
        summary.append({
            "variant": v, "label": VARIANTS[v]["label"], "runs": len(done),
            "solved_train": sum(1 for r in done if r["train_correctness"] >= 1 - EPS),
            "solved_held": sum(1 for r in done if (r["held_correctness"] or 0) >= 1 - EPS),
            "mean_fitness": _mean(fit),
            "median_fitness": statistics.median(fit) if fit else None,
            "mean_held_correctness": _mean(held),
            "mean_size": _mean([r["size"] for r in done]),
        })
    return {"ablation": meta, "runs": runs, "summary": summary}


def list_all(store):
    out = []
    for r in store.conn.execute("SELECT * FROM ablations ORDER BY ablation_id DESC"):
        n = store.conn.execute("SELECT COUNT(*) FROM ablation_runs WHERE ablation_id = ?",
                               (r["ablation_id"],)).fetchone()[0]
        out.append({"ablation_id": r["ablation_id"], "created_at": r["created_at"], "status": r["status"],
                    "population_size": r["population_size"], "max_generations": r["max_generations"],
                    "seeds": len(json.loads(r["seeds_json"])), "variants": json.loads(r["variants_json"]),
                    "runs": n})
    return out
