"""Runs one experiment in a background thread and lets the interface control it.

Start, Pause, Step and Stop are checked between generations, inside the progress
callback. They never touch the random number generator, so pressing them cannot
change the result of a run (spec V1.7, Section 14, "UI isolation"). The test file
test_runner.py proves this by comparing hashes.

States:
    idle / finished / stopped / failed    nothing is running
    running                               evolving
    pausing                               pause requested, finishing the current generation
    paused                                waiting; Step or Start continues
    stopping                              stop requested, run is ending
"""
import threading
import time

from evolution import Config, run
from storage import ExperimentStore

IDLE_STATES = ("idle", "finished", "stopped", "failed")


class Conflict(Exception):
    """The control does not make sense in the current state."""


class Runner:
    def __init__(self, db_path):
        self.db_path = db_path
        self.cond = threading.Condition()
        self.state = "idle"
        self.thread = None
        self._clear()

    # ------------------------------------------------------------------ helpers
    def _clear(self):
        self.config = None
        self.rec = None
        self.experiment_id = None
        self.history = []            # [generation, best, mean, correctness, size]
        self.log_lines = []
        self.error = None
        self.summary = None
        self.pause_requested = False
        self.stop_requested = False
        self.steps_allowed = 0
        self.waiting = False         # True while the engine thread is parked
        self.wait_started = None
        self.paused_total = 0.0
        self.t_start = None
        self.t_end = None
        self.last_best = None

    def _log(self, text):
        """Add a log line. Call with self.cond held."""
        self.log_lines.append(f"[{time.strftime('%H:%M:%S')}]  {text}")

    # ----------------------------------------------------------------- controls
    def start(self, config: Config):
        with self.cond:
            if self.state in ("running", "stopping"):
                raise Conflict("An experiment is already running.")
            if self.state in ("pausing", "paused"):          # Start doubles as Resume
                self.pause_requested = False
                self.state = "running"
                self._log("Resumed.")
                self.cond.notify_all()
                return
            self._launch(config, start_paused=False)

    def pause(self):
        with self.cond:
            if self.state != "running":
                raise Conflict("There is nothing running to pause.")
            self.pause_requested = True
            self.state = "pausing"

    def step(self, config: Config):
        with self.cond:
            if self.state in IDLE_STATES:                    # Step also starts a paused run
                self._launch(config, start_paused=True)
                return
            if self.state == "paused":
                if self.steps_allowed == 0:
                    self.steps_allowed = 1
                    self.cond.notify_all()
                return
            raise Conflict("Pause the experiment first, then use Step.")

    def stop(self):
        with self.cond:
            if self.state in IDLE_STATES:
                raise Conflict("There is no experiment to stop.")
            self.stop_requested = True
            self.state = "stopping"
            self.cond.notify_all()

    def _launch(self, config, start_paused):
        self._clear()
        self.config = config
        self.pause_requested = start_paused
        self.state = "pausing" if start_paused else "running"
        self.t_start = time.time()
        self.thread = threading.Thread(target=self._worker, args=(config,), daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------- worker
    def _worker(self, config):
        store = None
        try:
            store = ExperimentStore(self.db_path)       # SQLite connection lives in this thread
            self.rec = store.recorder()
            with self.cond:
                self._log("Experiment started: Sorting (N=6)")
                self._log(f"Population size: {config.population_size}")
                self._log(f"Mutation rate: {config.mutation_rate * 100:g}%")
                self._log(f"Crossover rate: {config.crossover_rate * 100:g}%")
                self._log(f"Max generations: {config.max_generations}")
                self._log(f"Evolution seed: {config.evolution_seed}    "
                          f"Dataset seed: {config.dataset_seed}")
                self._log(f"allow_store: {config.allow_store}    oob_policy: {config.oob_policy}")
            result = run(config, progress=self._progress, recorder=self.rec)
            with self.cond:
                self._finish(result)
        except Exception as exc:                        # noqa: BLE001 - shown to the user
            with self.cond:
                self.error = f"{type(exc).__name__}: {exc}"
                self._log(f"ERROR: {self.error}")
                self.state = "failed"
                self.t_end = time.time()
        finally:
            if store is not None:
                store.close()

    def _finish(self, result):
        h = result.held_out
        last_gen = result.history[-1].generation
        self.summary = {
            "experiment_id": self.experiment_id,
            "trajectory_hash": result.trajectory_hash,
            "best_fitness": result.best.fitness,
            "held_out_correctness": h.avg_correctness,
            "held_out_fitness": h.fitness,
        }
        self._log("Held-out test (100 arrays never used in selection): "
                  f"correctness={h.avg_correctness:.2f}  fitness={h.fitness:.2f}")
        self._log(f"Trajectory hash: {result.trajectory_hash}")
        if result.stopped_early:
            self._log(f"Stopped by user at generation {last_gen}.")
            self.state = "stopped"
        else:
            self._log(f"Finished: reached generation {last_gen}.")
            self.state = "finished"
        self.t_end = time.time()

    def _progress(self, stats):
        """Called by the engine after every generation. Returns True to stop the run."""
        with self.cond:
            if self.experiment_id is None:
                self.experiment_id = self.rec.experiment_id
                self._log(f"Saved to the database as experiment #{self.experiment_id}.")
            self.history.append([stats.generation, stats.best_fitness, stats.mean_fitness,
                                 stats.best_correctness, stats.best_size])
            if stats.generation == 0:
                self._log(f"Generation 0:   best={stats.best_fitness:.2f}   "
                          f"avg={stats.mean_fitness:.2f}   (random starting population)")
            else:
                if stats.generation % 10 == 0:
                    self._log(f"Generation {stats.generation}:   best={stats.best_fitness:.2f}   "
                              f"avg={stats.mean_fitness:.2f}")
            if self.last_best is None or stats.best_fitness > self.last_best + 1e-12:
                if stats.generation > 0:
                    self._log(f"New best individual #{stats.best_algo_id}  "
                              f"(fitness={stats.best_fitness:.2f}, size={stats.best_size})")
                self.last_best = stats.best_fitness

            # Park here while paused. Step lets exactly one more generation through.
            while True:
                if self.stop_requested:
                    return True
                if self.pause_requested and self.steps_allowed == 0:
                    if not self.waiting:
                        self.waiting = True
                        self.wait_started = time.time()
                        self.state = "paused"
                    self.cond.wait()
                    continue
                break
            if self.waiting:
                self.paused_total += time.time() - self.wait_started
                self.waiting = False
                self.wait_started = None
            if self.pause_requested and self.steps_allowed > 0:
                self.steps_allowed -= 1          # one Step: run one generation, then park again
            self.state = "running"
            return False

    # ----------------------------------------------------------------- snapshot
    def snapshot(self):
        with self.cond:
            now = time.time()
            elapsed = 0.0
            if self.t_start is not None:
                end = self.t_end if self.t_end is not None else now
                paused = self.paused_total
                if self.waiting and self.wait_started is not None:
                    paused += now - self.wait_started
                elapsed = max(0.0, end - self.t_start - paused)
            c = self.config
            last = self.history[-1] if self.history else None
            return {
                "state": self.state,
                "experiment_id": self.experiment_id,
                "config": None if c is None else {
                    "population_size": c.population_size,
                    "max_generations": c.max_generations,
                    "mutation_rate_pct": round(c.mutation_rate * 100, 6),
                    "crossover_rate_pct": round(c.crossover_rate * 100, 6),
                    "evolution_seed": c.evolution_seed,
                    "dataset_seed": c.dataset_seed,
                    "allow_store": c.allow_store,
                    "oob_policy": c.oob_policy,
                },
                "population_size": None if c is None else c.population_size,
                "max_generations": None if c is None else c.max_generations,
                "generation": None if last is None else last[0],
                "best_fitness": None if last is None else last[1],
                "mean_fitness": None if last is None else last[2],
                "best_correctness": None if last is None else last[3],
                "best_size": None if last is None else last[4],
                "history": list(self.history),
                "log": list(self.log_lines),
                "elapsed": elapsed,
                "error": self.error,
                "summary": self.summary,
            }
