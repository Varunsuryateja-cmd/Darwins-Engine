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
from render import best_view, case_rows
from storage import ExperimentStore
from vm import VM

IDLE_STATES = ("idle", "finished", "stopped", "failed")
HIST_BINS = 20            # the fitness histogram: 20 bars, each 5 points wide (0 to 100)


class Conflict(Exception):
    """The control does not make sense in the current state."""


class _Watcher:
    """Sits between the engine and the database recorder.

    It passes every call on to the recorder, and keeps what the screen needs: the
    fitness histogram and the best genome with its test cases. It only reads. It
    never touches the random number generator.
    """

    def __init__(self, runner, inner):
        self.runner = runner
        self.inner = inner
        self.train = None
        self.held = None
        self.vm = None
        self.last_genome = None

    @property
    def experiment_id(self):
        return self.inner.experiment_id

    def begin(self, config, train, held, ds_hash):
        self.inner.begin(config, train, held, ds_hash)
        self.train, self.held = train, held
        self.vm = VM(allow_store=config.allow_store, oob_policy=config.oob_policy)

    def generation(self, gen, pop, evals, stats):
        self.inner.generation(gen, pop, evals, stats)
        bins = [0] * HIST_BINS
        for e in evals:
            bins[min(HIST_BINS - 1, max(0, int(e.fitness // 5)))] += 1
        view = None
        for ind, ev in zip(pop, evals):
            if ind.algo_id == stats.best_algo_id:
                if ev.genome != self.last_genome:            # only when the best changed
                    view = best_view(ev, ind.algo_id, gen, self.train, self.vm)
                    self.last_genome = ev.genome
                break
        self.runner._pending = {"bins": bins, "view": view}

    def finish(self, result):
        self.inner.finish(result)

    def abort(self, reason):
        self.inner.abort(reason)


class Runner:
    def __init__(self, db_path):
        self.db_path = db_path
        self.cond = threading.Condition()
        self.state = "idle"
        self.thread = None
        self.run_serial = 0              # counts runs, so the page can tell them apart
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
        self.hist_bins = None
        self.best = None             # what the Best Individual tab shows
        self.best_version = 0
        self._pending = None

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
        self.run_serial += 1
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
            self.rec = _Watcher(self, store.recorder())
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
        # Add the held-out test cases to the Best Individual tab. They exist only now,
        # because the held-out set is never looked at while evolving.
        if self.best is None or self.best["genome"] != result.best.genome:
            view = best_view(result.best, result.best_individual.algo_id,
                             result.best_individual.birth_generation,
                             self.rec.train, self.rec.vm)
        else:
            view = dict(self.best)
        view["held_cases"] = case_rows(result.best.program, self.rec.held, self.rec.vm)
        self.best = view
        self.best_version += 1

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
            if self._pending is not None:                    # data the watcher collected
                self.hist_bins = self._pending["bins"]
                if self._pending["view"] is not None:
                    self.best = self._pending["view"]
                    self.best_version += 1
                self._pending = None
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
    def best_individual(self):
        """The Best Individual tab's data (tree, pseudo code, test cases), or None."""
        with self.cond:
            return self.best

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
            b = self.best
            return {
                "state": self.state,
                "run_serial": self.run_serial,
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
                "best_depth": None if b is None else b["depth"],
                "best_ops": None if b is None else b["avg_ops"],
                "best_faults": None if b is None else b["soft_faults"],
                "best_cases": None if b is None else len(b["train_cases"]),
                "best_version": self.best_version,
                "hist_bins": self.hist_bins,
                "history": list(self.history),
                "log": list(self.log_lines),
                "elapsed": elapsed,
                "error": self.error,
                "summary": self.summary,
            }
