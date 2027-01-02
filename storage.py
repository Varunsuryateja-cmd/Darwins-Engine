"""SQLite storage for experiments (spec V1.7, Sections 6.4, 14, 18).

What is saved, and where:
  datasets      the training and held-out arrays, with their hash
  experiments   seeds, every parameter, Python and engine version, status, trajectory hash
  individuals   every genome ever created: canonical text, hash, size, parents, origin
  evaluations   per-case correctness, operations, soft faults and statuses
                ('train' for every genome, 'held_out' for the best genome of the run)
  generations   best and mean fitness per generation
  population    which genomes made up each generation (elites keep their id)

Usage:
    store = ExperimentStore("darwins_engine.db")
    result = run(config, recorder=store.recorder())
    store.best(result.experiment_id)
"""
import datetime
import hashlib
import json
import platform
import sqlite3

from datasets import dataset_hash
from evolution import Config, ENGINE_VERSION, run
from fitness import evaluate
from genome_parser import parse_genome
from validator import validate
from vm import VM

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_hash   TEXT PRIMARY KEY,
    dataset_seed   INTEGER NOT NULL,
    train_json     TEXT NOT NULL,
    held_out_json  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at            TEXT NOT NULL,
    finished_at           TEXT,
    status                TEXT NOT NULL,      -- running | completed | stopped | failed
    failure_reason        TEXT,
    evolution_seed        INTEGER NOT NULL,
    dataset_seed          INTEGER NOT NULL,
    dataset_hash          TEXT NOT NULL REFERENCES datasets(dataset_hash),
    population_size       INTEGER NOT NULL,
    max_generations       INTEGER NOT NULL,
    tournament_size       INTEGER NOT NULL,
    elitism               INTEGER NOT NULL,
    crossover_rate        REAL NOT NULL,
    mutation_rate         REAL NOT NULL,
    allow_store           INTEGER NOT NULL,
    oob_policy            TEXT NOT NULL,
    python_version        TEXT NOT NULL,
    engine_version        TEXT NOT NULL,
    generations_completed INTEGER NOT NULL DEFAULT 0,
    trajectory_hash       TEXT,
    best_algo_id          INTEGER
);

CREATE TABLE IF NOT EXISTS individuals (
    experiment_id     INTEGER NOT NULL REFERENCES experiments(experiment_id),
    algo_id           INTEGER NOT NULL,
    birth_generation  INTEGER NOT NULL,
    genome            TEXT NOT NULL,          -- canonical serialization
    genome_hash       TEXT NOT NULL,
    size              INTEGER NOT NULL,
    parent_a          INTEGER,
    parent_b          INTEGER,                -- only when crossover was applied
    origin            TEXT NOT NULL,          -- initial|clone|crossover|mutation|crossover+mutation
    same_as_parent_a  INTEGER NOT NULL,
    PRIMARY KEY (experiment_id, algo_id)
);

CREATE TABLE IF NOT EXISTS evaluations (
    experiment_id     INTEGER NOT NULL,
    algo_id           INTEGER NOT NULL,
    split             TEXT NOT NULL CHECK (split IN ('train', 'held_out')),
    fitness           REAL NOT NULL,
    avg_correctness   REAL NOT NULL,
    avg_ops           REAL NOT NULL,
    size              INTEGER NOT NULL,
    soft_fault_total  INTEGER NOT NULL,
    abnormal_cases    INTEGER NOT NULL,
    correctness_json  TEXT NOT NULL,          -- one number per case
    ops_json          TEXT NOT NULL,
    soft_faults_json  TEXT NOT NULL,
    statuses_json     TEXT NOT NULL,          -- "HALT" or the abnormal reason, per case
    PRIMARY KEY (experiment_id, algo_id, split),
    FOREIGN KEY (experiment_id, algo_id) REFERENCES individuals(experiment_id, algo_id)
);

CREATE TABLE IF NOT EXISTS generations (
    experiment_id    INTEGER NOT NULL REFERENCES experiments(experiment_id),
    generation       INTEGER NOT NULL,
    best_algo_id     INTEGER NOT NULL,
    best_fitness     REAL NOT NULL,
    mean_fitness     REAL NOT NULL,
    best_correctness REAL NOT NULL,
    best_size        INTEGER NOT NULL,
    best_genome_hash TEXT NOT NULL,
    PRIMARY KEY (experiment_id, generation)
);

CREATE TABLE IF NOT EXISTS ablations (
    ablation_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    status           TEXT NOT NULL,           -- running | completed | stopped | failed
    population_size  INTEGER NOT NULL,
    max_generations  INTEGER NOT NULL,
    dataset_seed     INTEGER NOT NULL,
    seeds_json       TEXT NOT NULL,
    variants_json    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ablation_runs (
    ablation_id    INTEGER NOT NULL REFERENCES ablations(ablation_id),
    variant        TEXT NOT NULL,
    evolution_seed INTEGER NOT NULL,
    experiment_id  INTEGER NOT NULL REFERENCES experiments(experiment_id),
    PRIMARY KEY (ablation_id, variant, evolution_seed)
);
CREATE TABLE IF NOT EXISTS population (
    experiment_id  INTEGER NOT NULL,
    generation     INTEGER NOT NULL,
    slot           INTEGER NOT NULL,
    algo_id        INTEGER NOT NULL,
    PRIMARY KEY (experiment_id, generation, slot),
    FOREIGN KEY (experiment_id, algo_id) REFERENCES individuals(experiment_id, algo_id)
);
"""


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def genome_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _eval_row(experiment_id, algo_id, split, ev):
    abnormal = sum(1 for s in ev.statuses if s != "HALT")
    return (experiment_id, algo_id, split, ev.fitness, ev.avg_correctness,
            ev.avg_ops, ev.size, sum(ev.soft_faults), abnormal,
            json.dumps(ev.correctness), json.dumps(ev.ops),
            json.dumps(ev.soft_faults), json.dumps(ev.statuses))


def _eval_dict(row):
    if row is None:
        return None
    d = dict(row)
    for key in ("correctness", "ops", "soft_faults", "statuses"):
        d[key] = json.loads(d.pop(key + "_json"))
    return d


class RunRecorder:
    """Watches one run and writes it to the database. Never touches the RNG."""

    def __init__(self, store):
        self.store = store
        self.experiment_id = None
        self._seen = set()

    # called by evolution.run -------------------------------------------------
    def begin(self, config, train, held, ds_hash):
        c = self.store.conn
        c.execute("INSERT OR IGNORE INTO datasets VALUES (?, ?, ?, ?)",
                  (ds_hash, config.dataset_seed, json.dumps(train), json.dumps(held)))
        cur = c.execute(
            """INSERT INTO experiments (created_at, status, evolution_seed, dataset_seed,
                   dataset_hash, population_size, max_generations, tournament_size,
                   elitism, crossover_rate, mutation_rate, allow_store, oob_policy,
                   python_version, engine_version)
               VALUES (?, 'running', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (_now(), config.evolution_seed, config.dataset_seed, ds_hash,
             config.population_size, config.max_generations, config.tournament_size,
             config.elitism, config.crossover_rate, config.mutation_rate,
             int(config.allow_store), config.oob_policy,
             platform.python_version(), ENGINE_VERSION))
        self.experiment_id = cur.lastrowid
        c.commit()

    def generation(self, gen, pop, evals, stats):
        c, eid = self.store.conn, self.experiment_id
        new_individuals, new_evals = [], []
        for ind, ev in zip(pop, evals):
            if ind.algo_id in self._seen:
                continue                       # an elite carried over: already saved
            self._seen.add(ind.algo_id)
            new_individuals.append((
                eid, ind.algo_id, ind.birth_generation, ev.genome, genome_hash(ev.genome),
                ev.size, ind.parent_a, ind.parent_b, ind.origin, int(ind.same_as_parent_a)))
            new_evals.append(_eval_row(eid, ind.algo_id, "train", ev))
        c.executemany("INSERT INTO individuals VALUES (?,?,?,?,?,?,?,?,?,?)", new_individuals)
        c.executemany("INSERT INTO evaluations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", new_evals)
        c.execute("INSERT INTO generations VALUES (?,?,?,?,?,?,?,?)",
                  (eid, gen, stats.best_algo_id, stats.best_fitness, stats.mean_fitness,
                   stats.best_correctness, stats.best_size, genome_hash(stats.best_genome)))
        c.executemany("INSERT INTO population VALUES (?,?,?,?)",
                      [(eid, gen, slot, ind.algo_id) for slot, ind in enumerate(pop)])
        c.execute("UPDATE experiments SET generations_completed = ? WHERE experiment_id = ?",
                  (gen, eid))
        c.commit()

    def finish(self, result):
        c, eid = self.store.conn, self.experiment_id
        best_id = result.best_individual.algo_id
        c.execute("INSERT INTO evaluations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  _eval_row(eid, best_id, "held_out", result.held_out))
        c.execute(
            """UPDATE experiments SET status = ?, finished_at = ?, trajectory_hash = ?,
                   generations_completed = ?, best_algo_id = ? WHERE experiment_id = ?""",
            ("stopped" if result.stopped_early else "completed", _now(),
             result.trajectory_hash, result.history[-1].generation, best_id, eid))
        c.commit()

    def abort(self, reason):
        if self.experiment_id is None:
            return
        c = self.store.conn
        c.rollback()                           # drop a half-written generation
        c.execute("UPDATE experiments SET status = 'failed', failure_reason = ?, "
                  "finished_at = ? WHERE experiment_id = ?",
                  (reason, _now(), self.experiment_id))
        c.commit()


class ExperimentStore:
    def __init__(self, path="darwins_engine.db"):
        self.path = path
        self.conn = sqlite3.connect(path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")   # the screen can read while a run writes
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self):
        self.conn.close()

    def recorder(self):
        """A fresh recorder for one run: run(config, recorder=store.recorder())."""
        return RunRecorder(self)

    # reading -------------------------------------------------------------------
    def list_experiments(self):
        """All experiments, newest first, each with its best training fitness."""
        rows = self.conn.execute(
            """SELECT e.*, (SELECT v.fitness FROM evaluations v
                            WHERE v.experiment_id = e.experiment_id
                              AND v.algo_id = e.best_algo_id AND v.split = 'train')
                           AS best_fitness
               FROM experiments e ORDER BY e.experiment_id DESC""")
        return [dict(r) for r in rows]

    def get_experiment(self, experiment_id):
        row = self.conn.execute("SELECT * FROM experiments WHERE experiment_id = ?",
                                (experiment_id,)).fetchone()
        if row is None:
            raise KeyError(f"no experiment {experiment_id}")
        return dict(row)

    def config(self, experiment_id):
        e = self.get_experiment(experiment_id)
        return Config(
            evolution_seed=e["evolution_seed"], dataset_seed=e["dataset_seed"],
            population_size=e["population_size"], max_generations=e["max_generations"],
            tournament_size=e["tournament_size"], elitism=e["elitism"],
            crossover_rate=e["crossover_rate"], mutation_rate=e["mutation_rate"],
            allow_store=bool(e["allow_store"]), oob_policy=e["oob_policy"])

    def datasets(self, experiment_id):
        """(train, held_out) exactly as they were stored."""
        e = self.get_experiment(experiment_id)
        row = self.conn.execute("SELECT * FROM datasets WHERE dataset_hash = ?",
                                (e["dataset_hash"],)).fetchone()
        return json.loads(row["train_json"]), json.loads(row["held_out_json"])

    def history(self, experiment_id):
        rows = self.conn.execute(
            "SELECT * FROM generations WHERE experiment_id = ? ORDER BY generation",
            (experiment_id,))
        return [dict(r) for r in rows]

    def individual(self, experiment_id, algo_id):
        row = self.conn.execute(
            "SELECT * FROM individuals WHERE experiment_id = ? AND algo_id = ?",
            (experiment_id, algo_id)).fetchone()
        return None if row is None else dict(row)

    def evaluation(self, experiment_id, algo_id, split="train"):
        row = self.conn.execute(
            "SELECT * FROM evaluations WHERE experiment_id = ? AND algo_id = ? AND split = ?",
            (experiment_id, algo_id, split)).fetchone()
        return _eval_dict(row)

    def best(self, experiment_id):
        """The best genome of the run with its training and held-out evaluations."""
        e = self.get_experiment(experiment_id)
        algo_id = e["best_algo_id"]
        if algo_id is None:
            return None
        return {"individual": self.individual(experiment_id, algo_id),
                "train": self.evaluation(experiment_id, algo_id, "train"),
                "held_out": self.evaluation(experiment_id, algo_id, "held_out")}

    def population(self, experiment_id, generation):
        """One generation's genomes, best first (same tie-break as the engine)."""
        rows = self.conn.execute(
            """SELECT p.slot, i.algo_id, i.genome, i.origin, i.parent_a, i.parent_b,
                      e.fitness, e.avg_correctness, e.avg_ops, e.size, e.soft_fault_total
               FROM population p
               JOIN individuals i ON i.experiment_id = p.experiment_id AND i.algo_id = p.algo_id
               JOIN evaluations e ON e.experiment_id = p.experiment_id
                                 AND e.algo_id = p.algo_id AND e.split = 'train'
               WHERE p.experiment_id = ? AND p.generation = ?
               ORDER BY e.fitness DESC, e.size ASC, e.avg_ops ASC, i.genome ASC, p.slot ASC""",
            (experiment_id, generation))
        return [dict(r) for r in rows]

    def lineage(self, experiment_id, algo_id):
        """The main line of ancestors (through parent A), newest first.

        The last item is an initial random genome. Each item also carries its
        training fitness, so you can see where the improvements happened.
        """
        chain, current = [], algo_id
        while current is not None and len(chain) < 100000:
            ind = self.individual(experiment_id, current)
            if ind is None:
                raise KeyError(f"missing individual {current}")
            ev = self.evaluation(experiment_id, current, "train")
            ind["fitness"] = ev["fitness"] if ev else None
            chain.append(ind)
            current = ind["parent_a"]
        return chain

    # checking ------------------------------------------------------------------
    def verify(self, experiment_id):
        """Run the experiment again from its stored settings.

        Returns (matches, stored_hash, rerun_hash). The two hashes must be equal.
        """
        e = self.get_experiment(experiment_id)
        stop_at = e["generations_completed"]
        rerun = run(self.config(experiment_id), progress=lambda s: s.generation >= stop_at)
        return rerun.trajectory_hash == e["trajectory_hash"], e["trajectory_hash"], rerun.trajectory_hash

    def audit(self, experiment_id):
        """Check the saved data against itself. Returns a list of problems (empty = clean).

        It reloads the best genome from its text, runs it again on the stored
        datasets, and compares every stored number. It also checks that the
        datasets match their hash and that every lineage link points somewhere real.
        """
        problems = []
        e = self.get_experiment(experiment_id)
        train, held = self.datasets(experiment_id)
        if dataset_hash(train, held) != e["dataset_hash"]:
            problems.append("stored datasets do not match their hash")

        q = self.conn.execute
        for col in ("parent_a", "parent_b"):
            missing = q(f"""SELECT COUNT(*) FROM individuals i
                            WHERE i.experiment_id = ? AND i.{col} IS NOT NULL AND NOT EXISTS
                              (SELECT 1 FROM individuals p
                               WHERE p.experiment_id = i.experiment_id AND p.algo_id = i.{col})""",
                        (experiment_id,)).fetchone()[0]
            if missing:
                problems.append(f"{missing} individuals point to a missing {col}")

        best = self.best(experiment_id)
        if best is None:
            problems.append("experiment has no best genome")
            return problems
        ind = best["individual"]
        if genome_hash(ind["genome"]) != ind["genome_hash"]:
            problems.append("best genome text does not match its hash")
        try:
            program = parse_genome(ind["genome"])
        except ValueError as exc:
            problems.append(f"best genome cannot be parsed: {exc}")
            return problems
        allow_store = bool(e["allow_store"])
        check = validate(program, allow_store=allow_store)
        if not check:
            problems.append(f"best genome is invalid: [{check.check}] {check.message}")
            return problems

        vm = VM(allow_store=allow_store, oob_policy=e["oob_policy"])
        for split, cases in (("train", train), ("held_out", held)):
            stored = best[split]
            if stored is None:
                if e["status"] in ("completed", "stopped"):
                    problems.append(f"no {split} evaluation stored for the best genome")
                continue
            fresh = evaluate(program, cases, vm)
            if stored["fitness"] != fresh.fitness:
                problems.append(f"{split} fitness: stored {stored['fitness']} vs rerun {fresh.fitness}")
            if stored["correctness"] != list(fresh.correctness):
                problems.append(f"{split} per-case correctness differs from a rerun")
            if stored["ops"] != list(fresh.ops):
                problems.append(f"{split} per-case operation counts differ from a rerun")
            if stored["soft_faults"] != list(fresh.soft_faults):
                problems.append(f"{split} per-case soft faults differ from a rerun")
        return problems
