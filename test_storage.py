"""Stage 8: everything the spec says to store is stored, and can be trusted."""
import platform
from dataclasses import replace

import pytest

from datasets import make_datasets, dataset_hash
from evolution import Config, ENGINE_VERSION, run
from genome import serialize
from programs import bubble
from storage import ExperimentStore

SMALL = Config(evolution_seed=1, dataset_seed=1, population_size=20, max_generations=8)


@pytest.fixture
def store():
    s = ExperimentStore(":memory:")
    yield s
    s.close()


def record(store, config=SMALL, **kw):
    return run(config, recorder=store.recorder(), **kw)


def count(store, table, eid):
    return store.conn.execute(f"SELECT COUNT(*) FROM {table} WHERE experiment_id = ?",
                              (eid,)).fetchone()[0]


# ---------- recording must not change the science ----------
def test_recording_does_not_change_the_run(store):
    plain = run(SMALL)
    saved = record(store)
    assert plain.trajectory_hash == saved.trajectory_hash


# ---------- what is stored ----------
def test_row_counts(store):
    r = record(store)
    eid = r.experiment_id
    gens, pop = SMALL.max_generations + 1, SMALL.population_size
    assert count(store, "generations", eid) == gens
    assert count(store, "population", eid) == gens * pop
    n_ind = count(store, "individuals", eid)
    assert n_ind >= pop
    assert count(store, "evaluations", eid) == n_ind + 1        # +1 held-out row
    orphans = store.conn.execute(
        """SELECT COUNT(*) FROM population p WHERE NOT EXISTS
           (SELECT 1 FROM individuals i
            WHERE i.experiment_id = p.experiment_id AND i.algo_id = p.algo_id)""").fetchone()[0]
    assert orphans == 0


def test_experiment_metadata(store):
    r = record(store)
    e = store.get_experiment(r.experiment_id)
    assert e["status"] == "completed" and e["failure_reason"] is None
    assert (e["evolution_seed"], e["dataset_seed"]) == (1, 1)
    assert e["python_version"] == platform.python_version()
    assert e["engine_version"] == ENGINE_VERSION
    assert e["trajectory_hash"] == r.trajectory_hash
    assert e["generations_completed"] == 8
    assert e["best_algo_id"] == r.best_individual.algo_id
    assert e["dataset_hash"] == r.dataset_hash


def test_config_round_trips_including_flags(store):
    cfg = replace(SMALL, allow_store=True, oob_policy="terminate",
                  crossover_rate=0.55, mutation_rate=0.25, elitism=3, tournament_size=4)
    r = record(store, cfg)
    assert store.config(r.experiment_id) == cfg
    e = store.get_experiment(r.experiment_id)
    assert e["allow_store"] == 1 and e["oob_policy"] == "terminate"


def test_datasets_stored_once_and_match_hash(store):
    a = record(store)
    b = record(store, replace(SMALL, evolution_seed=2))
    assert store.conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 1
    train, held = store.datasets(a.experiment_id)
    assert (train, held) == make_datasets(1)
    assert dataset_hash(train, held) == store.get_experiment(b.experiment_id)["dataset_hash"]
    record(store, replace(SMALL, dataset_seed=2))
    assert store.conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 2


def test_best_and_held_out_are_stored(store):
    r = record(store)
    best = store.best(r.experiment_id)
    assert best["individual"]["genome"] == r.best.genome
    assert best["train"]["fitness"] == r.best.fitness
    assert len(best["train"]["correctness"]) == 40
    assert len(best["train"]["ops"]) == 40
    assert len(best["train"]["soft_faults"]) == 40
    assert best["held_out"]["fitness"] == r.held_out.fitness
    assert len(best["held_out"]["correctness"]) == 100
    assert set(best["train"]["statuses"]) <= {"HALT", "BUDGET_EXHAUSTED", "OUT_OF_BOUNDS"}


def test_history_matches_the_run(store):
    r = record(store)
    h = store.history(r.experiment_id)
    assert [x["generation"] for x in h] == list(range(9))
    assert [x["best_fitness"] for x in h] == [s.best_fitness for s in r.history]
    assert [x["mean_fitness"] for x in h] == [s.mean_fitness for s in r.history]


def test_population_query_is_ranked(store):
    r = record(store)
    pop = store.population(r.experiment_id, 3)
    assert len(pop) == SMALL.population_size
    fits = [p["fitness"] for p in pop]
    assert fits == sorted(fits, reverse=True)
    assert fits[0] == store.history(r.experiment_id)[3]["best_fitness"]


# ---------- lineage ----------
def test_lineage_ends_at_an_initial_genome(store):
    r = record(store, replace(SMALL, max_generations=15))
    chain = store.lineage(r.experiment_id, r.best_individual.algo_id)
    assert chain[0]["algo_id"] == r.best_individual.algo_id
    assert chain[-1]["origin"] == "initial" and chain[-1]["parent_a"] is None
    births = [c["birth_generation"] for c in chain]
    assert all(a > b for a, b in zip(births, births[1:]))       # parents are always older


def test_elites_keep_their_id(store):
    r = record(store)
    eid = r.experiment_id
    for gen in range(1, 9):
        prev = {row[0] for row in store.conn.execute(
            "SELECT algo_id FROM population WHERE experiment_id=? AND generation=?",
            (eid, gen - 1))}
        elite_ids = [row[0] for row in store.conn.execute(
            "SELECT algo_id FROM population WHERE experiment_id=? AND generation=? "
            "AND slot < ? ORDER BY slot", (eid, gen, SMALL.elitism))]
        assert set(elite_ids) <= prev
        for algo_id in elite_ids:
            assert store.individual(eid, algo_id)["birth_generation"] < gen


def test_origins_are_consistent(store):
    r = record(store, replace(SMALL, max_generations=12))
    rows = store.conn.execute(
        "SELECT * FROM individuals WHERE experiment_id = ?", (r.experiment_id,)).fetchall()
    origins = {x["origin"] for x in rows}
    assert origins <= {"initial", "clone", "crossover", "mutation", "crossover+mutation"}
    assert "crossover" in origins and "mutation" in origins
    for x in rows:
        if x["origin"] == "initial":
            assert x["birth_generation"] == 0 and x["parent_a"] is None
            continue
        assert x["birth_generation"] >= 1 and x["parent_a"] is not None
        if x["origin"].startswith("crossover"):
            assert x["parent_b"] is not None
        else:
            assert x["parent_b"] is None
        if x["origin"] == "clone":
            assert x["same_as_parent_a"] == 1


# ---------- run states ----------
def test_stopped_run_is_marked_and_still_verifiable(store):
    r = record(store, progress=lambda s: s.generation >= 3)
    e = store.get_experiment(r.experiment_id)
    assert e["status"] == "stopped" and e["generations_completed"] == 3
    assert store.best(r.experiment_id)["held_out"] is not None
    assert store.verify(r.experiment_id)[0]
    assert store.audit(r.experiment_id) == []


def test_failed_run_is_marked(store):
    def boom(stats):
        if stats.generation == 2:
            raise RuntimeError("boom")
        return False

    with pytest.raises(RuntimeError):
        record(store, progress=boom)
    e = store.list_experiments()[0]
    assert e["status"] == "failed" and "boom" in e["failure_reason"]
    assert e["generations_completed"] == 2                      # earlier generations kept


# ---------- trust checks ----------
def test_verify_reproduces_the_run(store):
    r = record(store)
    ok, stored, rerun = store.verify(r.experiment_id)
    assert ok and stored == rerun == r.trajectory_hash


def test_verify_detects_a_wrong_hash(store):
    r = record(store)
    store.conn.execute("UPDATE experiments SET trajectory_hash = 'deadbeef' WHERE experiment_id = ?",
                       (r.experiment_id,))
    assert not store.verify(r.experiment_id)[0]


def test_audit_is_clean_on_a_normal_run(store):
    r = record(store)
    assert store.audit(r.experiment_id) == []


def test_audit_catches_a_changed_fitness(store):
    r = record(store)
    store.conn.execute("UPDATE evaluations SET fitness = fitness + 1 "
                       "WHERE experiment_id = ? AND algo_id = ? AND split = 'train'",
                       (r.experiment_id, r.best_individual.algo_id))
    assert any("fitness" in p for p in store.audit(r.experiment_id))


def test_audit_catches_a_changed_genome(store):
    r = record(store)
    store.conn.execute("UPDATE individuals SET genome = ? WHERE experiment_id = ? AND algo_id = ?",
                       (serialize(bubble()), r.experiment_id, r.best_individual.algo_id))
    assert store.audit(r.experiment_id) != []


def test_audit_catches_a_missing_parent(store):
    r = record(store)
    store.conn.execute("PRAGMA foreign_keys = OFF")
    store.conn.execute("UPDATE individuals SET parent_a = 999999 WHERE experiment_id = ? "
                       "AND algo_id = (SELECT MAX(algo_id) FROM individuals WHERE experiment_id = ?)",
                       (r.experiment_id, r.experiment_id))
    assert any("parent_a" in p for p in store.audit(r.experiment_id))


def test_audit_catches_changed_dataset(store):
    r = record(store)
    store.conn.execute("UPDATE datasets SET train_json = '[[1,2,3,4,5,6]]'")
    assert any("datasets" in p for p in store.audit(r.experiment_id))


# ---------- the file on disk ----------
def test_data_survives_closing_and_reopening(tmp_path):
    path = str(tmp_path / "engine.db")
    s1 = ExperimentStore(path)
    r = run(SMALL, recorder=s1.recorder())
    s1.close()

    s2 = ExperimentStore(path)                       # like reopening VS Code tomorrow
    rows = s2.list_experiments()
    assert len(rows) == 1 and rows[0]["experiment_id"] == r.experiment_id
    assert rows[0]["best_fitness"] == r.best.fitness
    assert s2.audit(r.experiment_id) == []
    s2.close()


def test_two_experiments_get_separate_ids(store):
    a = record(store)
    b = record(store, replace(SMALL, evolution_seed=2))
    assert a.experiment_id != b.experiment_id
    assert len(store.list_experiments()) == 2
    assert store.list_experiments()[0]["experiment_id"] == b.experiment_id    # newest first
