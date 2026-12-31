"""Tests for the saved-experiment views (Stage 9, step 3)."""
import pytest
from fastapi.testclient import TestClient

import app as webapp
import library
from evolution import Config, run
from storage import ExperimentStore


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("lib") / "t.db")
    store = ExperimentStore(path)
    cfg = Config(evolution_seed=3, population_size=20, max_generations=6)
    result = run(cfg, recorder=store.recorder())
    store.close()
    return path, result


def test_list_has_the_run(db):
    path, result = db
    rows = library.list_experiments(path)
    assert len(rows) == 1 and rows[0]["status"] == "completed"
    assert rows[0]["generations_completed"] in (6, 7)
    assert rows[0]["best_fitness"] == pytest.approx(result.best.fitness)


def test_saved_view_matches_the_run(db):
    path, result = db
    v = library.saved_view(path, 1)
    s, best = v["snap"], v["best"]
    assert s["state"] == "saved" and s["generation"] == 6
    assert s["best_fitness"] == pytest.approx(result.history[-1].best_fitness)
    assert len(s["history"]) == 7
    assert sum(s["hist_bins"]) == 20
    assert best["genome"] == result.best.genome
    assert len(best["train_cases"]) == 40 and len(best["held_cases"]) == 100
    assert s["summary"]["held_out_fitness"] == pytest.approx(result.held_out.fitness)


def test_population_and_individual(db):
    path, result = db
    rows = library.population_rows(path, 1, 6)
    assert len(rows) == 20 and rows[0]["rank"] == 1
    assert [r["fitness"] for r in rows] == sorted((r["fitness"] for r in rows), reverse=True)
    one = library.individual_view(path, 1, rows[0]["algo_id"])
    assert one["pseudo"].rstrip().endswith("halt;") and one["tree"]["kind"] == "program"


def test_verify_and_audit(db):
    path, _ = db
    assert library.verify(path, 1)["matches"] is True
    assert library.audit(path, 1)["problems"] == []


def test_missing_experiment_is_404(db, monkeypatch):
    path, _ = db
    monkeypatch.setattr(webapp, "DB_PATH", path)
    c = TestClient(webapp.app)
    assert c.get("/api/experiments/99/view").status_code == 404
    assert c.get("/api/experiments/1/view").status_code == 200
    assert c.get("/api/experiments/1/population?generation=6").json()["rows"]
    assert c.get("/api/experiments/1/individual/999999").status_code == 404
    assert c.post("/api/experiments/1/audit").json()["problems"] == []
    assert c.post("/api/experiments/1/verify").json()["matches"] is True
