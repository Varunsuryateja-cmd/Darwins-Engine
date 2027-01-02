"""Tests for the ablation runner (Stage 9, step 4)."""
import time

import pytest

import ablation
import library
from evolution import Config, run
from storage import ExperimentStore


def wait(r, states, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if r.snapshot()["state"] in states:
            return
        time.sleep(0.02)
    raise AssertionError("timed out: " + r.snapshot()["state"])


@pytest.fixture()
def db(tmp_path):
    return str(tmp_path / "a.db")


def test_runs_every_variant_on_every_seed(db):
    r = ablation.AblationRunner(db)
    r.start([1, 2], ["baseline", "store_on", "terminate"], 12, 4, 1)
    wait(r, ("finished",))
    snap = r.snapshot()
    assert snap["done"] == snap["total"] == 6
    res = library.ablation_result(db, snap["ablation_id"])
    assert len(res["runs"]) == 6
    assert [s["variant"] for s in res["summary"]] == ["baseline", "store_on", "terminate"]
    assert all(s["runs"] == 2 for s in res["summary"])
    assert all(r_["status"] == "completed" and r_["held_correctness"] is not None for r_ in res["runs"])


def test_each_run_matches_a_plain_run_with_the_same_settings(db):
    """The ablation must not change results: same settings give the same trajectory hash."""
    r = ablation.AblationRunner(db)
    r.start([3], ["store_on", "terminate"], 12, 4, 1)
    wait(r, ("finished",))
    res = library.ablation_result(db, r.snapshot()["ablation_id"])
    store = ExperimentStore(db)
    for item in res["runs"]:
        v = ablation.VARIANTS[item["variant"]]
        plain = run(Config(evolution_seed=3, dataset_seed=1, population_size=12, max_generations=4,
                           allow_store=v["allow_store"], oob_policy=v["oob_policy"]))
        assert store.get_experiment(item["experiment_id"])["trajectory_hash"] == plain.trajectory_hash
        assert store.audit(item["experiment_id"]) == []
    store.close()


def test_stop_ends_the_batch_and_keeps_finished_runs(db):
    r = ablation.AblationRunner(db)
    r.start([1, 2, 3, 4, 5, 6], ["baseline"], 30, 40, 1)
    while r.snapshot()["done"] < 1:
        time.sleep(0.02)
    r.stop()
    wait(r, ("stopped",))
    res = library.ablation_result(db, r.snapshot()["ablation_id"])
    assert 1 <= len(res["runs"]) < 6
    assert res["ablation"]["status"] == "stopped"
    # a run cut short is listed but not counted in the summary
    counted = res["summary"][0]["runs"]
    assert counted == sum(1 for x in res["runs"] if x["status"] == "completed")


def test_second_start_is_refused_while_running(db):
    r = ablation.AblationRunner(db)
    r.start([1, 2], ["baseline"], 30, 30, 1)
    with pytest.raises(ablation.AblationBusy):
        r.start([1], ["baseline"], 10, 2, 1)
    r.stop()
    wait(r, ("stopped", "finished"))


def test_web_endpoints(db, monkeypatch):
    from fastapi.testclient import TestClient
    import app as webapp
    monkeypatch.setattr(webapp, "DB_PATH", db)
    monkeypatch.setattr(webapp, "ablations", ablation.AblationRunner(db))
    monkeypatch.setattr(webapp, "runner", webapp.Runner(db))
    c = TestClient(webapp.app)
    body = {"seeds": 2, "first_seed": 1, "population_size": 12, "max_generations": 3,
            "dataset_seed": 1, "variants": ["baseline", "terminate"]}
    assert c.post("/api/ablation/start", json={**body, "variants": []}).status_code == 422
    assert c.post("/api/ablation/start", json={**body, "population_size": 5}).status_code == 422
    assert c.post("/api/ablation/start", json=body).status_code == 200
    assert c.post("/api/start", json={"population_size": 12, "max_generations": 3,
                                      "mutation_rate_pct": 30, "crossover_rate_pct": 70,
                                      "evolution_seed": 1, "dataset_seed": 1, "allow_store": False,
                                      "oob_policy": "noop"}).status_code == 409
    wait(webapp.ablations, ("finished",))
    aid = c.get("/api/ablation/state").json()["ablation_id"]
    assert c.get(f"/api/ablations/{aid}").json()["summary"][0]["runs"] == 2
    assert c.get("/api/ablations").json()["ablations"][0]["runs"] == 4
    assert c.get("/api/ablations/999").status_code == 404
