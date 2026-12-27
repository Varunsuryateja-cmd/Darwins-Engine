"""The run controller: Start, Pause, Step and Stop must work and must never change a run."""
import time
from dataclasses import replace

import pytest

import runner as runner_module
from evolution import Config, run
from runner import Runner, Conflict, IDLE_STATES
from storage import ExperimentStore

SMALL = Config(evolution_seed=1, dataset_seed=1, population_size=20, max_generations=6)
LONG = Config(evolution_seed=3, dataset_seed=1, population_size=60, max_generations=400)


@pytest.fixture
def r(tmp_path):
    runner = Runner(str(tmp_path / "test.db"))
    yield runner
    try:                                   # never leave a thread running between tests
        runner.stop()
    except Conflict:
        pass
    if runner.thread:
        runner.thread.join(timeout=20)


def wait_for(cond, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    raise AssertionError("timed out waiting for the runner")


def state(r):
    return r.snapshot()["state"]


def stored_experiment(r, experiment_id):
    s = ExperimentStore(r.db_path)
    try:
        return s.get_experiment(experiment_id)
    finally:
        s.close()


def test_runs_to_the_end(r):
    r.start(SMALL)
    wait_for(lambda: state(r) == "finished")
    snap = r.snapshot()
    assert len(snap["history"]) == SMALL.max_generations + 1
    assert snap["generation"] == SMALL.max_generations
    assert any("Held-out test" in line for line in snap["log"])
    assert snap["summary"]["held_out_correctness"] >= 0.0
    assert snap["error"] is None


def test_same_result_as_running_without_the_interface(r):
    r.start(SMALL)
    wait_for(lambda: state(r) == "finished")
    snap = r.snapshot()
    assert snap["summary"]["trajectory_hash"] == run(SMALL).trajectory_hash
    e = stored_experiment(r, snap["experiment_id"])
    assert e["status"] == "completed" and e["trajectory_hash"] == snap["summary"]["trajectory_hash"]


def test_pause_really_pauses_and_step_runs_exactly_one_generation(r):
    r.start(LONG)
    r.pause()
    wait_for(lambda: state(r) == "paused")
    g = r.snapshot()["generation"]
    time.sleep(0.4)
    assert r.snapshot()["generation"] == g and state(r) == "paused"

    for k in range(1, 4):
        r.step(LONG)
        wait_for(lambda: r.snapshot()["generation"] == g + k and state(r) == "paused")
        time.sleep(0.1)
        assert r.snapshot()["generation"] == g + k             # not one more

    r.start(LONG)                                               # Start resumes
    wait_for(lambda: r.snapshot()["generation"] > g + 10)


def test_pause_step_resume_do_not_change_the_result(r):
    cfg = replace(SMALL, max_generations=40, population_size=30)
    r.start(cfg)
    r.pause()
    wait_for(lambda: state(r) == "paused")
    for _ in range(3):
        r.step(cfg)
        wait_for(lambda: state(r) == "paused")
    r.start(cfg)
    wait_for(lambda: state(r) in ("finished", "paused"))
    if state(r) == "paused":
        r.start(cfg)
        wait_for(lambda: state(r) == "finished")
    assert r.snapshot()["summary"]["trajectory_hash"] == run(cfg).trajectory_hash


def test_step_from_idle_starts_a_paused_run(r):
    r.step(SMALL)
    wait_for(lambda: state(r) == "paused")
    assert r.snapshot()["generation"] == 0                      # only the random start so far
    r.step(SMALL)
    wait_for(lambda: r.snapshot()["generation"] == 1 and state(r) == "paused")


def test_stop_ends_the_run_and_marks_it(r):
    r.start(LONG)
    wait_for(lambda: r.snapshot()["generation"] is not None)
    r.stop()
    wait_for(lambda: state(r) == "stopped")
    snap = r.snapshot()
    assert snap["summary"] is not None
    e = stored_experiment(r, snap["experiment_id"])
    assert e["status"] == "stopped"
    assert e["generations_completed"] == snap["generation"]


def test_stop_works_while_paused(r):
    r.start(LONG)
    r.pause()
    wait_for(lambda: state(r) == "paused")
    r.stop()
    wait_for(lambda: state(r) == "stopped")


def test_controls_are_rejected_in_the_wrong_state(r):
    with pytest.raises(Conflict):
        r.pause()
    with pytest.raises(Conflict):
        r.stop()
    r.start(LONG)
    with pytest.raises(Conflict):
        r.start(LONG)                                           # already running
    with pytest.raises(Conflict):
        r.step(LONG)                                            # must pause first


def test_a_second_run_replaces_the_first_on_screen_and_in_the_database(r):
    r.start(SMALL)
    wait_for(lambda: state(r) == "finished")
    first = r.snapshot()["experiment_id"]
    r.start(replace(SMALL, evolution_seed=2))
    wait_for(lambda: state(r) == "finished")
    second = r.snapshot()
    assert second["experiment_id"] != first
    assert len(second["history"]) == SMALL.max_generations + 1  # history was cleared, not appended
    s = ExperimentStore(r.db_path)
    assert len(s.list_experiments()) == 2
    s.close()


def test_elapsed_time_stops_counting_while_paused(r):
    r.start(LONG)
    r.pause()
    wait_for(lambda: state(r) == "paused")
    t1 = r.snapshot()["elapsed"]
    time.sleep(0.5)
    t2 = r.snapshot()["elapsed"]
    assert t2 - t1 < 0.1


def test_a_crash_is_reported_not_hidden(r, monkeypatch):
    def broken(config, progress=None, recorder=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(runner_module, "run", broken)
    r.start(SMALL)
    wait_for(lambda: state(r) == "failed")
    snap = r.snapshot()
    assert "boom" in snap["error"]
    assert any("ERROR" in line for line in snap["log"])
    assert state(r) in IDLE_STATES
