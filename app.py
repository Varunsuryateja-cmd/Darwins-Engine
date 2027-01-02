"""Darwin's Engine, web interface.

Start it with:        python app.py
It opens your browser at http://127.0.0.1:8000
Options:              python app.py 8001            (use another port)
                      python app.py --no-browser    (do not open the browser)

This file only connects the web page to the engine. All evolution logic lives in
the engine files, which know nothing about the web.
"""
import platform
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import ablation
import library
from evolution import Config, ENGINE_VERSION
from genome import N, NUM_REGISTERS, MAX_LOOP_COUNT
from runner import Runner, Conflict
from validator import MAX_DEPTH, MAX_PROGRAM_SIZE
from vm import MAX_OPS

BASE = Path(__file__).resolve().parent
DB_PATH = str(BASE / "darwins_engine.db")

app = FastAPI(title="Darwin's Engine")
runner = Runner(DB_PATH)
ablations = ablation.AblationRunner(DB_PATH)


class Params(BaseModel):
    """What the Parameters box sends. Rates are percentages here."""
    population_size: int = Field(100, ge=10, le=300)
    max_generations: int = Field(200, ge=1, le=2000)
    mutation_rate_pct: float = Field(30, ge=0, le=100)
    crossover_rate_pct: float = Field(70, ge=0, le=100)
    evolution_seed: int = Field(1, ge=0, le=2**31 - 1)
    dataset_seed: int = Field(1, ge=0, le=2**31 - 1)
    allow_store: bool = False
    oob_policy: Literal["noop", "terminate"] = "noop"

    def to_config(self) -> Config:
        return Config(
            evolution_seed=self.evolution_seed,
            dataset_seed=self.dataset_seed,
            population_size=self.population_size,
            max_generations=self.max_generations,
            crossover_rate=round(self.crossover_rate_pct / 100, 6),
            mutation_rate=round(self.mutation_rate_pct / 100, 6),
            allow_store=self.allow_store,
            oob_policy=self.oob_policy,
        )


def _no_ablation():
    if ablations.running():
        raise HTTPException(status_code=409, detail="An ablation is running. Wait for it or stop it first.")


def _conflict(exc: Conflict):
    return HTTPException(status_code=409, detail=str(exc))


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/info")
def info():
    c = Config()
    return {
        "engine_version": ENGINE_VERSION,
        "python_version": platform.python_version(),
        "spec": "V1.7",
        "database": DB_PATH,
        "defaults": {
            "population_size": c.population_size,
            "max_generations": c.max_generations,
            "mutation_rate_pct": c.mutation_rate * 100,
            "crossover_rate_pct": c.crossover_rate * 100,
            "evolution_seed": c.evolution_seed,
            "dataset_seed": c.dataset_seed,
        },
        "fixed": {
            "array_size": N,
            "registers": NUM_REGISTERS,
            "max_operations": MAX_OPS,
            "max_depth": MAX_DEPTH,
            "max_size": MAX_PROGRAM_SIZE,
            "loop_min": 1,
            "loop_max": MAX_LOOP_COUNT,
            "tournament_size": c.tournament_size,
            "elitism": c.elitism,
        },
    }


@app.get("/api/state")
def state():
    return runner.snapshot()


@app.get("/api/best")
def best():
    """Genome tree, pseudo code and test cases of the best individual so far."""
    return {"best": runner.best_individual()}


@app.post("/api/start")
def start(p: Params):
    _no_ablation()
    try:
        runner.start(p.to_config())
    except Conflict as exc:
        raise _conflict(exc)
    return {"ok": True}


@app.post("/api/pause")
def pause():
    try:
        runner.pause()
    except Conflict as exc:
        raise _conflict(exc)
    return {"ok": True}


@app.post("/api/step")
def step(p: Params):
    _no_ablation()
    try:
        runner.step(p.to_config())
    except Conflict as exc:
        raise _conflict(exc)
    return {"ok": True}


@app.post("/api/stop")
def stop():
    try:
        runner.stop()
    except Conflict as exc:
        raise _conflict(exc)
    return {"ok": True}


# ---------------------------------------------------------------- saved experiments
def _saved(fn, *args):
    """Call a library function and turn its errors into plain HTTP answers."""
    try:
        return fn(DB_PATH, *args)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\""))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/experiments")
def experiments():
    return {"experiments": library.list_experiments(DB_PATH)}


@app.get("/api/experiments/{experiment_id}/view")
def experiment_view(experiment_id: int):
    return _saved(library.saved_view, experiment_id)


@app.get("/api/experiments/{experiment_id}/population")
def experiment_population(experiment_id: int, generation: int):
    return {"rows": _saved(library.population_rows, experiment_id, generation)}


@app.get("/api/experiments/{experiment_id}/individual/{algo_id}")
def experiment_individual(experiment_id: int, algo_id: int):
    return _saved(library.individual_view, experiment_id, algo_id)


def _need_idle():
    if runner.snapshot()["state"] in ("running", "pausing", "paused", "stopping"):
        raise HTTPException(status_code=409, detail="Wait until the running experiment is finished or stopped.")


@app.post("/api/experiments/{experiment_id}/verify")
def experiment_verify(experiment_id: int):
    _need_idle()
    return _saved(library.verify, experiment_id)


@app.post("/api/experiments/{experiment_id}/audit")
def experiment_audit(experiment_id: int):
    return _saved(library.audit, experiment_id)


# ---------------------------------------------------------------------- ablation
class AblationParams(BaseModel):
    seeds: int = Field(5, ge=1, le=30)
    first_seed: int = Field(1, ge=0, le=2**31 - 1)
    population_size: int = Field(100, ge=10, le=300)
    max_generations: int = Field(200, ge=1, le=2000)
    dataset_seed: int = Field(1, ge=0, le=2**31 - 1)
    variants: list[Literal["baseline", "store_on", "terminate"]] = Field(min_length=1, max_length=3)


@app.get("/api/ablation/state")
def ablation_state():
    return ablations.snapshot()


@app.post("/api/ablation/start")
def ablation_start(p: AblationParams):
    if runner.snapshot()["state"] in ("running", "pausing", "paused", "stopping"):
        raise HTTPException(status_code=409, detail="Wait until the running experiment is finished or stopped.")
    variants = list(dict.fromkeys(p.variants))
    if p.seeds * len(variants) > 60:
        raise HTTPException(status_code=409, detail="At most 60 runs per ablation.")
    try:
        ablations.start(list(range(p.first_seed, p.first_seed + p.seeds)), variants,
                        p.population_size, p.max_generations, p.dataset_seed)
    except ablation.AblationBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"ok": True}


@app.post("/api/ablation/stop")
def ablation_stop():
    ablations.stop()
    return {"ok": True}


@app.get("/api/ablations")
def ablation_list():
    return {"ablations": library.list_ablations(DB_PATH)}


@app.get("/api/ablations/{ablation_id}")
def ablation_get(ablation_id: int):
    return _saved(library.ablation_result, ablation_id)


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


def main():
    args = sys.argv[1:]
    port = next((int(a) for a in args if a.isdigit()), 8000)
    url = f"http://127.0.0.1:{port}"
    if "--no-browser" not in args:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"Darwin's Engine is running at {url}")
    print("Leave this window open while you use it. Press Ctrl+C here to quit.")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
