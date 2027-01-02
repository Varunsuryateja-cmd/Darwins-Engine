# Darwin's Engine

A Genetic Programming laboratory that evolves a sorting program for arrays of 6 numbers.
Programs are trees of small instructions (loops, comparisons, swaps) that run inside a
custom virtual machine. The engine generates random programs, scores them, and improves them
with selection, crossover and mutation. A local web interface with a classic Windows 2000 look
lets you run, inspect and compare experiments.

Built from the frozen V1.7 specification (`Darwins_Engine_V1_7_FINAL_Frozen_Spec.pdf`).

## What it does

- **Genome and validator:** typed program tree, five validation checks (grammar, STORE flag,
  depth at most 6, loop-counter scope, size at most 60 nodes).
- **Virtual machine:** 4 registers, loop counters, an exact operation cost table, a 500-operation
  budget, and a choice of soft faults or termination for out-of-bounds access.
- **Evolution:** tournament selection (size 3), elitism (2), same-type subtree crossover,
  point, replace, insert and delete mutation, bounded retry on invalid children.
- **Datasets:** 40 training arrays and 100 held-out arrays from a stored seed. The held-out set
  never influences selection.
- **Reproducibility:** the same seeds and settings give the same trajectory hash, checked by a
  regression test and by the Verify button.
- **Storage:** every experiment, genome, parent link, per-case result and dataset goes into SQLite.
- **Interface:** live fitness chart, genome tree, pseudo code, test cases table, population
  browser, saved-experiment tree, Verify and Audit, and an ablation runner.

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
pip install pytest httpx2
```

`httpx2` is only needed by the tests.

## Run

```
python app.py
```

It opens `http://127.0.0.1:8000`. Use `python app.py 8001` for another port.

Run the tests:

```
python -m pytest
```

## Project layout

| File | Purpose |
|---|---|
| `genome.py`, `validator.py`, `genome_parser.py` | program tree, validation, parsing saved genomes |
| `vm.py`, `programs.py` | virtual machine and hand-written reference programs |
| `generator.py`, `operators.py` | random programs, mutation, crossover |
| `datasets.py`, `fitness.py`, `selection.py` | datasets, scoring, selection |
| `evolution.py` | the evolution loop and trajectory hash |
| `storage.py`, `library.py` | SQLite storage and read-only views of saved runs |
| `runner.py`, `ablation.py` | background experiment and ablation runners |
| `render.py` | genome tree, pseudo code and test case tables for the screen |
| `app.py`, `static/` | web server and the page |

The engine files know nothing about the web. The interface only reads engine state and
advances generations, so pressing Start, Pause, Step or Stop never changes a result.

## Ablation

The ablation tab runs the same experiment under three rule sets on the same seeds and data:

1. Baseline: STORE off, out-of-bounds instructions become soft faults.
2. STORE allowed.
3. Out-of-bounds terminates the case (the V1.6 behavior).

Results: Ablation #2 (population 100, 200 generations, dataset seed 1, evolution seeds 1 to 5). Terminating on the first out-of-bounds access failed to sort all training arrays in any run (0 of 5) and averaged fitness 71.95, against 90.20 for the baseline and 93.92 with STORE allowed. Baseline and STORE were not distinguishable at this sample size (3 of 5 training solves each). Two of the three baseline solvers did not sort all held-out arrays, so the evolved programs partly overfit the training set.

## Known issue in the specification

Test vectors T1 and T3 list 97 and 142 operations. Counting with the spec's own cost table gives
96 and 141 (T1 has 9 swaps, 25 comparisons at 2 each, loop entries and iterations, plus HALT).
T2, T4 and T5 match the table exactly. The tests use 96 and 141.

## Status

V1 engine and interface are complete. V2 ideas from the spec (variable-length arrays, constants,
else branches, more problems, lineage view) are not started.
