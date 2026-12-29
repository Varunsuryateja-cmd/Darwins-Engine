"""The readable views of a genome must say exactly what the genome does."""
import random

from datasets import make_datasets
from evolution import Config, run
from fitness import evaluate
from generator import generate_valid
from genome import Program, Loop, Swap, Const, Counter, serialize
from programs import bubble
from render import tree_json, pseudo_code, program_depth, case_rows, best_view
from validator import validate
from vm import VM

A = [8, 3, 5, 1, 9, 2]


def test_pseudo_code_of_bubble_sort():
    assert pseudo_code(bubble()) == "\n".join([
        "for (i = 0; i < 5; i++) {",
        "    for (j = 0; j < 5; j++) {",
        "        if (A[j] > A[j+1]) {",
        "            swap(A[j], A[j+1]);",
        "        }",
        "    }",
        "}",
        "halt;",
    ])


def test_pseudo_code_of_empty_program():
    assert pseudo_code(Program(())) == "halt;"


def test_tree_of_bubble_sort():
    t = tree_json(bubble())
    assert t["kind"] == "program"
    outer, halt = t["children"]
    assert outer["kind"] == "loop" and "LOOP 5" in outer["text"] and "counter i" in outer["text"]
    inner = outer["children"][0]
    assert inner["kind"] == "loop" and "counter j" in inner["text"]
    cond = inner["children"][0]
    assert cond["kind"] == "if" and cond["text"] == "IF A[j] > A[j+1]"
    assert cond["children"][0]["text"] == "SWAP A[j] <-> A[j+1]"
    assert halt == {"kind": "halt", "text": "HALT", "children": []}


def count_nodes(t):
    return 1 + sum(count_nodes(c) for c in t["children"])


def test_tree_covers_every_statement_of_random_programs():
    rng = random.Random(1)
    for _ in range(500):
        p = generate_valid(rng, allow_store=True)
        t = tree_json(p)
        assert count_nodes(t) >= 2                     # at least the root and HALT
        assert pseudo_code(p).endswith("halt;")
        assert pseudo_code(p).count("{") == pseudo_code(p).count("}")


def test_depth_matches_the_spec():
    assert program_depth(bubble()) == 4                 # spec Section 4.2 says P1 has depth 4
    assert program_depth(Program(())) == 0
    five = Program((Loop(2, (Loop(2, (Loop(2, (Loop(2, (Loop(2, (Swap(Const(0), Const(1)),)),)),)),)),)),))
    assert program_depth(five) == 6 and validate(five)


def test_depth_never_exceeds_the_validator_limit():
    rng = random.Random(2)
    for _ in range(1000):
        assert program_depth(generate_valid(rng)) <= 6


def test_case_rows_for_bubble_sort():
    rows = case_rows(bubble(), [A, [1] * 6], VM())
    assert rows[0] == {"input": A, "expected": [1, 2, 3, 5, 8, 9], "output": [1, 2, 3, 5, 8, 9],
                       "ops": 96, "soft_faults": 0, "status": "HALT", "correctness": 1.0,
                       "passed": True}
    assert rows[1]["ops"] == 87 and rows[1]["passed"]


def test_case_rows_report_faults_and_failures():
    rows = case_rows(bubble(5, 8), [A], VM())
    assert rows[0]["soft_faults"] == 15 and rows[0]["passed"]
    rows = case_rows(bubble(5, 8), [A], VM(oob_policy="terminate"))
    assert rows[0]["status"] == "OUT_OF_BOUNDS" and not rows[0]["passed"]
    assert rows[0]["correctness"] == 0.0 and rows[0]["ops"] == 25


def test_partly_sorted_output_is_not_a_pass():
    p = Program((Loop(1, (Loop(1, (Swap(Const(0), Const(1)),)),)),))   # one swap only
    rows = case_rows(p, [A], VM())
    assert not rows[0]["passed"] and 0.0 < rows[0]["correctness"] < 1.0


def test_best_view_agrees_with_the_evaluation():
    train, _ = make_datasets(1)
    vm = VM()
    ev = evaluate(bubble(), train, vm)
    v = best_view(ev, 7, 3, train, vm)
    assert v["algo_id"] == 7 and v["generation"] == 3 and v["genome"] == ev.genome
    assert v["size"] == 6 and v["depth"] == 4
    assert v["fitness"] == ev.fitness and v["soft_faults"] == sum(ev.soft_faults) == 0
    assert len(v["train_cases"]) == 40 and v["held_cases"] is None
    assert all(r["passed"] for r in v["train_cases"])
    assert [r["ops"] for r in v["train_cases"]] == list(ev.ops)
    assert [r["correctness"] for r in v["train_cases"]] == list(ev.correctness)


def test_best_view_of_an_evolved_program():
    r = run(Config(evolution_seed=1, dataset_seed=1, population_size=20, max_generations=5))
    train, _ = make_datasets(1)
    v = best_view(r.best, 0, 5, train, VM())
    assert v["pseudo"].endswith("halt;") and v["tree"]["kind"] == "program"
    assert v["soft_faults"] == sum(x["soft_faults"] for x in v["train_cases"])
    assert sum(x["correctness"] for x in v["train_cases"]) / 40 == r.best.avg_correctness
