"""The parser must be the exact reverse of serialize()."""
import random

import pytest

from generator import generate_valid
from genome import Program, Loop, Swap, Const, serialize
from operators import mutate
from genome_parser import parse_genome, ParseError
from programs import bubble


def test_bubble_round_trip():
    text = serialize(bubble())
    assert parse_genome(text) == bubble()
    assert serialize(parse_genome(text)) == text


def test_empty_program():
    assert parse_genome("HALT") == Program(())
    assert serialize(Program(())) == "HALT"


def test_random_programs_round_trip():
    rng = random.Random(1)
    for _ in range(3000):
        p = generate_valid(rng, allow_store=True)
        text = serialize(p)
        assert parse_genome(text) == p, text


def test_mutants_round_trip():
    rng = random.Random(2)
    for _ in range(1000):
        p = mutate(rng, generate_valid(rng))
        assert parse_genome(serialize(p)) == p


def test_all_location_forms():
    p = Program((Loop(3, (Loop(2, (Swap(Const(5), Const(0)),)),)),))
    assert parse_genome(serialize(p)) == p
    text = "LOOP 3 { LOOP 2 { SWAP A[i-1] A[j+1]; SWAP A[i] A[4] } }; HALT"
    assert serialize(parse_genome(text)) == text


@pytest.mark.parametrize("bad", [
    "",                                     # nothing, no HALT
    "SWAP A[0] A[1]",                       # no HALT
    "HALT; HALT",                           # text after HALT
    "LOOP x { SWAP A[0] A[1] }; HALT",      # bad count
    "IF (A[0] ?? A[1]) { SWAP A[0] A[1] }; HALT",
    "SWAP A[q] A[1]; HALT",                 # bad location
    "JUMP 3; HALT",                         # unknown statement
    "LOAD R A[0]; HALT",                    # bad register
    "LOOP 2 { SWAP A[0] A[1]; HALT",        # missing brace
])
def test_bad_text_is_rejected(bad):
    with pytest.raises(ParseError):
        parse_genome(bad)
