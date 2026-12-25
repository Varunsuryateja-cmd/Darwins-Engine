"""Read a canonical genome string back into a Program.

This is the reverse of genome.serialize(). It only checks the text format.
Whether the program is legal (depth, scope, size...) is still the validator's job.

    parse_genome(serialize(p)) == p    for every program p
"""
import re

from genome import (
    ArrayOp, Compare, Const, Counter, If, Load, Loop, Program, RegOp, Store,
    Swap, COUNTER_NAMES, OPERATORS,
)

_TOKEN = re.compile(r"A\[[^\]]*\]|[{}();]|<=|>=|==|!=|<|>|[A-Za-z]+\d*|\d+")


class ParseError(ValueError):
    pass


def _tokenize(text):
    tokens, pos = [], 0
    for m in _TOKEN.finditer(text):
        gap = text[pos:m.start()]
        if gap.strip():
            raise ParseError(f"unexpected text {gap.strip()!r}")
        tokens.append(m.group())
        pos = m.end()
    if text[pos:].strip():
        raise ParseError(f"unexpected text {text[pos:].strip()!r}")
    return tokens


def _loc(text):
    if text.isdigit():
        return Const(int(text))
    m = re.fullmatch(r"([ijklm])([+-]1)?", text)
    if not m:
        raise ParseError(f"bad location {text!r}")
    level = COUNTER_NAMES.index(m.group(1))
    offset = 0 if m.group(2) is None else int(m.group(2))
    return Counter(level, offset)


def _array_loc(token):
    if not (token.startswith("A[") and token.endswith("]")):
        raise ParseError(f"expected A[...], got {token!r}")
    return _loc(token[2:-1])


def _register(token):
    m = re.fullmatch(r"R(\d+)", token)
    if not m:
        raise ParseError(f"expected a register like R0, got {token!r}")
    return int(m.group(1))


def _operand(token):
    if token.startswith("A["):
        return ArrayOp(_array_loc(token))
    return RegOp(_register(token))


class _Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, expected=None):
        tok = self.peek()
        if tok is None:
            raise ParseError("unexpected end of genome")
        if expected is not None and tok != expected:
            raise ParseError(f"expected {expected!r}, got {tok!r}")
        self.i += 1
        return tok

    def statement(self):
        word = self.take()
        if word == "LOAD":
            reg = _register(self.take())
            return Load(reg, _array_loc(self.take()))
        if word == "STORE":
            reg = _register(self.take())
            return Store(reg, _array_loc(self.take()))
        if word == "SWAP":
            a = _array_loc(self.take())
            return Swap(a, _array_loc(self.take()))
        if word == "IF":
            self.take("(")
            left = _operand(self.take())
            op = self.take()
            if op not in OPERATORS:
                raise ParseError(f"bad operator {op!r}")
            right = _operand(self.take())
            self.take(")")
            return If(Compare(left, op, right), self.braced_block())
        if word == "LOOP":
            count = self.take()
            if not count.isdigit():
                raise ParseError(f"bad loop count {count!r}")
            return Loop(int(count), self.braced_block())
        raise ParseError(f"unknown statement {word!r}")

    def braced_block(self):
        self.take("{")
        body = []
        if self.peek() != "}":
            while True:
                body.append(self.statement())
                if self.peek() == ";":
                    self.take(";")
                    continue
                break
        self.take("}")
        return tuple(body)

    def program(self):
        body = []
        while self.peek() != "HALT":
            body.append(self.statement())
            self.take(";")
        self.take("HALT")
        if self.peek() is not None:
            raise ParseError(f"text after HALT: {self.peek()!r}")
        return Program(tuple(body))


def parse_genome(text: str) -> Program:
    return _Parser(_tokenize(text)).program()
