"""Peak `generate` step for the Trie benchmark.

Usage: python -I bench/gen.py SEED INPUTS_DIR

Writes INPUTS_DIR/ops.json, a seeded sequence of Trie operations that
bench/bench_trie.py replays:

    {"ops": [["insert", "abc"], ["contains", "ab"], ["len", null], ...]}

An argument is one of:
  - a str;
  - null or an int, which every method must reject with TypeError;
  - a str holding a lone surrogate, which must be rejected with ValueError;
  - {"sub": s}: s passed as a str subclass, which the trie stores as plain str.

The file is ASCII-only JSON, so lone surrogates survive as \\udXXX escapes.
Only ordered containers are iterated, so the file depends on SEED alone and
not on str hash randomisation.
"""

import json
import os
import random
import sys

# Sizes, tuned so that one round of the unchanged trie.py takes about a second.
N_WORDS = 400  # distinct words inserted up front (the empty word among them)
N_MIXED = 1500  # operations in the mixed phase
N_STEMS = 40  # shared word beginnings, so that stored words share prefixes
N_NODE_COUNT = 4  # node_count calls spread over the mixed phase
N_EMPTY_PREFIX = 2  # starts_with("") calls spread over the mixed phase

# Most characters are lowercase ASCII. The rest exercise ordering: an
# uppercase letter and "~" within ASCII, then 2-, 3- and 4-byte UTF-8
# characters, including U+FF61, which sorts before U+1F600 by UTF-8 bytes
# (Rust's str order) but after it by UTF-16 code units.
ASCII = "abcdefghijklmnopqrstuvwxyz"
EXOTIC = "Z~é中国｡\U0001f600"
P_EXOTIC = 0.07

# Arguments that every method must refuse.
INVALID = [None, 7, "a\ud800", "\udfff"]
METHODS = ["insert", "contains", "in", "remove", "starts_with", "with_prefix"]

# The mixed phase: operation kinds and their weights.
MIXED = {
    "contains": 26,
    "in": 6,
    "starts_with": 14,
    "with_prefix": 12,
    "remove": 18,
    "insert": 20,
    "len": 2,
    "__len__": 2,
}
P_SUBCLASS = 0.03  # chance that a word argument is passed as a str subclass


class _Words:
    """A set of words whose order depends on the seed alone."""

    def __init__(self):
        self.items = []
        self.index = {}

    def __contains__(self, word):
        return word in self.index

    def __len__(self):
        return len(self.items)

    def add(self, word):
        if word not in self.index:
            self.index[word] = len(self.items)
            self.items.append(word)

    def discard(self, word):
        i = self.index.pop(word, None)
        if i is None:
            return
        last = self.items.pop()
        if i < len(self.items):
            self.items[i] = last
            self.index[last] = i

    def pick(self, rng):
        return rng.choice(self.items)


class _Gen:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.stems = [self.chars(self.rng.randint(1, 3)) for _ in range(N_STEMS)]
        self.stored = _Words()
        self.removed = _Words()

    def char(self):
        if self.rng.random() < P_EXOTIC:
            return self.rng.choice(EXOTIC)
        return self.rng.choice(ASCII)

    def chars(self, n):
        return "".join(self.char() for _ in range(n))

    def word(self):
        return self.rng.choice(self.stems) + self.chars(self.rng.randint(0, 8))

    def miss(self):
        """A word that is probably not stored: often an extension or a
        proper prefix of a stored word."""
        r = self.rng.random()
        if self.stored and r < 0.4:
            return self.stored.pick(self.rng) + self.char()
        if self.stored and r < 0.7:
            return self.stored.pick(self.rng)[:-1]
        return self.word()

    def prefix(self, lo, hi):
        """Usually a non-empty prefix of a stored word, else 2 random chars."""
        if self.stored and self.rng.random() < 0.8:
            w = self.stored.pick(self.rng)
            if w:
                return w[: self.rng.randint(min(lo, len(w)), min(hi, len(w)))]
        return self.chars(2)

    def did_insert(self, word):
        self.stored.add(word)
        self.removed.discard(word)

    def did_remove(self, word):
        if word in self.stored:
            self.stored.discard(word)
            self.removed.add(word)

    def build(self):
        """Insert the vocabulary in shuffled order, with some duplicates."""
        vocab = {"": None}
        while len(vocab) < N_WORDS:
            vocab[self.word()] = None
        order = list(vocab)
        self.rng.shuffle(order)
        ops = []
        for w in order:
            ops.append(["insert", w])
            self.did_insert(w)
            if self.rng.random() < 0.1:
                ops.append(["insert", self.stored.pick(self.rng)])
        return ops

    def mixed_op(self, kind):
        rng = self.rng
        if kind in ("len", "__len__", "node_count"):
            return [kind, None]
        if kind in ("contains", "in"):
            hit = self.stored and rng.random() < 0.6
            arg = self.stored.pick(rng) if hit else self.miss()
        elif kind == "starts_with":
            arg = self.prefix(1, 4)
        elif kind == "with_prefix":
            arg = self.prefix(2, 4)
        elif kind == "remove":
            hit = self.stored and rng.random() < 0.75
            arg = self.stored.pick(rng) if hit else self.miss()
            self.did_remove(arg)
        elif kind == "insert":
            r = rng.random()
            if self.removed and r < 0.3:
                arg = self.removed.pick(rng)
            elif self.stored and r < 0.5:
                arg = self.stored.pick(rng)
            else:
                arg = self.word()
            self.did_insert(arg)
        else:
            raise AssertionError(kind)
        if rng.random() < P_SUBCLASS:
            arg = {"sub": arg}
        return [kind, arg]

    def mixed(self):
        kinds, weights = zip(*MIXED.items())
        plan = list(self.rng.choices(kinds, weights, k=N_MIXED))
        # The operations that are slowest in the unchanged trie.py come at
        # fixed counts, so that they cannot dominate a round by chance.
        for kind in ["node_count"] * N_NODE_COUNT:
            plan[self.rng.randrange(len(plan))] = kind
        ops = [self.mixed_op(kind) for kind in plan]
        for _ in range(N_EMPTY_PREFIX):
            ops.insert(self.rng.randrange(len(ops) + 1), ["starts_with", ""])
        # Refused arguments change nothing, so they may go anywhere.
        for method in METHODS:
            for bad in INVALID:
                ops.insert(self.rng.randrange(len(ops) + 1), [method, bad])
        return ops

    def ops(self):
        ops = self.build()
        ops += self.mixed()
        ops += [["len", None], ["node_count", None], ["with_prefix", ""]]
        return ops


def main(argv):
    if len(argv) != 3:
        sys.exit(f"usage: {argv[0]} SEED INPUTS_DIR")
    seed, inputs = int(argv[1]), argv[2]
    ops = _Gen(seed).ops()
    os.makedirs(inputs, exist_ok=True)
    with open(os.path.join(inputs, "ops.json"), "w", encoding="ascii") as f:
        json.dump({"ops": ops}, f, ensure_ascii=True, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
