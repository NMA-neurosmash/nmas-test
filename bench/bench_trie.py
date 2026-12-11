"""Peak `run` step: the Trie benchmark.

Usage: python -I bench/bench_trie.py INPUTS_DIR OUTPUTS_DIR

Replays INPUTS_DIR/ops.json (written by bench/gen.py) against trie.Trie, then
writes one JSON line per operation to OUTPUTS_DIR/results.jsonl. Peak times
the whole process (wall_ms). The gate diffs results.jsonl against the
unchanged code's, so every return value, its exact type, and every refused
argument must match.

trie.py is imported from this file's parent directory: $BUILD under Peak,
the repository's root when run by hand.
"""

import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Sub(str):
    """A str subclass: the trie must store and return such words as str."""


_OPS = {
    "insert": lambda t, a: t.insert(a),
    "contains": lambda t, a: t.contains(a),
    "in": lambda t, a: a in t,
    "remove": lambda t, a: t.remove(a),
    "starts_with": lambda t, a: t.starts_with(a),
    "with_prefix": lambda t, a: t.with_prefix(a),
    "len": lambda t, a: t.len(),
    "__len__": lambda t, a: len(t),
    "node_count": lambda t, a: t.node_count(),
}


def _decode(arg):
    if isinstance(arg, dict):
        return _Sub(arg["sub"])
    return arg


def run_benchmark(ops, trie_cls):
    """Apply each [name, arg] of ops to a new trie_cls() and return the
    results in order. A TypeError or ValueError is a result, recorded as
    {"error": name}; any other exception propagates."""
    trie = trie_cls()
    results = []
    for name, arg in ops:
        op = _OPS[name]
        try:
            result = op(trie, _decode(arg))
        except (TypeError, ValueError) as exc:
            result = {"error": type(exc).__name__}
        results.append(result)
    return results


def _encode(result):
    """A result as JSON that keeps its exact type: True and 1 differ, and a
    tuple, a str subclass or a numpy scalar shows up as a difference."""
    t = type(result)
    if t is list:
        return [w if type(w) is str else {"non_str": repr(w)} for w in result]
    if t in (bool, int, dict):
        return result
    return {"type": t.__name__, "repr": repr(result)}


def main(argv):
    if len(argv) != 3:
        sys.exit(f"usage: {argv[0]} INPUTS_DIR OUTPUTS_DIR")
    inputs, outputs = argv[1], argv[2]
    sys.path.insert(0, _ROOT)
    from trie import Trie

    with open(os.path.join(inputs, "ops.json"), encoding="ascii") as f:
        ops = json.load(f)["ops"]
    results = run_benchmark(ops, Trie)
    os.makedirs(outputs, exist_ok=True)
    path = os.path.join(outputs, "results.jsonl")
    with open(path, "w", encoding="ascii", newline="\n") as f:
        for result in results:
            f.write(json.dumps(_encode(result), ensure_ascii=True))
            f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
