"""A set of Unicode strings stored as a prefix tree (trie).

Each edge of the tree is labelled with one Unicode code point, so the nodes
below the root correspond one-to-one with the distinct non-empty prefixes of
the stored words. Strings are stored exactly as given (no normalisation), and
listings are ordered the way Rust orders ``str`` values: lexicographically by
their UTF-8 bytes, which is the same as ordering by code points.

Only Python ``str`` values that are valid Unicode text are accepted: anything
that is not a ``str`` raises ``TypeError``, and a string containing a lone
surrogate (which cannot be encoded as UTF-8) raises ``ValueError``.
"""

__all__ = ["Trie"]


class _Node:
    __slots__ = ("children", "end")

    def __init__(self):
        self.children = []
        self.end = False


def _check(word):
    if not isinstance(word, str):
        raise TypeError(f"expected str, got {type(word).__name__}")
    try:
        word.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"not valid Unicode text: {word!r}") from exc
    return str.__str__(word)


def _child(node, ch):
    for label, child in node.children:
        if label == ch:
            return child
    return None


class Trie:
    """A set of strings, stored one code point per node."""

    def __init__(self):
        self._root = _Node()

    def insert(self, word: str) -> bool:
        """Store ``word``. Return True if it was not stored before."""
        word = _check(word)
        if self.contains(word):
            return False
        node = self._root
        for i in range(len(word)):
            node = self._root
            for ch in word[: i + 1]:
                child = _child(node, ch)
                if child is None:
                    child = _Node()
                    node.children.append((ch, child))
                node = child
        node.end = True
        return True

    def contains(self, word: str) -> bool:
        """Return whether ``word`` is stored."""
        word = _check(word)
        return word in self._words()

    def len(self) -> int:
        """Return the number of stored words (the empty word included)."""
        return len(self._words())

    def node_count(self) -> int:
        """Return the number of nodes: the root plus one per distinct
        non-empty prefix of the stored words."""
        seen = []
        stack = [self._root]
        while stack:
            node = stack.pop()
            if any(node is other for other in seen):
                continue
            seen.append(node)
            for _, child in node.children:
                stack.append(child)
        return len(seen)

    def starts_with(self, prefix: str) -> bool:
        """Return whether some stored word begins with ``prefix``.

        A word equal to ``prefix`` counts. The empty prefix is true exactly
        when the trie holds at least one word.
        """
        return len(self.with_prefix(prefix)) > 0

    def with_prefix(self, prefix: str) -> list[str]:
        """Return every stored word that begins with ``prefix``, in ascending
        order as Rust compares strings (by UTF-8 bytes)."""
        prefix = _check(prefix)
        matches = []
        for word in self._words():
            if len(word) < len(prefix):
                continue
            same = True
            for i in range(len(prefix)):
                if word[i] != prefix[i]:
                    same = False
                    break
            if same:
                matches.append(word)
        swapped = True
        while swapped:
            swapped = False
            for i in range(len(matches) - 1):
                if matches[i].encode("utf-8") > matches[i + 1].encode("utf-8"):
                    matches[i], matches[i + 1] = matches[i + 1], matches[i]
                    swapped = True
        return matches

    def remove(self, word: str) -> bool:
        """Remove ``word`` and return whether it was stored.

        Nodes that no remaining word needs are dropped. If ``word`` was not
        stored, nothing changes.
        """
        word = _check(word)
        if not self.contains(word):
            return False
        node = self._root
        for ch in word:
            node = _child(node, ch)
        node.end = False
        while self._prune():
            pass
        return True

    def __len__(self) -> int:
        return self.len()

    def __contains__(self, word: str) -> bool:
        return self.contains(word)

    def _words(self):
        words = []
        stack = [(self._root, "")]
        while stack:
            node, prefix = stack.pop()
            if node.end:
                words.append(prefix)
            for ch, child in node.children:
                path = ""
                for c in prefix:
                    path = path + c
                stack.append((child, path + ch))
        return words

    def _prune(self):
        removed = False
        stack = [self._root]
        while stack:
            node = stack.pop()
            kept = []
            for ch, child in node.children:
                if child.children or child.end:
                    kept.append((ch, child))
                else:
                    removed = True
            node.children = kept
            for _, child in kept:
                stack.append(child)
        return removed
