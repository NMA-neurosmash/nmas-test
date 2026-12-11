import random
import unittest

from trie import Trie


def rust_sorted(words):
    return sorted(words, key=lambda s: s.encode("utf-8"))


def expected_node_count(words):
    return 1 + len({w[:i] for w in words for i in range(1, len(w) + 1)})


def state(t):
    return t.len(), t.node_count(), t.with_prefix("")


class BasicTest(unittest.TestCase):
    def test_new_trie_is_empty(self):
        t = Trie()
        self.assertEqual(t.len(), 0)
        self.assertEqual(len(t), 0)
        self.assertEqual(t.node_count(), 1)
        self.assertFalse(t.contains(""))
        self.assertFalse(t.starts_with(""))
        self.assertFalse(t.starts_with("a"))
        self.assertEqual(t.with_prefix(""), [])
        self.assertFalse(t.remove(""))
        self.assertFalse(t.remove("a"))
        self.assertEqual(state(t), (0, 1, []))

    def test_empty_word(self):
        t = Trie()
        self.assertTrue(t.insert(""))
        self.assertTrue(t.contains(""))
        self.assertIn("", t)
        self.assertEqual(t.len(), 1)
        self.assertEqual(t.node_count(), 1)
        self.assertTrue(t.starts_with(""))
        self.assertFalse(t.starts_with("a"))
        self.assertEqual(t.with_prefix(""), [""])
        self.assertFalse(t.insert(""))

        t.insert("ab")
        self.assertEqual(t.with_prefix(""), ["", "ab"])
        self.assertEqual(t.with_prefix("a"), ["ab"])
        self.assertTrue(t.remove(""))
        self.assertFalse(t.contains(""))
        self.assertEqual(t.len(), 1)
        self.assertEqual(t.node_count(), 3)
        self.assertTrue(t.starts_with(""))

        self.assertTrue(t.remove("ab"))
        self.assertFalse(t.starts_with(""))
        self.assertEqual(state(t), (0, 1, []))

    def test_duplicate_insert_changes_nothing(self):
        t = Trie()
        self.assertTrue(t.insert("hello"))
        before = state(t)
        self.assertFalse(t.insert("hello"))
        self.assertEqual(state(t), before)
        self.assertEqual(before, (1, 6, ["hello"]))

    def test_contains_is_exact(self):
        t = Trie()
        t.insert("cart")
        self.assertTrue(t.contains("cart"))
        self.assertFalse(t.contains("car"))
        self.assertFalse(t.contains("carts"))
        self.assertFalse(t.contains(""))

    def test_remove_prunes_unneeded_nodes(self):
        t = Trie()
        for w in ["car", "cat", "cart"]:
            t.insert(w)
        self.assertEqual(t.node_count(), 6)  # root, c, ca, car, cat, cart

        self.assertTrue(t.remove("cart"))
        self.assertEqual(t.node_count(), 5)
        self.assertFalse(t.contains("cart"))
        self.assertTrue(t.contains("car"))

        t.insert("cart")
        self.assertTrue(t.remove("car"))
        self.assertEqual(t.node_count(), 6)  # "car" is still a prefix of "cart"
        self.assertFalse(t.contains("car"))
        self.assertTrue(t.starts_with("car"))
        self.assertEqual(t.with_prefix("car"), ["cart"])

        self.assertTrue(t.remove("cart"))
        self.assertEqual(t.node_count(), 4)  # root, c, ca, cat
        self.assertTrue(t.remove("cat"))
        self.assertEqual(state(t), (0, 1, []))

    def test_failed_remove_changes_nothing(self):
        t = Trie()
        for w in ["car", "cat", "cart"]:
            t.insert(w)
        before = state(t)
        for w in ["ca", "c", "", "cab", "carts", "zzz"]:
            with self.subTest(word=w):
                self.assertFalse(t.remove(w))
                self.assertEqual(state(t), before)

    def test_remove_twice(self):
        t = Trie()
        t.insert("x")
        self.assertTrue(t.remove("x"))
        self.assertFalse(t.remove("x"))
        self.assertEqual(state(t), (0, 1, []))

    def test_starts_with(self):
        t = Trie()
        t.insert("apple")
        t.insert("apricot")
        self.assertTrue(t.starts_with(""))
        self.assertTrue(t.starts_with("ap"))
        self.assertTrue(t.starts_with("apple"))
        self.assertFalse(t.starts_with("apples"))
        self.assertFalse(t.starts_with("b"))
        t.remove("apricot")
        self.assertFalse(t.starts_with("apr"))
        self.assertTrue(t.starts_with("app"))

    def test_with_prefix(self):
        t = Trie()
        for w in ["banana", "band", "ban", "bandana", "apple", "b"]:
            t.insert(w)
        self.assertEqual(t.with_prefix("ban"), ["ban", "banana", "band", "bandana"])
        self.assertEqual(t.with_prefix("band"), ["band", "bandana"])
        self.assertEqual(t.with_prefix("bandanas"), [])
        self.assertEqual(t.with_prefix("c"), [])
        self.assertEqual(
            t.with_prefix(""), ["apple", "b", "ban", "banana", "band", "bandana"]
        )


class UnicodeTest(unittest.TestCase):
    def test_rust_string_order(self):
        words = ["b", "a", "B", "ab", "abc", "", "é", "z", "中",
                 "\U0001f600", "｡", "Z", "a b", "~"]
        t = Trie()
        for w in words:
            t.insert(w)
        # By UTF-8 bytes (= code points). U+FF61 sorts before U+1F600 here,
        # though UTF-16 order would put it after.
        expected = ["", "B", "Z", "a", "a b", "ab", "abc", "b", "z", "~",
                    "é", "中", "｡", "\U0001f600"]
        self.assertEqual(t.with_prefix(""), expected)
        self.assertEqual(expected, rust_sorted(words))

    def test_edges_are_code_points(self):
        composed, decomposed = "é", "é"
        t = Trie()
        t.insert(composed)
        t.insert(decomposed)
        self.assertEqual(t.len(), 2)
        self.assertEqual(t.node_count(), 4)  # root, "é", "e", "é"
        self.assertTrue(t.starts_with("e"))
        self.assertEqual(t.with_prefix("e"), [decomposed])
        self.assertTrue(t.remove(composed))
        self.assertEqual(t.node_count(), 3)
        self.assertFalse(t.contains(composed))
        self.assertTrue(t.contains(decomposed))

    def test_astral_and_cjk(self):
        t = Trie()
        for w in ["\U0001f600\U0001f603", "\U0001f600", "中文", "中国"]:
            t.insert(w)
        self.assertEqual(t.node_count(), 6)
        self.assertEqual(t.with_prefix("中"), ["中国", "中文"])
        self.assertEqual(
            t.with_prefix("\U0001f600"), ["\U0001f600", "\U0001f600\U0001f603"]
        )
        self.assertTrue(t.starts_with("\U0001f600"))
        self.assertFalse(t.starts_with("\U0001f603"))

    def test_rejects_non_unicode(self):
        t = Trie()
        for method in (t.insert, t.contains, t.remove, t.starts_with, t.with_prefix):
            with self.subTest(method=method.__name__):
                with self.assertRaises(TypeError):
                    method(b"abc")
                with self.assertRaises(TypeError):
                    method(None)
                with self.assertRaises(ValueError):
                    method("a\ud800")
        self.assertEqual(state(t), (0, 1, []))

    def test_str_subclass_is_stored_as_plain_str(self):
        class Word(str):
            pass

        t = Trie()
        t.insert(Word("hi"))
        self.assertTrue(t.contains("hi"))
        self.assertIs(type(t.with_prefix("")[0]), str)


class LongWordTest(unittest.TestCase):
    def test_word_deeper_than_recursion_limit(self):
        word = "ab" * 550
        t = Trie()
        t.insert(word)
        self.assertTrue(t.contains(word))
        self.assertFalse(t.contains(word[:-1]))
        self.assertTrue(t.starts_with(word[:-1]))
        self.assertEqual(t.node_count(), len(word) + 1)
        self.assertEqual(t.with_prefix("ab"), [word])
        self.assertTrue(t.remove(word))
        self.assertEqual(state(t), (0, 1, []))


class RandomisedTest(unittest.TestCase):
    ALPHABET = "abé中｡\U0001f600"

    def random_word(self, rng):
        return "".join(rng.choice(self.ALPHABET) for _ in range(rng.randint(0, 4)))

    def test_matches_reference_set(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                t, ref = Trie(), set()
                for _ in range(600):
                    word = self.random_word(rng)
                    if rng.random() < 0.65:
                        self.assertEqual(t.insert(word), word not in ref)
                        ref.add(word)
                    else:
                        if ref and rng.random() < 0.7:
                            word = rng.choice(sorted(ref))
                        self.assertEqual(t.remove(word), word in ref)
                        ref.discard(word)

                    self.assertEqual(t.len(), len(ref))
                    self.assertEqual(t.node_count(), expected_node_count(ref))
                    self.assertEqual(t.contains(word), word in ref)
                    probes = {"", word[: rng.randint(0, len(word))], self.random_word(rng)[:2]}
                    for p in probes:
                        expected = rust_sorted(w for w in ref if w.startswith(p))
                        self.assertEqual(t.with_prefix(p), expected)
                        self.assertEqual(t.starts_with(p), bool(expected))


if __name__ == "__main__":
    unittest.main()
