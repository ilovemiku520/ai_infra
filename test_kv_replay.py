import json
import random
import unittest
from pathlib import Path

from kv_replay import Cache, replay


class CacheTests(unittest.TestCase):
    def test_shared_tail_splits_once_then_last_owner_writes_in_place(self):
        cache = Cache(4)
        cache.apply(dict(op="start", id="a", tokens=6))
        cache.apply(dict(op="fork", id="b", parent="a"))
        self.assertEqual((cache.physical, cache.private), (2, 4))
        cache.apply(dict(op="append", id="a", tokens=1))
        self.assertEqual((cache.physical, cache.copies), (3, 1))
        cache.apply(dict(op="append", id="b", tokens=3))
        self.assertEqual((cache.physical, cache.private, cache.copies), (4, 5, 1))
        cache.apply(dict(op="finish", id="a"))
        self.assertEqual(cache.physical, 3)
        cache.apply(dict(op="finish", id="b"))
        self.assertEqual((cache.physical, cache.private), (0, 0))
        self.assertEqual(cache.report(2)["copied_bytes"], 8)

    def test_aligned_prefix_and_pruning_avoid_copies(self):
        cache = Cache(4)
        cache.apply(dict(op="start", id="a", tokens=4))
        cache.apply(dict(op="fork", id="b", parent="a"))
        cache.apply(dict(op="append", id="b", tokens=1))
        cache.apply(dict(op="fork", id="c", parent="b"))
        cache.apply(dict(op="finish", id="b"))
        cache.apply(dict(op="append", id="c", tokens=3))
        self.assertEqual((cache.physical, cache.private, cache.copies), (2, 3, 0))

    def test_independent_starts_with_equal_lengths_are_private(self):
        rows = replay(['{"op":"start","id":"a","tokens":5}',
                       '{"op":"start","id":"b","tokens":5}'], [4, 8], 2)
        for row in rows:
            self.assertEqual(row["private_peak_bytes"], 32)
            self.assertEqual(row["shared_peak_bytes"], 32)
            self.assertEqual(row["live_sequences"], 2)

    def test_trace_errors_include_source_line(self):
        for bad in [
            "{", "null", "{}", '{"op":"stop","id":"b"}',
            '{"op":"start","id":"b","tokens":true}',
            '{"op":"append","id":"a","tokens":0}',
            '{"op":"append","id":"a","tokens":1.5}',
            '{"op":"start","id":"a","tokens":2}',
            '{"op":"fork","id":"b","parent":"missing"}',
            '{"op":"finish","id":"b"}', '{"op":"finish","id":"a","tokens":5}',
        ]:
            with self.subTest(event=bad), self.assertRaisesRegex(ValueError, "line 3"):
                replay(['{"op":"start","id":"a","tokens":1}', "", bad], [4], 2)

    def test_empty_or_invalid_configuration(self):
        for sizes, cost in [([], 1), ([0], 1), ([4], -1)]:
            with self.assertRaises(ValueError):
                replay(['{"op":"start","id":"a","tokens":1}'], sizes, cost)
        with self.assertRaisesRegex(ValueError, "empty trace"):
            replay([" "], [4], 1)

    def test_example_peaks_and_reclamation(self):
        trace = Path(__file__).parent / "examples" / "proof_search.jsonl"
        with trace.open(encoding="utf-8") as stream:
            rows = replay(stream, [8, 16, 32], 131072)
        for row, private, shared, copies in zip(rows, [1082, 1086, 1092],
                                                [334, 338, 344], [1, 4, 4]):
            self.assertEqual(row["private_peak_bytes"], private * 1024**2)
            self.assertEqual(row["shared_peak_bytes"], shared * 1024**2)
            self.assertEqual(row["cow_copies"], copies)
            self.assertEqual(row["live_sequences"], 0)

    def test_against_explicit_token_histories(self):
        # Every write produces fresh token IDs. Equal page contents therefore
        # identify exactly the pages inherited from a common ancestor.
        for size in (1, 3, 8, 16):
            rng = random.Random(42)
            cache = Cache(size)
            histories = {}
            next_token = 0
            for step in range(500):
                if not histories:
                    op = "start"
                elif len(histories) >= 12:
                    op = "finish"
                else:
                    op = rng.choice(("start", "fork", "append", "finish"))
                name = str(step) if op in ("start", "fork") else rng.choice(list(histories))
                event = dict(op=op, id=name)
                if op == "fork":
                    event["parent"] = rng.choice(list(histories))
                    histories[name] = histories[event["parent"]]
                elif op == "finish":
                    del histories[name]
                else:
                    count = rng.randint(1, 20)
                    event["tokens"] = count
                    tokens = tuple(range(next_token, next_token + count))
                    histories[name] = histories.get(name, ()) + tokens
                    next_token += count
                cache.apply(event)
                pages = [tokens[i:i + size] for tokens in histories.values()
                         for i in range(0, len(tokens), size)]
                self.assertEqual(cache.physical, len(set(pages)))
                self.assertEqual(cache.private, len(pages))


if __name__ == "__main__":
    unittest.main()
