"""Check retrieval pressure, question isolation, and citation validation offline."""
import json
import unittest

from autoresearch_pressure import BUDGET, FIXTURES, expand, pack, trial

CASES = json.loads((FIXTURES / "cross-session.json").read_text())


class PressureTests(unittest.TestCase):
    def test_history_exceeds_answer_budget(self):
        for case in CASES:
            with self.subTest(case=case["id"]):
                history, scoring = expand(case)
                raw = pack(case["question"], history)
                required = scoring["sources"]
                self.assertGreater(len(json.dumps(history).encode()), BUDGET)
                self.assertFalse(set(required) <= raw.keys())
                selected = pack(case["question"], history, ["missing", *required, required[0]])
                self.assertLessEqual(len(json.dumps(selected).encode()), BUDGET)
                self.assertEqual(list(selected)[:len(required)], required)
                self.assertEqual(selected.keys() - history.keys(), set())

    def test_supplied_rankings_do_not_fall_back_to_keyword_results(self):
        case = CASES[0]
        history, _ = expand(case)
        ranked = ["s22", "s8", "s16"]
        self.assertEqual(list(pack(case["question"], history, ranked=ranked)), ranked)
        self.assertEqual(pack(case["question"], history, ranked=[]), {})
        self.assertEqual(list(pack(case["question"], history, ["s16"], ["s8"], ranked=ranked)),
                         ["s16", "s22"])

    def test_only_delivered_original_citations_count(self):
        case = CASES[0]
        history, scoring = expand(case)
        required = scoring["sources"]

        def reader(_system, payload):
            if "sessions" in payload:
                self.assertEqual(payload["sessions"], history)
                self.assertNotIn(case["question"], json.dumps(payload))
                reply = {"sources": [None, "made-up", *required, required[0]]}
            else:
                reply = {"answer": case["answer"], "citations": required}
            return reply, {"input": 1, "output": 1}

        self.assertFalse(trial(case, "archive", reader)["grounded"])
        mapped = trial(case, "source_map", reader)
        self.assertTrue(mapped["grounded"])
        self.assertEqual(mapped["pointers"], required)

    def test_retired_sessions_cannot_reenter_via_keyword_ranking(self):
        case = CASES[0]
        history, scoring = expand(case)
        required = scoring["sources"]
        retired = "s2"

        def reader(_system, payload):
            if "sessions" in payload:
                return {"sources": [retired, *required], "retired": [retired], "hint": "frost " * 30}, {"input": 1, "output": 1}
            evidence = payload["evidence"]
            self.assertNotIn(retired, evidence)
            self.assertLessEqual(len(json.dumps(evidence, ensure_ascii=False).encode()), BUDGET)
            self.assertTrue(set(required) <= evidence.keys())
            self.assertLessEqual(len(evidence["maintenance_hint"]), 160)
            return {"answer": case["answer"], "citations": [*required, "maintenance_hint"]}, {"input": 1, "output": 1}

        self.assertFalse(trial(case, "annotated", reader)["grounded"])


if __name__ == "__main__":
    unittest.main()
