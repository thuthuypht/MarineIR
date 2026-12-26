"""LLM-judge plumbing (offline): kappa, nDCG@10, external qrels for evaluate, judge fallback and consensus."""
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(BASE / "tools"))
import judge_external as je  # noqa: E402
import validation_score  # noqa: E402,F401
from evaluation import read_qrels  # noqa: E402


class Kappa(unittest.TestCase):
    def test_perfect_and_chance(self):
        self.assertEqual(je.kappa([0, 1, 2, 2], [0, 1, 2, 2]), 1.0)
        self.assertAlmostEqual(je.kappa([0, 0, 1, 1], [0, 1, 0, 1]), 0.0)
        self.assertGreater(je.kappa([0, 1, 2, 2], [0, 1, 1, 2], "linear"), je.kappa([0, 1, 2, 2], [0, 1, 1, 2]))

    def test_ndcg(self):
        self.assertEqual(je.ndcg10(["a", "b"], {"a": 2, "b": 1}), 1.0)
        self.assertLess(je.ndcg10(["b", "a"], {"a": 2, "b": 1}), 1.0)
        self.assertEqual(je.ndcg10(["x"], {}), 0.0)


class Qrels(unittest.TestCase):
    def test_read_and_reject(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "q.tsv"
            p.write_text("qid\tid\tgrade\tviolation\nN01\tPMC1\t2\tunknown\nN01\tPMC2\t0\t\n", encoding="utf-8")
            q, st = read_qrels(p, {("N01", "PMC1"), ("N01", "PMC3")})
            self.assertEqual(q["N01"]["PMC1"], (2, "unknown"))
            self.assertEqual(st["missing_from_qrels"], 1)
            p.write_text("qid\tid\tgrade\nN01\tPMC1\t3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_qrels(p, set())


class Judge(unittest.TestCase):
    def test_fallback_and_probabilities(self):
        stub = types.ModuleType("llm_common")
        stub.load = lambda name, four_bit=False: (_ for _ in ()).throw(OSError("x")) if name == "bad/m" else ("tok", name)
        stub.option_ids = lambda tok, opts: [[1], [2], [3]]
        stub.answer_prefix = lambda tok, prefix: prefix
        stub.option_logprobs = lambda tok, model, s, prompts, ids, prefix="": (
            [[float("nan")] * 3 for _ in prompts] if model == "nan/m" else [[math.log(.2), math.log(.3), math.log(.5)] for _ in prompts])
        old = sys.modules.get("llm_common")
        sys.modules["llm_common"] = stub
        try:
            import llm_judge
            pairs = [{"qid": "q", "id": str(i), "query": "x", "narrative": "n", "title": "t", "abstract": "a", "excerpts": "e"}
                     for i in range(5)]
            name, out, _, _, prompt = llm_judge.judge(pairs, "bad/m,nan/m,ok/m", "fisheries", llm_judge.RULES_MARINE, 2, False, True)
            self.assertEqual(name, "ok/m")
            self.assertAlmostEqual(out[0][2], .5, places=6)
            self.assertIn("Relevance description: n", prompt)
            self.assertEqual(llm_judge.parse_spec("a/b@4bit#primed"), ("a/b", True, "Grade:"))
            self.assertEqual(llm_judge.tag("NousResearch/Meta-Llama-3.1-8B-Instruct#primed"), "meta-llama-3-1-8b-instruct-primed")
            name, _, _, _, prompt = llm_judge.judge(pairs, "ok/m#primed", "fisheries", llm_judge.RULES_MARINE, 2, False, True)
            self.assertEqual(name, "ok/m#primed")
            self.assertIn("Grade:", prompt)
        finally:
            if old is not None:
                sys.modules["llm_common"] = old
            else:
                sys.modules.pop("llm_common", None)


if __name__ == "__main__":
    unittest.main()


class Validation(unittest.TestCase):
    def test_weighted_compare(self):
        import validation_score as vs
        ref = {("q", "a"): 2, ("q", "b"): 0, ("q", "c"): 1, ("q", "d"): 0}
        lab = {("q", "a"): 2, ("q", "b"): 0, ("q", "c"): 0, ("q", "d"): 0}
        w = {("q", "a"): 1.0, ("q", "b"): 10.0, ("q", "c"): 1.0, ("q", "d"): 10.0}
        r = vs.compare(ref, lab, list(ref), w)
        self.assertAlmostEqual(r["sample"]["exact"], 0.75)
        self.assertAlmostEqual(r["pool_estimate"]["exact"], 21 / 22, places=3)
        self.assertEqual(r["pool_estimate"]["by_llm_grade"]["0"]["pairs"], 3)
        self.assertEqual(vs.kappa_from({(0, 0): 5, (1, 1): 5}), 1.0)
