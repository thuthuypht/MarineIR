"""Witness-graph reranking: condition links, relation paths, graph search, prompt slots and folds (offline)."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src")); sys.path.insert(0, str(BASE / "tools"))
import graph_rag as gr  # noqa: E402

V = json.loads(gr.VOCAB.read_text(encoding="utf-8"))
L = {"gene": {"EGFR": {"1956": 9}, "BRAF": {"673": 9}}, "drug": {"osimertinib": {"MESH:C1": 5}},
     "disease": {"non-small cell lung cancer": {"own": ["MESH:D002289"], "sub": ["MESH:D000077192"], "sup": ["MESH:D008175"]}}}
BG = {("Gene|1956", "Chemical"): Counter({"MESH:C1": 80, "MESH:C9": 3}), ("Disease|MESH:D002289", "Chemical"): Counter({"MESH:C1": 50})}


def topic(treatment=None):
    t = {"year": 2020, "disease": "non-small cell lung cancer", "gene": "EGFR (L858R)"}
    return gr.Topic("x", {**t, **({"treatment": treatment} if treatment else {})}, V, L, BG)


def ann(dis, relations=()):
    return {"entities": [["D", *dis], ["G", "1956", ["EGFR"]], ["C", "MESH:C1", ["osimertinib"]]], "relations": list(relations)}


class Graph(unittest.TestCase):
    def test_levels(self):
        doc = {"title": "Osimertinib in lung adenocarcinoma", "abstract": "EGFR L858R was tested."}
        r, lines = gr.analyse_doc(topic(), doc, ann(["MESH:D000077192", ["lung adenocarcinoma"]]))
        self.assertEqual((r["dis_level"], r["all_sub"], r["all_exact"], r["var_hit"]), (2, 1, 0, 1)); self.assertIn("is a kind of", lines[0][1])
        r, _ = gr.analyse_doc(topic(), {**doc, "title": "x"}, ann(["MESH:D008175", ["lung cancer"]])); self.assertEqual((r["dis_level"], r["all_sub"]), (1, 0))
        r, _ = gr.analyse_doc(topic(), {**doc, "title": "x"}, ann(["MESH:D001943", ["breast cancer"]])); self.assertEqual(r["dis_level"], 0)

    def test_relations_and_bridge(self):
        doc = {"title": "NSCLC", "abstract": "Osimertinib and EGFR."}; rel = [["treat", "Chemical|MESH:C1", "Disease|MESH:D002289"], ["inhibit", "Chemical|MESH:C1", "Gene|1956"]]
        r, lines = gr.analyse_doc(topic("Osimertinib"), doc, ann(["MESH:D002289", ["NSCLC"]], rel))
        self.assertEqual((r["rel_connected"], r["rel_treat"], r["rel_pairs"]), (1, 1, round(2 / 3, 3))); self.assertGreater(r["bridge"], 3)
        self.assertIn("osimertinib treats NSCLC", dict(lines)["relations"])
        r, _ = gr.analyse_doc(topic("Osimertinib"), doc, ann(["MESH:D002289", ["NSCLC"]])); self.assertEqual(r["rel_connected"], 0)

    def test_conjunctive_walk(self):
        """A paper on both conditions beats a paper that repeats one of them."""
        E = lambda *x: {"entities": list(x), "relations": []}; D, G = ["D", "MESH:D002289", ["NSCLC"]], ["G", "1956", ["EGFR"]]
        A = {"1": E(D, G), "2": E(["D", "MESH:D002289", ["NSCLC"] * 30]), "3": E(["G", "673", ["BRAF"]]), "4": E(["G", "1956", ["EGFR"] * 3], ["G", "673", ["BRAF"]])}
        node, M, _ = gr.build_graph([{"id": i} for i in A], A, V, L); add, con = gr.graph_scores(topic(), node, M, 4)
        self.assertEqual(int(con.argmax()), 0); self.assertLess(con[2], con[1])

    def test_folds(self):
        T = {str(i): {"year": 2017 + i % 3, "disease": f"d{i % 11}"} for i in range(60)} | {"t": {"year": 2020, "disease": "d1"}}; f = gr.folds(T)
        self.assertNotIn("t", f); self.assertEqual(len(f), 60)
        self.assertEqual(len({(T[q]["disease"], k) for q, k in f.items()}), 11)

    def test_slots(self):
        class Tok:
            def apply_chat_template(s, m, **k): return "P"
            def encode(s, x, add_special_tokens=False): return [ord(c) for c in x.replace(" Yes", "Y")]
        ids, places = gr.chain_seq(Tok(), "s", "p", 3); s = "".join(map(chr, ids))
        self.assertEqual(s, "P1:Y\n2:Y\n3:"); self.assertEqual([s[len(s) - p] for p in places], [":", ":", ":"])


if __name__ == "__main__":
    unittest.main()
