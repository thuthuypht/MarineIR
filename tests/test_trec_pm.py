"""TREC-PM experiment: matching, event binding, subclass inference and the statistics (offline)."""
import json
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src")); sys.path.insert(0, str(BASE / "tools"))
import trec_pm as pm  # noqa: E402

V = json.loads((BASE / "config" / "trec_pm_vocab.json").read_text(encoding="utf-8"))


class PM(unittest.TestCase):
    def ev(self, dis, gene, title, abstract):
        return pm.evidence({"title": title, "abstract": abstract}, pm.Matcher(V["diseases"][dis]), [pm.gene_rx(V["genes"][g]) for g in pm.topic_genes(gene, V["genes"])])

    def test_binding(self):
        r = self.ev("melanoma", "BRAF (V600E)", "A trial", "Melanoma was studied. BRAF was mutated in colon samples.")
        self.assertEqual((r["flat"], r["direct"], r["inferred"]), (1, 0, 0))
        r = self.ev("melanoma", "BRAF (V600E)", "B-RAF in melanomas", "")
        self.assertEqual((r["flat"], r["direct"], r["inferred"]), (1, 1, 1))

    def test_inference_and_nested(self):
        r = self.ev("lung cancer", "EGFR (L858R)", "EGFR in lung adenocarcinoma", "")
        self.assertEqual((r["direct"], r["direct_n"], r["inferred"]), (0, 0, 1))
        self.assertTrue(r["subclass"])
        r = self.ev("lung cancer", "EGFR (L858R)", "EGFR mutation in non-small-cell lung cancer", "")
        self.assertEqual((r["direct"], r["direct_n"], r["inferred"]), (0, 1, 1))
        r = self.ev("lung adenocarcinoma", "KRAS (G12C)", "KRAS in lung cancer", "")       # a parent never matches
        self.assertEqual((r["direct"], r["inferred"]), (0, 0))

    def test_genes(self):
        g = V["genes"]
        self.assertEqual(pm.topic_genes("KIT (L576P), KIT amplification", g), ["KIT"])
        self.assertEqual(pm.topic_genes("EML4-ALK Fusion transcript", g), ["ALK"])
        self.assertEqual(pm.topic_genes("tumor cells negative for PD-L1 expression", g), ["PD-L1"])
        self.assertEqual(pm.topic_genes("AKT1(E17K), NF2 (K322)", g), ["NF2", "AKT1"])
        self.assertFalse(pm.gene_rx(g["MET"]).search("patients met the criteria"))
        self.assertTrue(pm.gene_rx(g["BRAF"]).search("BRAF(V600E)-mutant"))

    def test_stats(self):
        r = pm.cluster_test({str(i): .1 for i in range(12)}, {str(i): str(i % 6) for i in range(12)}, B=500)
        self.assertEqual((r["delta"], r["ci95"], r["clusters"]), (.1, [.1, .1], 6))
        self.assertEqual(pm.ndcg(["a", "b"], {"a": 2, "b": 1}), 1.0)


if __name__ == "__main__":
    unittest.main()
