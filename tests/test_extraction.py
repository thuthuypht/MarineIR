"""Extractor and proof regression tests (synthetic sentences; no corpus labels involved)."""
import json
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
from semantics import Ontology  # noqa: E402

ONTO = Ontology()


def doc(*paragraphs, title="Synthetic study", abstract=""):
    """paragraphs: (section, text) pairs, all typed as methods."""
    return {"id": "T1", "title": title, "abstract": abstract,
            "paragraphs": [{"section": s, "type": "methods", "text": t} for s, t in paragraphs]}


def events(*paragraphs, **kw):
    return ONTO.extract(doc(*paragraphs, **kw))


def support(constraints, evs, **kw):
    return ONTO.assess(constraints, evs, **kw)


class Roles(unittest.TestCase):
    def test_wrong_role_port_is_not_fishing_ground(self):
        evs = events(("Methods", "Yellowfin tuna were caught by purse seiners in the western Indian Ocean and landed at Port Victoria."))
        landing = support({"event_type": "landing", "taxon": "thunnus_albacares", "landed_at": "port_victoria"}, evs)
        capture_port = support({"event_type": "capture", "taxon": "thunnus_albacares", "fished_in": "port_victoria"}, evs)
        capture_ground = support({"event_type": "capture", "taxon": "thunnus_albacares", "fished_in": "west_indian"}, evs)
        self.assertEqual((landing["direct"], capture_port["direct"], capture_ground["direct"]), (1, 0, 1))
        self.assertEqual(capture_port["flat"], 1)          # flat co-occurrence is fooled, event binding is not

    def test_supply_site_is_not_observation_site(self):
        evs = events(("Methods", "Juvenile Atlantic salmon came from Hjelvik Settefisk."),
                     ("Methods", "The fish were monitored at Gudmundset for twelve weeks."))
        at_cage = support({"event_type": "observation", "taxon": "salmo_salar", "observed_at": "gudmundset"}, evs)
        at_source = support({"event_type": "observation", "taxon": "salmo_salar", "observed_at": "hjelvik"}, evs)
        origin = support({"event_type": "transfer", "taxon": "salmo_salar", "origin": "hjelvik"}, evs)
        self.assertEqual((at_cage["inferred"], at_source["inferred"], origin["inferred"]), (1, 0, 1))

    def test_targeting_is_not_catch(self):
        evs = events(("Methods", "This study covers the fishing grounds of longline fleets targeting Thunnus albacares in the Pacific Ocean."))
        self.assertEqual(support({"event_type": "capture", "taxon": "thunnus_albacares", "gear": "longline"}, evs)["inferred"], 0)
        intent = support({"event_type": "capture_intent", "target_taxon": "thunnus_albacares", "gear": "longline"}, evs)
        self.assertEqual(intent["direct"], 1)

    def test_catch_record_after_targeting_is_catch(self):
        evs = events(("Methods", "Longline vessels targeted Thunnus albacares. Yellowfin tuna caught by longline were recorded in logbooks."))
        self.assertEqual(support({"event_type": "capture", "taxon": "thunnus_albacares", "gear": "longline"}, evs)["direct"], 1)


class Linking(unittest.TestCase):
    def test_anaphor_links_to_unique_species(self):
        evs = events(("Methods", "Atlantic salmon were reared in tanks at 12 C. After six weeks the fish were weighed."))
        r = support({"event_type": "observation", "taxon": "salmo_salar", "system": "tank"}, evs)
        self.assertEqual(r["inferred"], 1)
        self.assertLess(r["graded"], 1.0)                        # linked evidence is less reliable
        src = {a["source"] for a in r["witness"]["assertions"].values() if a}
        self.assertTrue(any(s.startswith("linked") for s in src))

    def test_two_stocks_are_not_merged(self):
        evs = events(("Methods", "Atlantic salmon were reared in sea cages. Rainbow trout were reared in tanks. The fish were weighed monthly."))
        r = support({"event_type": "observation", "taxon": "salmo_salar", "system": "tank"}, evs)
        self.assertEqual(r["inferred"], 0)                       # ambiguous cohort: abstain
        weighed = [e for e in evs if e["type"] == "observation"]
        self.assertTrue(all("taxon" not in e["roles"] for e in weighed))
        self.assertTrue(any("taxon" in e["unresolved"] for e in weighed))

    def test_species_outside_ontology_blocks_false_uniqueness(self):
        d = doc(("Methods", "Macrodon ancylodon and Xiphopenaeus kroyeri dominated the catch. Macrodon ancylodon was the main fish. "
                            "Twenty individuals were measured from each net."))
        evs = ONTO.extract(d)
        r = support({"event_type": "observation", "taxon": "xiphopenaeus_kroyeri"}, evs)
        self.assertEqual(r["inferred"], 0)


class NegationAndConflicts(unittest.TestCase):
    def test_negation_blocks_support_and_counts_as_denial(self):
        evs = events(("Methods", "No bigeye tuna were caught by the longline fleet in 2019."))
        r = support({"event_type": "capture", "taxon": "thunnus_obesus", "gear": "longline"}, evs)
        self.assertEqual(r["inferred"], 0)
        self.assertEqual(r["violation"], 1)
        self.assertEqual(r["conflict"]["kind"], "denial")

    def test_not_only_is_not_negation(self):
        evs = events(("Methods", "We measured not only growth but also survival of Atlantic salmon in tanks."))
        self.assertEqual(support({"event_type": "observation", "taxon": "salmo_salar"}, evs)["direct"], 1)

    def test_missing_evidence_is_not_a_violation(self):
        evs = events(("Methods", "Atlantic salmon were sampled at Gudmundset."))
        r = support({"event_type": "observation", "taxon": "salmo_salar", "system": "tank"}, evs)
        self.assertEqual((r["inferred"], r["violation"]), (0, 0))

    def test_explicit_disjoint_value_is_a_conflict_only_without_compatible_mentions(self):
        evs = events(("Methods", "Rainbow trout were sampled in tanks."))
        q = {"event_type": "observation", "taxon": "salmo_salar"}
        self.assertEqual(support(q, evs, inventory={"oncorhynchus_mykiss", "tank"})["violation"], 1)
        self.assertEqual(support(q, evs, inventory={"oncorhynchus_mykiss", "salmo_salar"})["violation"], 0)

    def test_hedged_statement_is_skipped(self):
        evs = events(("Methods", "Yellowfin tuna could be caught by longline in future scenarios."))
        self.assertEqual(support({"event_type": "capture", "taxon": "thunnus_albacares"}, evs)["inferred"], 0)


class Inference(unittest.TestCase):
    def test_species_supports_family_but_not_reverse(self):
        sp = events(("Methods", "Atlantic salmon were sampled in tanks."))
        fam = events(("Methods", "Salmonids were sampled in tanks."))
        self.assertEqual(support({"event_type": "observation", "taxon": "salmonidae"}, sp)["inferred"], 1)
        self.assertEqual(support({"event_type": "observation", "taxon": "salmonidae"}, sp)["direct"], 0)
        self.assertEqual(support({"event_type": "observation", "taxon": "salmo_salar"}, fam)["inferred"], 0)
        self.assertEqual(support({"event_type": "observation", "taxon": "salmo_salar"}, fam)["violation"], 0)

    def test_edge_groups_can_be_switched_off(self):
        evs = events(("Methods", "Albacore were caught in the North Sea by trawl."))
        q = {"event_type": "capture", "taxon": "thunnus", "fished_in": "atlantic"}
        self.assertEqual(support(q, evs)["inferred"], 1)
        self.assertEqual(support(q, evs, groups=("taxon",))["inferred"], 0)
        self.assertEqual(support(q, evs, groups=("geo",))["inferred"], 0)
        self.assertEqual(support(q, evs, groups=())["inferred"], support(q, evs)["direct"])

    def test_geographic_containment_is_a_dag(self):
        self.assertEqual(ONTO.path("fished_in", "north_sea", "atlantic"), ["north_sea", "northeast_atlantic", "atlantic"])
        self.assertTrue(ONTO.disjoint("fished_in", "north_sea", "pacific"))
        self.assertFalse(ONTO.disjoint("fished_in", "seychelles", "indian"))   # country vs ocean: unknown, not disjoint


class OntologyAndSpans(unittest.TestCase):
    def test_ontology_structure(self):
        errors, _ = ONTO.check()
        self.assertEqual(errors, [])

    def test_cycle_and_missing_parent_detected(self):
        bad = json.loads((BASE / "config" / "ontology.json").read_text(encoding="utf-8"))
        bad["edges"].append({"child": "salmonidae", "parent": "salmo_salar", "relation": "taxon_parent", "source": "curated", "status": "pending"})
        bad["edges"].append({"child": "atlantic", "parent": "nowhere", "relation": "within", "source": "curated", "status": "pending"})
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "o.json"; p.write_text(json.dumps(bad), encoding="utf-8")
            errors, _ = Ontology(p).check()
        self.assertTrue(any("cycle" in e or "taxonomic parents" in e for e in errors))
        self.assertTrue(any("missing node nowhere" in e for e in errors))

    def test_spans_point_to_source_text(self):
        from common import fold_aligned
        d = doc(("Methods", "Juvenile Atlantic salmon (Salmo salar) were reared in sea cages at Gudmundset, Norway, and sampled monthly."))
        for e in ONTO.extract(d):
            for a in e["assertions"].values():
                if a.get("span"):
                    text = d["paragraphs"][e["paragraph"] - 1]["text"]
                    self.assertEqual(fold_aligned(text[a["span"][0]:a["span"][1]]), a["mention"])

    def test_v1_ontology_still_loads(self):
        v1 = Ontology(BASE / "config" / "ontology_v1.json")
        self.assertEqual(v1.schema, 1)
        self.assertIn("salmonidae", v1.chain("taxon", "salmo_salar"))


class Plumbing(unittest.TestCase):
    def test_cache_folder_is_created(self):
        """GPU backend regression (Kaggle, 2026-12-17): cache/ is not shipped in the archive."""
        import tempfile
        from unittest.mock import patch
        import common
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "not" / "yet" / "cache"
            with patch.object(common, "CACHE", missing):
                db = common.open_cache("predictions_torch.sqlite")
                db.execute("INSERT INTO predictions VALUES ('k', x'00')"); db.commit(); db.close()
            self.assertTrue((missing / "predictions_torch.sqlite").exists())

    def test_every_extracted_event_role_has_a_label(self):
        from roles import LABELS
        corpus = BASE / "data/corpora/pmc32_469e680c14/documents.jsonl"
        combos = set()
        for line in corpus.read_text(encoding="utf-8").splitlines():
            for e in ONTO.extract(json.loads(line)):
                combos |= {f"{e['type']}:{r}" for r in e["roles"] if r != "event_type"}
        self.assertEqual(combos - set(LABELS), set())


if __name__ == "__main__":
    unittest.main()
