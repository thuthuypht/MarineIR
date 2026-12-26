"""Protocol regression checks. All assessment labels used here are temporary synthetic fixtures."""
import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"src"))
import common
import evaluation
from ranking import read_queries
from semantics import Ontology


class Checks(unittest.TestCase):
    def test_scoped_proofs(self):
        onto=Ontology()
        def ev(i,t,place):
            return {"id":str(i),"roles":{"event_type":"capture","taxon":t,"fished_in":place},
                    "section":"Methods","text":"Synthetic test evidence."}
        es=[ev(1,"thunnus_albacares","west_indian"),ev(2,"salmo_salar","atlantic")]
        self.assertEqual(onto.proof({"taxon":"thunnus_albacares","fished_in":"atlantic"},es)[:3],(1,0,0))
        self.assertEqual(onto.proof({"taxon":"scombridae","fished_in":"indian"},es)[:3],(0,0,1))
        self.assertEqual(onto.proof({"taxon":"salmo_salar"},[ev(3,"salmonidae","atlantic")])[:3],(0,0,0))
        self.assertEqual(onto.proof({},es)[:3],(0,0,0))

    def test_no_family_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"queries.csv"
            common.write_table(p,["qid","family","split","kind","query"],
                 [{"qid":"q"+str(i),"family":"f","split":s,"kind":"natural","query":"open question"}
                  for i,s in enumerate(("train","test"))])
            with self.assertRaisesRegex(ValueError,"family crosses"):
                read_queries(p,Ontology())

    def test_excel_encoding(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"labels.csv";p.write_text("qid;id;grade\nq;d;0\n",encoding="utf-16")
            self.assertEqual(common.table(p)[0]["grade"],"0")

    def test_adjudication_reweight_and_metric(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);results=root/"results";run=results/"fixture";run.mkdir(parents=True)
            qs=[{"qid":q,"family":q,"split":"test","kind":"natural","query":"fixture","constraints":{}} for q in ("q1","q2")]
            ds=[{"id":i,"title":"doc "+i,"url":"https://example.org/"+i,"abstract":"fixture"} for i in ("x","y","z")]
            fs=[{"qid":q["qid"],"id":d["id"],"base":b,"candidate_rank":n,"A":0,"B":0,"C":0,"D":int(n==2)}
                for q in qs for n,(d,b) in enumerate(zip(ds,(.52,.50,.12)),1)]
            common.save_lines(run/"features.jsonl",fs)
            common.save_lines(run/"queries.jsonl",qs)
            common.save_lines(run/"documents.jsonl",ds)
            common.save_json(run/"manifest.json",{"kind":"rank","weight":.25,"backend":"unit-test",
                              "corpus_sha256":"unit-doc","query_sha256":"unit-query"})
            with patch.object(evaluation,"ROOT",root),patch.object(common,"RESULTS",results):
                pool=evaluation.mk_pool(run,2,0)
                for j in (1,2):
                    p=pool/f"assessor_{j}.csv";rows=common.table(p)
                    for r in rows:
                        r.update(grade="2" if r["id"]=="y" else "0",violation="no")
                    if j==2:
                        next(r for r in rows if r["qid"]=="q1" and r["id"]=="x")["grade"]="1"
                    common.write_table(p,evaluation.FIELDS,rows)
                self.assertIsNone(evaluation.evaluate(run,pool))
                adj=common.table(pool/"adjudication.csv");self.assertEqual(len(adj),1)
                adj[0].update(final_grade="0",final_violation="no")
                common.write_table(pool/"adjudication.csv",list(adj[0]),adj)
                dest=evaluation.evaluate(run,pool)
                diff=next(r for r in common.table(dest/"contrasts.tsv") if r["legacy"]=="D-C")
                self.assertAlmostEqual(float(diff["delta_ndcg10"]),1-1/math.log2(3))
                self.assertEqual(diff["families"],"2")
                self.assertEqual(float(diff["ci95_low"]),float(diff["ci95_high"]))
                self.assertEqual(common.read_json(dest/"evaluation.json")["selected_weight"],.25)
                copied=evaluation.mk_pool(run,1,0)
                self.assertTrue(all(r["grade"] for r in common.table(copied/"assessor_1.csv")))
                self.assertTrue((copied/"adjudication.csv").is_file())


    def test_v2_pipeline_end_to_end(self):
        """Lexical M1-M8 on the bundled corpus -> blinded pool -> synthetic labels -> all metrics."""
        import ranking
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);results=root/"results"
            with patch.object(evaluation,"ROOT",root),patch.object(common,"RESULTS",results):
                corpus=BASE/"data/corpora/pmc32_469e680c14/documents.jsonl"
                run=ranking.rank(corpus,BASE/"examples/engineering.tsv",backend="lexical")
                man=common.read_json(run/"manifest.json")
                self.assertTrue(all(man["invariance_checks"].values()))
                self.assertIn("M4",man["systems_available"]);self.assertIn("M8",man["systems_available"])
                # engineering queries are not allowed in a pilot, but the protocol code can be exercised on them
                qs=common.lines(run/"queries.jsonl")
                for i,q in enumerate(qs):q.update(split=("train","dev","test")[i%3],kind="natural")
                common.save_lines(run/"queries.jsonl",qs)
                pool=evaluation.mk_pool(run,5,1)
                feats={(r["qid"],r["id"]):r for r in common.lines(run/"features.jsonl")}
                for j in (1,2):
                    p=pool/f"assessor_{j}.csv";rows=common.table(p)
                    for r in rows:
                        f=feats.get((r["qid"],r["id"]),{})
                        r.update(grade="2" if f.get("inferred") else "1" if f.get("flat") else "0",violation="no")
                    common.write_table(p,evaluation.FIELDS,rows)
                with patch.object(evaluation,"filehash",lambda p:common.filehash(p) if Path(p).name!="queries.jsonl" else common.read_json(pool/"pool.json")["queries_sha256"]):
                    dest=evaluation.evaluate(run,pool)
                cons=common.table(dest/"contrasts.tsv")
                self.assertIn("M7-M6",{r["comparison"] for r in cons})
                metrics=common.table(dest/"metrics.tsv")
                for col in ("ndcg10","ndcg5","p5_g2","mrr10_g2","map10_g2","ndcg10_condensed"):
                    self.assertIn(col,metrics[0])
                self.assertTrue((dest/"family_check.tsv").exists() and (dest/"depth_sensitivity.tsv").exists())


if __name__=="__main__":
    unittest.main()
