"""Expert tooling (offline): blinded role sheets -> agreement -> adjudication -> gold sheet -> score-roles."""
import json
import unittest.mock
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(BASE / "tools"))
import common  # noqa: E402

try:
    import openpyxl  # noqa: F401
    HAVE_XLSX = True
except ImportError:
    HAVE_XLSX = False


def sheet_rows():
    rows = []
    for d in range(6):
        doc = f"PMC90000{d}"
        for k in range(3):
            linked = k == 1
            rows.append({"unit": f"{doc}|p2.s{k + 1}|{10 * k}-{10 * k + 4}", "doc": doc, "split": ["train", "dev", "test"][d % 3],
                         "section": "Methods", "previous": "", "sentence": f"The ⟦fish⟧ were sampled in tank {k}.", "next": "",
                         "mention": "fish", "mention_type": "taxon", "normalized": "fish",
                         "rule_label": "observation:taxon" if k < 2 else "none",
                         "rule_source": "linked-paragraph" if linked else ("explicit" if k == 0 else ""),
                         "gold_label": "", "gold_negated": "", "link_correct": "", "notes": ""})
    return rows


@unittest.skipUnless(HAVE_XLSX, "openpyxl not installed")
class RoleSheets(unittest.TestCase):
    def test_blind_merge_finalize(self):
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sheet = td / "role_annotation.csv"
            rows = sheet_rows()
            common.write_table(sheet, list(rows[0]), rows)
            out = td / "roles"
            py = [sys.executable, str(BASE / "tools" / "role_sheets.py")]
            subprocess.run(py + ["blind", "--sheet", str(sheet), "--overlap", "2", "--out", str(out)], check=True,
                           capture_output=True)
            plan = json.loads((out / "assignment.json").read_text(encoding="utf-8"))
            self.assertEqual(len(plan["both"]), 2)
            self.assertEqual(set(plan["A"]) | set(plan["B"]), {r["doc"] for r in rows})
            # blinded: no rule output in the annotator workbook
            wb = load_workbook(out / "roles_A.xlsx")
            head = [c.value for c in wb["Annotate"][1]]
            self.assertNotIn("rule_label", head)
            self.assertNotIn("rule_source", head)
            self.assertIn("Labels", wb.sheetnames)
            # annotators fill their workbooks; they disagree on one overlap unit
            first_overlap = sorted(u for u in (r["unit"] for r in rows) if u.split("|")[0] in plan["both"])[0]
            for who in ("A", "B"):
                wb = load_workbook(out / f"roles_{who}.xlsx")
                ws = wb["Annotate"]
                head = [c.value for c in ws[1]]
                ci = {h: i + 1 for i, h in enumerate(head)}
                for r in range(2, ws.max_row + 1):
                    unit = ws.cell(r, ci["unit"]).value
                    label = "observation:taxon"
                    if who == "B" and unit == first_overlap:
                        label = "none"
                    ws.cell(r, ci["gold_label"]).value = label
                    ws.cell(r, ci["gold_referent"]).value = "Salmo salar"
                wb.save(out / f"roles_{who}.xlsx")
            subprocess.run(py + ["merge", "--sheet", str(sheet), "--a", str(out / "roles_A.xlsx"), "--b", str(out / "roles_B.xlsx"),
                                 "--out", str(out)], check=True, capture_output=True)
            agree = json.loads((out / "agreement.json").read_text(encoding="utf-8"))
            self.assertEqual(agree["overlap_units"], 6)
            self.assertAlmostEqual(agree["agreement"], 5 / 6)
            adj = load_workbook(out / "adjudication.xlsx")
            ws = adj["Adjudicate"]
            self.assertEqual(ws.max_row, 2)                     # one disagreement
            # finalize refuses while the disagreement is open
            r = subprocess.run(py + ["finalize", "--sheet", str(sheet), "--a", str(out / "roles_A.xlsx"), "--b",
                                     str(out / "roles_B.xlsx"), "--adjudication", str(out / "adjudication.xlsx"), "--out", str(out)],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            head = [c.value for c in ws[1]]
            ws.cell(2, head.index("final_label") + 1).value = "observation:taxon"
            adj.save(out / "adjudication.xlsx")
            # fake run: the linked mention of each article was linked to salmo_salar by the rules
            run = td / "run"
            run.mkdir()
            events = [{"id": f"PMC90000{d}", "events": [{"type": "observation", "paragraph": 2, "sentence": 2,
                       "assertions": {"taxon": {"value": "salmo_salar" if d else "salmo_trutta", "span": [10, 14],
                                                "source": "linked-paragraph"}}}]} for d in range(6)]
            common.save_lines(run / "events.jsonl", events)
            subprocess.run(py + ["finalize", "--sheet", str(sheet), "--a", str(out / "roles_A.xlsx"), "--b", str(out / "roles_B.xlsx"),
                                 "--adjudication", str(out / "adjudication.xlsx"), "--run", str(run), "--out", str(out)],
                           check=True, capture_output=True)
            gold = common.table(out / "role_annotation_gold.csv")
            self.assertEqual(len(gold), len(rows))
            self.assertTrue(all(g["gold_label"] == "observation:taxon" for g in gold))
            self.assertTrue(all(g["rule_label"] for g in gold))            # rule columns restored
            links = {g["doc"]: g["link_correct"] for g in gold if g["rule_source"] == "linked-paragraph"}
            self.assertEqual(links["PMC900000"], "no")                       # rules chose S. trutta
            self.assertEqual(links["PMC900001"], "yes")
            # the gold sheet is accepted by the scorer
            from roles import score
            with unittest.mock.patch("roles.new_run", lambda kind: (td / "stage", td / "scores")):
                dest = score(out / "role_annotation_gold.csv")
            rep = json.loads((dest / "role_scores.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["links"]["correct"], 5)                     # links are scored over every row
            self.assertEqual(rep["links"]["wrong"], 1)


class Queries(unittest.TestCase):
    def test_checker_flags(self):
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "natural.csv"
            q.write_text("qid,family,split,kind,query,constraints_json\n"
                         "N01,F01,test,natural,Which studies measured growth of salmonids reared in sea cages?,\n"
                         "N02,F01,test,natural,Which studies sampled Penaeus vannamei in biofloc tanks in Thailand?,\n",
                         encoding="utf-8")
            r = subprocess.run([sys.executable, str(BASE / "tools" / "check_queries.py"), "--file", str(q)],
                               capture_output=True, text=True, check=True)
            self.assertIn("TAXON-INFERENCE", r.stdout)
            self.assertIn("NO-CONDITIONS: several values of systems", r.stdout)
            self.assertIn("UNKNOWN-TERM: Thailand", r.stdout)
            self.assertNotIn("Which studies", r.stdout.split("Summary")[0].split("UNKNOWN-TERM")[-1])


if __name__ == "__main__":
    import unittest.mock  # noqa: F401
    unittest.main()


class AuditAndSplits(unittest.TestCase):
    def test_eligibility_audit_is_blind_and_comparable(self):
        import csv
        import audit_sample
        with tempfile.TemporaryDirectory() as tmp:
            corpus, out = Path(tmp) / "corpus", Path(tmp) / "audit"
            corpus.mkdir()
            with open(corpus / "attribution.csv", "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "doi", "title", "authors", "year", "url", "license", "stratum", "xml_sha256"])
                for i in range(40):
                    w.writerow([f"PMC{i}", f"10.1/{i}", f"T{i}", "A", 2022, f"https://x/PMC{i}", "cc", "shrimp", "h"])
            reasons = (["out of scope (title/abstract)"] * 20 + ["stratum terms not in title/abstract"] * 12 +
                       ["secondary study (title)"] * 3 + ["article type review-article"] * 3 +
                       ["pmc route: out of scope (title/abstract)"] * 50)
            with open(corpus / "excluded.tsv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["pmcid", "doi", "stratum", "title", "reason"])
                for i, r in enumerate(reasons):
                    w.writerow(["" if i == 0 else f"PMCX{i}", f"10.2/{i}", "tuna", f"X{i}", r])
            rows = audit_sample.sample(corpus, 2026, out)
            self.assertEqual(len(rows), 60)
            self.assertFalse(any(r["reason"].startswith("pmc route:") for r in rows))
            with open(out / "eligibility_audit.csv", encoding="utf-8-sig") as f:
                header = next(csv.reader(f))
            self.assertNotIn("decision", header)
            self.assertNotIn("reason", header)
            sheet = list(csv.DictReader(open(out / "eligibility_audit.csv", encoding="utf-8-sig")))
            for r in sheet:
                r["expert_decision"] = "include"
            audit_sample.write(out / "eligibility_audit.csv", sheet, list(sheet[0]))
            pairs, agree = audit_sample.compare(out)
            self.assertEqual(agree, 30)
            self.assertEqual(pairs[("exclude", "include")], 30)

    def test_assign_splits_stratified_and_once(self):
        import csv
        import assign_splits
        with tempfile.TemporaryDirectory() as tmp:
            q, fam, log = Path(tmp) / "natural.csv", Path(tmp) / "fam.csv", Path(tmp) / "log.txt"
            strata = ["shrimp"] * 7 + ["salmon"] * 6 + ["tuna"] * 3 + ["capture"] * 2 + ["general"] * 2
            with open(fam, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["family", "stratum"])
                w.writerows([f"F{i + 1:02d}", s] for i, s in enumerate(strata))
            with open(q, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["qid", "family", "split", "kind", "query", "constraints_json"])
                w.writerows([f"N{i + 1:02d}", f"F{i // 2 + 1:02d}", "", "natural", f"query {i}", ""] for i in range(40))
            split = assign_splits.assign(q, fam, 2027, log)
            from collections import Counter
            self.assertEqual(Counter(split.values()), {"test": 10, "train": 6, "dev": 4})
            for s in set(strata):
                fams = [f"F{i + 1:02d}" for i, x in enumerate(strata) if x == s]
                self.assertGreaterEqual(sum(split[f] == "test" for f in fams), len(fams) // 2 - 1)
            rows = common.table(q)
            self.assertTrue(all(r["split"] == split[r["family"]] for r in rows))
            with self.assertRaises(SystemExit):
                assign_splits.assign(q, fam, 2027, log)


@unittest.skipUnless(HAVE_XLSX, "openpyxl not installed")
class ExpertPackage(unittest.TestCase):
    def test_build_fill_import(self):
        import csv
        import argparse
        import expert_package as ep
        import audit_sample
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sheet = tmp / "role_annotation.csv"
            common.write_table(sheet, list(sheet_rows()[0]), sheet_rows())
            corpus = tmp / "corpus"
            corpus.mkdir()
            with open(corpus / "attribution.csv", "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "doi", "title", "authors", "year", "url", "license", "stratum", "xml_sha256"])
                for i in range(40):
                    w.writerow([f"PMC{i}", f"10.1/{i}", f"T{i}", "A B", 2021 + i % 3, f"https://x/PMC{i}",
                                "https://creativecommons.org/licenses/by/4.0/", ["shrimp", "salmon"][i % 2], "h"])
            with open(corpus / "excluded.tsv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["pmcid", "doi", "stratum", "title", "reason"])
                for i, r in enumerate(["out of scope (title/abstract)"] * 20 + ["stratum terms not in title/abstract"] * 12
                                      + ["article type review-article"] * 6):
                    w.writerow([f"PMCX{i}", f"10.2/{i}", "tuna", f"X{i}", r])
            out = tmp / "pkg"
            ep.cmd_build(argparse.Namespace(sheet=str(sheet), corpus=corpus, run=None, out=str(out), overlap=2, seed=2026,
                                            no_project_keys=True))
            send = out / "1_Gui_chuyen_gia"
            for name in ep.ROLE_FILES + (ep.AUDIT_FILE, ep.QUERY_FILE, "D_Corpus40_NguonTacGia.xlsx"):
                self.assertTrue((send / name).exists(), name)
            self.assertTrue((out / "2_Dieu_phoi" / ep.COORD_FILE).exists())
            # role sheets: blinded (no rule columns) and readable by merge
            wb = load_workbook(send / ep.ROLE_FILES[0])
            self.assertEqual(wb.sheetnames, ["Hướng dẫn", "Annotate", "Labels"])
            head = [c.value for c in wb["Annotate"][1]]
            self.assertNotIn("rule_label", head)
            self.assertIn("gold_label", head)
            # audit: fill and compare with the key kept in the package
            wb = load_workbook(send / ep.AUDIT_FILE)
            ws = wb["Audit"]
            col = [c.value for c in ws[1]].index("expert_decision") + 1
            for r in range(2, ws.max_row + 1):
                ws.cell(row=r, column=col, value="exclude")
            wb.save(send / ep.AUDIT_FILE)
            pairs, agree = audit_sample.compare(out / "annotations" / "audit", send / ep.AUDIT_FILE)
            self.assertEqual(agree, 30)
            # queries: two writers, 10 families each
            incoming = tmp / "incoming"
            incoming.mkdir()
            strata = ["shrimp"] * 7 + ["salmon"] * 6 + ["tuna"] * 3 + ["capture"] * 2 + ["general"] * 2
            for w_i, fams in enumerate((range(0, 10), range(10, 20))):
                wb = load_workbook(send / ep.QUERY_FILE)
                ws = wb["Queries"]
                for f in fams:
                    for k in (0, 1):
                        r = 2 + 2 * f + k
                        ws.cell(row=r, column=3, value=strata[f])
                        ws.cell(row=r, column=4, value=f"Which studies measured growth of {'whiteleg' if k == 0 else 'penaeid'} "
                                                       f"shrimp reared in ponds, need {f}?")
                        ws.cell(row=r, column=5, value=f"writer {w_i + 1}")
                wb.save(incoming / f"C_writer{w_i + 1}.xlsx")
            qfile = tmp / "queries" / "natural.csv"
            ns = argparse.Namespace(dir=str(incoming), xlsx=None, queries=str(qfile), force=False)
            ep.cmd_import(ns)
            rows = common.table(qfile)
            self.assertEqual(len(rows), 40)
            self.assertEqual(len({r["family"] for r in rows}), 20)
            fam = common.table(qfile.parent / "natural_families.csv")
            self.assertEqual(sorted(Counter(x["stratum"] for x in fam).values()), [2, 2, 3, 6, 7])
            import assign_splits
            split = assign_splits.assign(qfile, qfile.parent / "natural_families.csv", 2027, qfile.parent / "seed.txt")
            ep.cmd_import(ns)   # re-import of reworded queries keeps the splits
            again = common.table(qfile)
            self.assertTrue(all(r["split"] == split[r["family"]] for r in again))
            (incoming / "C_writer2.xlsx").unlink()
            with self.assertRaises(SystemExit):
                ep.cmd_import(ns)   # families changed after the split draw


from collections import Counter  # noqa: E402


@unittest.skipUnless(HAVE_XLSX, "openpyxl not installed")
class GoldAndSummary(unittest.TestCase):
    def test_provisional_finalize_and_summary(self):
        import argparse, json, csv, subprocess
        import role_sheets
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = sheet_rows()
            sheet = tmp / "sheet.csv"
            common.write_table(sheet, list(rows[0]), rows)
            role_sheets.cmd_blind(argparse.Namespace(sheet=str(sheet), overlap=2, out=str(tmp)))
            for who, lab in (("A", "observation:taxon"), ("B", "none")):
                wb = load_workbook(tmp / f"roles_{who}.xlsx")
                ws = wb["Annotate"]
                col = [c.value for c in ws[1]].index("gold_label") + 1
                for r in range(2, ws.max_row + 1):
                    ws.cell(row=r, column=col, value=lab)
                wb.save(tmp / f"roles_{who}.xlsx")
            ns = argparse.Namespace(sheet=str(sheet), a=str(tmp / "roles_A.xlsx"), b=str(tmp / "roles_B.xlsx"), out=str(tmp))
            role_sheets.cmd_merge(ns)
            fin = argparse.Namespace(**vars(ns), adjudication=None, run=None, provisional=False)
            with self.assertRaises(SystemExit):        # disagreements must not silently take annotator A
                role_sheets.cmd_finalize(fin)
            fin.provisional = True
            role_sheets.cmd_finalize(fin)
            status = json.loads((tmp / "gold_status.json").read_text())
            self.assertGreater(status["pending_adjudication"], 0)
            gold = common.table(tmp / "role_annotation_gold.csv")
            self.assertEqual(sum(not r["gold_label"] for r in gold), status["pending_adjudication"])
            # adjudicate everything -> complete gold
            wb = load_workbook(tmp / "adjudication.xlsx")
            ws = wb["Adjudicate"]
            col = [c.value for c in ws[1]].index("final_label") + 1
            for r in range(2, ws.max_row + 1):
                ws.cell(row=r, column=col, value="observation:taxon")
            wb.save(tmp / "adjudication.xlsx")
            fin.adjudication, fin.provisional = str(tmp / "adjudication.xlsx"), False
            role_sheets.cmd_finalize(fin)
            gold = common.table(tmp / "role_annotation_gold.csv")
            self.assertTrue(all(r["gold_label"] for r in gold))
            # summary with two fake learned runs
            runs = []
            for seed in (1, 2):
                run = tmp / f"run{seed}"
                run.mkdir()
                common.write_table(run / "predictions.csv", ["unit", "split", "label", "prob"],
                                   [{"unit": r["unit"], "split": r["split"], "label": r["gold_label"] if seed == 1 else "none",
                                     "prob": 1} for r in gold])
                (run / "metrics.json").write_text(json.dumps({"seed": seed}))
                runs.append(str(run))
            out = subprocess.run([sys.executable, str(BASE / "tools" / "role_summary.py"), "--sheet",
                                  str(tmp / "role_annotation_gold.csv"), "--runs", *runs, "--boot", "200", "--split", "train"],
                                 capture_output=True, text=True, cwd=tmp,
                                 env={**__import__("os").environ, "MARINEIR_RESULTS": str(tmp / "results")})
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn('"f1_mean"', out.stdout)


class TrainRolesHelpers(unittest.TestCase):
    """Pure helpers of tools/train_roles.py (no torch needed)."""

    def test_type_mask_and_gold_consistency(self):
        import train_roles as tr
        from roles import LABELS
        tax = tr.allowed("taxon")
        self.assertTrue(tax[LABELS.index("none")])
        self.assertTrue(tax[LABELS.index("observation:taxon")])
        self.assertTrue(tax[LABELS.index("capture_intent:target_taxon")])
        self.assertFalse(tax[LABELS.index("capture:gear")])
        place = tr.allowed("place")
        self.assertTrue(place[LABELS.index("landing:landed_at")])
        self.assertFalse(place[LABELS.index("rearing:taxon")])
        self.assertEqual(sum(tr.allowed("gear")), 1 + sum(l.endswith(":gear") for l in LABELS))
        self.assertTrue(all(tr.allowed("something-else")))
        gold = BASE / "annotations" / "roles" / "role_annotation_gold.csv"
        if gold.exists():
            rows = [r for r in common.table(gold) if r["gold_label"]]
            self.assertTrue(all(tr.allowed(r["mention_type"])[LABELS.index(r["gold_label"])] for r in rows))

    def test_window_keeps_mention(self):
        import train_roles as tr
        s = "x" * 2000 + "⟦Salmo salar⟧" + "y" * 2000
        w = tr.window(s)
        self.assertIn("⟦Salmo salar⟧", w)
        self.assertLessEqual(len(w), tr.WINDOW + 2)
        self.assertEqual(tr.window("short ⟦fish⟧ text"), "short ⟦fish⟧ text")
        first, second = tr.pair_of({"sentence": "The ⟦fish⟧ were weighed.", "section": "Methods", "previous": "p",
                                    "next": "n", "rule_label": "observation:taxon"}, rule_hint=True)
        self.assertTrue(first.startswith("The ⟦fish⟧"))
        self.assertTrue(second.startswith("rule: observation:taxon | Methods"))
        self.assertNotIn("rule:", tr.pair_of({"sentence": "s", "section": "", "previous": "", "next": ""})[1])

    def test_class_weights_do_not_silence_none(self):
        import train_roles as tr
        from roles import LABELS
        labels = ["none"] * 280 + ["observation:taxon"] * 190 + ["capture:gear"] * 2
        sq, inv = tr.class_weights(labels, "sqrt"), tr.class_weights(labels, "inverse")
        i_none, i_gear = LABELS.index("none"), LABELS.index("capture:gear")
        self.assertLess(sq[i_gear] / sq[i_none], inv[i_gear] / inv[i_none])
        self.assertAlmostEqual(sq[i_gear] / sq[i_none], ((280 + 1) / (2 + 1)) ** 0.5, places=6)
        self.assertEqual(set(tr.class_weights(labels, "none")), {1.0})
        self.assertAlmostEqual(tr.micro_f1(["none", "a", "b"], ["a", "a", "none"]), 2 * 0.5 * 0.5 / 1.0)


class RolePopulation(unittest.TestCase):
    def test_two_phase_weights(self):
        import json, subprocess, os
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cols = ["unit", "doc", "split", "mention_type", "rule_label", "gold_label"]
            base = [{"unit": "D1|p1.s1|0-4", "doc": "D1", "split": "test", "mention_type": "taxon",
                     "rule_label": "observation:taxon", "gold_label": "observation:taxon"}]
            unif = [{"unit": "D1|p2.s1|0-4", "doc": "D1", "split": "test", "mention_type": "taxon",
                     "rule_label": "none", "gold_label": "observation:taxon"},
                    {"unit": "D1|p3.s1|0-4", "doc": "D1", "split": "test", "mention_type": "taxon",
                     "rule_label": "none", "gold_label": "none"}]
            common.write_table(tmp / "base.csv", cols, base)
            common.write_table(tmp / "unif.csv", cols, unif)
            (tmp / "meta.json").write_text(json.dumps({"articles": {"D1": {"candidates_not_in_base": 8, "sampled": 2}}}))
            run = tmp / "run"
            run.mkdir()
            common.write_table(run / "predictions.csv", ["unit", "split", "label"], [{"unit": base[0]["unit"], "split": "test", "label": "observation:taxon"}])
            common.write_table(run / "predictions_extra.csv", ["unit", "split", "label"],
                               [{"unit": u["unit"], "split": "test", "label": u["gold_label"]} for u in unif])
            (run / "metrics.json").write_text(json.dumps({"seed": 1}))
            out = subprocess.run([sys.executable, str(BASE / "tools" / "role_population.py"), "--base-gold", str(tmp / "base.csv"),
                                  "--uniform-gold", str(tmp / "unif.csv"), "--uniform-meta", str(tmp / "meta.json"),
                                  "--runs", str(run), "--boot", "50"], capture_output=True, text=True,
                                 env={**os.environ, "MARINEIR_RESULTS": str(tmp / "results")})
            self.assertEqual(out.returncode, 0, out.stderr)
            rep = json.loads(out.stdout[:out.stdout.rindex("}") + 1])
            # weight 8/2 = 4: reference roles 1 + 4*1 = 5, rules find 1 -> recall 0.2; learned finds all -> 1.0
            self.assertAlmostEqual(rep["weighted_reference_roles"], 5.0)
            self.assertAlmostEqual(rep["rules"]["recall"], 0.2)
            self.assertAlmostEqual(rep["learned"]["per_seed"][0]["recall"], 1.0)


class LayerwiseDecay(unittest.TestCase):
    def test_param_groups(self):
        import train_roles as tr

        class P:                                  # stand-in for a torch parameter
            requires_grad = True
        names = ["deberta.embeddings.word_embeddings.weight", "deberta.embeddings.LayerNorm.weight",
                 "deberta.encoder.layer.0.attention.self.query_proj.weight", "deberta.encoder.layer.0.attention.self.query_proj.bias",
                 "deberta.encoder.layer.11.output.dense.weight", "deberta.encoder.rel_embeddings.weight",
                 "deberta.encoder.LayerNorm.weight", "pooler.dense.weight", "classifier.weight", "classifier.bias"]
        params = {n: P() for n in names}
        groups = tr.param_groups(params.items(), 2e-5, 0.9, 0.01)
        lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
        wd_of = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
        self.assertAlmostEqual(lr_of[id(params["classifier.weight"])], 2e-5)
        self.assertAlmostEqual(lr_of[id(params["deberta.encoder.layer.11.output.dense.weight"])], 2e-5 * 0.9)
        self.assertAlmostEqual(lr_of[id(params["deberta.encoder.layer.0.attention.self.query_proj.weight"])], 2e-5 * 0.9 ** 12)
        self.assertAlmostEqual(lr_of[id(params["deberta.embeddings.word_embeddings.weight"])], 2e-5 * 0.9 ** 13)
        self.assertEqual(wd_of[id(params["classifier.bias"])], 0.0)
        self.assertEqual(wd_of[id(params["deberta.embeddings.LayerNorm.weight"])], 0.0)
        self.assertEqual(wd_of[id(params["classifier.weight"])], 0.01)
        self.assertEqual(sum(len(g["params"]) for g in groups), len(names))
        flat = tr.param_groups(params.items(), 2e-5, 1.0, 0.01)
        self.assertEqual({g["lr"] for g in flat}, {2e-5})


class CombineAndMarkers(unittest.TestCase):
    def test_marker_and_design_weights(self):
        import train_roles as tr
        self.assertEqual(tr.mark("We reared ⟦Penaeus vannamei⟧ in tanks.", "taxon", "punct"),
                         "We reared @ * taxon * Penaeus vannamei @ in tanks.")
        self.assertEqual(tr.mark("We reared ⟦P⟧.", "taxon", "brackets"), "We reared ⟦P⟧.")
        frame = {"sampled_with_rule_event": ["D1|p1.s1"],
                 "articles": {"D1": {"candidates_with_rule_event": 2, "candidates_without": 6}}}
        rows = [{"unit": "D1|p1.s1|0-1", "doc": "D1"}, {"unit": "D1|p1.s1|5-9", "doc": "D1"},
                {"unit": "D1|p2.s1|0-1", "doc": "D1"}, {"unit": "D1|p3.s1|0-1", "doc": "D1"}]
        self.assertEqual(tr.design_weights(rows, frame), [2.0, 2.0, 3.0, 3.0])
        self.assertAlmostEqual(tr.micro_f1(["a", "none"], ["a", "a"], [3.0, 1.0]), 2 * 0.75 * 1 / 1.75)

    def test_combine_hybrid_and_ensemble(self):
        import json, os, subprocess
        L = __import__("roles").LABELS
        i_obs, i_none = L.index("observation:taxon"), L.index("none")

        def probs(i, p):
            v = [(1 - p) / (len(L) - 1)] * len(L)
            v[i] = p
            return json.dumps(v)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cols = ["unit", "doc", "split", "mention_type", "rule_label", "gold_label"]
            sheet = [{"unit": "D1|p1.s1|0-1", "doc": "D1", "split": "dev", "mention_type": "taxon", "rule_label": "none", "gold_label": "observation:taxon"},
                     {"unit": "D1|p1.s2|0-1", "doc": "D1", "split": "dev", "mention_type": "taxon", "rule_label": "observation:taxon", "gold_label": "observation:taxon"},
                     {"unit": "D2|p1.s1|0-1", "doc": "D2", "split": "test", "mention_type": "taxon", "rule_label": "observation:taxon", "gold_label": "observation:taxon"}]
            common.write_table(tmp / "sheet.csv", cols, sheet)
            runs = []
            for seed, p_test in ((1, 0.9), (2, 0.2)):
                run = tmp / f"run{seed}"
                run.mkdir()
                rows = [{"unit": sheet[0]["unit"], "split": "dev", "label": "observation:taxon", "prob": 0.8, "raw": "observation:taxon", "probs": probs(i_obs, 0.8)},
                        {"unit": sheet[1]["unit"], "split": "dev", "label": "none", "prob": 0.7, "raw": "none", "probs": probs(i_none, 0.7)},
                        {"unit": sheet[2]["unit"], "split": "test", "label": "none", "prob": 0.6, "raw": "none", "probs": probs(i_none, 0.6)}]
                common.write_table(run / "predictions.csv", ["unit", "split", "label", "prob", "raw", "probs"], rows)
                (run / "metrics.json").write_text(json.dumps({"seed": seed}))
                runs.append(str(run))
            out = subprocess.run([sys.executable, str(BASE / "tools" / "role_combine.py"), "--sheet", str(tmp / "sheet.csv"),
                                  "--runs", *runs], capture_output=True, text=True,
                                 env={**os.environ, "MARINEIR_RESULTS": str(tmp / "results")})
            self.assertEqual(out.returncode, 0, out.stderr)
            paths = {l.split()[1]: Path(l.split()[2]) for l in out.stdout.splitlines() if l.startswith("COMBINED")}
            self.assertEqual(set(paths), {"hybrid", "ensemble", "hybrid_ensemble"})
            hyb = {r["unit"]: r["label"] for r in common.table(next((tmp / "results").glob("*_role_combined_*")) / "hybrid" / "seed1" / "predictions.csv")}
            self.assertEqual(hyb[sheet[2]["unit"]], "observation:taxon")     # rules first
            ens = {r["unit"]: r["label"] for r in common.table(paths["ensemble"] / "predictions.csv")}
            self.assertEqual(ens[sheet[2]["unit"]], "none")                  # the learned ensemble says none


class Judging(unittest.TestCase):
    def test_snippets_and_book_roundtrip(self):
        import judging as J
        doc = {"id": "D1", "title": "Shrimp ponds", "abstract": "Abstract.", "url": "https://europepmc.org/articles/D1",
               "paragraphs": [{"section": "Methods", "text": "Whiteleg shrimp were reared in earthen ponds for 60 days. "
                                                         "Water was exchanged weekly in all tanks of the hatchery."},
                              {"section": "References", "text": "Whiteleg shrimp ponds were cited here by others."}]}
        sn = J.snippets(doc, "Which experiments sampled whiteleg shrimp in aquaculture ponds?")
        self.assertEqual(sn[0], "Whiteleg shrimp were reared in earthen ponds for 60 days.")
        self.assertTrue(all("cited" not in s for s in sn))            # references are skipped
        with tempfile.TemporaryDirectory() as tmp:
            pairs = [("Q1", "D1"), ("Q1", "D2"), ("Q2", "D1")]
            docs = {"D1": doc, "D2": dict(doc, id="D2", title="Other")}
            path = Path(tmp) / "b.xlsx"
            n = J.write_book(path, pairs, {"Q1": "whiteleg shrimp in ponds", "Q2": "tuna caught"}, docs,
                             {"Q1": "Mức 2: ..."}, 1, "test")
            self.assertEqual(n, 3)
            from openpyxl import load_workbook
            wb = load_workbook(path)
            ws = wb["ChamDiem"]
            head = [c.value for c in ws[1]]
            for r in range(2, ws.max_row + 1):
                if ws.cell(r, head.index("id") + 1).value:
                    ws.cell(r, head.index("diem") + 1).value = 2
                    ws.cell(r, head.index("mau_thuan") + 1).value = "no"
            wb.save(path)
            got = J.read_book(path)
            self.assertEqual(set(got), set(pairs))
            self.assertTrue(all(v["grade"] == "2" and v["violation"] == "no" for v in got.values()))
            rep = J.agreement(got, got, sorted(got))
            self.assertEqual(rep["exact"], 1.0)


class LLMBaselines(unittest.TestCase):
    def test_m9_orders_by_llm_and_is_unavailable_without_it(self):
        from ranking import sorted_rows
        rows = [{"id": "a", "candidate_rank": 1, "base": .9, "m4": .9, "flat": 0, "direct": 0, "inferred": 0,
                 "graded": 0, "violation": 0, "llm": .1},
                {"id": "b", "candidate_rank": 2, "base": .5, "m4": .5, "flat": 1, "direct": 1, "inferred": 1,
                 "graded": 1, "violation": 0, "llm": .8}]
        self.assertEqual([r["id"] for r in sorted_rows(rows, "M9", .25)], ["b", "a"])
        self.assertEqual([r["id"] for r in sorted_rows(rows, "M3", .25)], ["a", "b"])
        rows[1]["llm"] = .1      # tie on the LLM score: M9 keeps the text order, M9ev adds the event term
        self.assertEqual([r["id"] for r in sorted_rows(rows, "M9", .25)], ["a", "b"])
        self.assertEqual([r["id"] for r in sorted_rows(rows, "M9ev", .25)], ["b", "a"])
        self.assertEqual(sorted_rows([{k: v for k, v in rows[0].items() if k != "llm"}], "M9", .25), [])
        rows[0].update(llm=0.0, llm_logit=-3.0, llm_norm=1.0); rows[1].update(llm=0.0, llm_logit=-9.0, llm_norm=0.0)
        self.assertEqual([r["id"] for r in sorted_rows(rows, "M9", .25)], ["a", "b"])    # log-odds, not rounded P
        self.assertEqual([r["id"] for r in sorted_rows(rows, "M9ev", 1.5)], ["b", "a"])  # 0 + 1.5 > 1 + 0

    def test_llm_role_prompt_lists_only_type_compatible_options(self):
        import llm_roles
        r = {"section": "METHODS", "previous": "", "next": "", "mention": "tanks", "mention_type": "system",
             "sentence": "Fish were reared in ⟦tanks⟧."}
        text, opts, letters = llm_roles.units_prompt(r, [])
        self.assertEqual(opts[0], "none")
        self.assertTrue(all(o == "none" or o.endswith(":system") for o in opts))
        self.assertEqual(len(opts), len(letters))
        self.assertIn("⟦tanks⟧", text)
