"""Collector fallback (offline): Europe PMC search outage -> PubMed [tiab] search -> PMC full text, same filters."""
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
import collect  # noqa: E402
import common  # noqa: E402

JATS = """<pmc-articleset><article article-type="research-article"><front><article-meta>
<title-group><article-title>{title}</article-title></title-group><abstract><p>{abstract}</p></abstract>
<permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/" xmlns:xlink="http://www.w3.org/1999/xlink"><p>CC BY</p></license></permissions>
</article-meta></front><body><sec><title>Materials and methods</title><p>{methods}</p></sec></body></article></pmc-articleset>"""

ARTICLES = {
    "900001": ("Growth of Atlantic salmon post-smolts in recirculating tanks", "Atlantic salmon aquaculture trial.",
               "Atlantic salmon post-smolts were reared in tanks at a research station and weighed every two weeks for twelve weeks in total."),
    "900002": ("Longline catches of yellowfin tuna in the western Indian Ocean", "Tuna fisheries logbooks.",
               "Yellowfin tuna caught by longline vessels were recorded in logbooks between 2015 and 2020 by observers on board."),
    "900003": ("A review of shrimp farming", "Shrimp aquaculture review.", "We searched the literature on shrimp farming in ponds for this review."),
    "900004": ("Coral bleaching on reef flats", "Corals mention Atlantic salmon only in the body.",
               "Atlantic salmon aquaculture effluents were not studied; coral cover was measured along transects at each reef site."),
    "900005": ("Kelp forest recovery after storms", "Kelp canopy cover along rocky shores.",
               "Kelp canopy was mapped by drone after two winter storms at three rocky-shore sites."),
    "900006": ("Skipjack tuna purse-seine fishing effort", "Tuna fisheries effort in the Pacific.",
               "Skipjack tuna catches by purse-seine vessels were compiled from logbooks for 2018-2021."),
    "900007": ("Fishery landings and catch composition of small-scale marine fisheries", "Marine fisheries catch surveys at landing sites.",
               "Catches were sampled at four landing sites during monthly surveys and weighed by species."),
}
NOT_CC_BY = {"900006"}
PMC_ONLY = {"900007"}       # missing from the PubMed [tiab] results; found by the PMC search route   # on-topic, but the PMC licence filter says it is not CC BY / CC0
PMC_FETCHED = []


def pubmed_xml(pmids):
    recs = "".join(f"<PubmedArticle><MedlineCitation><PMID>{p}</PMID><Article><ArticleTitle>{ARTICLES[p[1:]][0]}</ArticleTitle>"
                   f"<Abstract><AbstractText>{ARTICLES[p[1:]][1]}</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>"
                   for p in pmids)
    return f"<PubmedArticleSet>{recs}</PubmedArticleSet>".encode()


def fake_request(url, delays=None, data=None):
    q = parse_qs(data.decode()) if data else parse_qs(url.split("?", 1)[1] if "?" in url else "")
    db, term = q.get("db", [""])[0], q.get("term", [""])[0]
    if "ebi.ac.uk" in url:
        raise HTTPError(url, 503, "Search service is temporarily unavailable", {}, io.BytesIO(b""))
    if "esearch.fcgi" in url and db == "pubmed":
        assert "[tiab]" in term and '"pubmed pmc"[sb]' in term
        ids = ["3" + u for u in ARTICLES if u not in PMC_ONLY]
        return json.dumps({"esearchresult": {"count": str(len(ids)), "idlist": ids}}).encode()
    if "esearch.fcgi" in url and db == "pmc" and "[Title]" in term:   # PMC search route
        assert "cc by license" in term
        body = json.dumps({"esearchresult": {"count": str(len(ARTICLES)), "idlist": [u for u in ARTICLES if u not in NOT_CC_BY],
                                             "querytranslation": "QT"}})
        return body.replace("QT", "tab\there\x01").encode()    # raw control characters, as NCBI sometimes sends
    if "esearch.fcgi" in url and db == "pmc":        # licence filter on a batch of uids (POST)
        assert data and "cc by license" in term
        uids = re.findall(r"(\d+)\[uid\]", term)
        return json.dumps({"esearchresult": {"idlist": [u for u in uids if u not in NOT_CC_BY]}}).encode()
    if "esummary.fcgi" in url and db == "pubmed":
        res = {"3" + u: {"title": t, "articleids": [{"idtype": "pubmed", "value": "3" + u}, {"idtype": "doi", "value": f"10.9999/{u}"},
                                                      {"idtype": "pmc", "value": "PMC" + u}],
                         "pubdate": "2024 Jan 5", "sortpubdate": "2024/01/05 00:00", "authors": [{"name": "Doe J"}]}
               for u, (t, _, _) in ARTICLES.items()}
        return json.dumps({"result": {"uids": list(res), **res}}).encode()
    if "esummary.fcgi" in url and db == "pmc":
        uids = q["id"][0].split(",")
        res = {u: {"title": ARTICLES[u][0], "pubdate": "2024 Jan 5", "authors": [{"name": "Doe J"}],
                   "articleids": [{"idtype": "pmcid", "value": "PMC" + u}, {"idtype": "doi", "value": f"10.9999/{u}"},
                                  {"idtype": "pmid", "value": "3" + u}]} for u in uids}
        return json.dumps({"result": {"uids": uids, **res}}).encode()
    if "efetch.fcgi" in url and db == "pubmed":
        return pubmed_xml(q["id"][0].split(","))
    if "efetch.fcgi" in url:
        uid = q["id"][0]
        PMC_FETCHED.append(uid)
        t, a, m = ARTICLES[uid]
        return JATS.format(title=t, abstract=a, methods=m).encode()
    raise AssertionError(url)


class Fallback(unittest.TestCase):
    def test_europepmc_outage_switches_to_ncbi(self):
        seed = BASE / "data/corpora/pmc32_469e680c14/documents.jsonl"
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            with patch.object(collect, "request", fake_request), patch.object(collect, "CACHE", td / "cache"), \
                    patch.object(collect, "DATA", td / "data"), patch.object(collect.time, "sleep", lambda s: None):
                collect.SOURCE.update({"used": set(), "ncbi_licence_filter": None, "pubmed_prefilter": 0,
                                       "accepted_by_route": collect.Counter(), "considered_by_route": collect.Counter()})
                out = collect.collect(40, seed)
            docs = common.lines(out / "documents.jsonl")
            meta = common.read_json(out / "collection.json")
            excluded = common.table(out / "excluded.tsv")
        self.assertEqual(len(docs), 35)            # 32 seed + 3 eligible (one only via the PMC route); fewer than requested
        self.assertEqual(meta["source_used"], ["ncbi"])
        self.assertTrue({"PMC900001", "PMC900002"} <= {d["id"] for d in docs})
        reasons = {(r["pmcid"], r["reason"]) for r in excluded}
        self.assertIn(("PMC900003", "secondary study (search title)"), reasons)
        self.assertIn(("PMC900004", "stratum terms not in title/abstract"), reasons)
        strata = {d["id"]: d["stratum"] for d in docs}
        self.assertEqual((strata["PMC900001"], strata["PMC900002"]), ("salmon", "tuna"))
        self.assertTrue(all("creativecommons.org/" in d["license"] for d in docs))
        # the kelp paper is rejected from its PubMed record, before any full-text download
        self.assertIn(("PMC900005", "stratum terms not in title/abstract"), reasons)
        self.assertNotIn("900005", PMC_FETCHED)
        # the purse-seine paper is on topic but not CC BY: rejected by the PMC licence filter, never downloaded
        self.assertIn(("PMC900006", "no CC BY/CC0 licence (PMC filter)"), reasons)
        self.assertNotIn("900006", PMC_FETCHED)
        self.assertIs(meta["ncbi_licence_filter"], True)
        self.assertGreaterEqual(meta["rejected_before_download"], 3)
        self.assertIn("PMC900007", {d["id"] for d in docs})
        self.assertNotIn("out", meta["exclusion_reasons"])          # "out of scope ..." is not truncated
        self.assertEqual(meta["accepted_by_route"], {"pubmed_tiab": 2, "pmc_search": 1})
        self.assertTrue(meta["pool_exhausted"])
        self.assertEqual(meta["considered_by_route"]["pmc_search"], 1)     # only the record PubMed did not return
        # the union never re-screens a record within a stratum: one row per stratum (3 are cross-stratum duplicates)
        rows = [r["reason"] for r in excluded if r["pmcid"] == "PMC900005"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(r != "duplicate PMCID (other stratum)" for r in rows), 1)


class Formula(unittest.TestCase):
    def test_tex_and_mathml_are_not_prose(self):
        p = collect.ET.fromstring('<p xmlns:mml="http://www.w3.org/1998/Math/MathML">Angular distance (ADCA)'
                                  '<inline-formula><alternatives><tex-math>\\documentclass{minimal} \\usepackage{amsmath}'
                                  '</tex-math><mml:math><mml:mi>x</mml:mi></mml:math></alternatives></inline-formula>'
                                  ' was measured in <italic>each</italic> tank.</p>')
        self.assertEqual(collect.clean(p), "Angular distance (ADCA) [formula] was measured in each tank.")


class Census(unittest.TestCase):
    def test_exhausted_pool_is_frozen_only_with_census(self):
        sys.path.insert(0, str(BASE))
        import run as cli
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out = td / "corpora" / "pmc5_x_y"
            out.mkdir(parents=True)
            common.save_lines(out / "documents.jsonl", [{"id": f"PMC{i}"} for i in range(5)])
            common.save_json(out / "collection.json", {"pool_exhausted": True, "failures": [], "created_utc": "t",
                                                       "source_used": ["ncbi"]})
            seed = BASE / "data/corpora/pmc32_469e680c14/documents.jsonl"
            with patch.object(cli, "DATA", td), patch.object(cli, "collect", lambda n, base: out), \
                    patch.object(cli, "seed", lambda: seed):
                with self.assertRaises(ValueError):
                    cli.corpus_for(40)
                p = cli.corpus_for(40, census=True)
                self.assertEqual(p, out / "documents.jsonl")
                pointer = common.read_json(td / "snapshots" / "pmc_census.json")
                self.assertEqual((pointer["dataset"], pointer["count"]), ("pmc5_x_y", 5))
                self.assertEqual(cli.corpus_for(40, census=True), p)          # reuses the frozen census
                self.assertFalse((td / "snapshots" / "pmc_target_40.json").exists())


if __name__ == "__main__":
    unittest.main()
