"""Condition-level supervision: statements, facts, labels and the TREC Genomics 2005 topics (no network, no model)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
import condition_sup as cs  # noqa: E402
import genomics2005 as ge  # noqa: E402
import graph_rag as gr  # noqa: E402


def test_both_arms_see_the_same_pair():
    stm, y = ["The paper studies melanoma.", "The paper reports results on BRAF."], [1.0, None]
    a, la = cs.arm_view(stm, y, "BRAF in melanoma", .5, "cond"); b, lb = cs.arm_view(stm, y, "BRAF in melanoma", .5, "overall")
    assert a[-1] == b[0] and la == [1.0, None, .5] and lb == [.5] and len(a) == 3


def test_facts_only_state_what_the_abstract_does_not():
    assert cs.name_facts("gene", "ERBB2", ["HER2", "HER2", "neu"], [], "her2 in breast cancer", "her2") == [("gene", '"HER2" is another name of ERBB2')]
    assert cs.name_facts("gene", "ERBB2", ["HER2"], [], "erbb2 also called her2", "erbb2") == []
    assert cs.name_facts("disease", "lung cancer", [], [("lung adenocarcinoma", "x")], "lung adenocarcinoma", "") == [("disease", '"lung adenocarcinoma" is a kind of lung cancer')]


def test_prompt_without_facts_has_no_fact_block():
    d = {"title": "T", "abstract": "A"}
    assert "knowledge graph" not in cs.prompt(["s"], d, [], "A") and '- gene: "a" is another name of b' in cs.prompt(["s"], d, [("gene", '"a" is another name of b')], "A")


def test_score_variants_and_order():
    S = {"1|10": [2.0, -3.0, 1.0], "1|11": [1.0, 1.0, 1.0]}; v = cs.views("m", S)
    assert v["m"]["1|11"] > v["m"]["1|10"] and v["m:min"]["1|10"] == -3.0 and v["m:overall"]["1|10"] == 1.0
    assert cs.order({"1|10": .5, "1|9": .5, "1|11": .7}) == {"1": ["11", "9", "10"]}                      # ties: smaller PMID first


def test_genomics_topics():
    C = ge.conf(); T = C["topics"]
    assert sorted(map(int, T)) == list(range(110, 150)) and len({t["cluster"] for t in T.values()}) == 27
    for t in T.values():
        assert len(t["stm"]) == 2 + len(t["genes"]) and all(g in C["genes"] for g in t["genes"]) and t["stm"][0].startswith("The paper studies")
    assert ge.question("<110>Provide information about the role of the gene Interferon-beta in the disease Multiple Sclerosis.") == "the role of the gene Interferon-beta in the disease Multiple Sclerosis"


def test_genomics_levels():
    C = ge.conf(); mesh = C["diseases"]["cancer"]["own"]["mesh"][0]; L = {"gene": {g: {} for g in C["genes"]}, "disease": {d: {"own": [], "sub": [], "sup": []} for d in C["diseases"]}}
    L["gene"]["MMS2"] = {"7336": 5}; L["disease"]["cancer"]["own"] = ["MESH:" + mesh]; T = ge.Topic(C["topics"]["113"], C, L)
    doc = {"title": "UBE2V2 in breast cancer", "abstract": "We studied it."}; ann = {"entities": [["G", "7336", ["UBE2V2"]], ["D", "MESH:D001943", ["breast cancer"]]], "relations": [["associate", "Gene|7336", "Disease|MESH:D001943"]]}
    f, lev, joined = ge.analyse(T, doc, ann)
    assert lev == [2, 3] and joined == 1 and ("gene", '"UBE2V2" is another name of MMS2') in f and ("disease", '"breast cancer" is a kind of cancer') in f
    assert ge.analyse(T, {"title": "p53", "abstract": ""}, {"entities": [], "relations": []})[1] == [0, 0]


def test_average_precision():
    assert abs(ge.ap100(["a", "b", "c"], {"a": 2, "c": 1, "d": 0}) - (1 + 2 / 3) / 2) < 1e-9


def test_openz_reads_unpacked_files(tmp_path):
    gr.save_jl(tmp_path / "x.jsonl.gz", [{"a": 1}]); (tmp_path / "y.jsonl").write_text(json.dumps({"a": 2}) + "\n")
    assert gr.jl(tmp_path / "x.jsonl.gz") == [{"a": 1}] and gr.jl(tmp_path / "y.jsonl.gz") == [{"a": 2}]
