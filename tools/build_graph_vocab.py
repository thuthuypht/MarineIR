"""Builds config/graph_vocab.json for tools/graph_rag.py from the Disease Ontology (CC0): for every disease of the TREC-PM topics
2017-2020 its names, subclasses and superclasses with their MeSH cross-references, and search names of genes and drugs.

  python tools/build_graph_vocab.py --obo doid.obo
Only the topic texts were read to write this file, no judgment. Identifiers of genes, drugs and further synonyms are not listed
here: tools/graph_rag.py takes them from the PubTator 3 annotations (the concept that a name is annotated with).
"""
import argparse
import json
import re
from pathlib import Path

from build_trec_pm_vocab import GENES, MANUAL, ROOT, TOPIC

TOPIC20 = """hepatocellular carcinoma; ovarian carcinoma; renal cell carcinoma; urothelial carcinoma; differentiated thyroid carcinoma;
mantle cell lymphoma; medullary thyroid cancer; soft tissue sarcoma; follicular lymphoma; chronic lymphocytic leukemia"""
MANUAL20 = {**MANUAL, "medullary thyroid cancer": "medullary thyroid carcinoma", "urothelial carcinoma": "transitional cell carcinoma"}
# no class of DO, or a class without subclasses: subclasses listed here
VIRTUAL = {"differentiated thyroid carcinoma": (["differentiated thyroid carcinoma", "differentiated thyroid cancer"],
                                                ["papillary thyroid carcinoma", "follicular thyroid carcinoma"], "thyroid gland carcinoma"),
           "soft tissue sarcoma": (["soft tissue sarcoma", "soft-tissue sarcoma", "STS"], ["leiomyosarcoma", "liposarcoma", "synovial sarcoma", "rhabdomyosarcoma",
                                   "fibrosarcoma", "angiosarcoma", "malignant peripheral nerve sheath tumor", "epithelioid sarcoma", "clear cell sarcoma", "alveolar soft part sarcoma"], "sarcoma")}
GENES20 = {"KDR": ["KDR", "VEGFR2", "VEGFR-2", "vascular endothelial growth factor receptor 2"], "FGFR2": ["FGFR2", "fibroblast growth factor receptor 2"],
           "NTRK2": ["NTRK2", "TRKB", "TrkB"], "PTPN11": ["PTPN11", "SHP2", "SHP-2"], "SMO": ["SMO", "smoothened"]}
BROAD = {"disease", "disease of cellular proliferation", "cancer", "organ system cancer", "cell type cancer", "carcinoma", "benign neoplasm",
         "disease of anatomical entity", "genetic disease", "syndrome", "monogenic disease", "autosomal genetic disease"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--obo", type=Path, required=True); a = ap.parse_args()
    txt = a.obo.read_text(encoding="utf-8"); T, child, par, idx = {}, {}, {}, {}
    for b in txt.split("\n[Term]\n")[1:]:
        b = b.split("\n[")[0]
        if "is_obsolete: true" in b:
            continue
        i, n = re.search(r"^id: (\S+)", b, re.M).group(1), re.search(r"^name: (.*)", b, re.M).group(1)
        T[i] = (n, re.findall(r'^synonym: "(.*?)" EXACT', b, re.M), re.findall(r"^xref: MESH:(\S+)", b, re.M))
        par[i] = re.findall(r"^is_a: (\S+)", b, re.M)
        for p in par[i]:
            child.setdefault(p, []).append(i)
        for x in [n] + T[i][1]:
            idx.setdefault(x.lower(), set()).add(i)

    def closure(i, nxt):
        seen, todo = [], [i]
        while todo:
            for c in nxt.get(todo.pop(), []):
                if c not in seen:
                    seen.append(c); todo.append(c)
        return sorted(seen)

    def entry(ids, extra=()):
        return {"names": sorted({*extra, *(x for c in ids for x in [T[c][0], *T[c][1]])}), "mesh": sorted({m for c in ids for m in T[c][2]})}
    dis = {}
    for d in re.split(r";\s*", (TOPIC + "; " + TOPIC20).replace("\n", " ")):
        d = d.strip(); ids = idx.get(MANUAL20.get(d, d), set())
        if d in VIRTUAL:
            own, kids, up = VIRTUAL[d]; k = [next(iter(idx[x])) for x in kids]; u = next(iter(idx[up])); dn = sorted({*k, *(c for x in k for c in closure(x, child))})
            dis[d] = {"doid": None, "label": d, "own": {"names": own, "mesh": []}, "sub": {c: {**entry([c]), "label": T[c][0]} for c in dn},
                      "sup": {c: {**entry([c]), "label": T[c][0]} for c in [u] + [c for c in closure(u, par) if T[c][0] not in BROAD]}}
            continue
        if len(ids) != 1:
            raise SystemExit(f"{d}: {ids}")
        i = next(iter(ids)); up = [c for c in closure(i, par) if T[c][0] not in BROAD]; dn = closure(i, child)
        dis[d] = {"doid": i, "label": T[i][0], "own": entry([i], [d]), "sub": {c: {**entry([c]), "label": T[c][0]} for c in dn},
                  "sup": {c: {**entry([c]), "label": T[c][0]} for c in up}}
    out = {"source": "Disease Ontology " + re.search(r"data-version: (\S+)", txt).group(1) + " (CC0)", "diseases": dis, "genes": {**GENES, **GENES20}}
    (ROOT / "config" / "graph_vocab.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(len(dis), "diseases", sum(len(v["sub"]) for v in dis.values()), "subclass entries", sum(len(v["sup"]) for v in dis.values()), "superclass entries")
    for d in ("soft tissue sarcoma", "urothelial carcinoma", "non-small cell lung cancer", "melanoma", "differentiated thyroid carcinoma"):
        print(d, "|", dis[d]["label"], dis[d]["own"], "| sup", [x["label"] for x in dis[d]["sup"].values()], "| n sub", len(dis[d]["sub"]))


if __name__ == "__main__":
    main()
