"""Witness-graph reranking on TREC Precision Medicine: a literature knowledge graph (PubTator 3 entities and relations + Disease
Ontology), conjunctive graph search and graph-grounded verification of every condition of a query.

  kg       --out DIR [--test]     topics, corpus, PubTator 3 annotations of the corpus, PubMed-wide relation counts
  prepare  --run DIR              text scores, graph search, candidates, condition links, graph evidence text
  rerank   --run DIR              Qwen3-Reranker (text only): strong zero-shot text baseline
  chain    --run DIR --variant V  condition-by-condition LLM verification; V = none | graph | rewired
  ce       --run DIR --variant V --folds 0,1,..   cross-encoder fine-tuned on human labels; V = text | text2 (other seed) | graph
  probe    --run DIR              denies the fact on one condition at a time (see below)
  fuse     --run DIR              learned fusion, graph network, all contrasts (cross-validated by disease; test on 2020 if present)

DATA USE. Topics 2017-2019 (120) are development data: every choice may be made on them, by 5-fold cross-validation in which all
topics of a disease stay in one fold. Topics 2020 (31 with judgments; disease + gene + treatment) are the test set. They are
downloaded only with --test, and --test is used once, after the configuration has been committed.

FROZEN PROTOCOL FOR THE 2020 TOPICS (committed after the last development run, Kaggle version 17, before any 2020 file was downloaded
by this code). Measure: nDCG@10 with the grade as gain over the judged abstracts of 2017-2020, unjudged = not relevant; P@10 at grade
>= 1. Tests: bootstrap and sign-flip over diseases. Learned systems: trained on all 120 development topics.
  Primary    LTR text+graph - LTR text single. The comparator is the strongest text combination on the development topics (0.6763).
             The combination with as many models as the graph system (LTR text) was weaker there (0.6682), so it is not the primary comparator.
  Secondary  (Holm) see SECONDARY below: matched text combination; conjunctive vs additive PageRank; graph rule vs text and vs sentence rule;
             condition verifier vs reranker; witness facts vs none and vs rewired in the verifier; witness facts in the cross-encoder; full
             system vs fine-tuned cross-encoder and vs Qwen3-Reranker.
  All other differences (feature groups, graph network, linear fusion, candidate source) are descriptive.
  Probe      for test pairs whose conditions are all supported, the fact on one condition is replaced by its denial; reported is the change of
             the log-odds of that condition and of the others.
"""
import argparse
import csv
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
import trec_pm as pm  # noqa: E402

FTP = "https://ftp.ncbi.nlm.nih.gov/pub/lu/PubTator3/"
VOCAB = ROOT / "config" / "graph_vocab.json"
norm = pm.norm
KG_VERSION = 2        # raised when the content of the graph files changes; the notebook reuses only files of the same version
VAR = re.compile(r"\b([A-Z]\d{1,4}(?:[A-Z]|fs|\*))\b")
KIND = {"Disease": "D", "Gene": "G", "Chemical": "C", "Mutation": "V", "Variant": "V"}
VERB = {"treat": "treats", "cause": "causes", "associate": "is associated with", "inhibit": "inhibits", "stimulate": "stimulates", "interact": "interacts with",
        "positive_correlate": "correlates positively with", "negative_correlate": "correlates negatively with", "cotreat": "is combined with",
        "compare": "is compared with", "prevent": "prevents", "drug_interact": "interacts with"}


def openz(path):
    """Text of a .gz file, or of the same file without .gz: Kaggle unpacks .gz files when it makes a dataset."""
    path = Path(path); return gzip.open(path, "rt", encoding="utf-8") if path.exists() else open(path.with_suffix(""), encoding="utf-8")


def jl(path):
    with openz(path) as f:
        return list(map(json.loads, f))


def save_jl(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------- topics ----------------
def load_topics(test):
    topics, qrels, _, _ = pm.load_trec()
    if test:
        rel = defaultdict(dict)
        for l in pm.get(pm.NIST + "qrels-reduced-phase1-treceval-2020.txt").decode().splitlines():
            p = l.split()
            if len(p) >= 4 and p[2].isdigit():
                rel[f"2020-{p[0]}"][p[2]] = max(0, int(p[3]))
        for t in ET.fromstring(pm.get(pm.NIST + "topics2020.xml")).iter("topic"):
            q = f"2020-{t.get('number')}"
            if q in rel:
                topics[q] = {"year": 2020, "disease": t.findtext("disease").strip(), "gene": t.findtext("gene").strip(), "treatment": t.findtext("treatment").strip(), "demographic": ""}
                qrels[q] = rel[q]
    return topics, qrels


def question(t):
    if t.get("treatment"):
        return f"{t['treatment']} for the treatment of {t['disease'].lower()} with {t['gene']} alterations"
    return pm.question(t)


# ---------------- knowledge graph ----------------
def stream(name, awk, inputs, out):
    """curl | gunzip | awk; the transfer is repeated when any part of the pipe fails."""
    cmd = f"set -o pipefail; curl -sSf --retry 5 --retry-delay 5 '{FTP}{name}' | gzip -dc | awk -F'\\t' '{awk}' {' '.join(map(str, inputs))} - > '{out}'"
    return subprocess.Popen(["bash", "-c", cmd]), cmd


def run_all(jobs):
    for k in range(4):
        procs = [(j, *stream(*j)) for j in jobs]; bad = []
        for j, p, _ in procs:
            if p.wait():
                bad.append(j)
        if not bad:
            return
        print("  retry", [j[0] for j in bad], flush=True); jobs = bad; time.sleep(30)
    raise RuntimeError(f"download failed: {[j[0] for j in jobs]}")


def ids_of(s):
    return [x for x in re.split(r"[;,|]", s) if x and x != "-"]


def topic_names(topics, vocab):
    """Search names of every topic condition, before identifiers are known."""
    genes, drugs, dis = {}, {}, {}
    for t in topics.values():
        for g in pm.topic_genes(t["gene"], vocab["genes"]):
            genes[g] = {norm(x) for x in vocab["genes"][g] if "/" not in x}        # "BRCA1/2" names two genes
        if t.get("treatment"):
            n = norm(t["treatment"]); drugs[t["treatment"].lower()] = {n, n.replace("ziv ", "")}
        dis[t["disease"].lower()] = vocab["diseases"][t["disease"].lower()]
    return genes, drugs, dis


def link(names, mention_ids, share=.05, least=2):
    """Concept identifiers that the annotator gives to a set of names (rare ones are dropped)."""
    c = Counter()
    for n in names:
        c.update(mention_ids.get(n, {}))
    tot = sum(c.values())
    return {i: k for i, k in c.items() if k >= least and k / tot >= share}


def cmd_kg(a):
    a.out.mkdir(parents=True, exist_ok=True); t0 = time.time(); vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    topics, qrels = load_topics(a.test)
    ids = {d for q in qrels.values() for d in q}
    docs = pm.load_pubmed(ids, a.out / "pubmed.jsonl.gz"); ids &= set(docs)
    print(f"KG topics {len(topics)} | abstracts {len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    tmp = Path(a.tmp); tmp.mkdir(parents=True, exist_ok=True); pf = tmp / "pmids.txt"; pf.write_text("\n".join(sorted(ids)) + "\n")
    keep = "NR==FNR{s[$1]=1;next} ($1 in s)"
    run_all([(f"{n}2pubtator3.gz", keep, [pf], tmp / f"{n}.tsv") for n in ("gene", "disease", "chemical", "mutation")])
    ent = defaultdict(list); mention = {k: defaultdict(Counter) for k in "DGCV"}
    for n in ("gene", "disease", "chemical", "mutation"):
        for l in open(tmp / f"{n}.tsv", encoding="utf-8", errors="replace"):
            p = l.rstrip("\n").split("\t")
            if len(p) < 4 or p[1] not in KIND:
                continue
            k = KIND[p[1]]; ms = [m for m in p[3].split("|") if m]
            if not ms:
                continue                                          # a concept without a mention in the text
            ent[p[0]].append([k, p[2], ms])
            for m in ms:
                for i in (ids_of(p[2]) if k != "V" else []):
                    mention[k][norm(m)][i] += 1
    print(f"KG entity rows {sum(map(len, ent.values()))} in {len(ent)} abstracts ({time.time() - t0:.0f}s)", flush=True)
    gn, dn, dis = topic_names(topics, vocab); links = {"gene": {}, "drug": {}, "disease": {}}
    for g, names in gn.items():
        links["gene"][g] = link(names, mention["G"], share=.1)
    for d, names in dn.items():
        links["drug"][d] = link(names, mention["C"])
    for d, e in dis.items():
        own = link({norm(x) for x in e["own"]["names"]}, mention["D"], share=.2)
        own = set(own) | {"MESH:" + m for m in e["own"]["mesh"]}; sup = {"MESH:" + m for s in e["sup"].values() for m in s["mesh"]}
        links["disease"][d] = {"own": sorted(own - sup), "sub": sorted({"MESH:" + m for s in e["sub"].values() for m in s["mesh"]} - own), "sup": sorted(sup)}
    tset = {f"Gene|{i}" for v in links["gene"].values() for i in v} | {f"Chemical|{i}" for v in links["drug"].values() for i in v} | \
           {f"Disease|{i}" for v in links["disease"].values() for i in v["own"] + v["sub"]}
    tf = tmp / "topic_entities.txt"; tf.write_text("\n".join(sorted(tset)) + "\n")
    bg = tmp / "background.tsv"
    awk = ('FILENAME==ARGV[1]{s[$1]=1;next} FILENAME==ARGV[2]{t[$1]=1;next} {n++} ($1 in s){print} (($3 in t)||($4 in t)){c[$2 "\\t" $3 "\\t" $4]++} '
           f'END{{for(k in c) if(c[k]>=2) print c[k] "\\t" k > "{bg}"; print n > "{bg}.n"}}')
    run_all([("relation2pubtator3.gz", awk, [pf, tf], tmp / "relation.tsv")])
    rel = defaultdict(list)
    for l in open(tmp / "relation.tsv", encoding="utf-8", errors="replace"):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 4:
            rel[p[0]].append([p[1], p[2], p[3]])
    save_jl(a.out / "annotations.jsonl.gz", ({"id": d, "entities": ent.get(d, []), "relations": rel.get(d, [])} for d in sorted(ids, key=int)))
    nb = 0
    with gzip.open(a.out / "background.tsv.gz", "wt", encoding="utf-8") as f:
        for l in open(bg, encoding="utf-8", errors="replace"):
            f.write(l); nb += 1
    pm.dump(a.out / "topics.json", topics); pm.dump(a.out / "qrels.json", {q: {d: g for d, g in v.items() if d in docs} for q, v in qrels.items()}); pm.dump(a.out / "links.json", links)
    st = {"kg_version": KG_VERSION, "topics": len(topics), "corpus": len(ids), "entity_rows": sum(map(len, ent.values())), "relations": sum(map(len, rel.values())), "docs_with_relation": len(rel),
          "pubmed_relation_rows": int((tmp / "background.tsv.n").read_text()), "background_edges": nb, "vocab": vocab["source"], "seconds": round(time.time() - t0)}
    pm.dump(a.out / "kg.json", st); print("KG", st, flush=True)
    print("KG links gene", {g: list(v)[:4] for g, v in list(links["gene"].items())}); print("KG unlinked", [(k, n) for k in ("gene", "drug") for n, v in links[k].items() if not v], [n for n, v in links["disease"].items() if not v["own"]])


# ---------------- condition links of one paper ----------------
class DiseaseLinker:
    def __init__(self, entry, ids):
        self.own = {norm(n) for n in entry["own"]["names"]}; self.sub, self.sup = {}, {}
        for lv, src in ((self.sub, entry["sub"]), (self.sup, entry["sup"])):
            for e in src.values():
                for n in e["names"]:
                    if len(norm(n)) > 3 and norm(n) not in self.own:
                        lv.setdefault(norm(n), e["label"])
        self.ids = {k: set(v) for k, v in ids.items()}

    def level(self, mention, cids):
        """3 the requested disease, 2 a subclass, 1 a superclass, 0 another disease; with the class that was recognised."""
        m = norm(mention); m1 = m[:-1] if m.endswith("s") else m
        for x in (m, m1):
            if x in self.own:
                return 3, None
            if x in self.sub:
                return 2, self.sub[x]
            if x in self.sup:
                return 1, self.sup[x]
        if self.ids["own"] & cids:
            return 3, None
        if self.ids["sub"] & cids:
            return 2, "subclass by identifier"
        if self.ids["sup"] & cids:
            return 1, "superclass by identifier"
        return 0, None


class Topic:
    """The conditions of a topic, linked to the graph."""
    def __init__(self, q, t, vocab, links, bg):
        self.q, self.t = q, t; self.dis = DiseaseLinker(vocab["diseases"][t["disease"].lower()], links["disease"][t["disease"].lower()])
        self.genes = [(g, set(links["gene"][g]), pm.gene_rx(vocab["genes"][g])) for g in pm.topic_genes(t["gene"], vocab["genes"])]
        self.vars = VAR.findall(t["gene"]); self.drug = None
        if t.get("treatment"):
            n = t["treatment"]; self.drug = (n, set(links["drug"][n.lower()]), re.compile(r"(?i)(?<![a-z0-9])" + re.escape(n.lower().replace("ziv-", "")) + r"(?![a-z0-9])"))
        e = vocab["diseases"][t["disease"].lower()]; self.sent = pm.Matcher({"names": e["own"]["names"], "below": e["sub"]}), [rx for *_, rx in self.genes] + ([self.drug[2]] if self.drug else [])
        self.gid = {i for _, s, _ in self.genes for i in s}; did = self.dis.ids["own"] | self.dis.ids["sub"]
        # drugs that PubMed-wide relations tie to one of the genes AND to the disease: two-edge paths gene - drug - disease
        g, d = Counter(), Counter()
        for i in self.gid:
            g.update(bg.get(("Gene|" + i, "Chemical"), {}))
        for i in did:
            d.update(bg.get(("Disease|" + i, "Chemical"), {}))
        self.bridge = {c: (g[c], d[c]) for c in g if c in d}

    def key(self):
        return self.t["disease"].lower()


def background(path):
    """(topic entity, type of the other side) -> Counter of the other side's identifiers (number of PubMed papers)."""
    out = defaultdict(Counter)
    for l in openz(path):
        p = l.rstrip("\n").split("\t")
        if len(p) < 4 or p[1] == "compare" or "|" not in p[2] or "|" not in p[3]:
            continue
        n, a, b = int(p[0]), p[2], p[3]
        for x, y in ((a, b), (b, a)):
            ty, i = y.split("|", 1); out[(x, ty)][i] += n
    return out


def analyse_doc(T, doc, ann):
    """Links of every condition, relations among them and the evidence lines shown to the models."""
    title = norm(doc["title"]); names = {}; r = Counter(); dis = defaultdict(int); found = {}; own_ids = set()
    chem = {}
    for k, cid, ms in ann["entities"]:
        cids = set(ids_of(cid)) if k != "V" else set()
        for m in ms:
            for i in cids:
                names.setdefault({"D": "Disease|", "G": "Gene|", "C": "Chemical|"}[k] + i, m)
            if k == "D":
                lv, lab = T.dis.level(m, cids); dis[lv] += 1
                if lv:
                    if lv not in found:
                        found[lv] = (m, lab)
                    if lv >= 2:
                        own_ids |= {"Disease|" + i for i in cids}
                    if norm(m) in title:
                        r[f"dis_title{lv}"] = 1
            elif k == "C":
                for i in cids:
                    chem.setdefault(i, m)
    text = doc["title"] + ". " + doc["abstract"]; low = norm(text)
    r["dis_exact"], r["dis_sub"], r["dis_sup"] = int(dis[3] > 0), int(dis[2] > 0), int(dis[1] > 0)
    if not (dis[3] or dis[2]):                                  # names the annotator missed
        hit = next((n for n in sorted(T.dis.own, key=len, reverse=True) if f" {n} " in f" {low} " or f" {n}s " in f" {low} "), None)
        if hit:
            r["dis_exact"] = 1; found[3] = (hit, None)
    r["dis_level"] = 3 if r["dis_exact"] else 2 if r["dis_sub"] else 1 if r["dis_sup"] else 0
    r["dis_focus"] = round((dis[3] + dis[2]) / max(1, sum(dis.values())), 3); r["dis_forms"] = dis[3] + dis[2]
    gene_ids = Counter(i for k, cid, ms in ann["entities"] if k == "G" for i in ids_of(cid) for _ in ms)
    lines, targets, tnodes = [], [], []
    if 3 in found or 2 in found:
        lv = 3 if 3 in found else 2; m, lab = found[lv]
        lines.append(("disease", f'"{m}" ' + ("is the requested disease" if lv == 3 else f"is a kind of {T.t['disease'].lower()}" + (f" ({lab})" if lab and "identifier" not in lab else "")) + (", named in the title" if r["dis_title3"] or r["dis_title2"] else "")))
    elif 1 in found:
        lines.append(("disease", f'only the broader "{found[1][0]}" is named'))
    else:
        others = Counter(m for k, _, ms in ann["entities"] if k == "D" for m in ms).most_common(2)
        lines.append(("disease", "the requested disease is not named" + (f'; the paper names {", ".join(chr(34) + m + chr(34) for m, _ in others)}' if others else "")))
    for g, s, rx in T.genes:
        ex = any(i in gene_ids for i in s) or bool(rx.search(text)); ti = ex and bool(rx.search(doc["title"]) or any(norm(m) in title for k, c, ms in ann["entities"] if k == "G" and set(ids_of(c)) & s for m in ms))
        targets.append((int(ex), int(ti))); node = {"Gene|" + i for i in s if i in gene_ids}; tnodes.append(node)
        lines.append(("gene", f"{g} is {'annotated in the paper' if ex else 'not found'}" + (", named in the title" if ti else "")))
    vm = {v for k, _, ms in ann["entities"] if k == "V" for m in ms for v in VAR.findall(m)} | set(VAR.findall(text))
    r["var_asked"] = int(bool(T.vars)); r["var_hit"] = int(any(v in vm for v in T.vars)); r["var_any"] = int(any(k == "V" for k, _, _ in ann["entities"]))
    if T.vars:
        lines.append(("gene", f"variant {T.vars[0]} is {'reported' if r['var_hit'] else 'not reported'}"))
    if T.drug:
        n, s, rx = T.drug; ex = bool(set(chem) & s) or bool(rx.search(text)); ti = bool(rx.search(doc["title"]))
        targets.append((int(ex), int(ti))); tnodes.append({"Chemical|" + i for i in s if i in chem})
        lines.append(("treatment", f"{n} is {'annotated in the paper' if ex else 'not found'}" + (", named in the title" if ti else "")))
    r["tar_min"], r["tar_mean"] = min(x for x, _ in targets), round(sum(x for x, _ in targets) / len(targets), 3)
    r["tar_title_min"], r["tar_title_mean"] = min(y for _, y in targets), round(sum(y for _, y in targets) / len(targets), 3)
    r["all_exact"] = int(r["dis_level"] == 3 and r["tar_min"]); r["all_sub"] = int(r["dis_level"] >= 2 and r["tar_min"]); r["all_loose"] = int(r["dis_level"] >= 1 and r["tar_min"])
    r["title_all"] = int(r["tar_title_min"] and (r["dis_title3"] or r["dis_title2"]))
    w = pm.evidence(doc, *T.sent); r["sent_direct"], r["sent_inferred"] = w["direct"], w["inferred"]          # rule of M6 / M7: one sentence
    # relation graph of the paper
    cond = [own_ids] + tnodes; adj = defaultdict(set); shown = []; pairs = set(); treat = 0
    idx = {n: i for i, s in enumerate(cond) for n in s}
    for ty, x, y in ann["relations"]:
        adj[x].add(y); adj[y].add(x); i, j = idx.get(x), idx.get(y)
        if i is not None and j is not None and i != j:
            pairs.add((min(i, j), max(i, j)))
        if ty in ("treat", "prevent") and (x in own_ids or y in own_ids):
            treat += 1
        if (i is not None or j is not None) and x in names and y in names and names[x] != names[y]:
            shown.append(((i is None) + (j is None), 0 if ty in ("treat", "inhibit", "negative_correlate", "positive_correlate") else 1, f"{names[x]} {VERB.get(ty, ty)} {names[y]}"))
    m = len(cond); r["rel_pairs"] = round(len(pairs) / (m * (m - 1) / 2), 3); r["rel_treat"] = min(treat, 5); r["rel_n"] = min(len(ann["relations"]), 30)
    r["rel_dis_tar"] = int(any(i == 0 for i, _ in pairs))
    comp = set(cond[0]); todo = list(comp)                      # do relation paths of the paper join all conditions?
    while todo:
        for z in adj[todo.pop()] - comp:
            comp.add(z); todo.append(z)
    r["rel_connected"] = int(all(s & comp for s in cond) and bool(cond[0])); r["rel_conn_frac"] = round(sum(bool(s & comp) for s in cond[1:]) / max(1, m - 1), 3) if cond[0] else 0
    # two-edge paths through PubMed-wide relations: a drug of the paper that is tied to the gene and to the disease
    br = sorted(((min(T.bridge[i]), i) for i in chem if i in T.bridge), reverse=True)
    r["bridge"] = round(math.log1p(br[0][0]), 3) if br else 0; r["bridge_n"] = min(len(br), 5); r["n_drugs"] = min(len(chem), 8)
    seen = set()
    rels = [s for _, _, s in sorted(shown) if not (s.lower() in seen or seen.add(s.lower()))][:5]
    if rels:
        lines.append(("relations", "; ".join(rels)))
    if br:
        lines.append(("background", "; ".join(f"{chem[i]} is linked to {T.genes[0][0] if len(T.genes) == 1 else 'the genes'} in {T.bridge[i][0]} and to the disease in {T.bridge[i][1]} PubMed papers" for _, i in br[:2])))
    return dict(r), lines


# ---------------- graph search ----------------
def build_graph(D, ann, vocab, links):
    """Undirected graph of papers, concepts and disease classes; edge weights as in the text of the article."""
    import numpy as np
    from scipy.sparse import coo_matrix
    node, I, J, W = {}, [], [], []

    def nid(x):
        return node.setdefault(x, len(node))
    for d in D:
        nid("P|" + d["id"])
    pre = {"D": "Disease|", "G": "Gene|", "C": "Chemical|"}; relw = Counter(); df = Counter(); tf = {}
    for d in D:
        c = Counter()
        for k, cid, ms in ann[d["id"]]["entities"]:
            if k in pre:
                for i in ids_of(cid):
                    c[pre[k] + i] += max(1, len(ms))
        tf[d["id"]] = c; df.update(c.keys())
        for ty, x, y in ann[d["id"]]["relations"]:
            relw[(min(x, y), max(x, y))] += 1
    for d in D:
        for e, n in tf[d["id"]].items():
            I.append(nid("P|" + d["id"])); J.append(nid(e)); W.append((1 + math.log(n)) * math.log(1 + len(D) / df[e]))
    for (x, y), n in relw.items():
        if x in node and y in node and x != y:
            I.append(node[x]); J.append(node[y]); W.append(1 + math.log(n))
    isa = 0
    for d, l in links["disease"].items():
        own = ["Disease|" + i for i in l["own"] if "Disease|" + i in node]
        for i in l["sub"]:
            for o in own:
                if "Disease|" + i in node:
                    I.append(node["Disease|" + i]); J.append(node[o]); W.append(3.0); isa += 1
    n = len(node); A = coo_matrix((np.array(W + W), (np.array(I + J), np.array(J + I))), shape=(n, n)).tocsr()
    s = np.asarray(A.sum(0)).ravel(); s[s == 0] = 1
    from scipy.sparse import diags
    return node, A @ diags(1 / s), {"nodes": n, "edges": len(I), "relation_edges": len(relw), "isa_edges": isa}


def ppr(M, seeds, damping=.5, it=30):
    import numpy as np
    e = np.zeros(M.shape[0])
    for i, w in seeds.items():
        e[i] = w
    e /= e.sum(); p = e.copy()
    for _ in range(it):
        p = (1 - damping) * e + damping * (M @ p)
    return p


def graph_scores(T, node, M, papers):
    """Additive PPR (one walk from all conditions) and conjunctive PPR (one walk per condition; sum of logs, so that a paper far
    from any single condition is penalised)."""
    import numpy as np
    conds = [{**{"Disease|" + i: 1.0 for i in T.dis.ids["own"]}, **{"Disease|" + i: .5 for i in T.dis.ids["sub"]}}] + [{"Gene|" + i: 1.0 for i in s} for _, s, _ in T.genes]
    if T.drug:
        conds.append({"Chemical|" + i: 1.0 for i in T.drug[1]})
    P = []
    for c in conds:
        s = {node[k]: w for k, w in c.items() if k in node}
        P.append(ppr(M, s)[:papers] if s else np.zeros(papers))
    add = sum(p / max(p.sum(), 1e-12) for p in P); con = sum(np.log(p / max(p.sum(), 1e-12) + 1e-7) for p in P)
    return add, con


def rrf(lists, k=60):
    f = defaultdict(float)
    for l in lists:
        for r, i in enumerate(l, 1):
            f[i] += 1 / (k + r)
    return [i for i, _ in sorted(f.items(), key=lambda x: (-x[1], x[0]))]


def cmd_prepare(a):
    import numpy as np
    from rank_bm25 import BM25Okapi
    from judge_external import toks
    from neural import PREFIX
    from neural_torch import TorchNeural
    t0 = time.time(); vocab = json.loads(VOCAB.read_text(encoding="utf-8")); topics = json.loads((a.run / "topics.json").read_text()); qrels = json.loads((a.run / "qrels.json").read_text()); links = json.loads((a.run / "links.json").read_text())
    ids = {d for v in qrels.values() for d in v}; D = [d for d in jl(a.run / "pubmed.jsonl.gz") if d["id"] in ids]; ann = {r["id"]: r for r in jl(a.run / "annotations.jsonl.gz")}
    old = []
    if a.dev:                                                    # frozen run: development pairs and their scores are taken over unchanged
        import shutil
        old = jl(a.dev / "pairs.jsonl.gz")
        for f in [*a.dev.glob("rerank.*.json"), *a.dev.glob("chain_*.*.json")]:
            shutil.copy(f, a.run / f.name.replace(".json", "d.json"))
        topics = {q: t for q, t in topics.items() if t["year"] == 2020}
    bg = background(a.run / "background.tsv.gz"); texts = [d["title"] + ". " + d["abstract"] for d in D]
    node, M, info = build_graph(D, ann, vocab, links); print("GRAPH", info, f"({time.time() - t0:.0f}s)", flush=True)
    bm = BM25Okapi([toks(t) for t in texts]); nn = TorchNeural(32, profile=a.profile, fp16=a.profile == "strong"); qids = sorted(topics)
    V = nn.compute(nn.dense, texts); Q = nn.compute(nn.dense, [PREFIX + question(topics[q]) for q in qids]); print(f"GRAPH dense done ({time.time() - t0:.0f}s)", flush=True)
    rows, runs, rec = [], [], defaultdict(list)
    for n, q in enumerate(qids):
        T = Topic(q, topics[q], vocab, links, bg); s1 = bm.get_scores(toks(question(topics[q]))); s2 = V @ Q[n]; add, con = graph_scores(T, node, M, len(D))
        top = {s: [int(i) for i in np.argsort(-x, kind="stable")[:200]] for s, x in (("BM25", s1), ("dense", s2), ("PPR", add), ("CPPR", con))}
        text = rrf([top["BM25"][:100], top["dense"][:100]])[:100]; graph = rrf([top["BM25"][:100], top["dense"][:100], top["CPPR"][:100]])[:100]
        pos = {i for i, d in enumerate(D) if qrels[q].get(d["id"], 0) >= 1}
        for s, l in [*top.items(), ("text", text), ("graph", graph)]:
            runs.append({"qid": q, "system": s, "ids": [D[i]["id"] for i in l[:100]]})
            if pos:
                rec[s].append(len(pos & set(l[:100])) / min(100, len(pos)))
        cand = sorted(set(text) | set(graph)); sc = nn.compute(nn.cross, [(question(topics[q]), texts[i]) for i in cand])
        for k, i in enumerate(cand):
            r, lines = analyse_doc(T, D[i], ann[D[i]["id"]])
            rows.append({"qid": q, "id": D[i]["id"], "grade": qrels[q].get(D[i]["id"]), "text": int(i in set(text)), "graph": int(i in set(graph)), "bm25": round(float(s1[i]), 4), "dense": round(float(s2[i]), 5),
                         "cross": round(float(np.ravel(sc[k])[0]), 5), "ppr": round(math.log(float(add[i]) + 1e-7), 4), "cppr": round(float(con[i]), 4), "f": r, "ev": lines})
        if n % 20 == 0:
            print(f"  topic {n + 1}/{len(qids)} ({time.time() - t0:.0f}s)", flush=True)
    fresh = len(rows); rows = old + rows; save_jl(a.run / "pairs.jsonl.gz", rows); save_jl(a.run / "first_stage.jsonl.gz", runs); cid = {r["id"] for r in rows}
    save_jl(a.run / "documents.jsonl.gz", (d for d in D if d["id"] in cid))
    pm.dump(a.run / "prepare.json", {"graph": info, "pairs": len(rows), "new_pairs": fresh, "models": nn.info, "recall100": {k: round(sum(v) / len(v), 4) for k, v in rec.items()}, "seconds": round(time.time() - t0)})
    print(f"GRAPH prepared {fresh} pairs | capped recall@100 { {k: round(sum(v) / len(v), 4) for k, v in rec.items()} } ({time.time() - t0:.0f}s)", flush=True)
    ex = next(r for r in rows if r["f"].get("dis_sub") and not r["f"].get("dis_exact") and any(k == "relations" for k, _ in r["ev"])); print("GRAPH example", ex["qid"], ex["id"], evidence_text(ex["ev"]).replace("\n", " / "))


def evidence_text(lines, drop=None):
    return "\n".join(f"- {k}: {s}" for i, (k, s) in enumerate(lines) if i != drop)


# ---------------- LLM stages ----------------
def shard(rows, a, stem):
    """Split by row for the two GPUs; a run without --shards does everything. Pairs scored by the development run are left out."""
    done = {k for f in a.run.glob(f"{stem}.*d.json") for k in json.loads(f.read_text())["scores"]} if hasattr(a, "run") and a.run else set()
    rows = [r for r in rows if f"{r['qid']}|{r['id']}" not in done]
    return [r for i, r in enumerate(rows) if i % a.shards == a.shard]


def load_lm(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    try:
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    return tok, m.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def slots(tok, model, seqs, places, yes, no, batch):
    """log P(yes) - log P(no) at the given positions (counted from the end) of every token sequence."""
    import torch
    dev = next(model.parameters()).device; out = [None] * len(seqs); order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); t0 = time.time(); pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def score(ix):
        L = max(len(seqs[i]) for i in ix)
        x = torch.tensor([[pad] * (L - len(seqs[i])) + seqs[i] for i in ix], device=dev); m = torch.tensor([[0] * (L - len(seqs[i])) + [1] * len(seqs[i]) for i in ix], device=dev)
        with torch.inference_mode():
            h = model.model(input_ids=x, attention_mask=m, use_cache=False).last_hidden_state
            for r, i in enumerate(ix):
                lp = torch.log_softmax(model.lm_head(h[r, [L - p for p in places[i]]]).float(), -1); v = (torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)).tolist()
                if any(z != z for z in v):
                    raise RuntimeError("NaN score")
                out[i] = [round(z, 4) for z in v]

    def safe(ix):
        try:
            return score(ix)
        except torch.OutOfMemoryError:
            if len(ix) == 1:
                raise
        torch.cuda.empty_cache(); print(f"  out of memory with {len(ix)} sequences: halved", flush=True); h = len(ix) // 2; safe(ix[:h]); safe(ix[h:])
    for k in range(0, len(order), batch):
        ix = order[k:k + batch]; safe(ix)
        if k // batch % 100 == 0:
            print(f"  {k + len(ix)}/{len(order)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def firsts(tok, words):
    return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})


def cut(tok, text, n):
    t = tok.encode(text, add_special_tokens=False)
    return text if len(t) <= n else tok.decode(t[:n])


def cmd_rerank(a):
    rows = shard(jl(a.run / "pairs.jsonl.gz"), a, "rerank"); docs = {d["id"]: d for d in jl(a.run / "documents.jsonl.gz")}; topics = json.loads((a.run / "topics.json").read_text()); tok, model = load_lm(a.model)
    pre = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suf = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ins = "Given a clinical question about a disease, a gene and a treatment, retrieve research papers that address all of its conditions"
    seqs = [tok.encode(pre + f"<Instruct>: {ins}\n<Query>: {question(topics[r['qid']])}\n<Document>: " + cut(tok, docs[r["id"]]["title"] + ". " + docs[r["id"]]["abstract"], a.max_doc) + suf, add_special_tokens=False) for r in rows]
    s = slots(tok, model, seqs, [[1]] * len(seqs), firsts(tok, ["yes"]), firsts(tok, ["no"]), a.batch)
    pm.dump(a.run / f"rerank.{a.shard}.json", {"model": a.model, "scores": {f"{r['qid']}|{r['id']}": v[0] for r, v in zip(rows, s)}}); print(f"RERANK {a.model} shard {a.shard}: {len(rows)} pairs")


def conditions(t):
    c = [f"The paper studies {t['disease'].lower()} or a more specific form of it.", f"The paper reports results on {t['gene']}, not just a mention of it."]
    c.append(f"The paper evaluates {t['treatment']} as a treatment, alone or in combination." if t.get("treatment") else "The paper gives information that helps to choose a treatment, prevent the disease or estimate its prognosis.")
    return c


def chain_prompt(t, doc, ev, abstract):
    g = f"\nFacts about this paper from a knowledge graph (extracted automatically, may be incomplete):\n{ev}\n" if ev else ""
    return (f"Title: {doc['title']}\n\nAbstract: {abstract or '(no abstract)'}\n{g}\nCheck each statement against the paper:\n" + "\n".join(f"{i}. {c}" for i, c in enumerate(conditions(t), 1)) +
            "\n\nAnswer every statement with Yes or No, one per line, in the form \"1: Yes\".")


def chain_seq(tok, system, prompt, k):
    """Prompt + '1: Yes / 2: Yes / 3: Yes'; the score of slot i is read where its answer starts, given 'Yes' for the earlier ones,
    so that the sum of the log-probabilities is the log-probability that all conditions hold."""
    msg = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    try:
        s = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(s, add_special_tokens=False); pos = []; yes = tok.encode(" Yes", add_special_tokens=False)
    for i in range(1, k + 1):
        ids += tok.encode(("\n" if i > 1 else "") + f"{i}:", add_special_tokens=False); pos.append(len(ids))
        if i < k:
            ids += yes
    return ids, [len(ids) - p + 1 for p in pos]


SYSTEM = "You check whether a research paper satisfies the conditions of a literature search in precision medicine. Be strict: a condition holds only if the paper itself supports it."


SECONDARY = [("LTR text+graph", "LTR text"), ("CPPR*", "PPR*"), ("graph rule", "cross-encoder"), ("graph rule", "M7 rule"), ("chain", "Qwen3-Reranker"), ("chain+graph", "chain"), ("chain+graph", "chain+rewired"),
             ("CE graph", "CE text"), ("LTR text+graph", "CE text"), ("LTR text+graph", "Qwen3-Reranker")]


def cmd_probe(a):
    """Does the verifier use the fact on a condition for that condition? Facts on the conditions only; one of them is denied at a time."""
    topics = json.loads((a.run / "topics.json").read_text()); year = 2020 if any(t["year"] == 2020 for t in topics.values()) else 2019
    docs = {d["id"]: d for d in jl(a.run / "documents.jsonl.gz")}; S = merged(a.run, "chain_graph"); by = defaultdict(list); kinds = ("disease", "gene", "treatment")
    for r in jl(a.run / "pairs.jsonl.gz"):
        t = topics[r["qid"]]
        if t["year"] == year and r["f"].get("all_sub") and f"{r['qid']}|{r['id']}" in S:
            by[r["qid"]].append((-sum(map(logsig, S[f"{r['qid']}|{r['id']}"])), int(r["id"]), r))
    rows = [x[2] for q in sorted(by) for x in sorted(by[q], key=lambda x: x[:2])[:a.top]]; tok, model = load_lm(a.model); seqs, places, what = [], [], []
    for r in rows:
        t, d = topics[r["qid"]], docs[r["id"]]; ev = [(k, x) for k, x in r["ev"] if k in kinds]; deny = {"disease": "the requested disease is not named", "gene": f"{t['gene']} is not found", "treatment": f"{t.get('treatment')} is not found"}
        for k in (None, *[k for k in kinds if any(k == z for z, _ in ev)]):
            e = [x for x in ev if x[0] != k] + ([(k, deny[k])] if k else []); e.sort(key=lambda x: kinds.index(x[0]))
            q, p = chain_seq(tok, SYSTEM, chain_prompt(t, d, evidence_text(e), cut(tok, d["abstract"], a.max_doc)), len(conditions(t))); seqs.append(q); places.append(p); what.append(k)
    s = slots(tok, model, seqs, places, firsts(tok, [" Yes", "Yes"]), firsts(tok, [" No", "No"]), a.batch); out = {k: {"own": [], "others": [], "most": 0} for k in kinds}
    for v, k in zip(s, what):
        if k is None:
            base = v; continue
        i = kinds.index(k); d = [x - y for x, y in zip(v, base)]; o = [x for j, x in enumerate(d) if j != i]; out[k]["own"].append(d[i]); out[k]["others"].append(sum(o) / len(o)); out[k]["most"] += d[i] <= min(d)
    rep = {k: {"n": len(v["own"]), "own": round(sum(v["own"]) / len(v["own"]), 3), "others": round(sum(v["others"]) / len(v["others"]), 3), "own_drops_most": round(v["most"] / len(v["own"]), 3)} for k, v in out.items() if v["own"]}
    pm.dump(a.run / "probe.json", {"pairs": len(rows), "topics": len(by), "report": rep}); print("PROBE", len(rows), "pairs |", rep)


def cmd_chain(a):
    allrows = jl(a.run / "pairs.jsonl.gz"); docs = {d["id"]: d for d in jl(a.run / "documents.jsonl.gz")}; topics = json.loads((a.run / "topics.json").read_text())
    ev = {(r["qid"], r["id"]): r["ev"] for r in allrows}; by = defaultdict(list)
    for r in allrows:
        by[r["qid"]].append(r["id"])
    other = {}
    for q, ids in by.items():                                    # control: the facts of another candidate of the same topic
        p = ids[:]; random.Random(q).shuffle(p); other.update({(q, x): p[(i + 1) % len(p)] for i, x in enumerate(p)})
    rows = shard(allrows, a, f"chain_{a.variant}"); tok, model = load_lm(a.model); seqs, places = [], []
    for r in rows:
        t, d = topics[r["qid"]], docs[r["id"]]
        e = {"none": "", "graph": evidence_text(ev[(r["qid"], r["id"])]), "rewired": evidence_text(ev[(r["qid"], other[(r["qid"], r["id"])])])}[a.variant]
        s, p = chain_seq(tok, SYSTEM, chain_prompt(t, d, e, cut(tok, d["abstract"], a.max_doc)), len(conditions(t))); seqs.append(s); places.append(p)
    if a.shard == 0:
        print("CHAIN prompt example:", tok.decode(seqs[0])[-1200:].replace("\n", " / "), flush=True)
    s = slots(tok, model, seqs, places, firsts(tok, [" Yes", "Yes"]), firsts(tok, [" No", "No"]), a.batch)
    pm.dump(a.run / f"chain_{a.variant}.{a.shard}.json", {"model": a.model, "scores": {f"{r['qid']}|{r['id']}": v for r, v in zip(rows, s)}}); print(f"CHAIN {a.variant} {a.model} shard {a.shard}: {len(rows)} pairs")


# ---------------- fine-tuned cross-encoder ----------------
def folds(topics, k=5):
    """Disease-disjoint folds of the development topics, balanced by size."""
    g = defaultdict(list)
    for q, t in topics.items():
        if t["year"] < 2020:
            g[t["disease"].lower()].append(q)
    F = [[] for _ in range(k)]
    for d in sorted(g, key=lambda d: (-len(g[d]), d)):
        min(F, key=len).extend(g[d])
    return {q: i for i, f in enumerate(F) for q in f}


def short_evidence(lines):
    return " ; ".join(f"{k} : {s}" for k, s in lines)[:420]


def counterfactuals(pos, Ts, D, ann, qrels, qs, rng, rate):
    """Training pairs in which exactly one condition of a relevant paper is changed with the help of the graph: a treatment condition is
    added that the paper meets (same grade) or does not meet (grade 0), or the paper is paired with a topic whose disease or gene it
    does not contain (grade 0). They teach the cross-encoder that every condition counts; no topic of the held-out fold is used."""
    chems = {}; allc = Counter()
    for _, d, _, _ in pos:
        c = Counter()
        for k, _, ms in ann[d]["entities"]:
            if k == "C":
                c.update(m for m in ms if len(m) > 4 and re.fullmatch(r"[A-Za-z][A-Za-z-]+(?:ib|ab|in|ide|ine|one|el|us|cel|ate|mus|bicin)", m))
        chems[d] = [m for m, _ in c.most_common(3)]; allc.update(set(m.lower() for m in chems[d]))
    pool = [m for m, n in allc.items() if n >= 3]; out = []
    for q, d, g, _ in pos:
        if rng.random() >= rate:
            continue
        u = rng.random(); txt = (D[d]["title"] + " " + D[d]["abstract"]).lower()
        if u < .35 and chems[d]:
            out.append((q, d, g, (rng.choice(chems[d]), True)))
        elif u < .7 and pool:
            m = rng.choice(pool)
            if m not in txt:
                out.append((q, d, 0.0, (m, False)))
        else:
            z = rng.choice(qs)
            if z != q and d not in qrels[z]:
                r = analyse_doc(Ts[z], D[d], ann[d])[0]
                if r["dis_level"] == 0 or r["tar_min"] == 0:
                    out.append((z, d, 0.0, None))
    return out


def cmd_ce(a):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    topics = json.loads((a.run / "topics.json").read_text()); qrels = json.loads((a.run / "qrels.json").read_text()); links = json.loads((a.run / "links.json").read_text()); vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    cand = jl(a.run / "pairs.jsonl.gz"); fold = folds(topics); dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = {d["id"]: d for d in jl(a.run / "pubmed.jsonl.gz")}; ann = {r["id"]: r for r in jl(a.run / "annotations.jsonl.gz")}; bg = background(a.run / "background.tsv.gz")
    Ts = {q: Topic(q, t, vocab, links, bg) for q, t in topics.items()}; tok = AutoTokenizer.from_pretrained(a.model); evc = {(r["qid"], r["id"]): r["ev"] for r in cand}

    def pair(q, d, drug=None):
        t = {**topics[q], "treatment": drug[0]} if drug else topics[q]; e = evc.get((q, d))
        if a.variant == "graph" and e is None:
            e = evc[(q, d)] = analyse_doc(Ts[q], D[d], ann[d])[1]
        if a.variant == "graph" and drug:
            e = [x for x in e if x[0] in ("disease", "gene")] + [("treatment", f"{drug[0]} is {'annotated in the paper' if drug[1] else 'not found'}")] + [x for x in e if x[0] not in ("disease", "gene")]
        return question(t), (short_evidence(e) + " [SEP] " if a.variant == "graph" else "") + D[d]["title"] + ". " + D[d]["abstract"]

    def enc(b):
        return tok([x for x, _ in b], [y for _, y in b], truncation="only_second", max_length=a.max_len, padding=True, return_tensors="pt").to(dev)
    for f in map(int, a.folds.split(",")):
        sd = 100 + f + (1000 if a.variant == "text2" else 0); rng = random.Random(sd); torch.manual_seed(sd); train = []; t0 = time.time()
        for q, v in qrels.items():
            if q in fold and fold[q] != f:
                pos = [(q, d, g / 2) for d, g in v.items() if g > 0]; neg = [(q, d, 0.0) for d, g in v.items() if g == 0]; rng.shuffle(neg)
                train += [(*x, None) for x in pos + neg[:max(60, a.neg * len(pos))]]
        if a.cf:
            train += counterfactuals([x for x in train if x[2] > 0], Ts, D, ann, qrels, [q for q in fold if fold[q] != f], rng, a.cf)
        rng.shuffle(train); model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1, ignore_mismatched_sizes=True).to(dev); model.train()
        steps = math.ceil(len(train) / a.batch) * a.epochs; opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01); sch = get_linear_schedule_with_warmup(opt, steps // 10, steps); sc = torch.amp.GradScaler("cuda", enabled=dev == "cuda"); n = 0
        for ep in range(a.epochs):
            rng.shuffle(train)
            for k in range(0, len(train), a.batch):
                b = train[k:k + a.batch]
                with torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16, enabled=dev == "cuda"):
                    y = model(**enc([pair(q, d, dr) for q, d, _, dr in b])).logits[:, 0]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(y.float(), torch.tensor([x[2] for x in b], device=dev)); opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); sc.step(opt); sc.update(); sch.step(); n += 1
                if n % 200 == 0:
                    print(f"  ce {a.variant} fold {f} step {n}/{steps} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if a.apply:                                              # another collection: --folds 99 trains on all topics of 2017-2019
            T2 = {d["id"]: d["title"] + ". " + d["abstract"] for d in jl(a.docs)}; todo = sorted(jl(a.apply), key=lambda r: len(T2[r["id"]])); model.eval(); out = {}
            with torch.inference_mode():
                for k in range(0, len(todo), 64):
                    b = todo[k:k + 64]
                    with torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16, enabled=dev == "cuda"):
                        y = model(**enc([(r["question"], T2[r["id"]]) for r in b])).logits[:, 0].float().tolist()
                    out.update({f"{r['qid']}|{r['id']}": round(v, 4) for r, v in zip(b, y)})
            pm.dump(a.to, {"model": a.model, "train_pairs": len(train), "seed": sd, "epochs": a.epochs, "scores": out}); print(f"CE {a.variant} trained on {len({x[0] for x in train})} topics, {len(train)} pairs; {len(out)} pairs of the other collection scored ({time.time() - t0:.0f}s)", flush=True); del model, opt; continue
        model.eval(); todo = [r for r in cand if fold.get(r["qid"], f) == f]; out = {}      # own fold; 2020 topics are scored by all five models
        todo.sort(key=lambda r: len(D[r["id"]]["abstract"]))
        with torch.inference_mode():
            for k in range(0, len(todo), 64):
                b = todo[k:k + 64]
                with torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16, enabled=dev == "cuda"):
                    y = model(**enc([pair(r["qid"], r["id"]) for r in b])).logits[:, 0].float().tolist()
                out.update({f"{r['qid']}|{r['id']}": round(v, 4) for r, v in zip(b, y)})
        pm.dump(a.run / f"ce_{a.variant}.{f}.json", {"model": a.model, "train_pairs": len(train), "epochs": a.epochs, "scores": out}); print(f"CE {a.variant} fold {f}: {len(train)} training pairs, {len(out)} scored ({time.time() - t0:.0f}s)", flush=True)
        del model, opt


# ---------------- fusion, graph network and evaluation ----------------
TEXT_F = ["bm25", "dense", "cross", "rr", "ce_text", "cn0", "cn1", "cn2", "cn_sum", "cn_min"]
# The text system gets as many fine-tuned models and LLM passes as the graph system: a second cross-encoder (other seed) and the LLM pass
# with the facts of another paper. A gain of the graph system over it cannot come from averaging more models.
MATCH_F = ["ce_text2", "cr0", "cr1", "cr2", "cr_sum", "cr_min"]
GRAPH_F = ["ppr", "cppr", "ce_graph", "cg0", "cg1", "cg2", "cg_sum", "cg_min", "dis_level", "dis_exact", "dis_sub", "dis_sup", "dis_focus", "dis_forms", "dis_title3", "dis_title2", "tar_min", "tar_mean",
           "tar_title_min", "tar_title_mean", "var_asked", "var_hit", "var_any", "all_exact", "all_sub", "all_loose", "title_all", "sent_direct", "sent_inferred", "rel_pairs", "rel_treat", "rel_n", "rel_dis_tar", "rel_connected", "rel_conn_frac", "bridge", "bridge_n", "n_drugs"]
SCORES = {"ce_text2", "cr0", "cr1", "cr2", "cr_sum", "cr_min", "bm25", "dense", "cross", "rr", "ce_text", "ce_graph", "ppr", "cppr", "cn0", "cn1", "cn2", "cn_sum", "cn_min", "cg0", "cg1", "cg2", "cg_sum", "cg_min"}


def merged(run, stem):
    out = defaultdict(list)
    for p in sorted(run.glob(f"{stem}.*.json")):
        for k, v in json.loads(p.read_text())["scores"].items():
            out[k].append(v)
    return {k: v[0] if len(v) == 1 else (sum(v) / len(v) if not isinstance(v[0], list) else v[0]) for k, v in out.items()}


def logsig(x):
    return -math.log1p(math.exp(-x)) if x > -30 else x


def load_features(run):
    rows = jl(run / "pairs.jsonl.gz"); S = {s: merged(run, s) for s in ("rerank", "chain_none", "chain_graph", "chain_rewired", "ce_text", "ce_text2", "ce_graph")}; F = defaultdict(list)
    for r in rows:
        k = f"{r['qid']}|{r['id']}"; x = {**{c: r[c] for c in ("bm25", "dense", "cross", "ppr", "cppr")}, **r["f"], "rr": S["rerank"].get(k), "ce_text": S["ce_text"].get(k), "ce_text2": S["ce_text2"].get(k), "ce_graph": S["ce_graph"].get(k)}
        for p, s in (("cn", "chain_none"), ("cg", "chain_graph"), ("cr", "chain_rewired")):
            v = S[s].get(k)
            if v:
                x |= {f"{p}{i}": z for i, z in enumerate(v)} | {f"{p}_sum": sum(map(logsig, v)), f"{p}_min": min(v)}
        F[r["qid"]].append({"id": r["id"], "grade": r["grade"], "text": r["text"], "graph": r["graph"], "x": x})
    for q, R in F.items():                                       # scores are standardised within the topic
        for c in SCORES:
            v = [r["x"].get(c) for r in R]
            if all(z is not None for z in v):
                m = sum(v) / len(v); s = (sum((z - m) ** 2 for z in v) / len(v)) ** .5 or 1
                for r in R:
                    r["x"]["z_" + c] = (r["x"][c] - m) / s
    return F


def matrix(R, feats):
    return [[float(r["x"].get(("z_" if c in SCORES else "") + c) or 0) for c in feats] for r in R]


def ltr(F, train, apply, feats, sel, seeds=5):
    """LambdaMART; candidates of the system only (sel = text or graph list)."""
    import lightgbm as lgb
    import numpy as np
    X, y, g = [], [], []
    for q in train:
        R = [r for r in F[q] if r[sel]]; X += matrix(R, feats); y += [r["grade"] or 0 for r in R]; g.append(len(R))
    X, out, imp = np.array(X), defaultdict(float), np.zeros(len(feats))
    for s in range(seeds):
        p = {"objective": "lambdarank", "num_leaves": 7, "learning_rate": .05, "min_data_in_leaf": 60, "feature_fraction": .6, "bagging_fraction": .8, "bagging_freq": 1, "lambda_l2": 5, "lambdarank_truncation_level": 20,
             "label_gain": [0, 1, 2], "verbosity": -1, "seed": s, "num_threads": 4, "deterministic": True, "force_row_wise": True}
        m = lgb.train(p, lgb.Dataset(X, y, group=g), 200); imp += m.feature_importance("gain")
        for q in apply:
            R = [r for r in F[q] if r[sel]]
            for r, v in zip(R, m.predict(np.array(matrix(R, feats)))):
                out[(q, r["id"])] += v / seeds
    return out, imp


def linear(F, train, apply, feats, sel, l2=1.0):
    """Listwise (ListNet) linear fusion; no tree structure to overfit with ~100 topics."""
    import numpy as np
    from scipy.optimize import minimize
    D = []
    allx = np.array([v for q in train for v in matrix([r for r in F[q] if r[sel]], feats)]); mu, sd = allx.mean(0), allx.std(0) + 1e-6
    for q in train:
        R = [r for r in F[q] if r[sel]]; g = np.array([r["grade"] or 0 for r in R], float)
        if g.sum():
            D.append(((np.array(matrix(R, feats)) - mu) / sd, g / g.sum()))

    def f(w):
        L, G = l2 * w @ w / len(D), 2 * l2 * w / len(D)
        for X, p in D:
            s = X @ w; s -= s.max(); e = np.exp(s); e /= e.sum(); L -= p @ np.log(e + 1e-12) / len(D); G -= X.T @ (p - e) / len(D)
        return L, G
    w = minimize(f, np.zeros(len(feats)), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
    return {(q, r["id"]): float(v) for q in apply for R in [[r for r in F[q] if r[sel]]] for r, v in zip(R, ((np.array(matrix(R, feats)) - mu) / sd) @ w)}, w


def gnn(F, G, train, apply, feats, sel, seeds=3, epochs=30, dim=32):
    """Relational graph network over the papers and concepts of one topic: papers that share concepts exchange information."""
    import numpy as np
    import torch
    allx = np.array([v for q in train for v in matrix([r for r in F[q] if r[sel]], feats)]); mu, sd = allx.mean(0), allx.std(0) + 1e-6; dev = "cuda" if torch.cuda.is_available() else "cpu"; B = {}
    for q in {*train, *apply}:
        R = [r for r in F[q] if r[sel]]; g = G[q]; pos = {r["id"]: i for i, r in enumerate(R)}; E = [(pos[d], e) for d, e in g["pe"] if d in pos]
        B[q] = (torch.tensor((np.array(matrix(R, feats)) - mu) / sd, dtype=torch.float32, device=dev), torch.tensor(g["x"], dtype=torch.float32, device=dev), torch.tensor(E or [(0, 0)], device=dev).T, torch.tensor(g["ee"] or [(0, 0)], device=dev).T,
                torch.tensor([float(r["grade"] or 0) for r in R], device=dev), R)

    class Net(torch.nn.Module):
        def __init__(s, nf, ne):
            super().__init__(); L = torch.nn.Linear; s.p, s.e = L(nf, dim), L(ne, dim); s.pe, s.ee, s.ep = L(dim, dim), L(dim, dim), L(dim, dim); s.out = L(2 * dim, 1); s.skip = L(nf, 1); s.drop = torch.nn.Dropout(.3)

        def forward(s, x, z, pe, ee):
            h, u = torch.relu(s.p(x)), torch.relu(s.e(z))

            def agg(src, i, j, n):
                o = torch.zeros(n, dim, device=x.device).index_add_(0, j, src[i]); c = torch.zeros(n, device=x.device).index_add_(0, j, torch.ones(len(i), device=x.device)); return o / c.clamp(min=1)[:, None]
            u = torch.relu(u + s.pe(agg(h, pe[0], pe[1], len(u))) + s.ee(agg(u, torch.cat([ee[0], ee[1]]), torch.cat([ee[1], ee[0]]), len(u)))); m = torch.relu(s.ep(agg(u, pe[1], pe[0], len(h))))
            return (s.out(s.drop(torch.cat([h, m], 1))) + s.skip(x))[:, 0]
    out = defaultdict(float); tr = [q for q in train if B[q][4].sum() > 0]
    for sd_ in range(seeds):
        torch.manual_seed(sd_); rng = random.Random(sd_); net = Net(len(feats), len(next(iter(G.values()))["x"][0])).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=.05)
        for _ in range(epochs):
            net.train(); rng.shuffle(tr)
            for q in tr:
                x, z, pe, ee, g, _ = B[q]; loss = -(g / g.sum() * torch.log_softmax(net(x, z, pe, ee), 0)).sum(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            for q in apply:
                x, z, pe, ee, _, R = B[q]
                for r, v in zip(R, net(x, z, pe, ee).tolist()):
                    out[(q, r["id"])] += v / seeds
    return out


def topic_graphs(run, F, cap=300):
    """Concept nodes that at least two candidates share, with their links to the conditions."""
    topics = json.loads((run / "topics.json").read_text()); links = json.loads((run / "links.json").read_text()); vocab = json.loads(VOCAB.read_text(encoding="utf-8")); bg = background(run / "background.tsv.gz")
    need = {r["id"] for R in F.values() for r in R}; ann = {r["id"]: r for r in jl(run / "annotations.jsonl.gz") if r["id"] in need}; pre = {"D": "Disease|", "G": "Gene|", "C": "Chemical|"}; out = {}
    for q, R in F.items():
        T = Topic(q, topics[q], vocab, links, bg); df, rel = Counter(), Counter(); pe = []
        for r in R:
            es = {pre[k] + i for k, c, _ in ann[r["id"]]["entities"] if k in pre for i in ids_of(c)}; df.update(es); pe += [(r["id"], e) for e in es]; rel.update((x, y) for _, x, y in ann[r["id"]]["relations"])
        keep = {e: i for i, (e, n) in enumerate(df.most_common(cap)) if n >= 2} or {next(iter(df), "none"): 0}; did = {"Disease|" + i for i in T.dis.ids["own"]}; sid = {"Disease|" + i for i in T.dis.ids["sub"]}; gid = {"Gene|" + i for i in T.gid}; cid = {"Chemical|" + i for i in (T.drug[1] if T.drug else ())}
        x = [[float(e in did), float(e in sid), float(e in gid), float(e in cid), float(e.startswith("Disease")), float(e.startswith("Gene")), float(e.startswith("Chemical")), math.log1p(df[e]) / 5,
              math.log1p(min(T.bridge.get(e.split("|", 1)[-1], (0, 0)))) / 5 if e.startswith("Chemical") else 0.0] for e in keep]
        out[q] = {"x": x, "pe": [(d, keep[e]) for d, e in pe if e in keep], "ee": [(keep[a], keep[b]) for a, b in rel if a in keep and b in keep and a != b]}
    return out


def cmd_fuse(a):
    topics = json.loads((a.run / "topics.json").read_text()); qrels = json.loads((a.run / "qrels.json").read_text()); F = load_features(a.run); fold = folds(topics); G = topic_graphs(a.run, F) if a.gnn else {}
    dev_q = [q for q in topics if q in fold]; test_q = [q for q in topics if topics[q]["year"] == 2020]; clus = {q: t["disease"].lower() for q, t in topics.items()}; mean = lambda v: sum(v) / len(v)
    have = set()
    for c in TEXT_F + MATCH_F + GRAPH_F:                         # a score counts only when it covers every candidate
        n = sum(r["x"].get(c) is not None for R in F.values() for r in R); N = sum(map(len, F.values()))
        if n == N or (n and c not in SCORES):
            have.add(c)
        else:
            print(f"FUSE WARNING {c}: {n} of {N} candidates scored; not used")
    tf, mf, gf, runs = [c for c in TEXT_F if c in have], [c for c in MATCH_F if c in have], [c for c in GRAPH_F if c in have], {}

    def single(c, sel, w=1):
        return {(q, r["id"]): w * r["x"][c] for q, R in F.items() for r in R if r[sel] and r["x"].get(c) is not None}
    base = {"bm25": "BM25*", "dense": "dense*", "cross": "cross-encoder", "rr": "Qwen3-Reranker", "ce_text": "CE text", "cn_sum": "chain", "cn_min": "chain(min)"}
    base["ce_text2"] = "CE text (2)"
    for c, n in base.items():
        if c in have:
            runs[n] = single(c, "text")
    for c, n in {"ppr": "PPR*", "cppr": "CPPR*", "ce_graph": "CE graph", "cg_sum": "chain+graph", "cr_sum": "chain+rewired"}.items():
        if c in have:
            runs[n] = single(c, "text")
    runs["M7 rule"] = {(q, r["id"]): r["x"]["cross"] + .5 * r["x"].get("sent_inferred", 0) for q, R in F.items() for r in R if r["text"]}   # weight of run 13 (2017 topics)
    rule = lambda f: {(q, r["id"]): r["x"]["cross"] + .5 * f(r["x"]) for q, R in F.items() for r in R if r["text"]}                   # same weight as M7, not tuned
    runs["paper rule"] = rule(lambda x: x.get("all_sub", 0)); runs["graph rule"] = rule(lambda x: x.get("all_sub", 0) * x.get("rel_connected", 0))
    runs = {n: r for n, r in runs.items() if r}
    G2 = lambda f: [c for c in gf if f(c)]; sc = lambda c: c.startswith("cg") or c == "ce_graph"; lk = lambda c: c not in ("ppr", "cppr", "bridge", "bridge_n", "n_drugs") and not c.startswith("rel") and not sc(c)
    SETS = {"text single": (tf, "text"), "text": (tf + mf, "text"), "text+graph": (tf + gf, "text"), "text+graph,G-cand": (tf + gf, "graph"),
            "text+links": (tf + mf + G2(lk), "text"), "text+search": (tf + mf + G2(lambda c: c in ("ppr", "cppr")), "text"), "text+relations": (tf + mf + G2(lambda c: c.startswith(("rel", "bridge", "n_drugs"))), "text"),
            "text+symbolic": (tf + mf + G2(lambda c: not sc(c)), "text"), "text+grounded": (tf + G2(sc), "text"),
            "graph-links": (tf + G2(lambda c: not lk(c)), "text"), "graph-search": (tf + G2(lambda c: c not in ("ppr", "cppr")), "text"), "graph-relations": (tf + G2(lambda c: not c.startswith(("rel", "bridge", "n_drugs"))), "text"),
            "graph-chain": (tf + G2(lambda c: not c.startswith("cg")), "text"), "graph-ce": (tf + G2(lambda c: c != "ce_graph"), "text")}
    K = sorted(set(fold.values())); imp = None
    for name, (fs, sel) in SETS.items():
        for m, fn in (("LTR", ltr), ("LIN", linear)):
            if m == "LIN" and name not in ("text single", "text", "text+graph", "text+graph,G-cand"):
                continue
            o = {}
            for k in K:
                s, z = fn(F, [q for q in dev_q if fold[q] != k], [q for q in dev_q if fold[q] == k], fs, sel); o.update(s)
                if m == "LTR" and name == "text+graph":
                    imp = z if imp is None else imp + z
            if test_q:
                o.update(fn(F, dev_q, test_q, fs, sel)[0])
            runs[f"{m} {name}"] = o
    if a.gnn:
        for name in ("text", "text+graph"):
            fs, sel = SETS[name]; o = {}
            for k in K:
                o.update(gnn(F, G, [q for q in dev_q if fold[q] != k], [q for q in dev_q if fold[q] == k], fs, sel))
            if test_q:
                o.update(gnn(F, G, dev_q, test_q, fs, sel))
            runs["GNN " + ("text+graph" if name != "text" else "text nodes")] = o          # both use the concept nodes: not a text-only system
    for name in ("text", "text+graph"):                         # mean of standardised scores of the learned models
        ms = [n for n in (f"LTR {name}", f"LIN {name}", f"GNN {name}") if n in runs]; o = defaultdict(float)
        for n in ms:
            g = defaultdict(dict)
            for k, z in runs[n].items():
                g[k[0]][k] = z
            for v in g.values():
                if v:
                    mu = mean(list(v.values())); sd = mean([(z - mu) ** 2 for z in v.values()]) ** .5 or 1
                    for k, s in v.items():
                        o[k] += (s - mu) / sd / len(ms)
        runs[f"ENS {name}"] = o
    rep = {"systems": {}, "contrasts": {}}
    order = {}
    for n, r in runs.items():
        g = defaultdict(list)
        for (q, d), v in r.items():
            g[q].append((-v, int(d), d))
        order[n] = {q: [d for *_, d in sorted(g[q])] for q in F}
    for part, qs in (("dev", dev_q), ("test", test_q)):
        qs = [q for q in qs if any(g > 0 for g in qrels[q].values())]
        if not qs:
            continue
        N = {n: {q: pm.ndcg(o[q], qrels[q]) for q in qs} for n, o in order.items()}; P = {n: {q: pm.p10(o[q], qrels[q]) for q in qs} for n, o in order.items()}
        for n in order:
            rep["systems"][f"{part}|{n}"] = [round(mean(list(N[n].values())), 4), round(mean(list(P[n].values())), 4)]
            print(f"FUSE {part} | {n} | nDCG10 {mean(list(N[n].values())):.4f} | P10 {mean(list(P[n].values())):.4f}" + (" | years " + " ".join(f"{y}:{mean([v for q, v in N[n].items() if topics[q]['year'] == y]):.4f}" for y in (2017, 2018, 2019)) if part == "dev" else ""))
        for x, y in (("LTR text+graph", "LTR text single"), *SECONDARY, ("M7 rule", "cross-encoder"), ("paper rule", "cross-encoder"), ("graph rule", "paper rule"), ("chain+graph", "Qwen3-Reranker"), ("CE text", "Qwen3-Reranker"), ("LTR text", "LTR text single"),
                     ("LTR text+graph", "M7 rule"), ("LIN text+graph", "LIN text single"), ("LTR text+graph,G-cand", "LTR text+graph"), ("LTR text+links", "LTR text"), ("LTR text+search", "LTR text"), ("LTR text+relations", "LTR text"),
                     ("LTR text+symbolic", "LTR text"), ("LTR text+grounded", "LTR text"), ("LTR graph-links", "LTR text+graph"), ("LTR graph-search", "LTR text+graph"), ("LTR graph-relations", "LTR text+graph"), ("LTR graph-chain", "LTR text+graph"), ("LTR graph-ce", "LTR text+graph"),
                     ("GNN text+graph", "LTR text+graph"), ("ENS text+graph", "ENS text")):
            if x in N and y in N:
                c = pm.cluster_test({q: N[x][q] - N[y][q] for q in qs}, clus); p = pm.cluster_test({q: P[x][q] - P[y][q] for q in qs}, clus, B=2000); rep["contrasts"][f"{part}|{x} - {y}"] = [c, p]
                print(f"FUSE {part} | {x} - {y} | {c['delta']:+.4f} {c['ci95']} p {c['p']} nonzero {c['nonzero']} | P10 {p['delta']:+.4f} {p['ci95']}")
    if imp is not None:
        fs = SETS["text+graph"][0]; print("FUSE importance", [(fs[i], round(float(imp[i] / imp.sum()), 3)) for i in imp.argsort()[::-1][:16]])
    lv = defaultdict(list)
    for q in dev_q:
        for r in F[q]:
            if r["grade"] is not None:
                lv[(r["x"].get("dis_level", 0), r["x"].get("tar_min", 0), r["x"].get("rel_connected", 0))].append(r["grade"])
    print("FUSE dev grade by (disease level, targets found, connected)", {str(k): (len(v), round(mean([g >= 1 for g in v]), 3), round(mean([g == 2 for g in v]), 3)) for k, v in sorted(lv.items())})
    rep["runs"] = {n: {q: o[q][:100] for q in o} for n, o in order.items()}
    with gzip.open(a.run / "fuse.json.gz", "wt") as f:
        json.dump(rep, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = ap.add_subparsers(dest="cmd", required=True); P = lambda n: s.add_parser(n)
    p = P("kg"); p.add_argument("--out", type=Path, required=True); p.add_argument("--test", action="store_true"); p.add_argument("--tmp", default="/tmp/pubtator")
    p = P("prepare"); p.add_argument("--run", type=Path, required=True); p.add_argument("--profile", default="strong"); p.add_argument("--dev", type=Path, help="finished development run (frozen test run only)")
    for n, m, b in (("rerank", "Qwen/Qwen3-Reranker-4B", 16), ("chain", "Qwen/Qwen3-4B", 16)):
        p = P(n); p.add_argument("--run", type=Path, required=True); p.add_argument("--model", default=m); p.add_argument("--batch", type=int, default=b); p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1); p.add_argument("--max-doc", type=int, default=512)
        if n == "chain":
            p.add_argument("--variant", choices=("none", "graph", "rewired"), required=True)
    p = P("probe"); p.add_argument("--run", type=Path, required=True); p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--batch", type=int, default=16); p.add_argument("--max-doc", type=int, default=512); p.add_argument("--top", type=int, default=20)
    p = P("ce"); p.add_argument("--run", type=Path, required=True); p.add_argument("--variant", choices=("text", "text2", "graph"), required=True, help="text2: a second text model with another seed, so that the text system has as many models as the graph system"); p.add_argument("--folds", default="0,1,2,3,4"); p.add_argument("--model", default="ncbi/MedCPT-Cross-Encoder")
    p.add_argument("--batch", type=int, default=32); p.add_argument("--epochs", type=int, default=2); p.add_argument("--lr", type=float, default=2e-5); p.add_argument("--max-len", type=int, default=384); p.add_argument("--neg", type=int, default=2); p.add_argument("--cf", type=float, default=.6); p.add_argument("--apply", type=Path, help="pairs (qid, id, question) of another collection to score"); p.add_argument("--docs", type=Path); p.add_argument("--to", type=Path)
    p = P("fuse"); p.add_argument("--run", type=Path, required=True); p.add_argument("--gnn", action="store_true")
    a = ap.parse_args(); globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
