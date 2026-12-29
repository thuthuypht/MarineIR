"""Independent test of condition-level supervision on the TREC 2005 Genomics ad hoc task (human relevance judgments).

  build    --out G                  topics, judged abstracts (PubMed), PubTator 3 annotations of these abstracts
  prepare  --out G                  text scores, candidates, graph facts and evidence of every condition (no judgment is read)
  report   --out G                  all systems and planned contrasts; the only command that reads the relevance grades

COLLECTION. Topics 110-149 name two or more conditions (gene - disease, gene - process, two genes - function or disease, mutation -
impact); topics 100-109 ask for a laboratory method, have no conditions and are left out. The corpus is the union of the judged abstracts of
all topics; an abstract that was not judged for a topic counts as not relevant. Grades: 2 definitely, 1 possibly, 0 not relevant.
config/genomics2005.json holds the conditions; it was written from the topics alone.

The systems are those of tools/condition_sup.py, trained on TREC Precision Medicine 2017-2019 only. None of these query types occurs in the
training data: the test asks whether conditions that were learned one by one can be recombined.

PROTOCOL (fixed on 29 December 2026, before any relevance judgment of this collection was opened).
1. Development data are the 120 topics of 2017-2019 (training) and the 31 topics of 2020 (choice of the configuration; these topics had served
   as the test of the earlier graph systems and are not independent any more). About 80 systems and combinations were compared on the 2020 topics; the logs
   are annotations/graph_rag/sup_dev_log.txt and sup_fuse_log.txt.
2. Systems. "text": z(fine-tuned cross-encoder) + 0.5 z(cross-encoder). The fine-tuned cross-encoder is MedCPT trained on all topics of
   2017-2019 with the recipe of tools/graph_rag.py, mean of four seeds. "full": text + 0.5 z(cond1), where cond1 is the verifier trained with
   one label per condition that reads the revised facts of the graph. "full, one label" and "full, no facts" replace cond1 by overall0 and
   cond0. z standardises within the topic. The score of a verifier is the sum of the log-probabilities of all its statements.
3. Candidates: the 100 best papers of the fusion of BM25 and dense retrieval, the same for all systems.
4. Measure: nDCG@10 with grades 0, 1, 2 as gains; P@10 and AP@100 are descriptive. Test: sign-flip test and bootstrap over clusters of topics
   that share a gene.
5. Primary contrast: full - text. The eight contrasts in SECONDARY are corrected with Holm's method; the contrasts in OTHER are descriptive.
6. The test runs once. Only a technical failure allows a second run, with the same configuration. The result is reported whatever it is.

"""
import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
import condition_sup as cs  # noqa: E402
import graph_rag as gr  # noqa: E402
import trec_pm as pm  # noqa: E402

URL = "https://dmice.ohsu.edu/trec-gen/data/2005/"
CONF = ROOT / "config" / "genomics2005.json"
norm = pm.norm


def conf():
    return json.loads(CONF.read_text(encoding="utf-8"))


def question(line):
    """'<110>Provide information about the role of ...' -> 'the role of ...' """
    q = re.sub(r"^<\d+>\s*Provide information (about|on)\s+", "", line.strip()).rstrip(". "); return re.sub(r"\s+", " ", q)


def cmd_build(a):
    a.out.mkdir(parents=True, exist_ok=True); t0 = time.time(); C = conf(); top = {}
    for l in pm.get(URL + "adhoc2005narrative.txt").decode("utf-8", "replace").splitlines():
        m = re.match(r"<(\d+)>", l.strip())
        if m and m.group(1) in C["topics"]:
            top[m.group(1)] = {**C["topics"][m.group(1)], "question": question(l)}
    if len(top) != len(C["topics"]):
        raise RuntimeError(f"{len(top)} topics")
    raw = pm.get(URL + "genomics.qrels.large.txt").decode(); (a.out / "qrels.txt").write_text(raw)
    ids = {p[2] for p in map(str.split, raw.splitlines()) if len(p) >= 4 and p[2].isdigit()}; docs = pm.load_pubmed(ids, a.out / "pubmed.jsonl.gz"); ids &= set(docs)
    print(f"GEN topics {len(top)} | judged abstracts found {len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    tmp = Path(a.tmp); tmp.mkdir(parents=True, exist_ok=True); pf = tmp / "pmids.txt"; pf.write_text("\n".join(sorted(ids)) + "\n"); keep = "NR==FNR{s[$1]=1;next} ($1 in s)"
    gr.run_all([(f"{n}2pubtator3.gz", keep, [pf], tmp / f"g_{n}.tsv") for n in ("gene", "disease", "chemical", "relation")])
    ent, rel, mention = defaultdict(list), defaultdict(list), {k: defaultdict(Counter) for k in "DGC"}
    for n in ("gene", "disease", "chemical"):
        for l in open(tmp / f"g_{n}.tsv", encoding="utf-8", errors="replace"):
            p = l.rstrip("\n").split("\t"); k = gr.KIND.get(p[1]) if len(p) >= 4 else None; ms = [m for m in p[3].split("|") if m] if k in ("D", "G", "C") else []
            if ms:
                ent[p[0]].append([k, p[2], ms])
                for m in ms:
                    for i in gr.ids_of(p[2]):
                        mention[k][norm(m)][i] += 1
    for l in open(tmp / "g_relation.tsv", encoding="utf-8", errors="replace"):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 4:
            rel[p[0]].append([p[1], p[2], p[3]])
    gr.save_jl(a.out / "annotations.jsonl.gz", ({"id": d, "entities": ent.get(d, []), "relations": rel.get(d, [])} for d in sorted(ids, key=int)))
    L = {"gene": {g: gr.link({norm(x) for x in ns}, mention["G"], share=.03, least=3) for g, ns in C["genes"].items()}, "disease": {}}
    for d, e in C["diseases"].items():
        sup = {"MESH:" + m for s in e["sup"].values() for m in s["mesh"]}; own = set(gr.link({norm(x) for x in e["own"]["names"]}, mention["D"], share=.2)) | {"MESH:" + m for m in e["own"]["mesh"]}
        L["disease"][d] = {"own": sorted(own - sup), "sub": sorted({"MESH:" + m for s in e["sub"].values() for m in s["mesh"]} - own), "sup": sorted(sup - own)}
    surf = {g: [m for m, _ in Counter({m: sum(c[i] for i in ids_ if i in c) for m, c in mention["G"].items() if any(i in c for i in ids_)}).most_common(8)] for g, ids_ in L["gene"].items()}
    pm.dump(a.out / "topics.json", top); pm.dump(a.out / "links.json", L); pm.dump(a.out / "surfaces.json", surf)
    st = {"topics": len(top), "corpus": len(ids), "judged_missing_in_pubmed": len({p[2] for p in map(str.split, raw.splitlines()) if len(p) >= 4}) - len(ids), "entity_rows": sum(map(len, ent.values())), "relations": sum(map(len, rel.values())), "seconds": round(time.time() - t0)}
    pm.dump(a.out / "build.json", st); print("GEN", st, flush=True); print("GEN genes", {g: (len(v), surf[g][:4]) for g, v in L["gene"].items()})


# ---------------- conditions of one paper ----------------
class Topic:
    def __init__(self, t, C, L):
        self.t = t; self.genes = [(g, set(L["gene"][g]), {norm(x) for x in C["genes"][g]}) for g in t["genes"]]; self.dis = None
        if t["context"] in C["diseases"]:
            e = C["diseases"][t["context"]]; self.dis = gr.DiseaseLinker({"own": e["own"], "sub": e["sub"], "sup": e["sup"]}, L["disease"][t["context"]])


def analyse(T, doc, ann):
    """Facts for the prompt and the level of every condition that has a concept in the graph (3 itself, 2 a subclass, 1 a broader class)."""
    raw = doc["title"] + ". " + doc["abstract"]; text, title = norm(raw), norm(doc["title"]); pad = f" {text} "; out, lev, same, sub, sup = [], [], [], [], 0; names, own = {}, []
    for k, cid, ms in ann["entities"]:
        for i in gr.ids_of(cid):
            names.setdefault({"D": "Disease|", "G": "Gene|", "C": "Chemical|"}[k] + i, ms[0])
        if k == "D" and T.dis:
            for m in ms:
                lv, lab = T.dis.level(m, set(gr.ids_of(cid)))
                if lv == 3:
                    same.append(m)
                elif lv == 2:
                    sub.append((m, lab))
                sup |= lv == 1
                if lv >= 2:
                    own += ["Disease|" + i for i in gr.ids_of(cid)]
    nodes = []
    if T.dis:
        lev.append(3 if same else 2 if sub else 3 if any(f" {n} " in pad for n in T.dis.own if len(n) > 3) else 1 if sup else 0); nodes.append(set(own)); out += cs.name_facts("disease", T.t["context"], same, sub, text, title)
    for g, ids, ns in T.genes:
        hit = [m for k, cid, ms in ann["entities"] if k == "G" and ids & set(gr.ids_of(cid)) for m in ms]; lev.append(3 if hit or any(f" {n} " in pad for n in ns if len(n) > 3) else 0); nodes.append({"Gene|" + i for i in ids})
        said = any(f" {norm(x)} " in pad for x in re.split(r"[()]", g) if norm(x)); out += cs.name_facts("gene", g, hit, [], text, title) if hit and not said else []
    shown, seen = [], set()
    for ty, x, y in ann["relations"]:
        i, j = next((n for n, s in enumerate(nodes) if x in s), None), next((n for n, s in enumerate(nodes) if y in s), None)
        if (i is not None or j is not None) and i != j and x in names and y in names and names[x].lower() != names[y].lower():
            s = f"{names[x]} {gr.VERB.get(ty, ty)} {names[y]}"
            if s.lower() not in seen:
                seen.add(s.lower()); shown.append(((i is None) + (j is None), s))
    rel = [s for _, s in sorted(shown)][:3]
    return out + ([("the paper reports", "; ".join(rel))] if rel else []), lev, int(any(n == 0 for n, _ in shown))


def cmd_prepare(a):
    import numpy as np
    from rank_bm25 import BM25Okapi
    from judge_external import toks
    from neural import PREFIX
    from neural_torch import TorchNeural
    t0 = time.time(); C = conf(); top = json.loads((a.out / "topics.json").read_text()); L = json.loads((a.out / "links.json").read_text()); surf = json.loads((a.out / "surfaces.json").read_text()); ann = {r["id"]: r for r in gr.jl(a.out / "annotations.jsonl.gz")}
    D = [d for d in gr.jl(a.out / "pubmed.jsonl.gz") if d["id"] in ann]; texts = [d["title"] + ". " + d["abstract"] for d in D]; bm = BM25Okapi([toks(t) for t in texts]); nn = TorchNeural(32, profile="strong", fp16=True); V = nn.compute(nn.dense, texts); rows = []
    for q, t in top.items():
        T = Topic(t, C, L); s1 = bm.get_scores(toks(t["question"])); s2 = V @ nn.compute(nn.dense, [PREFIX + t["question"]])[0]; s3 = bm.get_scores(toks(t["question"] + " " + " ".join(x for g in t["genes"] for x in surf[g][:5])))
        r = {n: [int(i) for i in np.argsort(-s, kind="stable")[:100]] for n, s in (("b", s1), ("d", s2), ("x", s3))}; text = gr.rrf([r["b"], r["d"]])[:100]; graph = gr.rrf([r["b"], r["d"], r["x"]])[:100]
        cand = sorted(set(text) | set(graph)); sc = nn.compute(nn.cross, [(t["question"], texts[i]) for i in cand])
        for k, i in enumerate(cand):
            f, lev, joined = analyse(T, D[i], ann[D[i]["id"]])
            rows.append({"qid": q, "id": D[i]["id"], "text": int(i in set(text)), "graph": int(i in set(graph)), "bm25": round(float(s1[i]), 4), "xbm25": round(float(s3[i]), 4), "dense": round(float(s2[i]), 5), "cross": round(float(np.ravel(sc[k])[0]), 5), "facts": f, "lev": lev, "joined": joined, "stm": t["stm"], "question": t["question"]})
    gr.save_jl(a.out / "pairs.jsonl.gz", rows); need = {r["id"] for r in rows}; gr.save_jl(a.out / "documents.jsonl.gz", (d for d in D if d["id"] in need))
    print(f"GEN prepared {len(rows)} pairs, with facts {sum(bool(r['facts']) for r in rows) / len(rows):.3f}, all concepts supported {sum(min(r['lev']) >= 2 for r in rows) / len(rows):.3f}, models {nn.info} ({time.time() - t0:.0f}s)")
    for q in ("115", "116", "134"):
        r = next((r for r in rows if r["qid"] == q and r["facts"]), None); print("GEN example", q, r and (r["id"], r["facts"], r["lev"]))
    pm.dump(a.out / "prepare.json", {"pairs": len(rows)})


# ---------------- report ----------------
FULL = {"full": "cond1", "full, no facts": "cond0", "full, one label": "overall0"}          # text combination + this trained verifier
FUSE = {"cross": .5, "verifier": .5}            # weights of standardised scores, chosen on TREC-PM 2020 (development)
PRIMARY = ("full", "text")
SECONDARY = [("cond1", "overall0"), ("cond0", "overall0"), ("cond1", "cond0"), ("cond1", "verifier zero-shot"), ("full", "full, one label"), ("full", "cross-encoder fine-tuned"), ("full", "Qwen3-Reranker"), ("cond1", "cross-encoder fine-tuned")]
OTHER = [("cond1", "overall1"), ("overall1", "overall0"), ("full, no facts", "text"), ("full, one label", "text"), ("full, no facts", "full, one label"), ("full", "cond1"), ("cond1", "Qwen3-Reranker"), ("overall0", "Qwen3-Reranker"), ("cond1", "cross-encoder"),
         ("cross-encoder fine-tuned", "cross-encoder"), ("full", "BM25"), ("cross-encoder", "BM25"), ("graph rule", "cross-encoder"), ("full, graph candidates", "full")]


def qrels(run):
    R = defaultdict(dict)
    for l in (run / "qrels.txt").read_text().splitlines():
        p = l.split()
        if len(p) >= 4 and p[2].isdigit():
            R[p[0]][p[2]] = max(R[p[0]].get(p[2], 0), int(p[3]))
    return R


def ap100(ids, rel):
    """Average precision over the first 100 papers, relative to all relevant papers of the topic."""
    hit, s = 0, 0.0
    for i, d in enumerate(ids[:100], 1):
        if rel.get(d, 0) >= 1:
            hit += 1; s += hit / i
    n = sum(g >= 1 for g in rel.values()); return s / n if n else 0.0


def merged(run, stem):
    out = {}
    for f in sorted(run.glob(f"{stem}.*.json")):
        out |= json.loads(f.read_text())["scores"]
    return out


def systems(run, rows):
    """Scores of all systems on one candidate list; z: standardised within the topic."""
    K = {f"{r['qid']}|{r['id']}": r for r in rows}; z = cs.zscore; get = lambda c: {k: r[c] for k, r in K.items()}; E = {k: float(min(r["lev"]) >= 2) for k, r in K.items()}
    S = {"BM25": get("bm25"), "BM25 + names": get("xbm25"), "dense": get("dense"), "cross-encoder": get("cross")}; S["graph rule"] = {k: S["cross-encoder"][k] + .5 * E[k] for k in K}
    for stem, n in (("rerank", "Qwen3-Reranker"), ("zero", "verifier zero-shot"), *((f"gen_{x}", x) for x in ("overall0", "overall1", "cond0", "cond1"))):
        m = {k: v for k, v in merged(run, stem).items() if k in K}
        if len(m) < len(K):
            print("GEN WARNING", stem, len(m), "of", len(K)); continue
        S |= cs.views(n, m) if n in ("cond0", "cond1", "verifier zero-shot") else {n: {k: v[0] if isinstance(v, list) else v for k, v in m.items()}}
    ce = [json.loads(f.read_text())["scores"] for f in sorted(run.glob("ce.*.json"))]                            # fine-tuned cross-encoders: mean over the seeds
    if ce and all(k in m for m in ce for k in K):
        S["cross-encoder fine-tuned"] = {k: sum(m[k] for m in ce) / len(ce) for k in K}; x, y = z(S["cross-encoder fine-tuned"]), z(S["cross-encoder"]); S["text"] = {k: x[k] + FUSE["cross"] * y[k] for k in K}
        for n, v in FULL.items():
            if v in S:
                a = z(S[v]); S[n] = {k: S["text"][k] + FUSE["verifier"] * a[k] for k in K}
    return S


def cmd_report(a):
    top = json.loads((a.out / "topics.json").read_text()); R = qrels(a.out); allrows = gr.jl(a.out / "pairs.jsonl.gz"); mean = lambda v: sum(v) / len(v)
    qs = [q for q in sorted(top) if any(g >= 1 for g in R[q].values())]; clus = {q: top[q]["cluster"] for q in top}; print(f"GEN topics with a relevant abstract {len(qs)} of {len(top)}, clusters {len({clus[q] for q in qs})}, judged pairs {sum(len(R[q]) for q in qs)}, relevant {sum(g >= 1 for q in qs for g in R[q].values())}")
    S = systems(a.out, [r for r in allrows if r["text"]]); O = {n: cs.order(s) for n, s in S.items()}; G = systems(a.out, [r for r in allrows if r["graph"]])
    if "full" in G:
        O["full, graph candidates"] = cs.order(G["full"])
    M = {"nDCG10": pm.ndcg, "P10": pm.p10, "AP100": ap100}; V = {m: {n: {q: f(o[q], R[q]) for q in qs} for n, o in O.items()} for m, f in M.items()}; rep = {"systems": {}, "contrasts": {}, "topics": {}}
    rec = {n: mean([len({r["id"] for r in allrows if r["qid"] == q and r[n]} & {d for d, g in R[q].items() if g >= 1}) / min(100, sum(g >= 1 for g in R[q].values())) for q in qs]) for n in ("text", "graph")}; print("GEN capped recall of the candidates", {k: round(v, 4) for k, v in rec.items()})
    for n in O:
        rep["systems"][n] = {m: round(mean(list(V[m][n].values())), 4) for m in M}; by = defaultdict(list)
        for q in qs:
            by[top[q]["template"]].append(V["nDCG10"][n][q])
        print(f"GEN test | {n} | " + " | ".join(f"{m} {rep['systems'][n][m]:.4f}" for m in M) + " | " + " ".join(f"{t} {mean(v):.3f}" for t, v in sorted(by.items())))
    C = {}
    for k, (x, y) in enumerate([PRIMARY, *SECONDARY, *OTHER]):
        if x in O and y in O:
            c = {m: pm.cluster_test({q: V[m][x][q] - V[m][y][q] for q in qs}, clus, B=5000 if m == "nDCG10" else 2000) for m in M}; C[f"{x} - {y}"] = c; c["role"] = "primary" if not k else "secondary" if k <= len(SECONDARY) else "descriptive"
    sec = sorted((n for n, c in C.items() if c["role"] == "secondary"), key=lambda n: C[n]["nDCG10"]["p"]); run = 0
    for i, n in enumerate(sec):
        run = max(run, min(1, C[n]["nDCG10"]["p"] * (len(sec) - i))); C[n]["holm"] = round(run, 4)
    for n, c in C.items():
        d = c["nDCG10"]; print(f"GEN test | {c['role']} | {n} | {d['delta']:+.4f} {d['ci95']} p {d['p']}" + (f" holm {c['holm']}" if "holm" in c else "") + f" nonzero {d['nonzero']} | P10 {c['P10']['delta']:+.4f} {c['P10']['ci95']} | AP100 {c['AP100']['delta']:+.4f} {c['AP100']['ci95']}")
    rep["contrasts"] = C; rep["topics"] = {q: {n: round(V["nDCG10"][n][q], 4) for n in O} for q in qs}; pm.dump(a.out / "report.json", rep)


def cmd_posthoc(a):
    """Exploratory, written after the test had been read: would any second scorer help as much as the trained verifier? Same scores, no model runs."""
    top = json.loads((a.out / "topics.json").read_text()); R = qrels(a.out); rows = [r for r in gr.jl(a.out / "pairs.jsonl.gz") if r["text"]]; S = systems(a.out, rows); K = list(S["text"]); z = cs.zscore; mean = lambda v: sum(v) / len(v)
    E = {f"{r['qid']}|{r['id']}": float(min(r["lev"]) >= 2) for r in rows}; add = lambda s, w, x: {k: s[k] + w * x[k] for k in K}; Z = {n: z(S[n]) for n in ("BM25", "dense", "Qwen3-Reranker", "verifier zero-shot", "overall0", "overall1", "cond0", "cond1")}
    for n in Z:
        for w in (.25, .5, 1.0):
            S[f"text + {w} {n}"] = add(S["text"], w, Z[n])
    S["text + rule"] = add(S["text"], .5, E); S["full + rule"] = add(S["full"], .5, E); S["verifier zero-shot + rule"] = add(Z["verifier zero-shot"], .5, E); S["cond1 + rule"] = add(Z["cond1"], .5, E)
    qs = [q for q in sorted(top) if any(g >= 1 for g in R[q].values())]; clus = {q: top[q]["cluster"] for q in qs}; V = {}
    for n in S:
        o = cs.order(S[n]); V[n] = {q: pm.ndcg(o[q], R[q]) for q in qs}
        if "+" in n and n != "BM25 + names":
            print(f"GEN posthoc | {n} | nDCG10 {mean(list(V[n].values())):.4f} | P10 {mean([pm.p10(o[q], R[q]) for q in qs]):.4f}")
    for x, y in [(f"text + 0.5 {n}", "text") for n in ("BM25", "dense", "Qwen3-Reranker", "verifier zero-shot", "overall1")] + [("full", "text + 0.5 verifier zero-shot"), ("full, one label", "text + 0.5 verifier zero-shot"), ("full", "text + 0.5 Qwen3-Reranker"), ("full, one label", "text + 0.5 Qwen3-Reranker"), ("text + rule", "text"), ("full + rule", "full"), ("graph rule", "cross-encoder fine-tuned"), ("graph rule", "verifier zero-shot"), ("verifier zero-shot + rule", "verifier zero-shot"), ("cond1 + rule", "cond1")]:
        c = pm.cluster_test({q: V[x][q] - V[y][q] for q in qs}, clus, B=5000); print(f"GEN posthoc | {x} - {y} | {c['delta']:+.4f} {c['ci95']} p {c['p']} nonzero {c['nonzero']}")
    d = {q: V["full"][q] - V["text"][q] for q in qs}; loo = [mean([v for q, v in d.items() if clus[q] != g]) for g in sorted(set(clus.values()))]; print(f"GEN posthoc primary: better {sum(v > 1e-9 for v in d.values())}, worse {sum(v < -1e-9 for v in d.values())}, equal {sum(abs(v) <= 1e-9 for v in d.values())}; leaving out one group of topics {min(loo):+.4f} to {max(loo):+.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = ap.add_subparsers(dest="cmd", required=True)
    for n in ("build", "prepare", "report", "posthoc"):
        p = s.add_parser(n); p.add_argument("--out", type=Path, required=True); p.add_argument("--tmp", default="/tmp/pubtator")
    a = ap.parse_args(); globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
