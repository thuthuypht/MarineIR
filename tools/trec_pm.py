"""Ranking experiment on TREC Precision Medicine (scientific abstracts, 2017-2019) with NIST-organised human judgments.

  prepare --out DIR [--profile pinned|strong]   download topics, qrels, raw judgments, PubMed abstracts; features and text scores
  llm     --run DIR                             M9 (zero-shot Qwen2.5-7B reranker) on the same candidates
  analyse --run DIR                             lambda on 2017, test on 2018+2019; facet-level check of inference
  pairs   --run DIR                             top-10 pool of the test topics for the LLM judges
  judges  --run DIR --judge DIR                 the same contrasts with LLM labels and with human labels

PROTOCOL (fixed before any ranking result was seen)
 corpus    all PubMed abstracts judged for any topic of the three years; unjudged pairs count as not relevant (as in trec_eval).
           AACR/ASCO abstracts have no PMID and are dropped from corpus and qrels.
 text      M1 BM25; M2 BGE; M3 = RRF(M1,M2) top 100 -> cross-encoder on title+abstract. M5-M7, M9 rerank the same 100.
 evidence  the scoring rule of the marine systems, Ev = max over units of min over conditions, with a sentence (or the title) as
           the unit and two kinds of condition: the topic's disease and each of its genes.
           M5 all conditions somewhere in the abstract, exact disease names; M6 all in ONE sentence, exact disease names;
           M7 = M6 + Disease Ontology subclasses. Mentions are matched longest-first.
           Controls: M5i = M5 + subclasses; M6n = M6 but a disease name nested in a longer one also counts (plain string search).
 score     base + lambda * Ev; one lambda for all event systems, chosen for M6 on the 2017 topics (nDCG@10; ties -> smaller).
 test      2018 + 2019 topics; nDCG@10 (gain = grade) and P@10 (grade >= 1). Primary contrast M7 - M6. Secondary (Holm):
           M6-M5, M7-M3, M9-M3, M9-M7, M9ev-M9, M7-M6n, M5i-M5. Topics are resampled in clusters of the same disease.
 facets    NIST assessors marked each abstract's disease as Exact / More Specific / More General / Not Disease; this tests the
           subclass edges directly, without any ranking.
"""
import argparse
import csv
import gzip
import io
import json
import math
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
NIST = "https://trec.nist.gov/data/precmed/"
FILES = {2017: ("topics2017.xml", "qrels-final-abstracts.txt", "abstracts.judgments.2017.csv"),
         2018: ("topics2018.xml", "qrels-treceval-abstracts-2018-v2.txt", "abstracts.judgments.2018-v2.csv"),
         2019: ("topics2019.xml", "qrels-treceval-abstracts.2019.txt", "abstracts.judgments.2019.csv")}
GRID = (0.0, .1, .25, .5, 1.0)
EVENT = {"M5": "flat", "M5i": "flat_i", "M6": "direct", "M6n": "direct_n", "M7": "inferred"}
CONTRASTS = ("M7-M6", "M6-M5", "M7-M3", "M9-M3", "M9-M7", "M9ev-M9", "M7-M6n", "M5i-M5")
SYSTEMS = ("M1", "M2", "M3", "M5", "M5i", "M6", "M6n", "M7", "M9", "M9ev")


# ---------------- vocabulary and matching ----------------
def norm(s):
    s = s.lower().replace("tumour", "tumor").replace("oesophag", "esophag").replace("leukaemia", "leukemia").replace("’", "'")
    return " ".join(re.findall(r"[a-z0-9]+", s))


class Matcher:
    """Disease mentions of one topic: exact names of the requested class and names of its subclasses, longest match first."""
    def __init__(self, entry):
        self.own = {norm(n) for n in entry["names"] if len(norm(n)) > 2}
        self.sub = {}
        for c, e in entry["below"].items():
            for n in e["names"]:
                k = norm(n)
                if len(k) > 3 and k not in self.own:
                    self.sub.setdefault(k, c)
        alls = sorted(self.own | set(self.sub), key=lambda x: (-len(x), x))
        self.rx = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, alls)) + r")s?(?![a-z0-9])")
        self.rx_own = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, sorted(self.own, key=len, reverse=True))) + r")s?(?![a-z0-9])")

    def find(self, sent):
        t = norm(sent); own = nested = False; sub = None
        for m in self.rx.finditer(t):
            if m.group(1) in self.own:
                own = True
            else:
                sub = sub or self.sub[m.group(1)]
        nested = bool(self.rx_own.search(t))
        return own, nested, sub


def gene_rx(aliases):
    parts = []
    for a in aliases:
        p = re.escape(a).replace(r"\ ", r"[\s-]+").replace(" ", r"[\s-]+")
        parts.append("(?i:" + p + ")" if (len(a) > 5 and " " in a) or re.search(r"\d", a) else p)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(sorted(parts, key=len, reverse=True)) + r")(?![a-z0-9])")


def topic_genes(text, genes):
    out = [g for g in genes if re.search(r"(?<![A-Za-z0-9])" + re.escape(g) + r"(?![A-Za-z0-9])", text) and g not in ("TIL", "TMB")]
    low = text.lower()
    if "mutational burden" in low:
        out.append("TMB")
    if "infiltrating lymphocytes" in low:
        out.append("TIL")
    return out


SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def evidence(doc, dm, gms):
    """Binary evidence and the witness sentence for one topic and one abstract."""
    units = [doc["title"]] + [s for s in SPLIT.split(doc["abstract"]) if s]
    rows = [(dm.find(u), [bool(g.search(u)) for g in gms]) for u in units]
    r = {"flat": 0, "flat_i": 0, "direct": 0, "direct_n": 0, "inferred": 0, "witness": None, "subclass": None}
    if not rows:
        return r
    anyg = all(any(g[i] for _, g in rows) for i in range(len(gms)))
    r["flat"] = int(anyg and any(d[0] for d, _ in rows)); r["flat_i"] = int(anyg and any(d[0] or d[2] for d, _ in rows))
    for i, (d, g) in enumerate(rows):
        if all(g):
            r["direct"] |= int(d[0]); r["direct_n"] |= int(d[1])
            if d[0] or d[2]:
                r["inferred"] = 1
                if r["witness"] is None:
                    r["witness"], r["subclass"] = i, (None if d[0] else d[2])
    r["dis_own"] = int(any(d[0] for d, _ in rows)); r["dis_nested"] = int(any(d[1] for d, _ in rows)); r["dis_sub"] = int(any(d[2] for d, _ in rows))
    return r


# ---------------- data ----------------
def get(url, data=None, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "MarineIR/2.0 (research; github.com/thuthuypht/MarineIR)"})
            return urllib.request.urlopen(req, timeout=120).read()
        except Exception as err:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {k + 1}: {url[:80]} {err}", flush=True); time.sleep(3 * 2 ** k)


def load_trec():
    topics, qrels, facets, dropped = {}, defaultdict(dict), {}, Counter()
    for y, (ft, fq, fj) in FILES.items():
        for t in ET.fromstring(get(NIST + ft)).iter("topic"):
            topics[f"{y}-{t.get('number')}"] = {"year": y, "disease": t.findtext("disease").strip(), "gene": t.findtext("gene").strip(),
                                                "demographic": (t.findtext("demographic") or "").strip()}
        for l in get(NIST + fq).decode().splitlines():
            p = l.split()
            if len(p) < 4:
                continue
            if not p[2].isdigit():
                dropped[y] += 1; continue
            qrels[f"{y}-{p[0]}"][p[2]] = max(0, int(p[3]))
        for r in csv.DictReader(io.StringIO(get(NIST + fj).decode("utf-8", "replace"))):
            if r["trec_doc_id"].isdigit() and r["disease_desc"]:
                facets[(f"{y}-{r['trec_topic_number']}", r["trec_doc_id"])] = r["disease_desc"]
    return topics, qrels, facets, dict(dropped)


def load_pubmed(ids, cache):
    docs = {}
    if cache.exists():
        docs = {d["id"]: d for d in map(json.loads, gzip.open(cache, "rt", encoding="utf-8"))}
    todo = [i for i in sorted(ids, key=int) if i not in docs]
    for k in range(0, len(todo), 200):
        body = urllib.parse.urlencode({"db": "pubmed", "retmode": "xml", "id": ",".join(todo[k:k + 200])}).encode()
        for t in range(4):
            try:
                root = ET.fromstring(get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", body)); break
            except ET.ParseError:
                time.sleep(5)
        else:
            raise RuntimeError("efetch: malformed XML")
        for a in root.iter("PubmedArticle"):
            m = a.find("MedlineCitation"); art = m.find("Article")
            ab = " ".join("".join(x.itertext()).strip() for x in art.findall("Abstract/AbstractText"))
            tt = art.find("ArticleTitle")
            docs[m.findtext("PMID")] = {"id": m.findtext("PMID"), "title": "".join(tt.itertext()).strip() if tt is not None else "", "abstract": ab}
        if k // 200 % 20 == 0:
            print(f"  PubMed {k + 200}/{len(todo)}", flush=True)
        time.sleep(.4)
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        for i in sorted(docs, key=int):
            f.write(json.dumps(docs[i], ensure_ascii=False) + "\n")
    return docs


def question(t):
    return f"treatment, prevention and prognosis of {t['disease'].lower()} with {t['gene']}"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_prepare(a):
    a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    vocab = json.loads((ROOT / "config" / "trec_pm_vocab.json").read_text(encoding="utf-8"))
    topics, qrels, facets, dropped = load_trec()
    ids = {d for q in qrels.values() for d in q}
    print(f"PM topics {len(topics)} | judged PMIDs {len(ids)} | qrels {sum(map(len, qrels.values()))} | dropped non-PubMed {dropped}", flush=True)
    docs = load_pubmed(ids, a.cache or a.out.parent / "trec_pm_pubmed.jsonl.gz")
    miss = ids - set(docs)
    print(f"PM abstracts fetched {len(docs)} | no longer in PubMed {len(miss)} ({time.time() - t0:.0f}s)", flush=True)
    order = sorted((i for i in ids if i in docs), key=int); D = [docs[i] for i in order]
    from rank_bm25 import BM25Okapi
    from judge_external import toks
    bm = BM25Okapi([toks(d["title"] + " " + d["abstract"]) for d in D])
    from neural_torch import TorchNeural
    from neural import PREFIX
    nn = TorchNeural(64 if a.profile == "pinned" else 32, profile=a.profile, fp16=a.profile == "strong")
    qids = sorted(topics); texts = [d["title"] + ". " + d["abstract"] for d in D]
    V = nn.compute(nn.dense, texts); Q = nn.compute(nn.dense, [PREFIX + question(topics[q]) for q in qids])
    print(f"PM dense done ({time.time() - t0:.0f}s)", flush=True)
    feats, runs = [], []
    for n, q in enumerate(qids):
        t = topics[q]; s1 = bm.get_scores(toks(question(t))); s2 = V @ Q[n]
        r1 = sorted(range(len(D)), key=lambda i: (-s1[i], i))[:100]; r2 = sorted(range(len(D)), key=lambda i: (-float(s2[i]), i))[:100]
        runs += [{"qid": q, "system": s, "ids": [order[i] for i in r]} for s, r in (("M1", r1), ("M2", r2))]
        f = Counter()
        for r in (r1, r2):
            for k, i in enumerate(r, 1):
                f[i] += 1 / (60 + k)
        cand = [i for i, _ in sorted(f.items(), key=lambda x: (-x[1], x[0]))[:100]]
        sc = nn.compute(nn.cross, [(question(t), texts[i]) for i in cand])
        gs = topic_genes(t["gene"], vocab["genes"]); dm = Matcher(vocab["diseases"][t["disease"].lower()]); gm = [gene_rx(vocab["genes"][g]) for g in gs]
        if not gs:
            raise RuntimeError("no gene condition for " + q)
        t["genes"] = gs
        for k, i in enumerate(cand):
            feats.append({"qid": q, "id": order[i], "cr": k, "base": float(sc[k]), "grade": qrels[q].get(order[i]), **evidence(D[i], dm, gm)})
    # facet check over all judged pairs with a disease label
    fac = defaultdict(Counter); cache_m = {}
    for (q, d), lab in facets.items():
        if d in docs and q in topics:
            dm = cache_m.setdefault(q, Matcher(vocab["diseases"][topics[q]["disease"].lower()]))
            e = evidence(docs[d], dm, [])
            kind = "own" if e["dis_own"] else "nested_only" if e["dis_nested"] else "sub_only" if e["dis_sub"] else "none"
            fac[f"{topics[q]['year']}|{lab}"][kind] += 1
            if e["dis_sub"]:
                fac[f"{topics[q]['year']}|{lab}"]["any_sub"] += 1
    with gzip.open(a.out / "features.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in feats:
            f.write(json.dumps(r) + "\n")
    with gzip.open(a.out / "first_stage.jsonl.gz", "wt") as f:
        for r in runs:
            f.write(json.dumps(r) + "\n")
    dump(a.out / "topics.json", topics); dump(a.out / "qrels.json", {q: {d: g for d, g in v.items() if d in docs} for q, v in qrels.items()})
    cand_ids = {r["id"] for r in feats}
    with gzip.open(a.out / "documents.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in sorted(cand_ids, key=int):
            f.write(json.dumps(docs[i], ensure_ascii=False) + "\n")
    dump(a.out / "manifest.json", {"kind": "trec_pm", "profile": a.profile, "topics": len(topics), "corpus": len(D), "missing_pmids": len(miss),
         "dropped_non_pubmed": dropped, "judged_pairs": sum(map(len, qrels.values())), "vocab": vocab["source"], "text_models": nn.info,
         "facets": {k: dict(v) for k, v in fac.items()}, "seconds": round(time.time() - t0)})
    print(f"PM prepared {a.out} ({len(feats)} candidate pairs, {time.time() - t0:.0f}s)", flush=True)


def load_run(run):
    F = defaultdict(list)
    for r in map(json.loads, gzip.open(run / "features.jsonl.gz", "rt", encoding="utf-8")):
        F[r["qid"]].append(r)
    if (run / "llm.json").exists():
        L = json.loads((run / "llm.json").read_text())["logit"]
        for q, rows in F.items():
            x = [L[q][r["id"]] for r in rows]; lo, hi = min(x), max(x)
            for r, v in zip(rows, x):
                r["llm"], r["llm_norm"] = v, (v - lo) / (hi - lo) if hi > lo else 0.0
    first = {(r["qid"], r["system"]): r["ids"] for r in map(json.loads, gzip.open(run / "first_stage.jsonl.gz", "rt"))}
    return F, first, json.loads((run / "topics.json").read_text()), json.loads((run / "qrels.json").read_text()), json.loads((run / "manifest.json").read_text())


def ranking(F, first, q, s, lam):
    if s in ("M1", "M2"):
        return first[(q, s)]
    rows = F[q]
    if s.startswith("M9") and "llm" not in rows[0]:
        return None
    f = {"M3": lambda r: r["base"], "M9": lambda r: r.get("llm"), "M9ev": lambda r: r.get("llm_norm", 0) + lam * r["inferred"]}.get(s) or (lambda r: r["base"] + lam * r[EVENT[s]])
    return [r["id"] for r in sorted(rows, key=lambda r: (-f(r), -r["base"], r["cr"]))]


def ndcg(ids, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ids[:10])); ide = sorted(rel.values(), reverse=True)[:10]
    z = sum(g / math.log2(i + 2) for i, g in enumerate(ide))
    return dcg / z if z else None


def p10(ids, rel):
    return sum(rel.get(d, 0) >= 1 for d in ids[:10]) / 10


def cluster_test(diff, clus, B=5000, seed=7):
    """Topic mean with cluster bootstrap interval and cluster sign-flip p value."""
    g = defaultdict(list)
    for q, d in diff.items():
        g[clus[q]].append(d)
    G = [(sum(v), len(v)) for _, v in sorted(g.items())]; n = sum(x[1] for x in G); obs = sum(x[0] for x in G) / n
    rng = random.Random(seed); bs, hit = [], 0
    for _ in range(B):
        S = [G[rng.randrange(len(G))] for _ in G]; bs.append(sum(x[0] for x in S) / sum(x[1] for x in S))
        hit += abs(sum(x[0] * rng.choice((-1, 1)) for x in G) / n) >= abs(obs) - 1e-12
    bs.sort()
    return {"delta": round(obs, 4), "ci95": [round(bs[int(.025 * B)], 4), round(bs[int(.975 * B) - 1], 4)], "p": round((hit + 1) / (B + 1), 4),
            "topics": n, "clusters": len(G), "nonzero": sum(abs(d) > 1e-12 for d in diff.values())}


def holm(res):
    ks = sorted((k for k in res if k != "M7-M6"), key=lambda k: res[k]["p"]); m, run = len(ks), 0
    for i, k in enumerate(ks):
        run = max(run, min(1, res[k]["p"] * (m - i))); res[k]["holm"] = round(run, 4)


def cmd_analyse(a):
    F, first, topics, qrels, man = load_run(a.run)
    clus = {q: t["disease"].lower() for q, t in topics.items()}
    tr = [q for q in topics if topics[q]["year"] == 2017]; te = [q for q in topics if topics[q]["year"] > 2017]
    mean = lambda x: sum(x) / len(x)
    val = lambda s, l, qs, fn=ndcg: {q: v for q in qs if (r := ranking(F, first, q, s, l)) is not None and (v := fn(r, qrels[q])) is not None}
    curve = {l: mean(list(val("M6", l, tr).values())) for l in GRID}
    lam = min(GRID, key=lambda l: (-round(curve[l], 6), l))
    rep = {"profile": man["profile"], "lambda": lam, "train_curve_M6": curve, "systems": {}, "contrasts": {}, "contrasts_p10": {}, "by_year": {}, "lambda_grid_test": {}}
    label = f"PM[{man['profile']}]"
    print(f"{label} lambda {lam} | train curve M6 {({k: round(v, 4) for k, v in curve.items()})}")
    N, P = {}, {}
    for s in SYSTEMS:
        N[s], P[s] = val(s, lam, te), val(s, lam, te, p10)
        if N[s]:
            rep["systems"][s] = {"ndcg10": round(mean(list(N[s].values())), 4), "p10": round(mean(list(P[s].values())), 4),
                                 "judged10": round(mean([sum(d in qrels[q] for d in ranking(F, first, q, s, lam)[:10]) / 10 for q in te]), 4)}
            print(f"{label} test {s} | {rep['systems'][s]}")
    for c in CONTRASTS:
        x, y = c.split("-")
        if N[x] and N[y]:
            for V, k in ((N, "contrasts"), (P, "contrasts_p10")):
                rep[k][c] = cluster_test({q: V[x][q] - V[y][q] for q in V[x]}, clus)
            rep["by_year"][c] = {y_: round(mean([N[x][q] - N[y][q] for q in N[x] if topics[q]["year"] == y_]), 4) for y_ in (2018, 2019)}
    holm(rep["contrasts"]); holm(rep["contrasts_p10"])
    for c, r in rep["contrasts"].items():
        print(f"{label} {c} | nDCG {r} | P10 {rep['contrasts_p10'][c]['delta']} {rep['contrasts_p10'][c]['ci95']} | years {rep['by_year'][c]}")
    # condensed lists: only judged candidates
    cond = {s: {q: ndcg([d for d in ranking(F, first, q, s, lam) if d in qrels[q]], qrels[q]) for q in te if qrels[q] and ranking(F, first, q, s, lam)} for s in ("M3", "M6", "M7", "M9")}
    rep["condensed"] = {c: cluster_test({q: v - cond[c.split("-")[1]][q] for q, v in cond[c.split("-")[0]].items() if v is not None}, clus)
                        for c in ("M7-M6", "M7-M3", "M9-M3", "M9-M7") if cond[c.split("-")[0]]}
    for l in GRID:
        rep["lambda_grid_test"][l] = {s: round(mean(list(val(s, l, te).values())), 4) for s in EVENT}
    print(f"{label} condensed {rep['condensed']}\n{label} test by lambda (sensitivity, not used for selection) {rep['lambda_grid_test']}")
    # evidence as a relevance signal among judged candidates of the test topics
    ev = {}
    for name, cond_f in {"none": lambda r: not r["flat_i"], "direct": lambda r: r["direct"], "inferred_only": lambda r: r["inferred"] and not r["direct"],
                         "document_only": lambda r: r["flat_i"] and not r["inferred"]}.items():
        g = [r["grade"] for q in te for r in F[q] if r["grade"] is not None and cond_f(r)]
        ev[name] = {"n": len(g), "rel": round(sum(x >= 1 for x in g) / max(1, len(g)), 4), "definitely": round(sum(x == 2 for x in g) / max(1, len(g)), 4)}
    rep["evidence_vs_grade"] = ev; print(f"{label} evidence vs grade {ev}")
    fac = defaultdict(Counter)
    for k, v in man["facets"].items():
        for kk, n in v.items():
            fac[k.split("|")[1]][kk] += n
    rep["facets"] = {k: dict(v) for k, v in fac.items()}; print(f"{label} facets {rep['facets']}")
    rep["per_topic"] = {s: {q: round(v, 4) for q, v in N[s].items()} for s in N}
    dump(a.run / "report.json", rep)


def cmd_llm(a):
    from llm_common import load_with_fallback, option_ids, option_logprobs
    F, _, topics, _, _ = load_run(a.run)
    docs = {d["id"]: d for d in map(json.loads, gzip.open(a.run / "documents.jsonl.gz", "rt", encoding="utf-8"))}
    name, tok, model = load_with_fallback(["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]); ids = option_ids(tok, ["Yes", "No"])
    system = "You are an expert in precision medicine who judges whether research papers answer a literature search."
    keys, prompts = [], []
    for q, rows in F.items():
        for r in rows:
            d = docs[r["id"]]; ab = d["abstract"][:1500]
            keys.append((q, r["id"]))
            prompts.append(f"Search question: {question(topics[q])}\n\nPaper title: {d['title']}\n\nAbstract: {ab or '(no abstract)'}\n\nDoes this paper satisfy every condition of the search "
                           "question (disease, gene or genetic alteration, and information on treatment, prevention or prognosis)? Answer with Yes or No only.")
    out = defaultdict(dict); order = sorted(range(len(prompts)), key=lambda i: len(prompts[i])); t0 = time.time()
    for k in range(0, len(order), a.batch):
        ix = order[k:k + a.batch]
        for i, lp in zip(ix, option_logprobs(tok, model, system, [prompts[i] for i in ix], ids)):
            if lp[0] != lp[0]:
                raise RuntimeError("NaN score")
            out[keys[i][0]][keys[i][1]] = round(lp[0] - lp[1], 4)
        if k // a.batch % 100 == 0:
            print(f"  LLM {k + len(ix)}/{len(order)} ({time.time() - t0:.0f}s)", flush=True)
    dump(a.run / "llm.json", {"model": name, "system": system, "example": prompts[0], "logit": out})
    print(f"PM llm {name}: {len(order)} pairs in {time.time() - t0:.0f}s")


def pooled(F, first, topics, lam):
    return {q: sorted({d for s in ("M1", "M3", "M5", "M6", "M7", "M9", "M9ev") for d in (ranking(F, first, q, s, lam) or [])[:10]}, key=int)
            for q in topics if topics[q]["year"] > 2017}


def cmd_pairs(a):
    F, first, topics, qrels, _ = load_run(a.run); lam = json.loads((a.run / "report.json").read_text())["lambda"]
    docs = {d["id"]: d for d in map(json.loads, gzip.open(a.run / "documents.jsonl.gz", "rt", encoding="utf-8"))}
    n = 0
    with open(a.run / "pairs.jsonl", "w", encoding="utf-8") as f:
        for q, ids in pooled(F, first, topics, lam).items():
            t = topics[q]
            nar = (f"Grade 2: the paper gives information on treatment, prevention or prognosis for {t['disease']} (or a more specific form of it) and addresses the gene or alteration {t['gene']}. "
                   f"Grade 1: it covers these only partly, for example a more general disease, a different variant of the gene, or the gene without treatment-related information. Grade 0: another disease, another gene, or not about precision medicine.")
            for i in ids:
                if i in docs:
                    d = docs[i]; n += 1
                    f.write(json.dumps({"qid": q, "id": i, "query": question(t), "narrative": nar, "title": d["title"], "abstract": d["abstract"][:1800] or "(no abstract)", "excerpts": "(none)"}, ensure_ascii=False) + "\n")
    print(f"PM judge pairs {n}")


def cmd_judges(a):
    from judge_external import kappa
    F, first, topics, qrels, _ = load_run(a.run); lam = json.loads((a.run / "report.json").read_text())["lambda"]
    clus = {q: t["disease"].lower() for q, t in topics.items()}; meta = json.loads((a.judge / "judge.json").read_text()); out = {}
    for m, info in meta["models"].items():
        L = defaultdict(dict)
        for r in csv.DictReader(open(a.judge / info["file"], encoding="utf-8-sig"), delimiter="\t"):
            L[r["qid"]][r["id"]] = int(r["grade"])
        J = [(qrels[q][d], g) for q, v in L.items() for d, g in v.items() if d in qrels[q]]
        human = {q: {d: qrels[q].get(d, 0) for d in v} for q, v in L.items()}
        res = {"judged_pairs": len(J), "exact": round(sum(x == y for x, y in J) / len(J), 4), "kappa_linear": kappa([x for x, _ in J], [y for _, y in J], "linear"),
               "human_dist": dict(Counter(x for x, _ in J)), "llm_dist": dict(Counter(y for _, y in J)), "contrasts": {}, "systems": {}}
        val = lambda s, R: {q: v for q in L if (r := ranking(F, first, q, s, lam)) and (v := ndcg(r, R[q])) is not None}
        for s in ("M1", "M3", "M5", "M6", "M7", "M9", "M9ev"):
            h, l = val(s, human), val(s, L)
            if h and l:
                res["systems"][s] = {"human": round(sum(h.values()) / len(h), 4), "llm": round(sum(l.values()) / len(l), 4)}
        for c in ("M7-M6", "M6-M5", "M7-M3", "M9-M3", "M9-M7", "M9ev-M9"):
            x, y = c.split("-"); res["contrasts"][c] = {}
            for nme, R in (("human", human), ("llm", L)):
                vx, vy = val(x, R), val(y, R); ks = [q for q in vx if q in vy]
                if ks:
                    res["contrasts"][c][nme] = cluster_test({q: vx[q] - vy[q] for q in ks}, clus)
        out[m] = res
        print(f"PMJUDGE {m} | n {res['judged_pairs']} exact {res['exact']} kw {res['kappa_linear']} | human {res['human_dist']} llm {res['llm_dist']} | {res['systems']}")
        for c, v in res["contrasts"].items():
            print(f"PMJUDGE {m} | {c} | " + " | ".join(f"{k} {r['delta']:+.4f} {r['ci95']}" for k, r in v.items()))
    dump(a.run / "judges.json", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("prepare"); p.add_argument("--out", type=Path, required=True); p.add_argument("--profile", default="pinned"); p.add_argument("--cache", type=Path)
    for c in ("llm", "analyse", "pairs", "judges"):
        p = s.add_parser(c); p.add_argument("--run", type=Path, required=True)
        if c == "llm":
            p.add_argument("--batch", type=int, default=8)
        if c == "judges":
            p.add_argument("--judge", type=Path, required=True)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "llm": cmd_llm, "analyse": cmd_analyse, "pairs": cmd_pairs, "judges": cmd_judges}[a.cmd](a)


if __name__ == "__main__":
    main()
