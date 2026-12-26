"""External check of the LLM relevance judge and of the text pipeline on a public test collection with human labels.

  python tools/judge_external.py prepare [--dataset beir/trec-covid] [--per-grade 6] [--depth 100]
  python tools/llm_judge.py --pairs results/<external run>/pairs.jsonl --domain "biomedicine (COVID-19)" --generic-rules --model ...
  python tools/judge_external.py score --ext results/<external run> --judge results/<judge run>

TREC-COVID (BEIR version: 171k CORD-19 abstracts, 50 topics, graded NIST labels 0/1/2, the same scale as ours).
prepare: BM25 over title + abstract, then the top 100 reranked by the cross-encoder of M3 (ms-marco-MiniLM-L6-v2) and by
bge-reranker-v2-m3; nDCG@10 of the three systems with the NIST labels (for comparison with published BEIR results);
pairs for the LLM judge = a stratified sample of NIST-labelled pairs (up to --per-grade per grade and topic, fixed seed)
plus the top 10 of every system. score: agreement of each LLM judge with NIST on the labelled pairs (exact, Cohen's and
linear-weighted kappa, binary kappa at >=1 and >=2, confusion) and the nDCG@10 of the systems with NIST labels versus
LLM labels (system order, per-topic Pearson r and Kendall tau). Prints EXTERNAL lines and writes summary.json.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import lines, new_run, read_json, save_json, save_lines, table, write_table  # noqa: E402

STOP = set("a an the of in on at to for from by with and or not no is are was were be been what which who how does do "
           "did that this these those as it its into about can".split())
TOK = re.compile(r"[a-z0-9]+")


def toks(text):
    return [t for t in TOK.findall((text or "").lower()) if t not in STOP]


def load_irds(dataset):
    import ir_datasets
    ds = ir_datasets.load(dataset)
    docs = {d.doc_id: {"title": getattr(d, "title", "") or "", "text": getattr(d, "text", "") or ""} for d in ds.docs_iter()}
    queries = {}
    for q in ds.queries_iter():
        queries[q.query_id] = {"question": getattr(q, "text", "") or "", "query": getattr(q, "query", "") or "",
                               "narrative": getattr(q, "narrative", "") or ""}
    qrels = defaultdict(dict)
    for r in ds.qrels_iter():
        if int(r.relevance) >= 0:
            qrels[r.query_id][r.doc_id] = int(r.relevance)
    return docs, queries, qrels


def load_hf(dataset):
    """BEIR copy on the Hugging Face hub (no narratives there)."""
    from datasets import load_dataset
    name = dataset.split("/")[-1]
    corpus = load_dataset(f"BeIR/{name}", "corpus")["corpus"]
    docs = {r["_id"]: {"title": r.get("title") or "", "text": r.get("text") or ""} for r in corpus}
    qs = load_dataset(f"BeIR/{name}", "queries")["queries"]
    queries = {r["_id"]: {"question": r["text"], "query": "", "narrative": ""} for r in qs}
    qrels = defaultdict(dict)
    for r in load_dataset(f"BeIR/{name}-qrels")["test"]:
        if int(r["score"]) >= 0:
            qrels[str(r["query-id"])][str(r["corpus-id"])] = int(r["score"])
    queries = {k: v for k, v in queries.items() if k in qrels}
    return docs, queries, qrels


def load(dataset):
    try:
        out = load_irds(dataset)
        print("source: ir_datasets", flush=True)
    except Exception as err:  # noqa: BLE001  (download host down, package missing)
        print(f"ir_datasets failed ({err}); trying the Hugging Face copy", flush=True)
        out = load_hf(dataset)
        print("source: Hugging Face BeIR (no narratives)", flush=True)
    docs, queries, qrels = out
    queries = {k: v for k, v in queries.items() if k in qrels}
    return docs, queries, qrels


def ndcg10(ranked, labels):
    dcg = sum((labels.get(d, 0)) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(labels.values(), reverse=True)[:10]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def rerank(model_name, queries, docs, cands, batch=32, max_length=512):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    out = {}
    for qid, ids in cands.items():
        q = queries[qid]["question"]
        scores = []
        for k in range(0, len(ids), batch):
            chunk = ids[k:k + batch]
            enc = tok([q] * len(chunk), [(docs[d]["title"] + ". " + docs[d]["text"]) for d in chunk], truncation=True,
                      max_length=max_length, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                logit = model(**enc).logits.float()
            scores += (logit[:, 0] if logit.shape[1] == 1 else logit[:, -1]).tolist()
        out[qid] = [d for _, d in sorted(zip(scores, ids), key=lambda x: -x[0])]
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None
    return out


def cmd_prepare(a):
    t0 = time.time()
    docs, queries, qrels = load(a.dataset)
    print(f"{a.dataset}: {len(docs)} documents, {len(queries)} topics, {sum(len(v) for v in qrels.values())} labels "
          f"({time.time() - t0:.0f}s)", flush=True)
    from rank_bm25 import BM25Okapi
    ids = list(docs)
    bm = BM25Okapi([toks(docs[d]["title"] + " " + docs[d]["text"]) for d in ids])
    cands = {}
    for qid, q in queries.items():
        s = bm.get_scores(toks(q["question"] + " " + q["query"]))
        top = sorted(range(len(ids)), key=lambda i: -s[i])[:a.depth]
        cands[qid] = [ids[i] for i in top]
    print(f"BM25 done ({time.time() - t0:.0f}s)", flush=True)
    systems = {"BM25": cands}
    systems["BM25+MiniLM-CE"] = rerank("cross-encoder/ms-marco-MiniLM-L6-v2", queries, docs, cands)
    systems["BM25+bge-reranker-v2-m3"] = rerank("BAAI/bge-reranker-v2-m3", queries, docs, cands, batch=16)
    print(f"rerankers done ({time.time() - t0:.0f}s)", flush=True)
    nist = {s: {q: ndcg10(r[q], qrels.get(q, {})) for q in queries} for s, r in systems.items()}
    rng = random.Random(2026)
    sample = set()
    for qid, lab in qrels.items():
        for g in (0, 1, 2):
            pool = sorted(d for d, v in lab.items() if v == g and d in docs)
            sample.update((qid, d) for d in rng.sample(pool, min(a.per_grade, len(pool))))
    top10 = {(q, d) for r in systems.values() for q in r for d in r[q][:10]}
    pairs = sorted(sample | top10)
    stage, dest = new_run("external")
    save_lines(stage / "pairs.jsonl", [{
        "qid": q, "id": d, "query": queries[q]["question"], "narrative": queries[q]["narrative"] or "(none)",
        "title": docs[d]["title"], "abstract": (docs[d]["text"][:1800] or "(no abstract)"), "excerpts": "(none)",
        "nist": qrels.get(q, {}).get(d), "in_sample": (q, d) in sample, "in_top10": (q, d) in top10} for q, d in pairs])
    write_table(stage / "runs.tsv", ["system", "qid", "rank", "id"],
                [{"system": s, "qid": q, "rank": i + 1, "id": d} for s, r in systems.items() for q in r for i, d in enumerate(r[q][:a.depth])])
    write_table(stage / "qrels_nist.tsv", ["qid", "id", "grade"],
                [{"qid": q, "id": d, "grade": g} for q, lab in qrels.items() for d, g in lab.items()])
    summ = {"dataset": a.dataset, "documents": len(docs), "topics": len(queries), "nist_labels": sum(len(v) for v in qrels.values()),
            "per_grade": a.per_grade, "depth": a.depth, "pairs": len(pairs), "sample_pairs": len(sample),
            "ndcg10_nist": {s: round(sum(v.values()) / len(v), 4) for s, v in nist.items()},
            "judged_at_10": {s: round(sum(d in qrels.get(q, {}) for q in r for d in r[q][:10]) / (10 * len(r)), 4)
                             for s, r in systems.items()},
            "seconds": round(time.time() - t0, 1)}
    save_json(stage / "prepare.json", summ)
    os.replace(stage, dest)
    for s, v in summ["ndcg10_nist"].items():
        print(f"EXTERNAL system {s} | nDCG@10 (NIST labels) {v:.3f} | judged@10 {summ['judged_at_10'][s]:.2f}")
    print(f"External run: {dest} ({len(pairs)} pairs for the judge)")


def kappa(a, b, weights=None):
    cats = sorted(set(a) | set(b))
    n = len(a)
    if n == 0:
        return None
    w = (lambda i, j: 1 - abs(i - j) / (max(cats) - min(cats) or 1)) if weights == "linear" else (lambda i, j: float(i == j))
    po = sum(w(x, y) for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[i] * cb[j] * w(i, j) for i in cats for j in cats) / n / n
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def corr(x, y):
    from scipy.stats import kendalltau, pearsonr
    return round(float(pearsonr(x, y)[0]), 4), round(float(kendalltau(x, y)[0]), 4)


def cmd_score(a):
    ext, jdir = Path(a.ext), Path(a.judge)
    pairs = {(p["qid"], p["id"]): p for p in lines(ext / "pairs.jsonl")}
    runs = defaultdict(lambda: defaultdict(list))
    for r in table(ext / "runs.tsv"):
        runs[r["system"]][r["qid"]].append(r["id"])
    nist = defaultdict(dict)
    for r in table(ext / "qrels_nist.tsv"):
        nist[r["qid"]][r["id"]] = int(r["grade"])
    jmeta = read_json(jdir / "judge.json")
    out = {"external_run": ext.name, "judge_run": jdir.name, "judges": {}}
    for model, m in jmeta["models"].items():
        llm = defaultdict(dict)
        for r in table(jdir / m["file"]):
            llm[r["qid"]][r["id"]] = int(r["grade"])
        def agree(keep):
            lab = [(nist[q][d], llm[q][d]) for (q, d), p in pairs.items() if keep(p) and d in nist.get(q, {}) and d in llm.get(q, {})]
            if not lab:
                return None
            h, l = [x for x, _ in lab], [y for _, y in lab]
            return {"pairs": len(lab), "exact": round(sum(x == y for x, y in lab) / len(lab), 4),
                    "kappa": kappa(h, l), "kappa_linear": kappa(h, l, "linear"),
                    "kappa_binary_ge1": kappa([int(x >= 1) for x in h], [int(y >= 1) for y in l]),
                    "kappa_binary_ge2": kappa([int(x >= 2) for x in h], [int(y >= 2) for y in l]),
                    "nist_dist": dict(Counter(h)), "llm_dist": dict(Counter(l)),
                    "confusion_nist_llm": dict(sorted(Counter(f"{x}-{y}" for x, y in lab).items()))}
        res = {"stratified_sample": agree(lambda p: p.get("in_sample")),
               "top10_judged": agree(lambda p: p.get("in_top10")),
               "unjudged_top10_llm": dict(Counter(llm[q][d] for (q, d), p in pairs.items()
                                                  if p.get("in_top10") and d not in nist.get(q, {}) and d in llm.get(q, {})))}
        sysres, xs, ys = {}, [], []
        for s, r in runs.items():
            a_ = {q: ndcg10(r[q], nist.get(q, {})) for q in r}
            b_ = {q: ndcg10(r[q], llm.get(q, {})) for q in r}
            sysres[s] = {"ndcg10_nist": round(sum(a_.values()) / len(a_), 4), "ndcg10_llm": round(sum(b_.values()) / len(b_), 4)}
            xs += [a_[q] for q in sorted(r)]; ys += [b_[q] for q in sorted(r)]
        res["systems"] = sysres
        res["order_nist"] = sorted(sysres, key=lambda s: -sysres[s]["ndcg10_nist"])
        res["order_llm"] = sorted(sysres, key=lambda s: -sysres[s]["ndcg10_llm"])
        res["per_topic_pearson"], res["per_topic_kendall"] = corr(xs, ys)
        out["judges"][model] = res
        for k in ("stratified_sample", "top10_judged"):
            v = res[k]
            if v:
                print(f"EXTERNAL judge {model} | {k} | n {v['pairs']} | exact {v['exact']:.3f} | kappa {v['kappa']} | kappa_lin "
                      f"{v['kappa_linear']} | kappa>=1 {v['kappa_binary_ge1']} | kappa>=2 {v['kappa_binary_ge2']} | "
                      f"NIST {v['nist_dist']} LLM {v['llm_dist']}")
        print(f"EXTERNAL judge {model} | per-topic nDCG@10 NIST vs LLM: r {res['per_topic_pearson']} tau "
              f"{res['per_topic_kendall']} | system order same {res['order_nist'] == res['order_llm']} | unjudged top10 LLM "
              f"{res['unjudged_top10_llm']}")
        for s, v in sysres.items():
            print(f"EXTERNAL ndcg {model} | {s} | NIST {v['ndcg10_nist']:.3f} | LLM {v['ndcg10_llm']:.3f}")
    save_json(ext / "summary.json", out)
    save_json(jdir / "external_summary.json", out)          # kept with the judge run (several judges per external run)
    print(f"External summary: {jdir / 'external_summary.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("prepare"); p.add_argument("--dataset", default="beir/trec-covid")
    p.add_argument("--per-grade", type=int, default=6); p.add_argument("--depth", type=int, default=100)
    c = s.add_parser("score"); c.add_argument("--ext", required=True); c.add_argument("--judge", required=True)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
