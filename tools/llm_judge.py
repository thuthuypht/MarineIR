"""Graded relevance labels (0, 1, 2) from an instruction-tuned LLM, for evaluation pools or any list of pairs.

  python tools/llm_judge.py --pool annotations/<run>_k10_bg3 [--pool ...] --model <hf id> [--model ...]
  python tools/llm_judge.py --pairs pairs.jsonl --domain "biomedicine (COVID-19)" --model <hf id>

For each pair the model reads the information need, its relevance description (the grade-2 / grade-1 / grade-0
criteria written by the question's author; English translation in data/queries/natural_relevance_en.csv), general
assessment rules, the paper's title, its abstract (first 1,800 characters) and up to four body sentences that share
the most words with the need (the same excerpts the expert workbooks show; no ranking system is involved). The grade
is the most probable of the answer tokens "0", "1", "2" at the first answer position (no sampling); the three
probabilities are kept. Pools are de-duplicated by (qid, id). Models are loaded one after the other in float16 over
the available GPUs (or 4-bit with --4bit) and their download cache is removed after use.
Writes results/<ts>_judge_<id>/qrels_<model>.tsv (qid, id, grade, violation=unknown, p0, p1, p2) and judge.json.
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import digest, lines, new_run, read_json, save_json, table, write_table  # noqa: E402

RULES_MARINE = [
    "Only the paper's own study counts (data it collected or analysed); organisms, places or methods mentioned only in "
    "the introduction, the discussion or cited work do not make a paper relevant.",
    "When the information need names a broad group (a family, a genus, a large sea area), a paper about one species or "
    "sub-area in that group qualifies; when it names one species or place, other species or places do not.",
    "Reviews, models without real data and forecasts are at most grade 1 unless the relevance description allows them.",
    "Judge the holding system (pond, tank, cage, biofloc, recirculating system) from the physical description in the "
    "methods, not from the word the authors use.",
]
RULES_GENERIC = [
    "Judge only from the title, abstract and excerpts shown; do not assume content that is not stated.",
    "A paper that only mentions the topic in passing, without addressing the information need, is not relevant.",
]
SYSTEM = ("You are an expert assessor of scientific literature in {domain}. You judge how well a research paper meets an "
          "information need, applying its relevance description exactly.")
PROMPT = """Information need: {query}
Relevance description: {narrative}

Assessment rules:
{rules}

Paper title: {title}
Abstract: {abstract}
Excerpts from the paper: {excerpts}

Grade the paper: 2 = relevant (meets the grade-2 criteria), 1 = partly relevant (meets the grade-1 criteria), 0 = not relevant.
Answer with a single digit: 0, 1 or 2."""
ABSTRACT_MAX = 1800


PRIMER = "Grade:"


def parse_spec(spec):
    """'org/model[@4bit][#primed]' -> (hf id, 4-bit?, answer prefix). #primed writes "Grade:" at the start of the
    answer, so that the next token is the digit itself."""
    name, _, flags = spec.partition("#")
    name, _, q = name.partition("@")
    return name, q == "4bit", (PRIMER if flags == "primed" else "")


def tag(model):
    name, four, prefix = parse_spec(model)
    t = re.sub(r"[^A-Za-z0-9]+", "-", name.split("/")[-1]).strip("-").lower()
    return t + ("-4bit" if four else "") + ("-primed" if prefix else "")


def pool_pairs(pools, corpus, narr_file):
    """[(qid, id, prompt fields)] for the pairs of the pools (de-duplicated)."""
    import judging
    seen, pairs = set(), []
    queries, narr = {}, {r["qid"]: r["relevance_en"] for r in table(narr_file)}
    for pool in pools:
        meta = read_json(pool / "pool.json")
        run = ROOT / "results" / meta["run"]
        queries.update({q["qid"]: q["query"] for q in lines(run / "queries.jsonl")})
        for r in table(pool / "pool_ids.tsv"):
            k = (r["qid"], r["id"])
            if k not in seen:
                seen.add(k)
                pairs.append(k)
    docs = judging.corpus_index(corpus, {d for _, d in pairs})
    out = []
    for qid, did in pairs:
        d = docs[did]
        ab = (d.get("abstract") or "").strip()
        ab = ab if len(ab) <= ABSTRACT_MAX else ab[:ABSTRACT_MAX].rsplit(" ", 1)[0] + " ..."
        ex = judging.snippets(d, queries[qid])
        out.append({"qid": qid, "id": did, "query": queries[qid], "narrative": narr.get(qid, "(none)"),
                    "title": d.get("title", ""), "abstract": ab or "(no abstract)",
                    "excerpts": " | ".join(ex) if ex else "(none)"})
    return out


def drop(model_name):
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / ("models--" + model_name.replace("/", "--"))
    shutil.rmtree(cache, ignore_errors=True)


def judge(pairs, model_spec, domain, rules, batch, four_bit, keep_cache=False):
    """model_spec: one HF id, or several separated by commas (the first that loads and gives finite scores is used)."""
    from llm_common import answer_prefix, load, option_ids, option_logprobs
    sysmsg = SYSTEM.format(domain=domain)
    rtext = "\n".join(f"- {r}" for r in rules)
    prompts = [PROMPT.format(rules=rtext, **{k: p[k] for k in ("query", "narrative", "title", "abstract", "excerpts")})
               for p in pairs]
    model = None
    for spec in model_spec.split(","):
        model_name, four, prefix = parse_spec(spec)
        try:
            tok, model = load(model_name, four_bit=four_bit or four)
            ids = option_ids(tok, ["0", "1", "2"])
            prefix = answer_prefix(tok, prefix)
            if any(len(i) == 0 for i in ids):
                raise RuntimeError(f"option tokens {ids}")
            test = option_logprobs(tok, model, sysmsg, prompts[:2], ids, prefix=prefix)
            if any(math.isnan(x) or math.isinf(x) for r in test for x in r):
                raise RuntimeError(f"non-finite scores {test}")
            break
        except Exception as err:  # noqa: BLE001  (download, out of memory, float16 overflow)
            print(f"  {model_name} unusable: {err}", flush=True)
            model = None
            try:
                import gc, torch
                gc.collect(); torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            drop(model_name)
    if model is None:
        raise RuntimeError(f"no usable model in {model_spec}")
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    t0 = time.time()
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        for i, lp in zip(idx, option_logprobs(tok, model, sysmsg, [prompts[i] for i in idx], ids, prefix=prefix)):
            m = max(lp)
            ex = [math.exp(x - m) for x in lp]
            s = sum(ex)
            out[i] = [x / s for x in ex]
        if k // batch % 50 == 0:
            print(f"  {spec}: {k + len(idx)}/{len(prompts)} ({time.time() - t0:.0f}s)", flush=True)
    secs = time.time() - t0
    nan = sum(any(math.isnan(x) for x in o) for o in out)
    if nan:
        raise RuntimeError(f"{spec}: {nan} pairs with non-finite scores")
    del model
    try:
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    if not keep_cache:
        drop(model_name)                                       # two 8B models do not fit the disk together
    return spec, out, secs, sysmsg, (prompts[0] + ("\n\n[assistant answer starts with] " + prefix if prefix else "")) if prompts else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, action="append", default=[])
    ap.add_argument("--pairs", type=Path, help="JSONL with qid, id, query, narrative, title, abstract, excerpts")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--domain", default="fisheries and aquaculture")
    ap.add_argument("--generic-rules", action="store_true")
    ap.add_argument("--narratives", type=Path, default=ROOT / "data" / "queries" / "natural_relevance_en.csv")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--keep-cache", action="store_true", help="keep the downloaded model (judged again next)")
    a = ap.parse_args()
    if a.pairs:
        pairs = lines(a.pairs)
    else:
        import judging
        corpus = a.corpus or judging.default_corpus_file()
        pairs = pool_pairs(a.pool, corpus, a.narratives)
    rules = RULES_GENERIC if a.generic_rules else RULES_MARINE
    stage, dest = new_run("judge")
    info = {"pairs": len(pairs), "pools": [p.name for p in a.pool], "pairs_file": str(a.pairs) if a.pairs else None,
            "domain": a.domain, "rules": rules, "prompt_sha": digest([SYSTEM, PROMPT, rules]), "models": {}}
    used = []
    for spec in a.model:
        m, probs, secs, sysmsg, example = judge(pairs, spec, a.domain, rules, a.batch, a.four_bit, a.keep_cache)
        used.append(m)
        rows = []
        for p, pr in zip(pairs, probs):
            g = max(range(3), key=lambda j: pr[j])
            rows.append({"qid": p["qid"], "id": p["id"], "grade": g, "violation": "unknown",
                         "p0": round(pr[0], 4), "p1": round(pr[1], 4), "p2": round(pr[2], 4)})
        write_table(stage / f"qrels_{tag(m)}.tsv", ["qid", "id", "grade", "violation", "p0", "p1", "p2"], rows)
        from collections import Counter
        info["models"][m] = {"file": f"qrels_{tag(m)}.tsv", "seconds": round(secs, 1),
                             "grades": dict(Counter(r["grade"] for r in rows))}
        (stage / f"example_prompt_{tag(m)}.txt").write_text(sysmsg + "\n\n" + example, encoding="utf-8")
        print(f"JUDGE {m}: {info['models'][m]['grades']} in {secs:.0f}s", flush=True)
    if len(used) >= 2:                                         # agreement between judges + consensus labels
        from judge_external import kappa
        rows = {m: table(stage / info["models"][m]["file"]) for m in used}
        info["agreement"] = {}
        for i, m1 in enumerate(used):
            for m2 in used[i + 1:]:
                g1, g2 = [int(r["grade"]) for r in rows[m1]], [int(r["grade"]) for r in rows[m2]]
                info["agreement"][f"{tag(m1)}|{tag(m2)}"] = {
                    "exact": round(sum(x == y for x, y in zip(g1, g2)) / len(g1), 4), "kappa": kappa(g1, g2),
                    "kappa_linear": kappa(g1, g2, "linear"),
                    "kappa_binary_ge1": kappa([int(x >= 1) for x in g1], [int(y >= 1) for y in g2])}
                print(f"JUDGE agreement {tag(m1)} vs {tag(m2)}: {info['agreement'][f'{tag(m1)}|{tag(m2)}']}", flush=True)
        cons = []
        for j, base in enumerate(rows[used[0]]):
            pr = [sum(float(rows[m][j][f"p{g}"]) for m in used) / len(used) for g in range(3)]
            cons.append({"qid": base["qid"], "id": base["id"], "grade": max(range(3), key=lambda g: pr[g]), "violation": "unknown",
                         "p0": round(pr[0], 4), "p1": round(pr[1], 4), "p2": round(pr[2], 4)})
        write_table(stage / "qrels_consensus.tsv", ["qid", "id", "grade", "violation", "p0", "p1", "p2"], cons)
        from collections import Counter
        info["models"]["consensus"] = {"file": "qrels_consensus.tsv", "grades": dict(Counter(r["grade"] for r in cons)),
                                       "rule": "argmax of the mean of the judges' probabilities"}
        print(f"JUDGE consensus: {info['models']['consensus']['grades']}", flush=True)
    save_json(stage / "judge.json", info)
    os.replace(stage, dest)
    print(f"Judge run: {dest}")


if __name__ == "__main__":
    main()
