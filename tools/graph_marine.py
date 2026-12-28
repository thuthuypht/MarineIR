"""Graph-grounded condition checking on the MarineIR questions: the event index and the marine ontology take the place of PubTator 3.

  evidence --run RUN --out DIR                       conditions of every question and event-graph facts for its 100 candidates (CPU)
  chain    --out DIR --variant none|graph|rewired    condition-by-condition verification (tools/graph_rag.py, same model and prompt form)
  pairs    --run RUN --out DIR --labels JUDGE_DIR    top-ten papers without a label, for tools/llm_judge.py
  report   --run RUN --out DIR --labels DIR [...]    nDCG@10 (gain 2^g-1) on the test families and on all questions, family bootstrap

The marine labels come from LLM judges and are provisional; systems that use an LLM can be favoured by them.
"""
import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
import graph_rag as gr  # noqa: E402
from common import lines, table  # noqa: E402
from semantics import Ontology  # noqa: E402

GROUP = {"taxon": "taxa", "target_taxon": "taxa", "gear": "gears", "system": "systems", "quantity": "quantities"}
ACT = {"observation": "measured or sampled", "rearing": "reared", "transfer": "moved or supplied", "capture": "caught", "landing": "landed", "intended_capture": "targeted by a fishery"}
PLACE = {"observed_at": "observed or sampled in", "reared_at": "reared in", "origin": "supplied from", "destination": "moved to", "fished_in": "caught in", "landed_at": "landed in"}
SYSTEM = "You check whether a research paper satisfies the conditions of a literature search in fisheries and aquaculture. Be strict: a condition holds only if the paper itself supports it."


def pairs_of(out):
    """pairs.jsonl.gz, or pairs.jsonl: Kaggle unpacks .gz files of an uploaded archive."""
    p = out / "pairs.jsonl.gz"
    return gr.jl(p) if p.exists() else list(lines(out / "pairs.jsonl"))


class Names:
    def __init__(self, o):
        self.o = o

    def __call__(self, role, key):
        if role == "event_type":
            return ACT.get(key, key)
        n = self.o.names.get(GROUP.get(role, "regions"), {}).get(key)
        return n[0] if n else key.replace("_", " ")


def conditions(q, name):
    c = q.get("constraints") or {}; out = []; tx = name("taxon", c["taxon"]) if "taxon" in c else "the animals"
    if "taxon" in c:
        out.append(f"The paper reports its own results on {tx} or a member of this group.")
    if c.get("event_type") and "taxon" in c:
        out.append(f"In the paper, {tx} were {ACT.get(c['event_type'], c['event_type'])}.")
    for r, v in c.items():
        if r in PLACE:
            out.append(f"In the paper, {tx} were {PLACE[r]} {name(r, v)} or a place inside it.")
        elif r == "system":
            out.append(f"The animals were held in this system: {name(r, v)}.")
        elif r == "gear":
            out.append(f"The fishing gear was: {name(r, v)}.")
        elif r == "quantity":
            out.append(f"The paper measured: {name(r, v)}.")
    return out + [f"The paper answers the question: {q['query']}"]


def facts(o, name, c, events):
    """One line per condition with the best-supported value, then the single event that binds them, or what was found instead."""
    pos = [e for e in events if not e.get("negated")]; out = []
    for role, need in c.items():
        if role == "event_type":
            continue
        hit = Counter(); other = Counter()
        for e in pos:
            v = e["roles"].get(role)
            if v is None:
                continue
            p = o.path(role, v, need)
            if p:
                hit[tuple(p)] += 1
            else:
                other[v] += 1
        lab = role.replace("_", " ")
        if hit:
            p, n = min(hit.items(), key=lambda x: (len(x[0]), -x[1]))
            out.append((lab, f"{name(role, p[0])}" + (f" is part of {name(role, need)} ({' > '.join(name(role, x) for x in p)})" if len(p) > 1 else " is reported") + f" in {n} event{'s' if n > 1 else ''}"))
        elif other:
            out.append((lab, f"{name(role, need)} is not reported; the events name " + ", ".join(name(role, v) for v, _ in other.most_common(3))))
        else:
            out.append((lab, f"{name(role, need)} is not reported in any event"))
    if c:
        a = o.assess(c, events)
        if a["witness"]:
            out.append(("one event with all conditions", '"' + (a["witness"]["passage"] or "")[:260] + '"'))
        else:
            out.append(("one event with all conditions", "none found"))
    return out


def cmd_evidence(a):
    o = Ontology(); name = Names(o); a.out.mkdir(parents=True, exist_ok=True); ev = {r["id"]: r["events"] for r in lines(a.run / "events_h.jsonl")}
    Q = {}; rows = []
    for q in lines(a.run / "queries.jsonl"):
        Q[q["qid"]] = {"query": q["query"], "constraints": q.get("constraints") or {}, "conditions": conditions(q, name), "family": q.get("family"), "split": q.get("split")}
    for r in lines(a.run / "features.jsonl"):
        c = Q[r["qid"]]["constraints"]; rows.append({"qid": r["qid"], "id": r["id"], "base": r["base"], "ev": facts(o, name, c, ev.get(r["id"], []))})
    gr.pm.dump(a.out / "queries.json", Q); gr.save_jl(a.out / "pairs.jsonl.gz", rows)
    print("MARINE evidence", len(rows), "pairs |", "one-event witness:", sum(e[-1][1] != "none found" for e in (r["ev"] for r in rows) if e)); return rows


def prompt(q, doc, ev, abstract):
    g = f"\nFacts about this paper from an event graph of its full text (extracted automatically, may be incomplete):\n{ev}\n" if ev else ""
    return (f"Title: {doc['title']}\n\nAbstract: {abstract or '(no abstract)'}\n{g}\nCheck each statement against the paper:\n" + "\n".join(f"{i}. {c}" for i, c in enumerate(q["conditions"], 1)) +
            "\n\nAnswer every statement with Yes or No, one per line, in the form \"1: Yes\".")


def cmd_chain(a):
    Q = json.loads((a.out / "queries.json").read_text()); allrows = pairs_of(a.out); docs = {d["id"]: d for d in lines(a.run / "documents.jsonl")}; ev = {(r["qid"], r["id"]): r["ev"] for r in allrows}; by = defaultdict(list)
    for r in allrows:
        by[r["qid"]].append(r["id"])
    other = {}
    for q, ids in by.items():
        p = ids[:]; random.Random(q).shuffle(p); nxt = {x: p[(i + 1) % len(p)] for i, x in enumerate(p)}; other.update({(q, x): nxt[x] for x in ids})
    rows = gr.shard(allrows, a, "none in this run"); tok, model = gr.load_lm(a.model); seqs, places = [], []
    for r in rows:
        k = (r["qid"], r["id"]); d = docs[r["id"]]; e = {"none": "", "graph": gr.evidence_text(ev[k]), "rewired": gr.evidence_text(ev[(r["qid"], other[k])])}[a.variant]
        s, p = gr.chain_seq(tok, SYSTEM, prompt(Q[r["qid"]], d, e, gr.cut(tok, d.get("abstract") or "", a.max_doc)), len(Q[r["qid"]]["conditions"])); seqs.append(s); places.append(p)
    if a.shard == 0:
        print("MARINE prompt example:", tok.decode(seqs[0])[-1500:].replace("\n", " / "), flush=True)
    s = gr.slots(tok, model, seqs, places, gr.firsts(tok, [" Yes", "Yes"]), gr.firsts(tok, [" No", "No"]), a.batch)
    gr.pm.dump(a.out / f"chain_{a.variant}.{a.shard}.json", {"model": a.model, "scores": {f"{r['qid']}|{r['id']}": v for r, v in zip(rows, s)}}); print(f"MARINE CHAIN {a.variant} shard {a.shard}: {len(rows)} pairs")


def rankings(a):
    R = defaultdict(lambda: defaultdict(list))
    for r in table(a.run / "rankings.tsv"):
        if r["system"] in ("M3", "M4", "M6", "M7", "M9", "M9ev", "M7h"):
            R[r["system"]][r["qid"]].append((int(r["rank"]), r["id"]))
    R = {s: {q: [d for _, d in sorted(v)] for q, v in x.items()} for s, x in R.items()}; pos = {(q, d): i for q, l in R["M3"].items() for i, d in enumerate(l)}
    for v, n in (("none", "chain"), ("graph", "chain+graph"), ("rewired", "chain+rewired")):
        S = gr.merged(a.out, f"chain_{v}"); x = defaultdict(list)
        for k, s in S.items():
            q, d = k.split("|"); x[q].append((-sum(map(gr.logsig, s)), pos.get((q, d), 999), d))
        if x:
            R[n] = {q: [d for *_, d in sorted(l)] for q, l in x.items()}
    return R


def labels(dirs, col="phi"):
    L = defaultdict(dict)
    for p in dirs:
        for f in sorted(p.glob("qrels_*.tsv")):
            if col in f.name:
                for r in csv.DictReader(open(f, encoding="utf-8-sig"), delimiter="\t"):
                    L[r["qid"]][r["id"]] = int(r["grade"])
    return L


def cmd_pairs(a):
    import judging
    R = rankings(a); L = labels(a.labels, a.judge); Q = json.loads((a.out / "queries.json").read_text()); nar = {r["qid"]: r["relevance_en"] for r in table(ROOT / "data" / "queries" / "natural_relevance_en.csv")}
    need = sorted({(q, d) for s in ("chain", "chain+graph", "chain+rewired") if s in R for q, l in R[s].items() for d in l[:10] if d not in L[q]}); docs = judging.corpus_index(a.corpus, {d for _, d in need})
    with open(a.out / "judge_pairs.jsonl", "w", encoding="utf-8") as f:
        for q, i in need:
            d = docs[i]; ab = (d.get("abstract") or "").strip(); ab = ab if len(ab) <= 1800 else ab[:1800].rsplit(" ", 1)[0] + " ..."; ex = judging.snippets(d, Q[q]["query"])
            f.write(json.dumps({"qid": q, "id": i, "query": Q[q]["query"], "narrative": nar.get(q, "(none)"), "title": d.get("title", ""), "abstract": ab or "(no abstract)", "excerpts": " | ".join(ex) if ex else "(none)"}, ensure_ascii=False) + "\n")
    print("MARINE new pairs to label", len(need))


def cmd_report(a):
    R = rankings(a); L = labels(a.labels, a.judge); Q = json.loads((a.out / "queries.json").read_text()); g = lambda x: 2 ** x - 1

    def ndcg(ids, rel):
        z = sum(g(x) / math.log2(i + 2) for i, x in enumerate(sorted(rel.values(), reverse=True)[:10])); return sum(g(rel.get(d, 0)) / math.log2(i + 2) for i, d in enumerate(ids[:10])) / z if z else None
    fam = {q: v["family"] for q, v in Q.items()}; rep = {}
    for part, qs in (("test", [q for q in Q if Q[q]["split"] == "test"]), ("all", list(Q))):
        qs = [q for q in qs if any(L[q].values())]; N = {s: {q: ndcg(R[s][q], L[q]) for q in qs} for s in R}
        cov = {s: sum(d in L[q] for q in qs for d in R[s][q][:10]) / (10 * len(qs)) for s in R}
        for s in N:
            print(f"MARINE {a.judge} {part} | {s} | nDCG10 {sum(N[s].values()) / len(qs):.4f} | labelled {cov[s]:.3f}")
        for x, y in (("chain+graph", "chain"), ("chain+graph", "chain+rewired"), ("chain+graph", "M3"), ("chain+graph", "M7"), ("chain+graph", "M9"), ("chain", "M9")):
            if x in N and y in N:
                c = gr.pm.cluster_test({q: N[x][q] - N[y][q] for q in qs}, fam); rep[f"{part}|{x}-{y}"] = c; print(f"MARINE {a.judge} {part} | {x} - {y} | {c['delta']:+.4f} {c['ci95']} p {c['p']}")
    gr.pm.dump(a.out / f"report_{a.judge}.json", rep)


def cmd_gaps(a):
    """How often do the facts deny a condition of a paper that a judge calls relevant? (gaps of the event index)"""
    Q = json.loads((a.run / "queries.json").read_text()); P = pairs_of(a.run)
    for j in ("phi", "llama"):
        L = labels(a.labels, j)
        for g in (0, 1, 2):
            rows = [r for r in P if L[r["qid"]].get(r["id"]) == g and Q[r["qid"]]["constraints"]]
            print(f"GAPS {j} | grade {g} | papers {len(rows)} | a condition 'not reported' {sum(any('is not reported' in x for _, x in r['ev']) for r in rows) / len(rows):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = ap.add_subparsers(dest="cmd", required=True)
    for n in ("evidence", "chain", "pairs", "report", "gaps"):
        p = s.add_parser(n); p.add_argument("--run", type=Path, required=True); p.add_argument("--out", type=Path, required=n != "gaps")
        if n == "chain":
            p.add_argument("--variant", choices=("none", "graph", "rewired"), required=True); p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--batch", type=int, default=16); p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1); p.add_argument("--max-doc", type=int, default=512)
        if n in ("pairs", "report", "gaps"):
            p.add_argument("--labels", type=Path, nargs="+", required=True); p.add_argument("--judge", default="phi")
        if n == "pairs":
            p.add_argument("--corpus", type=Path, required=True)
    a = ap.parse_args(); globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
