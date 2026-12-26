"""Zero-shot LLM reranker baseline (M9, and M9ev = M9 + event term) for a ranking run.

  python tools/llm_rerank.py --run results/<rank run> [--model Qwen/Qwen2.5-7B-Instruct] [--batch 4]

For every candidate of every query, an instruction-tuned LLM reads the question, the title and the abstract (first
1,500 characters) and answers whether the paper reports its own study that satisfies every condition of the
question; the score is the log-odds log P(Yes) - log P(No) at the first answer token (field 'llm_logit'; 'llm' is
the corresponding probability and 'llm_norm' the log-odds min-max scaled to [0, 1] within the question, which M9ev
adds to the event term on the scale of the text score). Probabilities alone underflow: with a strict question most
candidates get P(Yes) below 1e-6, and rounding them would leave M9 ordered by the text score. The candidate lists
and the text score of M3 are unchanged, so M9 reranks exactly the same top-100 candidates as M3-M8.
Writes a copy of the run (results/<ts>_rank_llm_<id>/) whose features.jsonl carries the field 'llm', whose
rankings.tsv also lists M9 and M9ev, and whose manifest lists M9; pooling (tools/judging.py build) and run.py
evaluate then include M9 and M9ev. Needs a GPU; a 7B model in float16 is split over two T4 cards.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import digest, lines, new_run, read_json, save_json, save_lines, table, write_table  # noqa: E402
from ranking import LLM, sorted_rows, system_score  # noqa: E402
from llm_common import load_with_fallback, option_ids, option_logprobs  # noqa: E402
import math  # noqa: E402

SYSTEM = "You are an expert in fisheries and aquaculture science who judges whether research papers answer a literature search."
PROMPT = ("Search question: {q}\n\nPaper title: {t}\n\nAbstract: {a}\n\n"
          "Does this paper report its own study that satisfies every condition of the search question "
          "(organism, activity, place, gear or holding system, and measurement, where the question names them)? "
          "Answer with Yes or No only.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--fallback", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=1500)
    a = ap.parse_args()
    src = Path(a.run)
    man = read_json(src / "manifest.json")
    if man.get("kind") != "rank":
        raise SystemExit("Choose a ranking run.")
    docs = {d["id"]: d for d in lines(src / "documents.jsonl")}
    queries = {q["qid"]: q for q in lines(src / "queries.jsonl")}
    feats = lines(src / "features.jsonl")
    t0 = time.time()
    model_name, tok, model = load_with_fallback([a.model, a.fallback])
    ids = option_ids(tok, ["Yes", "No"])
    print(f"model {model_name} loaded in {time.time() - t0:.0f}s; option ids {ids}", flush=True)
    prompts = []
    for r in feats:
        d = docs[r["id"]]
        ab = (d.get("abstract") or "").strip()
        ab = ab if len(ab) <= a.max_chars else ab[:a.max_chars].rsplit(" ", 1)[0] + " ..."
        prompts.append(PROMPT.format(q=queries[r["qid"]]["query"], t=d.get("title", ""), a=ab or "(no abstract)"))
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))    # length-sorted batches: little padding
    out = [None] * len(prompts)
    t1 = time.time()
    for k in range(0, len(order), a.batch):
        idx = order[k:k + a.batch]
        for i, lp in zip(idx, option_logprobs(tok, model, SYSTEM, [prompts[i] for i in idx], ids)):
            out[i] = lp[0] - lp[1]                                       # log-odds of Yes against No
        if k // a.batch % 100 == 0:
            print(f"  {k + len(idx)}/{len(prompts)} scored ({time.time() - t1:.0f}s)", flush=True)
    if any(s is None or s != s for s in out):
        raise SystemExit("some candidates have no score")
    stage, dest = new_run("rank_llm")
    for f in src.iterdir():
        if f.is_file() and f.name not in ("features.jsonl", "manifest.json", "rankings.tsv"):
            shutil.copyfile(f, stage / f.name)
    lo, hi = {}, {}
    for r, x in zip(feats, out):
        lo[r["qid"]] = min(lo.get(r["qid"], x), x); hi[r["qid"]] = max(hi.get(r["qid"], x), x)
    sig = lambda x: 1 / (1 + math.exp(-x)) if x > -700 else 0.0
    rows = [dict(r, llm_logit=round(x, 4), llm=sig(x),
                 llm_norm=round((x - lo[r["qid"]]) / (hi[r["qid"]] - lo[r["qid"]]), 6) if hi[r["qid"]] > lo[r["qid"]] else 0.0)
            for r, x in zip(feats, out)]
    save_lines(stage / "features.jsonl", rows)
    ranks = table(src / "rankings.tsv") if (src / "rankings.tsv").exists() else []
    by_q = {}
    for r in rows:
        by_q.setdefault(r["qid"], []).append(r)
    for qid, group in by_q.items():
        for s in LLM:
            for j, r in enumerate(sorted_rows(group, s, man["weight"], man.get("mu", 1.0)), 1):
                ranks.append({"qid": qid, "system": s, "rank": j, "id": r["id"],
                              "score": system_score(r, s, man["weight"], man.get("mu", 1.0)),
                              "candidate_rank": r["candidate_rank"]})
    if ranks:
        write_table(stage / "rankings.tsv", list(ranks[0].keys()), ranks)
    man2 = dict(man)
    man2["systems_available"] = list(dict.fromkeys(list(man.get("systems_available", [])) + ["M9"]))
    man2["llm_reranker"] = {"model": model_name, "source_run": src.name, "prompt_sha": digest([SYSTEM, PROMPT]),
                            "max_chars": a.max_chars, "pairs": len(out), "seconds": round(time.time() - t1, 1),
                            "input": "question, title and abstract; log P(Yes) - log P(No) at the first answer token",
                            "logit_quantiles": [round(sorted(out)[int(q * (len(out) - 1))], 3) for q in (0, .1, .5, .9, 1)]}
    save_json(stage / "manifest.json", man2)
    os.replace(stage, dest)
    print(f"LLM reranker run: {dest} ({len(out)} pairs, {time.time() - t1:.0f}s)")


if __name__ == "__main__":
    main()
