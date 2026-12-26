"""Sampling frame of a role sheet, for population-weighted recall of the rules.

  python tools/role_sampling.py --sheet results/<run>_role_sheet_<id>/role_annotation.csv
                                --corpus data/corpora/<corpus>/documents.jsonl --run results/<rank run>
                                [--out annotations/roles/role_sampling.json]

annotate-roles takes up to N Methods/Results sentences with an ontology mention per article and puts sentences in
which the rules found an event first. Rule-positive sentences are therefore over-represented, which inflates recall
measured on the sample (the rules cannot recall anything in a rule-negative sentence). This script counts, for every
sampled article, the candidate sentences with and without a rule event and lists which sampled sentences had one, so
that tools/role_summary.py can weight each sentence by the inverse of its sampling fraction.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import lines, table  # noqa: E402
from roles import sentences  # noqa: E402
from semantics import Ontology  # noqa: E402

GROUPS = ("taxa", "regions", "gears", "systems", "generic", "anaphors")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "annotations" / "roles" / "role_sampling.json")
    args = ap.parse_args()
    rows = table(args.sheet)
    docs = {r["doc"] for r in rows}
    sampled = {"|".join(r["unit"].split("|")[:2]) for r in rows}
    onto = Ontology()
    event_at = set()
    for rec in lines(args.run / "events.jsonl"):
        if rec["id"] in docs:
            for e in rec["events"]:
                event_at.add(f"{rec['id']}|p{e.get('paragraph')}.s{e.get('sentence')}")
    frame = {}
    for d in lines(args.corpus):
        if d["id"] not in docs:
            continue
        pos = neg = 0
        for i, p in enumerate(d["paragraphs"]):
            if p["type"] not in ("methods", "results"):
                continue
            for j, (_, _, s) in enumerate(sentences(p["text"]), 1):
                m = onto.mentions(s)
                if any(m[g] for g in GROUPS):
                    if f"{d['id']}|p{i + 1}.s{j}" in event_at:
                        pos += 1
                    else:
                        neg += 1
        frame[d["id"]] = {"candidates_with_rule_event": pos, "candidates_without": neg}
    missing = docs - set(frame)
    if missing:
        sys.exit(f"{len(missing)} sheet articles are not in the corpus file")
    out = {"sheet": str(args.sheet), "corpus": str(args.corpus.parent.name), "run": args.run.name,
           "articles": frame, "sampled_sentences": len(sampled),
           "sampled_with_rule_event": sorted(s for s in sampled if s in event_at)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    tot_p = sum(v["candidates_with_rule_event"] for v in frame.values())
    tot_n = sum(v["candidates_without"] for v in frame.values())
    print(f"{len(frame)} articles: {tot_p} candidate sentences with a rule event, {tot_n} without "
          f"({tot_p / max(tot_p + tot_n, 1):.1%}); sample: {len(out['sampled_with_rule_event'])}/{len(sampled)} with a rule event")
    print("->", args.out)


if __name__ == "__main__":
    main()
