"""Uniform supplementary role sheet: sentences drawn at random, without preference for rule-positive ones.

  python tools/uniform_sheet.py --base results/<run>_role_sheet_<id>/role_annotation.csv
                                --corpus data/corpora/<corpus>/documents.jsonl --run results/<rank run>
                                [--split test] [--per-article 8] [--seed 2027]

The first role sheet puts sentences in which the rules found an event first, so recall measured on it is optimistic.
This sheet takes, in every article of the base sheet's chosen split, a uniform random sample of the candidate
Methods/Results sentences (an ontology mention, as before) that were NOT already in the base sheet. Rules and the
learned classifier can then be scored on an unbiased sample of held-out sentences.
Output: results/<ts>_role_sheet_uniform_<id>/role_annotation.csv (same columns as the base sheet; unit ids are
compatible) and role_sheet.json with the sampling frame.
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import lines, new_run, save_json, table, write_table  # noqa: E402
from roles import GROUP_ROLE, rule_label, sentences, split_of  # noqa: E402
from semantics import Ontology  # noqa: E402

GROUPS = ("taxa", "regions", "gears", "systems", "generic", "anaphors")


def build(base, corpus, run, split, per_article, seed):
    base_rows = table(base)
    docs = sorted({r["doc"] for r in base_rows if r["split"] == split})
    taken = {"|".join(r["unit"].split("|")[:2]) for r in base_rows}
    events = {r["id"]: r["events"] for r in lines(Path(run) / "events.jsonl") if r["id"] in set(docs)}
    onto = Ontology()
    rng = random.Random(seed)
    rows, frame = [], {}
    by_id = {d["id"]: d for d in lines(corpus) if d["id"] in set(docs)}
    for did in docs:
        d = by_id[did]
        cands = []
        for i, p in enumerate(d["paragraphs"]):
            if p["type"] not in ("methods", "results"):
                continue
            sents = sentences(p["text"])
            for j, (s0, _, s) in enumerate(sents, 1):
                m = onto.mentions(s)
                ments = [(g, k, a, b) for g in GROUPS for k, a, b in m[g]]
                if ments and f"{did}|p{i + 1}.s{j}" not in taken:
                    cands.append((i, j, s0, s, ments, sents))
        chosen = rng.sample(cands, min(per_article, len(cands)))
        frame[did] = {"candidates_not_in_base": len(cands), "sampled": len(chosen)}
        for i, j, s0, s, ments, sents in sorted(chosen, key=lambda c: (c[0], c[1])):
            for g, k, a, b in ments:
                span = [s0 + a, s0 + b]
                label, source = rule_label(events.get(did, []), i + 1, j, span)
                rows.append({"unit": f"{did}|p{i + 1}.s{j}|{span[0]}-{span[1]}", "doc": did, "split": split_of(did),
                             "section": d["paragraphs"][i]["section"], "previous": sents[j - 2][2] if j > 1 else "",
                             "sentence": s[:a] + "⟦" + s[a:b] + "⟧" + s[b:], "next": sents[j][2] if j < len(sents) else "",
                             "mention": s[a:b], "mention_type": GROUP_ROLE[g], "normalized": k,
                             "rule_label": label, "rule_source": source,
                             "gold_label": "", "gold_negated": "", "link_correct": "", "notes": ""})
    return rows, frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-article", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    rows, frame = build(a.base, a.corpus, a.run, a.split, a.per_article, a.seed)
    if not rows:
        sys.exit("No candidate sentences left to sample.")
    stage, dest = new_run("role_sheet_uniform")
    write_table(stage / "role_annotation.csv", list(rows[0]), rows)
    save_json(stage / "role_sheet.json", {"base": str(a.base), "run": a.run.name, "corpus": a.corpus.parent.name,
                                          "split": a.split, "per_article": a.per_article, "seed": a.seed,
                                          "articles": frame, "units": len(rows),
                                          "rule_positive_units": sum(r["rule_label"] != "none" for r in rows)})
    import os
    os.replace(stage, dest)
    print(f"Uniform sheet: {dest / 'role_annotation.csv'} ({len(rows)} mentions in "
          f"{sum(v['sampled'] for v in frame.values())} sentences from {len(frame)} articles)")


if __name__ == "__main__":
    main()
