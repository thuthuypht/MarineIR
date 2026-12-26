"""Every role unit of a ranking run's corpus: one row per ontology mention in a Methods/Results sentence.

  python tools/corpus_units.py --run results/<rank run> [--max-docs N]

Same columns as the expert role sheets (role_annotation.csv; gold columns empty) and the same unit identifiers, so
that tools/train_roles.py --extra-sheet and tools/role_combine.py --extra-sheet label it like the uniform sample.
Generic nouns and anaphors ("the fish", "larvae") that the rules did not link get a value only when exactly one
compatible taxon is in scope, with the extractor's own scopes (earlier sentences of the paragraph, earlier
paragraphs, then title and abstract); the scope is written to 'notes' (resolved:<scope>) and the taxon to
'normalized'. Unresolvable generic mentions are left out (their value is unknown).
Writes results/<ts>_role_units_<id>/role_annotation.csv and role_units.json.
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import filehash, lines, new_run, read_json, save_json, write_table  # noqa: E402
from roles import GROUP_ROLE, rule_label, split_of  # noqa: E402
from semantics import MULTI_SPECIES, Ontology, sentences  # noqa: E402
import re  # noqa: E402

COLS = ["unit", "doc", "split", "section", "previous", "sentence", "next", "mention", "mention_type", "normalized",
        "rule_label", "rule_source", "gold_label", "gold_negated", "link_correct", "notes"]


def corpus_of(man):
    for cand in (ROOT / "data" / "corpora").glob("*/documents.jsonl"):
        if filehash(cand) == man["corpus_sha256"]:
            return cand
    raise SystemExit("Corpus of this run not found under data/corpora.")


def resolve(onto, key, sentence, history, focal, i, j):
    """(taxon, scope) for a generic mention when exactly one compatible taxon is in scope, else (None, reason)."""
    if re.search(MULTI_SPECIES, sentence.lower()):
        return None, "multi_species"
    hint = onto.generic.get(key)
    scopes = (("linked-paragraph", [h[0] for h in history if h[1] == i and h[2] < j]),
              ("linked-section", [h[0] for h in history if h[1] < i]),
              ("linked-document", list(focal)))
    for scope, vals in scopes:
        cands = sorted({v for v in vals if onto.compatible_taxon(v, hint)})
        if len(cands) == 1 and not cands[0].startswith("unknown:"):
            return cands[0], scope
        if cands:
            return None, "ambiguous"
    return None, "no_taxon_in_scope"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--max-docs", type=int, default=0, help="first N documents only (tests)")
    a = ap.parse_args()
    man = read_json(a.run / "manifest.json")
    docs = lines(corpus_of(man))
    if a.max_docs:
        docs = docs[:a.max_docs]
    events = {r["id"]: r["events"] for r in lines(a.run / "events.jsonl")}
    onto = Ontology()
    rows, skipped = [], Counter()
    for d in docs:
        evs = events.get(d["id"], [])
        focal = onto._focal_taxa(d)
        history = []                       # (taxon, paragraph, sentence) of explicit mentions, in reading order
        for i, p in enumerate(d["paragraphs"]):
            if p["type"] not in ("methods", "results"):
                continue
            sents = sentences(p["text"])
            for j, (s0, s1, s) in enumerate(sents, 1):
                m = onto.mentions(s)
                for g in ("taxa", "regions", "gears", "systems", "generic", "anaphors"):
                    for k, x, y in m[g]:
                        span = [s0 + x, s0 + y]
                        label, source = rule_label(evs, i + 1, j, span)
                        note, value = "", k
                        if g in ("generic", "anaphors") and label == "none":
                            value, note = resolve(onto, k, s, history, focal, i, j)
                            if value is None:
                                skipped["generic_" + note] += 1
                                continue
                            note = "resolved:" + note
                        rows.append({"unit": f"{d['id']}|p{i+1}.s{j}|{span[0]}-{span[1]}", "doc": d["id"],
                                     "split": split_of(d["id"]), "section": p["section"],
                                     "previous": sents[j - 2][2] if j > 1 else "",
                                     "sentence": s[:x] + "⟦" + s[x:y] + "⟧" + s[y:],
                                     "next": sents[j][2] if j < len(sents) else "", "mention": s[x:y],
                                     "mention_type": GROUP_ROLE[g], "normalized": value, "rule_label": label,
                                     "rule_source": source, "gold_label": "", "gold_negated": "", "link_correct": "",
                                     "notes": note})
                history.extend((k, i, j) for k, _, _ in m["taxa"])
    stage, dest = new_run("role_units")
    write_table(stage / "role_annotation.csv", COLS, rows)
    save_json(stage / "role_units.json", {"run": a.run.name, "documents": len(docs), "units": len(rows),
                                          "units_with_rule_role": sum(r["rule_label"] != "none" for r in rows),
                                          "by_type": dict(Counter(r["mention_type"] for r in rows)),
                                          "skipped": dict(skipped)})
    os.replace(stage, dest)
    print(f"Corpus units: {dest / 'role_annotation.csv'} ({len(rows)} units in {len(docs)} documents)")


if __name__ == "__main__":
    main()
