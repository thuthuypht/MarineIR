"""Check expert queries BEFORE any ranking: schema, splits by family, parsed conditions, ontology coverage.

  python tools/check_queries.py [--file data/queries/natural.csv]

It never ranks documents, so experts can run it while writing queries without seeing system output.
For each query it prints the conditions the system will use (manual constraints_json, or the parser) and flags:
  NO-CONDITIONS  the parser found no condition: M5-M8 return the text ranking for this query
  TAXON-INFERENCE the taxon is a genus/family: a witness may need taxonomic inference (M7 vs M6)
  SPATIAL         a place condition: containment inference may apply
  UNKNOWN-TERM    a Latin binomial or capitalised place that the ontology does not know (it will be ignored)
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ranking import read_queries  # noqa: E402
from semantics import Ontology  # noqa: E402

BINOMIAL = re.compile(r"(?<![.?!] )(?<!^)\b([A-Z][a-z]+ [a-z]{3,})\b")
COMMON = {"which", "what", "how", "where", "when", "who", "are", "is", "do", "does", "studies", "papers", "articles"}
PLACEISH = re.compile(r"\b(?:in|off|from|at|near|of) (?:the )?((?:[A-Z][a-z]+)(?: [A-Z][a-z]+)*)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "data" / "queries" / "natural.csv"))
    args = ap.parse_args()
    onto = Ontology()
    try:
        qs = read_queries(args.file, onto)
    except ValueError as err:
        sys.exit(f"ERROR: {err}")
    parents = set(onto.taxon_parent.values())
    flags_count, splits, fam_split = Counter(), Counter(), {}
    print(f"{len(qs)} queries in {args.file}\n")
    for q in qs:
        c = q["constraints"]
        flags = []
        if not c or set(c) == {"event_type"}:
            m0 = onto.mentions(q["query"])
            multi = [f"{g} ({', '.join(sorted({k for k, _, _ in m0[g]}))})" for g in ("taxa", "gears", "systems", "regions")
                     if len({k for k, _, _ in m0[g]}) > 1]
            flags.append("NO-CONDITIONS" + (": several values of " + "; ".join(multi) +
                                            " -> rephrase or write constraints_json" if multi else ""))
        tax = c.get("taxon") or c.get("target_taxon")
        if tax and tax in parents:
            flags.append("TAXON-INFERENCE")
        if any(r in c for r in ("observed_at", "reared_at", "fished_in", "landed_at", "origin", "destination")):
            flags.append("SPATIAL")
        m = onto.mentions(q["query"])
        found = {q["query"][a:b].lower() for g in m for _, a, b in m[g]}
        unknown = [t for t in BINOMIAL.findall(q["query"]) if t.split()[0].lower() not in COMMON
                   and t.lower() not in found and not any(t.lower() in f for f in found)]
        unknown += [t for t in PLACEISH.findall(q["query"]) if t.lower() not in found and not any(t.lower() in f for f in found)]
        if unknown:
            flags.append("UNKNOWN-TERM: " + ", ".join(sorted(set(unknown))))
        for f in flags:
            flags_count[f.split(":")[0]] += 1
        splits[(q["split"], q["kind"])] += 1
        fam_split[q["family"]] = q["split"]
        print(f"{q['qid']:<8} [{q['split']}/{q['kind']}, family {q['family']}] {q['query']}")
        print(f"         conditions ({q['constraint_source']}): {c or '{}'}" + (f"   <- {'; '.join(flags)}" if flags else ""))
    fams = Counter(fam_split.values())
    print("\nSummary")
    print("  queries by split/kind:", dict(splits))
    print("  families by split:", dict(fams))
    print("  flags:", dict(flags_count))
    nat_test = [q for q in qs if q["kind"] == "natural" and q["split"] == "test"]
    if len({q["family"] for q in nat_test}) < 8:
        print("  WARNING: fewer than 8 natural test families; the primary contrast will have little power.")
    if flags_count["NO-CONDITIONS"] > len(qs) / 3:
        print("  WARNING: more than a third of the queries have no condition the event matcher can use.")
    if not flags_count["TAXON-INFERENCE"]:
        print("  WARNING: no query asks for a genus or family; the inference contrast cannot be observed.")
    if not flags_count["SPATIAL"]:
        print("  NOTE: no place condition; spatial inference will not be tested.")


if __name__ == "__main__":
    main()
