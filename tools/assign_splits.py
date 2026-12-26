"""Assign expert query families to train/dev/test by a seeded, stratified draw (Part C of the expert guide).

  python tools/assign_splits.py [--queries data/queries/natural.csv] [--families data/queries/natural_families.csv]

natural_families.csv has two columns, family,stratum (one row per family), written by the coordinator.
Families are grouped by stratum, shuffled within each stratum, and dealt in blocks of 10 (5 test, 3 train, 2 dev),
so every stratum gets about half of its families in test. Run once, before any ranking; the draw is logged.
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = ["test", "train", "test", "dev", "test", "train", "test", "dev", "test", "train"]
COLS = ["qid", "family", "split", "kind", "query", "constraints_json"]


def assign(queries, families, seed, log):
    with open(families, encoding="utf-8-sig", newline="") as f:
        stratum = {r["family"].strip(): r["stratum"].strip() for r in csv.DictReader(f)}
    with open(queries, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    fams = {r["family"].strip() for r in rows}
    if set(stratum) != fams:
        raise SystemExit(f"natural_families.csv must list exactly the query families; missing {sorted(fams - set(stratum))}, "
                         f"extra {sorted(set(stratum) - fams)}")
    if any((r.get("split") or "").strip() for r in rows):
        raise SystemExit("Splits are already assigned; the draw is done once. Clear the split column only if no ranking was run.")
    rng = random.Random(seed)
    order = []
    for s in sorted(set(stratum.values())):
        group = sorted(x for x, v in stratum.items() if v == s)
        rng.shuffle(group)
        order += group
    k = rng.randrange(len(BLOCK))
    block = BLOCK[k:] + BLOCK[:k]
    split = {fam: block[i % len(block)] for i, fam in enumerate(order)}
    for r in rows:
        r["family"] = r["family"].strip()
        r["split"], r["kind"] = split[r["family"]], "natural"
    with open(queries, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    Path(log).write_text(f"seed {seed}, offset {k}\n" + "\n".join(f"{x}\t{stratum[x]}\t{split[x]}" for x in sorted(split)) + "\n",
                         encoding="utf-8")
    print("families by split:", dict(Counter(split.values())))
    print("by stratum:", dict(Counter((stratum[x], split[x]) for x in split)))
    return split


def main():
    q = ROOT / "data" / "queries"
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=q / "natural.csv")
    ap.add_argument("--families", type=Path, default=q / "natural_families.csv")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--log", type=Path, default=q / "natural_split_seed.txt")
    a = ap.parse_args()
    assign(a.queries, a.families, a.seed, a.log)


if __name__ == "__main__":
    main()
