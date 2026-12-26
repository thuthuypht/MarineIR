"""Blinded eligibility audit of the frozen corpus (Part B of the expert guide).

  python tools/audit_sample.py [--corpus data/corpora/pmc498_accd9e_cf6ccbb7] [--seed 2026]
  python tools/audit_sample.py --compare [--sheet annotations/audit/B_KiemTra_Corpus.xlsx]

Sample: 30 included articles + 30 PubMed-route exclusions (15 out of scope, 10 stratum terms, 5 secondary/type).
eligibility_audit.csv (for the expert) has no decision and is shuffled; eligibility_key.csv stays with the coordinator.
The expert judges the intended criteria from the article itself, so disagreements estimate the error of the lexical filter.
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "annotations" / "audit"
QUESTIONS = ["q1_primary", "q2_topic", "q3_disease_or_lab_focus", "q4_methods", "expert_decision", "note"]
EXCLUDED_SAMPLE = ((("out of scope",), 15), (("stratum terms",), 10), (("secondary study", "article type"), 5))


def rd(path, **kw):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, **kw))


def write(path, rows, cols):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sample(corpus, seed, out, n_included=30, write_files=True):
    rng = random.Random(seed)
    rows = [dict(pmcid=r["id"], doi=r["doi"], title=r["title"], url=r["url"], decision="include", reason="")
            for r in rng.sample(rd(corpus / "attribution.csv"), n_included)]
    exc = [r for r in rd(corpus / "excluded.tsv", delimiter="\t") if not r["reason"].startswith("pmc route:")]
    for prefixes, n in EXCLUDED_SAMPLE:
        pool = [r for r in exc if r["reason"].startswith(prefixes)]
        rows += [dict(pmcid=r["pmcid"], doi=r["doi"], title=r["title"], decision="exclude", reason=r["reason"],
                      url=f"https://pmc.ncbi.nlm.nih.gov/articles/{r['pmcid']}/" if r["pmcid"] else f"https://doi.org/{r['doi']}")
                 for r in rng.sample(pool, min(n, len(pool)))]
    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["item"] = f"E{i:02d}"
    if not write_files:
        return rows
    out.mkdir(parents=True, exist_ok=True)
    write(out / "eligibility_audit.csv", rows, ["item", "title", "url"] + QUESTIONS)
    write(out / "eligibility_key.csv", rows, ["item", "pmcid", "doi", "decision", "reason"])
    print(f"{len(rows)} items (seed {seed}) -> {out}")
    return rows


def read_returned(path):
    """The expert's sheet: the CSV written by sample(), or the Excel workbook of the expert package (sheet Audit)."""
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        ws = load_workbook(path, read_only=True, data_only=True)["Audit"]
        it = ws.iter_rows(values_only=True)
        head = [str(h) for h in next(it)]
        rows = [{h: ("" if v is None else str(v).strip()) for h, v in zip(head, vals)} for vals in it]
        return {r["item"]: r for r in rows if r.get("item")}
    return {r["item"]: r for r in rd(path)}


def compare(out, sheet=None):
    a = read_returned(sheet or out / "eligibility_audit.csv")
    k = {r["item"]: r for r in rd(out / "eligibility_key.csv")}
    expert = {i: (a[i].get("expert_decision") or "").strip().lower() for i in k}
    missing = [i for i in k if expert[i] not in ("include", "exclude")]
    if missing:
        print("WARNING: no valid expert_decision for", ", ".join(missing))
    pairs = Counter((k[i]["decision"], expert[i]) for i in k)
    agree = sum(k[i]["decision"] == expert[i] for i in k)
    print("system -> expert:", dict(pairs))
    print(f"agreement: {agree} / {len(k)}")
    for i in sorted(k):
        if k[i]["decision"] != expert[i]:
            print(i, k[i]["pmcid"] or k[i]["doi"], k[i]["decision"], k[i]["reason"], "| expert:", expert[i], a[i].get("note", ""))
    return pairs, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "corpora" / "pmc498_accd9e_cf6ccbb7")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--compare", action="store_true", help="compare the returned expert sheet with the key")
    ap.add_argument("--sheet", type=Path, help="returned sheet (.xlsx or .csv); default <out>/eligibility_audit.csv")
    args = ap.parse_args()
    compare(args.out, args.sheet) if args.compare else sample(args.corpus, args.seed, args.out)


if __name__ == "__main__":
    main()
