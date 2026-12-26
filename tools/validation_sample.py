"""Stratified sample of pooled pairs for the expert check of the LLM relevance labels (Part C3b).

  python tools/validation_sample.py --pool annotations/<run>_k10_bg3 --qrels results/<judge run>/qrels_<model>.tsv \
         --out <dir> [--per-grade 2:60,1:40,0:80] [--seed 2026]

Strata are the LLM grades; within a stratum pairs are drawn at random (fixed seed), so agreement over the whole pool
can be estimated with the stratum weights N_h / n_h that sample.tsv records. Writes two blinded workbooks in the same
format as the main round (C3b_KiemChung_ChuyenGia1.xlsx, ..._ChuyenGia2.xlsx; order shuffled per assessor, no system
or LLM information shown) and sample.tsv (qid, id, llm_grade, weight).
"""
import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import read_json, table, write_table  # noqa: E402
import judging  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--qrels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-grade", default="2:60,1:40,0:80")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    want = {int(k): int(v) for k, v in (x.split(":") for x in a.per_grade.split(","))}
    pooled = {(r["qid"], r["id"]) for r in table(a.pool / "pool_ids.tsv")}
    grade = {(r["qid"], r["id"]): int(r["grade"]) for r in table(a.qrels) if (r["qid"], r["id"]) in pooled}
    strata = defaultdict(list)
    for k, g in sorted(grade.items()):
        strata[g].append(k)
    rng = random.Random(a.seed)
    take, short = {}, 0
    for g in (2, 1):                                   # rare grades first; what they lack goes to grade 0
        n = min(want.get(g, 0), len(strata[g]))
        short += want.get(g, 0) - n
        take[g] = rng.sample(strata[g], n)
    take[0] = rng.sample(strata[0], min(want.get(0, 0) + short, len(strata[0])))
    rows, pairs = [], []
    for g, ks in take.items():
        w = len(strata[g]) / len(ks) if ks else 0
        for k in ks:
            rows.append({"qid": k[0], "id": k[1], "llm_grade": g, "weight": round(w, 4)})
            pairs.append(k)
    pairs.sort()
    run = ROOT / "results" / read_json(a.pool / "pool.json")["run"]
    queries = judging.run_queries(run)
    docs = judging.corpus_index(judging.default_corpus_file(), {d for _, d in pairs})
    narr = judging.narratives()
    a.out.mkdir(parents=True, exist_ok=True)
    for i in (1, 2):
        judging.write_book(a.out / f"C3b_KiemChung_ChuyenGia{i}.xlsx", pairs, queries, docs, narr, i, f"Chuyên gia {i}")
    write_table(a.out / "sample.tsv", ["qid", "id", "llm_grade", "weight"], sorted(rows, key=lambda r: (r["qid"], r["id"])))
    print(f"Validation sample: {len(pairs)} pairs ({dict(Counter(r['llm_grade'] for r in rows))}; pool strata "
          f"{ {g: len(v) for g, v in sorted(strata.items())} }) -> {a.out}")


if __name__ == "__main__":
    main()
