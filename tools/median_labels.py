"""Median grade of several LLM label sets (a post-hoc robustness check) and pairwise agreement between them.

  python tools/median_labels.py --qrels results/<judge run>/qrels_a.tsv --qrels ... --out annotations/llmjudge/qrels_median.tsv

Writes qid, id, grade (median of the input grades), violation=unknown, and prints the pairwise exact agreement and
linear-weighted kappa and the share of pairs on which all label sets agree.
"""
import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import table, write_table  # noqa: E402
from judge_external import kappa  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qrels", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sets = [{(r["qid"], r["id"]): int(r["grade"]) for r in table(p)} for p in a.qrels]
    keys = sorted(set.intersection(*(set(s) for s in sets)))
    if any(len(s) != len(keys) for s in sets):
        raise SystemExit("the label sets cover different pairs")
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            x, y = [sets[i][k] for k in keys], [sets[j][k] for k in keys]
            print(f"MEDIAN agreement {a.qrels[i].parent.name}|{a.qrels[j].parent.name} | exact "
                  f"{sum(u == v for u, v in zip(x, y)) / len(x):.3f} | kappa_lin {kappa(x, y, 'linear')}")
    unan = sum(len({s[k] for s in sets}) == 1 for k in keys)
    rows = [{"qid": k[0], "id": k[1], "grade": int(statistics.median(s[k] for s in sets)), "violation": "unknown"} for k in keys]
    write_table(a.out, ["qid", "id", "grade", "violation"], rows)
    print(f"MEDIAN {len(keys)} pairs, unanimous {unan} ({100 * unan / len(keys):.1f}%) -> {a.out}")


if __name__ == "__main__":
    main()
