"""Expert check of the LLM relevance labels on the stratified validation sample (Part C3b).

  python tools/validation_score.py --a C3b_KiemChung_ChuyenGia1.xlsx --b C3b_KiemChung_ChuyenGia2.xlsx \
         --sample annotations/c3b_validation/sample.tsv [--qrels NAME=qrels.tsv ...] [--adjudicated C3b_BatDong.xlsx] --out DIR

The sample (tools/validation_sample.py) holds 180 pooled pairs drawn at random within the strata of the primary judge's
grade; sample.tsv gives each pair's primary grade and stratum weight N_h / n_h. The script
  1. reads both returned workbooks, checks values and completeness, and records file metadata (who saved the file, when)
     next to the agreement figures, so that the provenance of the labels can be reported;
  2. computes agreement between the experts (exact, Cohen's and linear-weighted kappa) and writes the adjudication
     workbook C3b_BatDong.xlsx for the pairs on which they differ (to be completed jointly by both experts);
  3. with the adjudicated workbook (or, before adjudication, on the pairs where the experts agree), compares every LLM
     label set (the primary judge from sample.tsv, others with --qrels) with the expert labels: per-pair agreement in the
     sample and, with the stratum weights, estimates for the whole pool (weighted confusion matrix, weighted kappa, share of
     pooled pairs that the experts grade 1 or 2 for each LLM grade).
Prints VALID lines and writes DIR/validation.json.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import table  # noqa: E402
import judging  # noqa: E402


def kappa_from(conf, weights="none"):
    """Cohen's kappa from a (possibly weighted) 3x3 confusion dict {(i, j): count}."""
    n = sum(conf.values())
    if not n:
        return None
    w = (lambda i, j: 1 - abs(i - j) / 2) if weights == "linear" else (lambda i, j: float(i == j))
    po = sum(c * w(i, j) for (i, j), c in conf.items()) / n
    ra = Counter(); cb = Counter()
    for (i, j), c in conf.items():
        ra[i] += c; cb[j] += c
    pe = sum(ra[i] * cb[j] * w(i, j) for i in range(3) for j in range(3)) / n / n
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def compare(ref, lab, keys, weight):
    """Agreement of label set `lab` with reference `ref` on `keys`: in the sample and weighted to the pool."""
    conf, wconf = Counter(), Counter()
    for k in keys:
        conf[(ref[k], lab[k])] += 1
        wconf[(ref[k], lab[k])] += weight[k]
    n, W = sum(conf.values()), sum(wconf.values())
    per = {}
    for g in range(3):
        row = {e: wconf[(e, g)] for e in range(3)}
        tot = sum(row.values())
        if tot:
            per[str(g)] = {"pairs": sum(conf[(e, g)] for e in range(3)), "expert_ge1": round((row[1] + row[2]) / tot, 3),
                           "expert_2": round(row[2] / tot, 3), "expert_0": round(row[0] / tot, 3)}
    return {"pairs": n,
            "sample": {"exact": round(sum(c for (i, j), c in conf.items() if i == j) / n, 4) if n else None,
                       "kappa": kappa_from(conf), "kappa_linear": kappa_from(conf, "linear"),
                       "confusion_expert_llm": {f"{i}-{j}": conf[(i, j)] for i in range(3) for j in range(3)}},
            "pool_estimate": {"exact": round(sum(c for (i, j), c in wconf.items() if i == j) / W, 4) if W else None,
                              "kappa": kappa_from(wconf), "kappa_linear": kappa_from(wconf, "linear"),
                              "expert_grade_share": {str(e): round(sum(c for (i, j), c in wconf.items() if i == e) / W, 4)
                                                     for e in range(3)} if W else None,
                              "by_llm_grade": per}}


def provenance(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    p = wb.properties
    fmt = lambda d: d.isoformat() if isinstance(d, datetime) else d  # noqa: E731
    return {"file": Path(path).name, "creator": p.creator, "last_modified_by": p.lastModifiedBy, "created": fmt(p.created),
            "modified": fmt(p.modified), "application": getattr(wb, "_application", None)}


def adjudicated(path, a, b):
    """Final grade per pair: the agreed grade, or final_grade from the adjudication workbook."""
    from openpyxl import load_workbook
    ws = load_workbook(path, data_only=True)["BatDong"]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    fin = {}
    for r in rows[1:]:
        d = dict(zip(head, r))
        if d.get("id"):
            g = str(d.get("final_grade") or "").strip().removesuffix(".0")
            if g not in ("0", "1", "2"):
                raise SystemExit(f"adjudication incomplete: {d.get('qid')} {d.get('id')} final_grade={g!r}")
            fin[(str(d["qid"]), str(d["id"]))] = int(g)
    out = {}
    for k in a:
        if a[k]["grade"] == b[k]["grade"]:
            out[k] = int(a[k]["grade"])
        elif k in fin:
            out[k] = fin[k]
        else:
            raise SystemExit(f"pair {k} differs between the experts but is missing from the adjudication workbook")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--sample", type=Path, default=ROOT / "annotations" / "c3b_validation" / "sample.tsv")
    ap.add_argument("--qrels", action="append", default=[], help="NAME=path of another LLM label set (qid, id, grade)")
    ap.add_argument("--adjudicated", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sample = {(r["qid"], r["id"]): r for r in table(a.sample)}
    weight = {k: float(r["weight"]) for k, r in sample.items()}
    A, B = judging.read_book(a.a), judging.read_book(a.b)
    rep = {"sample": str(a.sample), "pairs": len(sample), "provenance": [provenance(a.a), provenance(a.b)]}
    for name, X in (("expert_1", A), ("expert_2", B)):
        if set(X) != set(sample):
            raise SystemExit(f"{name}: the workbook does not hold the pairs of {a.sample.name}")
        missing = [k for k in X if not X[k]["grade"]]
        rep[f"{name}_missing"] = len(missing)
        if missing:
            print(f"VALID {name}: {len(missing)} pairs not graded yet")
    keys = [k for k in sample if A[k]["grade"] and B[k]["grade"]]
    ga, gb = {k: int(A[k]["grade"]) for k in keys}, {k: int(B[k]["grade"]) for k in keys}
    conf = Counter((ga[k], gb[k]) for k in keys)
    rep["experts"] = {"pairs": len(keys), "exact": round(sum(ga[k] == gb[k] for k in keys) / len(keys), 4) if keys else None,
                      "kappa": kappa_from(conf), "kappa_linear": kappa_from(conf, "linear"),
                      "confusion": {f"{i}-{j}": conf[(i, j)] for i in range(3) for j in range(3)},
                      "grades_1": dict(Counter(ga.values())), "grades_2": dict(Counter(gb.values())),
                      "identical_notes": sum(1 for k in keys if A[k]["notes"].strip() and A[k]["notes"].strip() == B[k]["notes"].strip()),
                      "violation_agree": round(sum(A[k]["violation"] == B[k]["violation"] for k in keys) / len(keys), 4) if keys else None}
    print(f"VALID experts | pairs {len(keys)} | exact {rep['experts']['exact']} | kappa {rep['experts']['kappa']} | "
          f"kappa_lin {rep['experts']['kappa_linear']} | grades E1 {rep['experts']['grades_1']} E2 {rep['experts']['grades_2']}")
    for p in rep["provenance"]:
        print(f"VALID file {p['file']} | creator {p['creator']} | last saved by {p['last_modified_by']} | created {p['created']} | "
              f"modified {p['modified']}")
    a.out.mkdir(parents=True, exist_ok=True)
    queries = getattr(judging.read_book, "queries", {})
    n_dis = judging.compare_book(a.out / "C3b_BatDong.xlsx", A, B, queries, {}, "MarineIR – Phân xử bất đồng (kiểm chứng C3b)",
                                 ["final_grade", "final_violation", "ly_do"])
    rep["disagreements"] = n_dis
    print(f"VALID adjudication workbook: {n_dis} pairs -> {a.out / 'C3b_BatDong.xlsx'}")
    labels = {"primary": {k: int(r["llm_grade"]) for k, r in sample.items()}}
    for spec in a.qrels:
        name, _, path = spec.partition("=")
        q = {(r["qid"], r["id"]): int(r["grade"]) for r in table(Path(path))}
        labels[name] = {k: q[k] for k in sample if k in q}
    refs = {"expert_1": ga, "expert_2": gb}
    if a.adjudicated:
        refs["adjudicated"] = adjudicated(a.adjudicated, A, B)
    else:
        refs["agreed_only"] = {k: ga[k] for k in keys if ga[k] == gb[k]}
    rep["comparisons"] = {}
    for rname, ref in refs.items():
        for lname, lab in labels.items():
            ks = [k for k in ref if k in lab]
            res = compare(ref, lab, ks, weight)
            rep["comparisons"][f"{lname}|{rname}"] = res
            s, pe = res["sample"], res["pool_estimate"]
            print(f"VALID {lname} vs {rname} | n {res['pairs']} | sample exact {s['exact']} kappa_lin {s['kappa_linear']} | "
                  f"pool est. exact {pe['exact']} kappa_lin {pe['kappa_linear']} | expert grade share {pe['expert_grade_share']} | "
                  f"by LLM grade {json.dumps(pe['by_llm_grade'])}")
    rep["note"] = ("Pool estimates weight each sampled pair by N_h/n_h of its primary-judge stratum. Before adjudication the "
                   "reference 'agreed_only' covers only the pairs on which both experts gave the same grade, which favours easy pairs.")
    (a.out / "validation.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"VALID report: {a.out / 'validation.json'}")


if __name__ == "__main__":
    main()
