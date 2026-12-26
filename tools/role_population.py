"""Design-based (two-phase) accuracy of role labelling on held-out articles, for the rules and learned runs.

  python tools/role_population.py --base-gold annotations/roles/role_annotation_gold.csv
                                  --uniform-gold annotations/roles_uniform/role_annotation_gold.csv
                                  --uniform-meta results/<run>_role_sheet_uniform_<id>/role_sheet.json
                                  [--runs results/<role_classifier run> ...] [--name text] [--split test] [--boot 10000]

In every held-out article, the candidate Methods/Results sentences with an ontology mention fall into two parts:
  S1  the sentences of the first role sheet (all labelled; chosen with a preference for rule-positive sentences);
  R   the remaining candidates, of which the uniform sheet labels a simple random sample of n_a sentences.
Article totals are estimated as  S1 total + |R_a| / n_a * (uniform-sample total),  for true positives, predictions
and reference roles; summing over articles gives precision, recall and F1 for all candidate sentences of the held-out
articles, without the imputation used by role_summary.py. 95% intervals resample articles. Learned runs need
predictions.csv (first sheet) and predictions_extra.csv (uniform sheet) written by train_roles.py --extra-sheet.
Units without a reference label (disagreements not yet adjudicated) are left out and counted in the report.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import new_run, save_json, table  # noqa: E402


def counts(gold, pred):
    tp = sum(g == p != "none" for g, p in zip(gold, pred))
    return tp, sum(p != "none" for p in pred), sum(g != "none" for g in gold)


def prf(tp, npred, ngold):
    p = tp / npred if npred else 0.0
    r = tp / ngold if ngold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def article_totals(base, unif, weight, systems):
    """article -> system -> [tp, pred, gold] (weighted)."""
    out = {}
    for doc in sorted(set(weight) | {r["doc"] for r in base}):
        out[doc] = {}
        b = [r for r in base if r["doc"] == doc]
        u = [r for r in unif if r["doc"] == doc]
        w = weight.get(doc, 0.0)
        for s, pred in systems.items():
            cb = counts([r["gold_label"] for r in b], [pred.get(r["unit"], "none") for r in b])
            cu = counts([r["gold_label"] for r in u], [pred.get(r["unit"], "none") for r in u])
            out[doc][s] = [cb[i] + w * cu[i] for i in range(3)]
    return out


def score(tot, docs, s):
    return prf(*[sum(tot[d][s][i] for d in docs) for i in range(3)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-gold", type=Path, required=True)
    ap.add_argument("--uniform-gold", type=Path, required=True)
    ap.add_argument("--uniform-meta", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--name", default="learned")
    ap.add_argument("--split", default="test")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    meta = json.loads(a.uniform_meta.read_text())
    base_all = [r for r in table(a.base_gold) if r["split"] == a.split]
    unif_all = [r for r in table(a.uniform_gold) if r["split"] == a.split]
    base = [r for r in base_all if (r.get("gold_label") or "").strip()]
    unif = [r for r in unif_all if (r.get("gold_label") or "").strip()]
    weight = {d: v["candidates_not_in_base"] / v["sampled"] for d, v in meta["articles"].items() if v["sampled"]}
    systems = {"rules": {r["unit"]: r["rule_label"] for r in base_all + unif_all}}
    seeds = []
    for run in a.runs:
        run = Path(run)
        pred = {r["unit"]: r["label"] for r in table(run / "predictions.csv")}
        if (run / "predictions_extra.csv").exists():
            pred.update({r["unit"]: r["label"] for r in table(run / "predictions_extra.csv")})
        else:
            sys.exit(f"{run} has no predictions_extra.csv (train_roles.py --extra-sheet)")
        m = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
        name = f"seed{m.get('seed', run.name)}"
        systems[name] = pred
        seeds.append(name)
    tot = article_totals(base, unif, weight, systems)
    docs = sorted(tot)
    report = {"split": a.split, "articles": len(docs),
              "base_units": len(base), "uniform_units": len(unif),
              "uniform_units_without_reference": len(unif_all) - len(unif),
              "base_units_without_reference": len(base_all) - len(base),
              "candidate_sentences_estimated": sum(v["candidates_not_in_base"] for v in meta["articles"].values())
              + len({"|".join(r["unit"].split("|")[:2]) for r in base_all}),
              "weighted_reference_roles": sum(tot[d]["rules"][2] for d in docs),
              "rules": score(tot, docs, "rules")}
    sample_only = {s: prf(*counts([r["gold_label"] for r in unif], [systems[s].get(r["unit"], "none") for r in unif]))
                   for s in systems}
    report["uniform_sample_only"] = {"rules": sample_only["rules"]}
    rng = random.Random(2026)
    boots = {s: [] for s in systems}
    diff = []
    for _ in range(a.boot):
        sample = [rng.choice(docs) for _ in docs]
        sc = {s: score(tot, sample, s) for s in systems}
        for s in systems:
            boots[s].append(sc[s])
        if seeds:
            diff.append(statistics.mean(sc[s]["f1"] for s in seeds) - sc["rules"]["f1"])

    def ci(v):
        v = sorted(v)
        return [v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]]
    for k in ("precision", "recall", "f1"):
        report["rules"][f"{k}_ci95"] = ci([x[k] for x in boots["rules"]])
    if seeds:
        per = [{"seed": s, **score(tot, docs, s), "uniform_sample_only": sample_only[s]} for s in seeds]
        f1s = [x["f1"] for x in per]
        mean_boot = {k: [statistics.mean(boots[s][i][k] for s in seeds) for i in range(a.boot)] for k in ("precision", "recall", "f1")}
        report["learned"] = {"name": a.name, "per_seed": per, "f1_mean": statistics.mean(f1s),
                             "f1_sd": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
                             "precision_mean": statistics.mean(x["precision"] for x in per),
                             "recall_mean": statistics.mean(x["recall"] for x in per),
                             **{f"{k}_mean_ci95": ci(mean_boot[k]) for k in ("precision", "recall", "f1")},
                             "minus_rules_f1": {"ci95": ci(diff), "p_le_0": sum(x <= 0 for x in diff) / len(diff)}}
    stage, dest = new_run("role_population")
    save_json(stage / "role_population.json", report)
    import os
    os.replace(stage, dest)
    print(json.dumps(report, indent=1))
    print("Role population:", dest)


if __name__ == "__main__":
    main()
