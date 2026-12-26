"""Summary of role-labelling accuracy against the expert gold sheet: rules and (optionally) learned runs.

  python tools/role_summary.py --sheet annotations/roles/role_annotation_gold.csv [--runs results/<run> ...]
                               [--split test] [--boot 10000]

* rules: micro P/R/F1 ('none' excluded) on the split and on all labelled units, with 95% CIs from an
  article-level bootstrap (articles are resampled, so mentions of one article stay together);
* learned runs (train_roles.py, one per seed): test micro F1 per seed, mean and SD, and a paired article-level
  bootstrap of (mean learned F1 over seeds) - (rules F1) on the same units;
* the most frequent rule errors (gold label, rule label) on all units, for the error analysis;
* with --sampling (tools/role_sampling.py): population-weighted precision and recall of the rules over all candidate
  Methods/Results sentences of the sampled articles, correcting for the sheet's preference for rule-positive
  sentences (articles whose rule-negative sentences were not sampled get the pooled rate of gold roles per
  rule-negative sentence), with an article-level bootstrap CI.
Writes results/<ts>_role_summary_<id>/role_summary.json.
"""
import argparse
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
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


def by_article(units, gold, systems):
    """article -> per system (tp, npred, ngold); summing over a resample gives micro scores."""
    out = defaultdict(lambda: {s: [0, 0, 0] for s in systems})
    for u in units:
        doc = u.split("|")[0]
        for s, pred in systems.items():
            c = counts([gold[u]], [pred.get(u, "none")])
            for i in range(3):
                out[doc][s][i] += c[i]
    return out


def bootstrap(art, systems, n, seed=2026, diff=None):
    docs = sorted(art)
    rng = random.Random(seed)
    f1 = {s: [] for s in systems}
    d = []
    for _ in range(n):
        sample = [rng.choice(docs) for _ in docs]
        tot = {s: [sum(art[x][s][i] for x in sample) for i in range(3)] for s in systems}
        sc = {s: prf(*tot[s])["f1"] for s in systems}
        for s in systems:
            f1[s].append(sc[s])
        if diff:
            learned, base = diff
            d.append(statistics.mean(sc[x] for x in learned) - sc[base])

    def ci(v):
        v = sorted(v)
        return [v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]]
    res = {s: ci(v) for s, v in f1.items()}
    if diff:
        res["difference"] = {"ci95": ci(d), "p_le_0": sum(x <= 0 for x in d) / len(d)}
    return res


def weighted_rules(rows, frame, boot, seed=2026):
    """Population-weighted P/R/F1 of the rules (see module docstring)."""
    pos_sent = set(frame["sampled_with_rule_event"])
    per = {}
    for r in rows:
        doc = r["doc"]
        key = "|".join(r["unit"].split("|")[:2])
        a = per.setdefault(doc, {"pos": set(), "neg": set(), "tp": 0, "pred": 0, "gpos": 0, "gneg": 0})
        if key in pos_sent:
            a["pos"].add(key)
            a["tp"] += r["gold_label"] == r["rule_label"] != "none"
            a["pred"] += r["rule_label"] != "none"
            a["gpos"] += r["gold_label"] != "none"
        else:
            a["neg"].add(key)
            a["gneg"] += r["gold_label"] != "none"
            a["pred"] += r["rule_label"] != "none"     # 0 by construction; kept for safety

    def estimate(docs):
        sn = sum(len(per[d]["neg"]) for d in docs)
        rate = sum(per[d]["gneg"] for d in docs) / sn if sn else 0.0
        tp = pred = gold = 0.0
        for d in docs:
            a, f = per[d], frame["articles"][d]
            wp = f["candidates_with_rule_event"] / len(a["pos"]) if a["pos"] else 0.0
            tp += a["tp"] * wp
            pred += a["pred"] * wp
            gold += a["gpos"] * wp
            if a["neg"]:
                gold += a["gneg"] * f["candidates_without"] / len(a["neg"])
            else:
                gold += f["candidates_without"] * rate
        return prf(tp, pred, gold), tp, pred, gold

    docs = sorted(per)
    point, tp, pred, gold = estimate(docs)
    rng = random.Random(seed)
    rs, fs = [], []
    for _ in range(boot):
        m = estimate([rng.choice(docs) for _ in docs])[0]
        rs.append(m["recall"])
        fs.append(m["f1"])
    rs.sort()
    fs.sort()
    ci = lambda v: [v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]]
    n_pos = sum(f["candidates_with_rule_event"] for f in frame["articles"].values())
    n_neg = sum(f["candidates_without"] for f in frame["articles"].values())
    return {**point, "recall_ci95": ci(rs), "f1_ci95": ci(fs), "weighted_gold_roles": gold,
            "candidate_sentences": n_pos + n_neg, "candidate_share_with_rule_event": n_pos / (n_pos + n_neg),
            "sample_share_with_rule_event": len(pos_sent) / frame["sampled_sentences"],
            "articles_without_sampled_negatives": sum(not per[d]["neg"] and frame["articles"][d]["candidates_without"] > 0
                                                      for d in docs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="role_classifier runs (one per seed)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", default="learned", help="label of the learned system in the report")
    ap.add_argument("--pred-name", default="predictions.csv",
                    help="predictions file inside each run (predictions_extra.csv for the uniform sheet)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--sampling", type=Path, help="role_sampling.json (default: next to the sheet, if present)")
    args = ap.parse_args()
    rows = [r for r in table(args.sheet) if (r.get("gold_label") or "").strip()]
    gold = {r["unit"]: r["gold_label"] for r in rows}
    rules = {r["unit"]: r["rule_label"] for r in rows}
    status = args.sheet.parent / "gold_status.json"
    report = {"sheet": str(args.sheet), "labelled_units": len(rows), "articles": len({r["doc"] for r in rows}),
              "gold_status": json.loads(status.read_text()) if status.exists() else None, "rules": {}}
    for name, units in (("all", [r["unit"] for r in rows]), (args.split, [r["unit"] for r in rows if r["split"] == args.split])):
        tot = counts([gold[u] for u in units], [rules[u] for u in units])
        art = by_article(units, gold, {"rules": rules})
        report["rules"][name] = {"units": len(units), "articles": len(art), **prf(*tot), "gold_roles": tot[2],
                                 "f1_ci95": bootstrap(art, {"rules": rules}, args.boot)["rules"]}
    sampling = args.sampling or args.sheet.parent / "role_sampling.json"
    if Path(sampling).exists():
        report["rules"]["population_weighted"] = weighted_rules(rows, json.loads(Path(sampling).read_text()), args.boot)
    errors = Counter((gold[u], rules[u]) for u in gold if gold[u] != rules[u])
    report["rule_errors_top"] = [{"gold": g, "rule": p, "count": c} for (g, p), c in errors.most_common(12)]
    report["rule_errors_by_kind"] = {
        "missed (rule none, gold role)": sum(c for (g, p), c in errors.items() if p == "none"),
        "spurious (rule role, gold none)": sum(c for (g, p), c in errors.items() if g == "none"),
        "wrong event or role": sum(c for (g, p), c in errors.items() if g != "none" and p != "none")}
    if args.runs:
        learned, per_seed = {}, []
        test_units = [r["unit"] for r in rows if r["split"] == args.split]
        for run in args.runs:
            run = Path(run)
            pred = {r["unit"]: r["label"] for r in table(run / args.pred_name) if r.get("split") == args.split}
            meta = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
            name = f"seed{meta.get('seed', run.name)}"
            learned[name] = pred
            tot = counts([gold[u] for u in test_units], [pred.get(u, "none") for u in test_units])
            per_seed.append({"run": run.name, "seed": meta.get("seed"), **prf(*tot)})
        systems = {**learned, "rules": rules}
        art = by_article(test_units, gold, systems)
        boot = bootstrap(art, systems, args.boot, diff=(list(learned), "rules"))
        f1s = [x["f1"] for x in per_seed]
        report["learned"] = {"name": args.name, "split": args.split, "units": len(test_units), "per_seed": per_seed,
                             "f1_mean": statistics.mean(f1s), "f1_sd": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
                             "precision_mean": statistics.mean(x["precision"] for x in per_seed),
                             "recall_mean": statistics.mean(x["recall"] for x in per_seed),
                             "minus_rules": boot["difference"]}
    stage, dest = new_run("role_summary")
    save_json(stage / "role_summary.json", report)
    import os
    os.replace(stage, dest)
    print(json.dumps({k: v for k, v in report.items() if k not in ("rule_errors_top",)}, indent=1))
    print("Role summary:", dest)


if __name__ == "__main__":
    main()
