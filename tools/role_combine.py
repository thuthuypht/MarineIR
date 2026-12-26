"""Seed ensembles and rules-first hybrids of role_classifier runs, written as ordinary runs for scoring.

  python tools/role_combine.py --sheet annotations/roles/role_annotation_gold.csv
                               --extra-sheet results/<run>_role_sheet_uniform_<id>/role_annotation.csv
                               --runs results/<role_classifier run> ... [--name text]

Modes (each writes predictions.csv, predictions_extra.csv and metrics.json, so role_summary.py and role_population.py
score them like any other run):
  hybrid/seed<k>        rules first: the rule label wherever the rules assign a role (their precision is ~0.85), else
                        the learned arg-max label if its probability reaches a threshold chosen on dev; one per seed,
                        so the mean, SD and paired bootstrap over seeds stay available;
  ensemble/all          mean of the seeds' label probabilities, arg-max, abstention threshold chosen on dev;
  hybrid_ensemble/all   rules first, then the ensemble.
Thresholds are chosen on the dev articles only (micro-F1; weighted by inverse sampling fraction with --design-weights).
Runs without the 'probs' column (code before 2.0.19) are combined from their labels (no threshold, majority vote).
Prints one line 'COMBINED <mode> <path>' per output run.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import new_run, save_json, table, write_table  # noqa: E402
from roles import LABELS  # noqa: E402

GRID = [0.0, .3, .4, .5, .6, .7, .8, .9]


def micro_f1(gold, pred, w=None):
    w = w or [1.0] * len(gold)
    tp = sum(x for g, p, x in zip(gold, pred, w) if g == p != "none")
    npred = sum(x for p, x in zip(pred, w) if p != "none")
    ngold = sum(x for g, x in zip(gold, w) if g != "none")
    pr = tp / npred if npred else 0
    rc = tp / ngold if ngold else 0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def load_run(run):
    """unit -> (split, label, raw, probs or None) for predictions.csv and predictions_extra.csv."""
    out = {}
    for name in ("predictions.csv", "predictions_extra.csv"):
        f = Path(run) / name
        if not f.exists():
            continue
        for r in table(f):
            probs = json.loads(r["probs"]) if r.get("probs") else None
            out[(name, r["unit"])] = (r.get("split", ""), r["label"], r.get("raw") or r["label"], probs)
    return out


def decide(raw, prob, rule, theta, hybrid):
    """Final label of one unit."""
    if hybrid and rule and rule != "none":
        return rule
    return raw if prob >= theta else "none"


def tune(units, gold, rule, raw, prob, hybrid, w):
    """Threshold on dev maximising micro-F1 (ties -> higher threshold)."""
    scores = {t: micro_f1([gold[u] for u in units], [decide(raw[u], prob[u], rule.get(u), t, hybrid) for u in units],
                          [w.get(u, 1.0) for u in units] if w else None) for t in GRID}
    return max(GRID, key=lambda t: (scores[t], t)), scores


def write(d, rows_base, rows_extra, meta):
    d.mkdir(parents=True, exist_ok=True)
    cols = ["unit", "split", "label", "prob", "raw"]
    write_table(d / "predictions.csv", cols, rows_base)
    if rows_extra:
        write_table(d / "predictions_extra.csv", cols, rows_extra)
    save_json(d / "metrics.json", meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True, help="role sheet with gold labels (first sheet)")
    ap.add_argument("--extra-sheet", type=Path, help="uniform sheet given to train_roles.py --extra-sheet")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", default="learned")
    ap.add_argument("--design-weights", type=Path, help="role_sampling.json (weighted dev F1 for the thresholds)")
    a = ap.parse_args()
    base = table(a.sheet)
    extra = table(a.extra_sheet) if a.extra_sheet else []
    rule = {("predictions.csv", r["unit"]): r.get("rule_label", "none") for r in base}
    rule.update({("predictions_extra.csv", r["unit"]): r.get("rule_label", "none") for r in extra})
    gold = {("predictions.csv", r["unit"]): r["gold_label"] for r in base if (r.get("gold_label") or "").strip()}
    w = {}
    if a.design_weights:
        from train_roles import design_weights
        rows = [r for r in base if (r.get("gold_label") or "").strip()]
        ws = design_weights(rows, json.loads(a.design_weights.read_text()))
        w = {("predictions.csv", r["unit"]): x for r, x in zip(rows, ws)}
    runs = [(Path(r), load_run(r)) for r in a.runs]
    seeds = []
    for run, _ in runs:
        m = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
        seeds.append(m.get("seed", run.name))
    keys = sorted(set.intersection(*[set(p) for _, p in runs]))
    dev = [k for k in keys if runs[0][1][k][0] == "dev" and k[0] == "predictions.csv" and k in gold]
    split_of = {k: runs[0][1][k][0] for k in keys}
    stage, dest = new_run("role_combined")
    report = {"name": a.name, "runs": [r.name for r, _ in runs], "seeds": seeds, "dev_units": len(dev), "outputs": {}}

    def emit(out, raw, prob, theta, hybrid, meta):
        rows = {"predictions.csv": [], "predictions_extra.csv": []}
        for k in keys:
            rows[k[0]].append({"unit": k[1], "split": split_of[k], "label": decide(raw[k], prob[k], rule.get(k), theta, hybrid),
                               "prob": round(prob[k], 5), "raw": raw[k]})
        meta = {**meta, "out": out, "threshold": theta, "hybrid": hybrid, "name": a.name}
        write(stage / out, rows["predictions.csv"], rows["predictions_extra.csv"], meta)
        report["outputs"][out] = {k: v for k, v in meta.items() if k != "out"}

    # hybrid per seed
    for (run, p), seed in zip(runs, seeds):
        raw = {k: p[k][2] for k in keys}
        prob = {k: (max(p[k][3]) if p[k][3] else 1.0) for k in keys}
        theta, sc = tune(dev, gold, rule, raw, prob, True, w)
        emit(f"hybrid/seed{seed}", raw, prob, theta, True, {"seed": f"hyb{seed}", "mode": "hybrid", "source": run.name,
                                                            "dev_f1_by_threshold": sc})
    # ensemble (probability average; majority vote for old runs without probabilities)
    has_probs = all(p[k][3] is not None for _, p in runs for k in keys)
    raw, prob = {}, {}
    for k in keys:
        if has_probs:
            v = [sum(p[k][3][i] for _, p in runs) / len(runs) for i in range(len(LABELS))]
            i = max(range(len(LABELS)), key=v.__getitem__)
            raw[k], prob[k] = LABELS[i], v[i]
        else:
            votes = [p[k][1] for _, p in runs]
            lab = max(set(votes), key=lambda x: (votes.count(x), x != "none"))
            raw[k], prob[k] = lab, votes.count(lab) / len(votes)
    for hybrid, out in ((False, "ensemble/all"), (True, "hybrid_ensemble/all")):
        theta, sc = tune(dev, gold, rule, raw, prob, hybrid, w) if has_probs else (0.0, {})
        emit(out, raw, prob, theta, hybrid, {"seed": "ens" if not hybrid else "hybens", "mode": out.split("/")[0],
                                             "probability_average": has_probs, "dev_f1_by_threshold": sc})
    save_json(stage / "combined.json", report)
    import os
    os.replace(stage, dest)
    for out in report["outputs"]:
        print("COMBINED", out.split("/")[0], dest / out)
    print("Role combined:", dest)


if __name__ == "__main__":
    main()
