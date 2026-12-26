"""Expert audit of explanation traces, separate from the blinded relevance judgments.

Sheet columns to fill: event_correct, roles_correct, links_correct, all_steps_supported (yes/no/unknown)
and error_type (wrong_place, wrong_taxon, wrong_event_merge, background_statement, negation_missed,
intent_not_catch, link_wrong, other). Re-run the same command to compute the statistics.
"""
import json
import os
import random

from common import ROOT, filehash, lines, new_run, platform_record, read_json, save_json, table, write_table

EXPERT = ("event_correct", "roles_correct", "links_correct", "all_steps_supported")
ERRORS = ("wrong_place", "wrong_taxon", "wrong_event_merge", "background_statement", "negation_missed",
          "intent_not_catch", "link_wrong", "other")


def _bonus(p, weight, mu):
    """Bonuses under the final lambda/mu (v1 proofs carry only a binary bonus)."""
    inferred = p.get("inferred", 1)
    graded = p.get("graded", float(inferred))
    return weight * inferred, weight * (graded - mu * p.get("violation", 0))


def audit(run, n, evaluation=None):
    if n < 1:
        raise ValueError("Sample size must be positive.")
    proofs = [p for p in lines(run / "proofs.jsonl") if p.get("event") or p.get("paths")]
    if not proofs:
        print("No positive event proofs in this run."); return
    weight = mu = None
    if evaluation:
        ev = read_json(evaluation / "evaluation.json")
        weight, mu = float(ev["selected_weight"]), float(ev.get("selected_mu", 1.0))
    root = ROOT / "annotations" / (run.name + f"_xai{n}")
    path = root / "proof_audit.csv"; root.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        queries = {q["qid"]: q["query"] for q in lines(run / "queries.jsonl")}
        rng = random.Random(1943)

        def linked(p):
            return any(a and a.get("source", "explicit") != "explicit" for a in (p.get("assertions") or {}).values())
        # Balance inference use x linking where available.
        strata = [[p for p in proofs if (p["steps"] > 0) == s and linked(p) == l] for s in (True, False) for l in (True, False)]
        for s in strata:
            rng.shuffle(s)
        sample = []
        while len(sample) < n and any(strata):
            for group in strata:
                if group and len(sample) < n:
                    sample.append(group.pop())
        rng.shuffle(sample)
        rows = []
        for p in sample:
            b7, b8 = _bonus(p, weight if weight is not None else p.get("lambda", .25), mu if mu is not None else p.get("mu", 1.0))
            rows.append({"qid": p["qid"], "id": p["id"], "query": queries[p["qid"]], "constraints": json.dumps(p["constraints"]),
                         "source": p["source"], "section": p["section"], "paragraph": p.get("paragraph", ""), "sentence": p.get("sentence", ""),
                         "passage": p["passage"], "role_paths": json.dumps(p["paths"], ensure_ascii=False),
                         "assertions": json.dumps(p.get("assertions"), ensure_ascii=False),
                         "edges": json.dumps(p.get("edges"), ensure_ascii=False), "reliability": p.get("reliability", ""),
                         "text_score": p.get("base", ""), "bonus_M7_final": b7, "bonus_M8_final": b8,
                         **{k: "" for k in EXPERT}, "error_type": "", "notes": ""})
        write_table(path, list(rows[0]), rows)
    rows = table(path)
    labels = {k: [(r.get(k) or "").strip().lower() for r in rows] for k in EXPERT}
    for k, vals in labels.items():
        if any(v not in ("", "yes", "no", "unknown") for v in vals):
            raise ValueError(f"Expected yes/no/unknown in {k}.")
    errs = [(r.get("error_type") or "").strip() for r in rows]
    if any(e and e not in ERRORS for e in errs):
        raise ValueError("Unknown error_type. Allowed: " + ", ".join(ERRORS))
    print("Expert explanation sheet:", path)
    deletion = {}
    for p in proofs:
        for role, d in (p.get("deletions") or {}).items():
            s = deletion.setdefault(role, {"n": 0, "lost_support": 0, "mean_score_change_M8": 0.0})
            s["n"] += 1; s["lost_support"] += int(d["inferred_after"] == 0); s["mean_score_change_M8"] += d["score_change_M8"]
    for s in deletion.values():
        s["mean_score_change_M8"] /= max(1, s["n"])
    counts = {"proofs_in_run": len(proofs), "audited_selection": len(rows),
              **{f"{k}_yes_among_definite": (v.count("yes") / (v.count("yes") + v.count("no")) if v.count("yes") + v.count("no") else None) for k, v in labels.items()},
              **{f"{k}_unknown": v.count("unknown") for k, v in labels.items()},
              **{f"{k}_not_assessed": v.count("") for k, v in labels.items()},
              "error_types": {e: errs.count(e) for e in ERRORS if errs.count(e)},
              "decisive_deletion_lost_support": sum(p.get("after_role_removal") == 0 for p in proofs),
              "deletion_by_role": deletion,
              "controls_available": sum(p.get("control_role") is not None for p in proofs),
              "unrelated_control_retained_support": sum(p.get("after_control_removal") == 1 for p in proofs),
              "bonus_recomputed_with": {"lambda": weight, "mu": mu, "evaluation": evaluation.name if evaluation else None}}
    print(json.dumps(counts, indent=1, ensure_ascii=False))
    if any(any(v) for v in labels.values()):
        stage, dest = new_run("proof_audit")
        save_json(stage / "audit.json", {**platform_record(), **counts, "run": run.name, "sheet_sha256": filehash(path),
                                         "sampling": "balanced by inference use and by explicit vs linked evidence"})
        os.replace(stage, dest); print("Audit:", dest)
