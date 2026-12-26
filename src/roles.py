"""Role annotation sheets and role-aware P/R/F1 for event extractors (rules or learned).

Unit = one ontology mention in one Methods/Results sentence. Split by ARTICLE (train/dev/test) so that
a classifier never sees sentences of a held-out paper. Experts fill gold_label using EVENT:ROLE labels,
for example capture:taxon, capture:fished_in, landing:landed_at, observation:observed_at,
rearing:system, transfer:origin, capture_intent:target_taxon, or 'none' (mention is not a participant),
plus gold_negated (yes/no) and, for linked sentences, link_correct (yes/no/unknown).
"""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT, lines, new_run, read_json, save_json, table, write_table
from semantics import Ontology, sentences
import os

LABELS = ["none",
          "observation:taxon", "observation:observed_at", "observation:system", "observation:quantity",
          "rearing:taxon", "rearing:reared_at", "rearing:system",
          "transfer:taxon", "transfer:origin", "transfer:destination", "transfer:system",
          "capture:taxon", "capture:target_taxon", "capture:gear", "capture:fished_in",
          "capture_intent:target_taxon", "capture_intent:gear", "capture_intent:fished_in",
          "landing:taxon", "landing:landed_at", "landing:gear"]
GROUP_ROLE = {"taxa": "taxon", "regions": "place", "gears": "gear", "systems": "system", "quantities": "quantity",
              "generic": "taxon", "anaphors": "taxon"}


def split_of(doc_id):
    h = int(hashlib.sha256(("roles-2026-" + doc_id).encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else "dev" if h < 8 else "test"


def rule_label(events, p_idx, s_idx, span):
    """Label assigned by the rule extractor to the mention at this span (or 'none')."""
    for e in events:
        if e.get("negated") or e.get("paragraph") != p_idx or e.get("sentence") != s_idx:
            continue
        for role, a in e.get("assertions", {}).items():
            if a.get("span") and a["span"][0] <= span[0] < a["span"][1] and role != "event_type":
                return f"{e['type']}:{role}", a.get("source", "explicit")
    return "none", ""


def annotation_sheet(run, articles=30, per_article=10):
    run = Path(run)
    man = read_json(run / "manifest.json")
    corpus = None
    for cand in (ROOT / "data" / "corpora").glob("*/documents.jsonl"):
        from common import filehash
        if filehash(cand) == man["corpus_sha256"]:
            corpus = cand
            break
    if corpus is None:
        raise ValueError("Corpus of this run not found under data/corpora.")
    docs = {d["id"]: d for d in lines(corpus)}
    events = {r["id"]: r["events"] for r in lines(run / "events.jsonl")}
    onto = Ontology()
    rng = random.Random(2026)
    ids = sorted(docs)
    rng.shuffle(ids)
    # Stratify articles by stratum where available.
    by_stratum = defaultdict(list)
    for i in ids:
        by_stratum[docs[i].get("stratum", "")].append(i)
    chosen = []
    while len(chosen) < min(articles, len(ids)):
        for s in sorted(by_stratum):
            if by_stratum[s] and len(chosen) < articles:
                chosen.append(by_stratum[s].pop())
    rows = []
    for did in chosen:
        d = docs[did]
        cands = []
        for i, p in enumerate(d["paragraphs"]):
            if p["type"] not in ("methods", "results"):
                continue
            sents = sentences(p["text"])
            for j, (s0, s1, s) in enumerate(sents, 1):
                m = onto.mentions(s)
                ments = [(g, k, a, b) for g in ("taxa", "regions", "gears", "systems", "generic", "anaphors") for k, a, b in m[g]]
                if ments:
                    cands.append((i, j, s0, s, ments, sents))
        rng.shuffle(cands)
        # Oversample sentences where rules found an event so that positives are not too rare.
        cands.sort(key=lambda c: -any(e.get("paragraph") == c[0] + 1 and e.get("sentence") == c[1] for e in events[did]))
        for i, j, s0, s, ments, sents in cands[:per_article]:
            for g, k, a, b in ments:
                span = [s0 + a, s0 + b]
                label, source = rule_label(events[did], i + 1, j, span)
                marked = s[:a] + "⟦" + s[a:b] + "⟧" + s[b:]
                rows.append({"unit": f"{did}|p{i+1}.s{j}|{span[0]}-{span[1]}", "doc": did, "split": split_of(did),
                             "section": d["paragraphs"][i]["section"], "previous": sents[j - 2][2] if j > 1 else "",
                             "sentence": marked, "next": sents[j][2] if j < len(sents) else "",
                             "mention": s[a:b], "mention_type": GROUP_ROLE[g], "normalized": k,
                             "rule_label": label, "rule_source": source,
                             "gold_label": "", "gold_negated": "", "link_correct": "", "notes": ""})
    stage, dest = new_run("role_sheet")
    write_table(stage / "role_annotation.csv", list(rows[0]), rows)
    save_json(stage / "role_sheet.json", {"run": run.name, "corpus": corpus.parent.name, "articles": len(chosen),
                                          "units": len(rows), "split_counts": dict(Counter(r["split"] for r in rows)),
                                          "labels": LABELS, "instructions": __doc__})
    os.replace(stage, dest)
    print("Role annotation sheet:", dest / "role_annotation.csv", f"({len(rows)} mentions, {len(chosen)} articles)")
    return dest


def prf(gold, pred, labels):
    out = {}
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        f1 = 2 * pr * rc / (pr + rc) if pr and rc else (0.0 if (pr is not None or rc is not None) else None)
        out[lab] = {"support": tp + fn, "predicted": tp + fp, "precision": pr, "recall": rc, "f1": f1}
    return out


def score(sheet, predictions=None, split="test"):
    """Per-label and per-role P/R/F1 on held-out articles; 'none' excluded from micro averages.
    predictions: optional CSV with columns unit,label (e.g. from train_roles.py).
    split: train, dev, test, or all (the rules are not trained, so 'all' is a fair view of them)."""
    rows = [r for r in table(sheet) if (r.get("gold_label") or "").strip()]
    if not rows:
        raise ValueError("No gold labels in the sheet yet.")
    bad = {r["gold_label"] for r in rows} - set(LABELS)
    if bad:
        raise ValueError(f"Unknown gold labels: {sorted(bad)}")
    test = rows if split == "all" else [r for r in rows if r["split"] == split]
    systems = {"rules_v2": {r["unit"]: r["rule_label"] for r in rows}}
    if predictions:
        systems["learned"] = {r["unit"]: r["label"] for r in table(predictions)}
    report = {"split": split, "units": len(test), "articles": len({r["doc"] for r in test})}
    for name, pred in systems.items():
        gold = [r["gold_label"] for r in test]
        guess = [pred.get(r["unit"], "none") for r in test]
        per = prf(gold, guess, [l for l in LABELS if l != "none"])
        tp = sum(g == p and g != "none" for g, p in zip(gold, guess))
        npred = sum(p != "none" for p in guess); ngold = sum(g != "none" for g in gold)
        micro_p = tp / npred if npred else None; micro_r = tp / ngold if ngold else None
        micro_f = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p and micro_r else 0.0
        # Role-level view (event type ignored): e.g. all *:fished_in pooled.
        role_g = [g.split(":")[-1] for g in gold]; role_p = [p.split(":")[-1] for p in guess]
        roles = sorted({x for x in role_g + role_p if x != "none"})
        report[name] = {"micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f},
                        "by_label": {k: v for k, v in per.items() if v["support"] or v["predicted"]},
                        "by_role": prf(role_g, role_p, roles)}
    links = [(r.get("link_correct") or "").strip().lower() for r in rows if r.get("rule_source", "").startswith("linked")]
    report["links"] = {"assessed": sum(v in ("yes", "no") for v in links), "correct": links.count("yes"),
                       "wrong": links.count("no"), "unknown": links.count("unknown"),
                       "precision": links.count("yes") / (links.count("yes") + links.count("no")) if links.count("yes") + links.count("no") else None}
    report["links"]["missed_taxon_roles"] = sum(1 for r in rows if r["gold_label"] != "none" and r["rule_label"] == "none"
                                                and r["mention_type"] == "taxon")
    stage, dest = new_run("role_scores")
    save_json(stage / "role_scores.json", report)
    os.replace(stage, dest)
    print(json.dumps({k: (v["micro"] if isinstance(v, dict) and "micro" in v else v) for k, v in report.items()}, indent=1))
    print("Role scores:", dest)
    return dest
