"""Event index from the rules-first role classifier: rule events plus the roles the classifier adds.

  python tools/hybrid_events.py --run results/<rank run> --units results/<role_units run>/role_annotation.csv \
         --pred results/<role_combined run>/hybrid_ensemble/all/predictions_extra.csv

Rules first: every rule event is kept unchanged. A unit whose final label is a role that the rules did not assign
adds that role, with the unit's normalized value, to the rule event of the same type in the same sentence when that
slot is empty, and otherwise to a classifier event (one per sentence and event type). The assertion records the
source 'classifier' (or 'classifier+<link scope>' for a resolved generic noun) and a confidence equal to the label
probability, multiplied by the extractor's scope confidence for resolved generic nouns, so that the binary systems
(threshold 0.5) use only confident classifier roles. Writes results/<ts>_events_hybrid_<id>/events.jsonl (one line
per document, the format of `run.py rank --events`) and events_hybrid.json (counts).
"""
import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import filehash, lines, new_run, read_json, save_json, save_lines, table  # noqa: E402
from semantics import CONF, sentences  # noqa: E402


def parse_unit(u):
    doc, ps, span = u.split("|")
    p, s = ps.split(".")
    a, b = span.split("-")
    return doc, int(p[1:]), int(s[1:]), int(a), int(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--units", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    a = ap.parse_args()
    man = read_json(a.run / "manifest.json")
    corpus = next(c for c in (ROOT / "data" / "corpora").glob("*/documents.jsonl") if filehash(c) == man["corpus_sha256"])
    docs = {d["id"]: d for d in lines(corpus)}
    events = {r["id"]: r["events"] for r in lines(a.run / "events.jsonl")}
    units = {r["unit"]: r for r in table(a.units)}
    pred = {r["unit"]: r for r in table(a.pred)}
    missing = [u for u in units if u not in pred]
    if missing:
        raise SystemExit(f"{len(missing)} units have no prediction (e.g. {missing[0]})")
    stats = Counter()
    added = defaultdict(lambda: defaultdict(dict))        # doc -> (p, s, type) -> role -> assertion
    for u, r in units.items():
        lab = pred[u]["label"]
        if lab == "none" or lab == r["rule_label"]:
            stats["kept_rule_or_none"] += 1
            continue
        if r["rule_label"] != "none":
            stats["rule_role_overridden_ignored"] += 1      # rules first: never replace a rule role
            continue
        etype, role = lab.split(":")
        doc, pi, si, x, y = parse_unit(u)
        conf = float(pred[u].get("prob") or 0)
        note = r.get("notes", "")
        source = "classifier"
        if note.startswith("resolved:"):
            scope = note.split(":", 1)[1]
            conf *= CONF[scope]
            source = "classifier+" + scope
        slot = added[doc][(pi, si, etype)]
        if role in slot and slot[role]["confidence"] >= conf:
            stats["duplicate_role_in_sentence"] += 1
            continue
        slot[role] = {"value": r["normalized"], "mention": r["mention"], "span": [x, y], "source": source,
                      "confidence": round(conf, 4), "unit": u}
        stats["classifier_roles"] += 1
    out = []
    for did, d in docs.items():
        evs = [dict(e) for e in events.get(did, [])]
        for (pi, si, etype), roles in sorted(added.get(did, {}).items()):
            p = d["paragraphs"][pi - 1]
            sents = sentences(p["text"])
            s0, s1, text = sents[si - 1]
            for role, asr in roles.items():                     # paragraph-relative -> sentence-relative span
                asr["span"] = [asr["span"][0] - s0, asr["span"][1] - s0]
            host = [e for e in evs if e.get("paragraph") == pi and e.get("sentence") == si and e["type"] == etype
                    and not e.get("negated")]
            if host:
                e = host[0]
                e["roles"] = dict(e["roles"]); e["assertions"] = dict(e["assertions"])
                for role, asr in roles.items():
                    if role not in e["roles"] and role not in e.get("unresolved", {}):
                        e["roles"][role] = asr["value"]; e["assertions"][role] = asr
                        stats["roles_added_to_rule_events"] += 1
                continue
            evs.append({"id": f"p{pi}.s{si}.clf.{etype}", "doc": did, "type": etype,
                        "roles": {"event_type": etype, **{k: v["value"] for k, v in roles.items()}},
                        "assertions": roles, "section": p["section"], "paragraph": pi, "sentence": si, "text": text,
                        "clause": text.lower(), "trigger": None, "negated": False, "unresolved": {},
                        "extractor": "classifier"})
            stats["classifier_events"] += 1
        out.append({"id": did, "events": evs})
    stage, dest = new_run("events_hybrid")
    save_lines(stage / "events.jsonl", out)
    stats["rule_events"] = sum(len(v) for v in events.values())
    stats["events_total"] = sum(len(r["events"]) for r in out)
    stats["docs_with_events_rules"] = sum(bool(v) for v in events.values())
    stats["docs_with_events_hybrid"] = sum(bool(r["events"]) for r in out)
    save_json(stage / "events_hybrid.json", {"run": a.run.name, "units": str(a.units), "pred": str(a.pred), **stats})
    os.replace(stage, dest)
    print(f"Hybrid events: {dest / 'events.jsonl'}", dict(stats))


if __name__ == "__main__":
    main()
