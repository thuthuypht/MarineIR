"""Add the event features of a second ranking run (same candidates and text scores, another event index) to a run.

  python tools/merge_events_variant.py --into results/<rank run, e.g. rank_llm> --from results/<rank_frozen run>

The --from run must come from `run.py rank --base-from <the pilot run> --events <hybrid events>`, so that every query
has the same candidates with the same text score. Its flat/direct/inferred/graded/violation features are copied as
*_h, which enables M6h, M7h and M8h (M6-M8 on the rules-first classifier's event index), and its proofs are kept as
proofs_h.jsonl. Writes results/<ts>_rank_merged_<id>/ (all files of --into, features with *_h, rankings with the
three systems, manifest listing them).
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import lines, new_run, read_json, save_json, save_lines, table, write_table  # noqa: E402
from ranking import HYBRID, sorted_rows, system_score  # noqa: E402

FIELDS = ("flat", "direct", "inferred", "graded", "violation")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--into", type=Path, required=True)
    ap.add_argument("--from", dest="src", type=Path, required=True)
    a = ap.parse_args()
    man, other = read_json(a.into / "manifest.json"), read_json(a.src / "manifest.json")
    if man["corpus_sha256"] != other["corpus_sha256"] or man["query_sha256"] != other["query_sha256"]:
        raise SystemExit("The two runs use different corpora or queries.")
    h = {(r["qid"], r["id"]): r for r in lines(a.src / "features.jsonl")}
    rows = lines(a.into / "features.jsonl")
    if set(h) != {(r["qid"], r["id"]) for r in rows}:
        raise SystemExit("The two runs have different candidate sets; rank the second with --base-from the first.")
    for r in rows:
        o = h[(r["qid"], r["id"])]
        if abs(o["base"] - r["base"]) > 1e-6:
            raise SystemExit(f"Text scores differ for {r['qid']} {r['id']}.")
        for f in FIELDS:
            r[f + "_h"] = o[f]
    stage, dest = new_run("rank_merged")
    for f in a.into.iterdir():
        if f.is_file() and f.name not in ("features.jsonl", "manifest.json", "rankings.tsv"):
            shutil.copyfile(f, stage / f.name)
    if (a.src / "proofs.jsonl").exists():
        shutil.copyfile(a.src / "proofs.jsonl", stage / "proofs_h.jsonl")
    if (a.src / "events.jsonl").exists():
        shutil.copyfile(a.src / "events.jsonl", stage / "events_h.jsonl")
    save_lines(stage / "features.jsonl", rows)
    ranks = table(a.into / "rankings.tsv") if (a.into / "rankings.tsv").exists() else []
    by_q = {}
    for r in rows:
        by_q.setdefault(r["qid"], []).append(r)
    w, mu = man["weight"], man.get("mu", 1.0)
    for qid, group in by_q.items():
        for s in HYBRID:
            for j, r in enumerate(sorted_rows(group, s, w, mu), 1):
                ranks.append({"qid": qid, "system": s, "rank": j, "id": r["id"], "score": system_score(r, s, w, mu),
                              "candidate_rank": r["candidate_rank"]})
    if ranks:
        write_table(stage / "rankings.tsv", list(ranks[0].keys()), ranks)
    man2 = dict(man)
    man2["systems_available"] = list(dict.fromkeys(list(man.get("systems_available", [])) + list(HYBRID)))
    man2["hybrid_events"] = {"source_run": a.src.name, "events_input_hash": other.get("events_input_hash"),
                             "extractor": other.get("extractor")}
    save_json(stage / "manifest.json", man2)
    os.replace(stage, dest)
    print(f"Merged run: {dest} (systems {', '.join(HYBRID)} added)")


if __name__ == "__main__":
    main()
