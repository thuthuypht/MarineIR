"""Guideline-prompted LLM baseline for role labelling (zero-shot or k-shot), scored like the trained classifiers.

  python tools/llm_roles.py --sheet annotations/roles/role_annotation_gold.csv \
         [--extra-sheet results/<uniform sheet run>/role_annotation.csv] [--shots 0|k] [--model ...]

Each unit (one ontology mention in one Methods/Results sentence, with the previous and next sentence) is shown to an
instruction-tuned LLM together with the label guideline given to the expert annotators (label table and hard
cases, in English). The options are 'none' plus the labels whose role fits the mention type (the same restriction as
the trained classifiers); the answer is the option letter with the highest probability at the first answer token.
With --shots k, k labelled units of the same mention type from TRAIN articles are shown first (fixed seed).
Writes results/<ts>_role_llm_<id>/ with predictions.csv (test and dev units of --sheet), predictions_extra.csv
(--extra-sheet) and metrics.json, so tools/role_summary.py and tools/role_population.py score it unchanged.
"""
import argparse
import json
import os
import random
import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import digest, new_run, save_json, table, write_table  # noqa: E402
from roles import LABELS  # noqa: E402
from train_roles import allowed, window  # noqa: E402
from llm_common import load_with_fallback, option_ids, option_probs  # noqa: E402

SYSTEM = ("You are an expert annotator of fisheries and aquaculture papers. You label the role that one marked "
          "mention plays in an event that the paper's own study reports.")
GUIDE = """Events: observation (organisms or samples measured, weighed, sampled, monitored, analysed), rearing (organisms reared,
cultured, stocked, fed), transfer (organisms transported, supplied, purchased), capture (an actual catch is reported:
catch, catch records, CPUE), capture_intent (a fleet or fishery targets a species, no catch reported), landing (catch
landed or unloaded at a port).
Roles: taxon (the organism), target_taxon (the targeted species), observed_at / reared_at / fished_in / landed_at (a
named place or area), origin / destination (where organisms came from / went to, as a named place or facility),
system (a kind of holding unit: pond, tank, sea cage, RAS, biofloc, raceway), gear (fishing gear).
Rules:
- 'none' when the mention takes part in no event of THIS study: background, results of other studies (citations,
  'has been reported', 'is known to'), hypotheses, simulations, plans ('will be', 'could', 'projected', 'scenario'),
  adjectives and names ('farmed salmon market', 'Norwegian Institute of Marine Research'), data sources
  ('Data were obtained from the Directorate of Fisheries').
- targets / directed at / aims at -> capture_intent; caught / catch records / CPUE -> capture; landed -> landing.
- One sentence, two events: attach the mention to the verb that governs it directly ('Fish reared in tanks were
  sampled weekly': tanks = rearing:system, fish = observation:taxon).
- Negated events keep their label ('No albacore were caught' -> capture:taxon).
- Generic words and pronouns (fish, the species, larvae, smolts) get the role they play, as usual.
- transfer:system is a kind of unit as origin or destination ('moved into sea cages'); transfer:destination is a named place.
- capture:target_taxon only when the catch reported is another species ('In the tuna-directed fishery, 120 sharks were caught')."""
ITEM = """Section: {section}
Previous sentence: {prev}
Sentence (the mention is marked ⟦ ⟧): {sent}
Next sentence: {next}
Mention: "{mention}" (type: {mtype})
Options:
{options}
Answer with the letter of one option only."""


def units_prompt(r, shots):
    opts = [lab for lab, ok in zip(LABELS, allowed(r["mention_type"])) if ok]
    letters = string.ascii_uppercase[:len(opts)]
    text = ITEM.format(section=r.get("section", "") or "-", prev=(r.get("previous") or "-")[:400],
                       sent=window(r["sentence"]), next=(r.get("next") or "-")[:400], mention=r["mention"],
                       mtype=r["mention_type"], options="\n".join(f"{c}. {o}" for c, o in zip(letters, opts)))
    parts = [GUIDE, ""]
    for ex in shots:
        eopts = [lab for lab, ok in zip(LABELS, allowed(ex["mention_type"])) if ok]
        el = string.ascii_uppercase[eopts.index(ex["gold_label"])] if ex["gold_label"] in eopts else "A"
        parts += ["Example:", units_prompt_core(ex, eopts), f"Answer: {el}", ""]
    parts += ["Now label this unit:" if shots else "Label this unit:", text]
    return "\n".join(parts), opts, list(letters)


def units_prompt_core(r, opts):
    letters = string.ascii_uppercase[:len(opts)]
    return ITEM.format(section=r.get("section", "") or "-", prev=(r.get("previous") or "-")[:300],
                       sent=window(r["sentence"], 400), next=(r.get("next") or "-")[:300], mention=r["mention"],
                       mtype=r["mention_type"], options="\n".join(f"{c}. {o}" for c, o in zip(letters, opts)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--extra-sheet", type=Path)
    ap.add_argument("--splits", default="test,dev")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--fallback", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    base = table(a.sheet)
    train = [r for r in base if r["split"] == "train" and (r.get("gold_label") or "").strip()]
    rng = random.Random(a.seed)
    pool = {}
    for r in train:
        pool.setdefault(r["mention_type"], []).append(r)
    def shots_for(r):
        if not a.shots:
            return []
        cand = pool.get(r["mention_type"], [])
        none = [x for x in cand if x["gold_label"] == "none"]
        role = [x for x in cand if x["gold_label"] != "none"]
        k_none = min(len(none), a.shots // 3)            # about one third 'none', as in the gold sheet
        pick = rng.sample(none, k_none) + rng.sample(role, min(len(role), a.shots - k_none))
        rng.shuffle(pick)
        return pick
    targets = [("predictions.csv", [r for r in base if r["split"] in a.splits.split(",")])]
    if a.extra_sheet:
        targets.append(("predictions_extra.csv", table(a.extra_sheet)))
    t0 = time.time()
    model_name, tok, model = load_with_fallback([a.model, a.fallback])
    print(f"model {model_name} loaded in {time.time() - t0:.0f}s", flush=True)
    stage, dest = new_run("role_llm")
    cols = ["unit", "split", "label", "prob", "raw", "probs"]
    t1 = time.time()
    n = 0
    example = None
    for fname, rows in targets:
        items = [units_prompt(r, shots_for(r)) for r in rows]
        example = example or items[0][0] if items else example
        out = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: len(items[i][0]))
        for k in range(0, len(order), a.batch):
            idx = order[k:k + a.batch]
            # one call per distinct option count (the option letters differ by mention type)
            groups = {}
            for i in idx:
                groups.setdefault(tuple(items[i][2]), []).append(i)
            for letters, gi in groups.items():
                probs = option_probs(tok, model, SYSTEM, [items[i][0] for i in gi], option_ids(tok, list(letters)))
                for i, p in zip(gi, probs):
                    opts = items[i][1]
                    full = [0.0] * len(LABELS)
                    for lab, v in zip(opts, p):
                        full[LABELS.index(lab)] = v
                    j = max(range(len(opts)), key=lambda x: p[x])
                    out[i] = {"unit": rows[i]["unit"], "split": rows[i].get("split", ""), "label": opts[j],
                              "prob": round(p[j], 5), "raw": opts[j], "probs": json.dumps([round(x, 5) for x in full])}
            n += len(idx)
            if k // a.batch % 50 == 0:
                print(f"  {fname}: {k + len(idx)}/{len(rows)} ({time.time() - t1:.0f}s)", flush=True)
        write_table(stage / fname, cols, out)
    tag = f"llm{a.shots}shot"
    save_json(stage / "metrics.json", {"seed": tag, "model": model_name, "shots": a.shots, "shot_seed": a.seed,
                                       "units": n, "seconds": round(time.time() - t1, 1),
                                       "prompt_sha": digest([SYSTEM, GUIDE, ITEM]), "sheet": str(a.sheet),
                                       "extra_sheet": str(a.extra_sheet) if a.extra_sheet else None,
                                       "decision": "arg-max over the type-compatible options (no threshold)"})
    (stage / "example_prompt.txt").write_text(example or "", encoding="utf-8")
    os.replace(stage, dest)
    print(f"LLM role run ({tag}): {dest} ({n} units, {time.time() - t1:.0f}s)")


if __name__ == "__main__":
    main()
