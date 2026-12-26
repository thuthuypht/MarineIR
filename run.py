"""Experiment entry points. Paths default to this project's directory on any operating system.

Main commands (see HUONG_DAN.md):
  smoke | test | status | ontology-check | ontology-sync
  starter [--backend neural|torch|lexical]       32 bundled articles, 8 engineering probes, M1-M8
  rank --queries Q [--corpus C] [--base-from RUN] [--backend ...] [--ontology ...]
  compare --old RUN --new RUN                     before/after table per query (promoted/demoted, sentence, reason)
  collect --target N                              Europe PMC (needs Internet)
  pilot [--target N] [--backend ...]              natural queries -> blinded sheets -> evaluation
  pool / evaluate / audit / power / report        assessment, metrics, explanation audit, sample size, LaTeX
  annotate-roles / score-roles                    role-annotation sheet and per-role P/R/F1 of the extractor
  import-external                                 AquaDocs-style external corpus
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import (DATA, RESULTS, code_manifest, digest, filehash, lines, new_run, platform_record,
                    read_json, save_json, save_lines, table, words, write_table)
from collect import EXCLUDED, collect
from evaluation import evaluate, mk_pool
from ranking import rank, read_corpus, read_queries
from semantics import Ontology


def smoke():
    original = ROOT / "fixtures/v1"; stage, dest = new_run("smoke")
    shutil.copy2(original / "cases.json", stage / "cases.json")
    shutil.copy2(original / "check.py", stage / "check.py")
    subprocess.run([sys.executable, str(stage / "check.py")], check=True)
    assert table(stage / "observed.tsv") == table(original / "observed.tsv")
    onto = Ontology(); data = read_json(original / "cases.json")
    for q in data["queries"]:
        ev = [dict(e, section="v1", text="See locators in cases.json") for e in data["events"][q["doc"]]]
        got = onto.proof(q["roles"], ev)
        if list(got[:3]) != q["expected"]:
            raise ValueError(f"Engine regression in {q['id']}")
    save_json(stage / "smoke.json", {**platform_record(), "kind": "smoke", "checks": 6, "matched_outputs": 18,
                                     "source_sha256": filehash(original / "cases.json"), "code": code_manifest()})
    os.replace(stage, dest); print("Six logic checks passed:", dest); return dest


def seed():
    pointer = DATA / "starter.json"
    if not pointer.exists():
        raise ValueError("Missing packaged corpus pointer data/starter.json.")
    record = read_json(pointer)
    p = DATA / "corpora" / record["dataset"] / "documents.jsonl"
    if filehash(p) != record["sha256"]:
        raise ValueError("The packaged corpus checksum differs.")
    return p


def corpus_for(n, collection="v2", census=False):
    """Frozen corpus of n articles; with census=True a shorter corpus is accepted when the candidate pool was
    exhausted (every eligible article found), and frozen as data/snapshots/pmc_census.json."""
    base = seed()
    if n == len(lines(base)):
        return base
    pointers = [DATA / "snapshots" / f"pmc_target_{n}.json"] + ([DATA / "snapshots" / "pmc_census.json"] if census else [])
    for pointer in pointers:
        if pointer.exists():
            record = read_json(pointer); p = DATA / "corpora" / record["dataset"] / "documents.jsonl"
            if not p.is_file() or filehash(p) != record["sha256"]:
                raise ValueError("Frozen snapshot changed: " + str(p))
            return p
    p = collect(n, base) / "documents.jsonl"
    count = len(lines(p))
    if count == n:
        save_json(pointers[0], {"dataset": p.parent.name, "sha256": filehash(p)})
        return p
    meta = read_json(p.parent / "collection.json")
    if census and meta.get("pool_exhausted") and len(meta.get("failures", [])) <= max(5, count // 100):
        save_json(pointers[-1], {"dataset": p.parent.name, "sha256": filehash(p), "count": count, "target": n,
                                 "created_utc": meta.get("created_utc"), "source_used": meta.get("source_used"),
                                 "note": "candidate pool exhausted: all eligible articles under the protocol"})
        print(f"Census: {count} eligible articles (target {n} not reachable); frozen as data/snapshots/pmc_census.json")
        return p
    raise ValueError(f"Only {count}/{n} retrieved. Resume with the same command"
                     + ("" if census else ", or add --census to accept the exhausted pool") + ".")


def external_input(raw, reference):
    from difflib import SequenceMatcher
    from collections import defaultdict
    from urllib.parse import urlsplit
    dev = read_corpus(reference); rows = lines(raw)
    seen = {}; tokens = defaultdict(set)
    ids = {d["id"] for d in dev}; dois = {d.get("doi", "").lower() for d in dev if d.get("doi")} | EXCLUDED

    def remember(title):
        norm = " ".join(words(title)); seen[norm] = set(norm.split())
        for t in seen[norm]:
            tokens[t].add(norm)
    for d in dev:
        remember(d["title"])
    kept = []; reject = []
    for d in rows:
        title = d["title"]; norm = " ".join(words(title)); bag = set(norm.split()); doi = (d.get("doi") or "").lower()
        related = set().union(*(tokens[t] for t in bag)) if bag else set()
        near = next((other for other in related if len(bag & seen[other]) / max(1, len(bag | seen[other])) >= .82
                     or (len(bag & seen[other]) >= 3 and SequenceMatcher(None, norm, other).ratio() >= .94)), None)
        licensed = (urlsplit(d.get("license", "")).hostname or "").lower() in {"creativecommons.org", "www.creativecommons.org"}
        reason = ("duplicate ID/DOI" if d["id"] in ids or (doi and doi in dois) else "duplicate/near title" if near is not None or norm in seen else
                  "no open licence URL" if not licensed else "missing source" if not d.get("source") else "")
        if reason:
            reject.append({"id": d["id"], "reason": reason}); continue
        kept.append(d); ids.add(d["id"]); dois.add(doi); remember(title)
    if not kept:
        raise ValueError("No external documents passed the checks.")
    path = DATA / "corpora" / ("external_" + digest(kept)[:10]); path.mkdir(parents=True, exist_ok=True)
    save_lines(path / "documents.jsonl", kept); read_corpus(path / "documents.jsonl")
    write_table(path / "excluded.tsv", ["id", "reason"], reject)
    save_json(path / "collection.json", {"reference_sha256": filehash(reference), "input_sha256": filehash(raw), "kept": len(kept), "excluded": len(reject)})
    print("External corpus:", path / "documents.jsonl")


def pilot(args):
    p = corpus_for(args.target, census=True); qs = DATA / "queries/natural.csv"
    if not table(qs):
        print("Corpus ready:", p, "\nExperts can now add their natural information needs to", qs)
        return
    questions = read_queries(qs, Ontology())
    if any(q["kind"] == "engineering" for q in questions):
        raise ValueError("Use independent expert queries for the pilot.")
    sig = digest([filehash(p), filehash(qs), code_manifest(), args.backend, args.profile, .25, 100, args.batch, args.threads])
    pointer = DATA / "jobs" / (sig + ".json")
    if pointer.exists():
        dest = RESULTS / read_json(pointer)["run"]
        if not (dest / "manifest.json").exists():
            raise ValueError(f"Saved run missing: {dest}")
    else:
        dest = rank(p, qs, args.backend, .25, 100, args.batch, args.threads, profile=args.profile)
        save_json(pointer, {"run": dest.name})
    pool = mk_pool(dest, args.depth, 3)
    print("Blind assessment sheets:", pool)
    return evaluate(dest, pool)


def parser():
    p = argparse.ArgumentParser(description="Marine and fisheries event retrieval (CPU/ONNX or GPU/PyTorch)")
    s = p.add_subparsers(dest="action", required=True)
    s.add_parser("smoke"); s.add_parser("status"); s.add_parser("test")
    oc = s.add_parser("ontology-check"); oc.add_argument("--ontology", type=Path)
    os_ = s.add_parser("ontology-sync"); os_.add_argument("--write", action="store_true")
    os_.add_argument("--ontology", type=Path)
    st = s.add_parser("starter"); st.add_argument("--backend", choices=["neural", "torch", "lexical"], default="neural")
    pc = s.add_parser("collect"); pc.add_argument("--target", type=int, default=1000)
    pc.add_argument("--census", action="store_true", help="accept fewer articles when the candidate pool is exhausted")
    pi = s.add_parser("pilot"); pi.add_argument("--target", type=int, default=1000); pi.add_argument("--depth", type=int, default=15)
    pi.add_argument("--backend", choices=["neural", "torch", "lexical"], default="neural")
    rk = s.add_parser("rank"); rk.add_argument("--corpus", type=Path); rk.add_argument("--queries", type=Path, required=True)
    rk.add_argument("--backend", choices=["neural", "torch", "lexical"], default="neural"); rk.add_argument("--weight", type=float, default=.25)
    rk.add_argument("--limit", type=int, default=100); rk.add_argument("--events", type=Path)
    rk.add_argument("--base-from", type=Path, help="reuse candidates and text scores of an earlier run (fair extractor comparison)")
    rk.add_argument("--ontology", type=Path); rk.add_argument("--tau", type=float, default=.5); rk.add_argument("--mu", type=float, default=1.0)
    for sub in (st, pi, rk):
        sub.add_argument("--threads", type=int, default=4); sub.add_argument("--batch", type=int, default=8)
        sub.add_argument("--profile", default="pinned"); sub.add_argument("--fp16", action="store_true")
    cp = s.add_parser("compare"); cp.add_argument("--old", type=Path, required=True); cp.add_argument("--new", type=Path, required=True)
    cp.add_argument("--old-system", default="D"); cp.add_argument("--new-systems", default="M7,M8")
    hp = s.add_parser("pool"); hp.add_argument("--run", type=Path, required=True); hp.add_argument("--depth", type=int, default=15)
    hp.add_argument("--background", type=int, default=3)
    ev = s.add_parser("evaluate"); ev.add_argument("--run", type=Path, required=True); ev.add_argument("--pool", type=Path, required=True)
    ev.add_argument("--calibration", type=Path)
    ev.add_argument("--qrels", type=Path, help="TSV qid, id, grade[, violation] covering the pool (e.g. LLM labels)")
    au = s.add_parser("audit"); au.add_argument("--run", type=Path, required=True); au.add_argument("--n", type=int, default=30)
    au.add_argument("--evaluation", type=Path, help="recompute bonuses with the final lambda/mu of this evaluation")
    pw = s.add_parser("power"); pw.add_argument("--evaluation", type=Path, required=True); pw.add_argument("--delta", type=float, default=.05)
    pw.add_argument("--comparison", default="M7-M6")
    sm = s.add_parser("summarize", help="descriptive probe summary of a rank run (prints to the log)")
    sm.add_argument("--run", type=Path, required=True); sm.add_argument("--k", type=int, default=10)
    rp = s.add_parser("report"); rp.add_argument("--run", type=Path, required=True); rp.add_argument("--evaluation", type=Path)
    rp.add_argument("--compare", type=Path)
    ar = s.add_parser("annotate-roles"); ar.add_argument("--run", type=Path, required=True); ar.add_argument("--articles", type=int, default=30)
    ar.add_argument("--per-article", type=int, default=10)
    sr = s.add_parser("score-roles"); sr.add_argument("--sheet", type=Path, required=True); sr.add_argument("--predictions", type=Path)
    sr.add_argument("--split", default="test", choices=["train", "dev", "test", "all"])
    ex = s.add_parser("import-external"); ex.add_argument("--input", type=Path, required=True); ex.add_argument("--reference", type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    a = args.action
    if a == "smoke":
        smoke()
    elif a == "test":
        import unittest
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        sys.exit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
    elif a == "ontology-check":
        onto = Ontology(args.ontology)
        errors, warnings = onto.check()
        print(f"{onto.source_path.name}: schema {onto.schema}, version {onto.raw.get('version')}, "
              f"{len(onto.names['taxa'])} taxa, {len(onto.names['regions'])} regions, {len(onto.edges)} edges")
        for w in warnings:
            print("  warning:", w)
        for e in errors:
            print("  ERROR:", e)
        if errors:
            raise ValueError(f"{len(errors)} ontology errors")
        print("Ontology structure OK" + (f" ({len(warnings)} edges await WoRMS/curator confirmation)" if warnings else ""))
    elif a == "ontology-sync":
        from ontology_sync import sync
        sync(args.ontology, args.write)
    elif a == "collect":
        print(corpus_for(args.target, census=args.census))
    elif a == "starter":
        smoke()
        return rank(seed(), ROOT / "examples/engineering.tsv", args.backend, .25, 100, args.batch, args.threads,
                    profile=args.profile, fp16=args.fp16)
    elif a == "pilot":
        return pilot(args)
    elif a == "rank":
        return rank(args.corpus or seed(), args.queries, args.backend, args.weight, args.limit, args.batch, args.threads,
                    args.events, base_from=args.base_from, ontology=args.ontology, profile=args.profile, tau=args.tau,
                    mu=args.mu, fp16=args.fp16)
    elif a == "compare":
        from report import compare_runs
        compare_runs(args.old, args.new, args.old_system, args.new_systems.split(","))
    elif a == "pool":
        print("Blind assessment sheets:", mk_pool(args.run, args.depth, args.background))
    elif a == "evaluate":
        return evaluate(args.run, args.pool, args.calibration, args.qrels)
    elif a == "audit":
        from audit import audit
        return audit(args.run, args.n, args.evaluation)
    elif a == "power":
        from evaluation import power
        power(args.evaluation, args.delta, args.comparison)
    elif a == "summarize":
        from summary import run_summary
        run_summary(args.run, args.k)
    elif a == "report":
        from report import latex_report
        latex_report(args.run, args.evaluation, args.compare)
    elif a == "annotate-roles":
        from roles import annotation_sheet
        annotation_sheet(args.run, args.articles, args.per_article)
    elif a == "score-roles":
        from roles import score
        score(args.sheet, args.predictions, args.split)
    elif a == "import-external":
        external_input(args.input, args.reference)
    else:
        print("Project root:", ROOT, "\nResults:", RESULTS, "\nExpert labels:", ROOT / "annotations")
        for p in sorted(RESULTS.glob("*/manifest.json")):
            m = read_json(p)
            print(p.parent.name, m["backend"], m["document_count"], "documents,", m["query_count"], "queries")
        for p in sorted(RESULTS.glob("*/evaluation.json")):
            print("Evaluation:", p.parent)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as error:
        print("ERROR:", error, file=sys.stderr)
        sys.exit(1)
