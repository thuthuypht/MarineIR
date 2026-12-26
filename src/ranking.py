"""One candidate set per information need and matched ranking variants M1-M8 (+ ablations).

M1  BM25 on full text (whole corpus)            M5 (B) M3 + lambda * flat co-occurrence of values
M2  BGE on title+abstract (whole corpus)        M6 (C) M3 + lambda * direct event match (roles, one event)
M3 (A) RRF(BM25, BGE) top-100, MiniLM max over  M7 (D) M6 + taxonomic / geographic inference
       3 lexically selected passages            M8     M7 with graded reliability (Eq. 1) and an explicit-
M4  M3 with entity- and section-aware passages         conflict penalty: base + lambda * (h - mu * violation)
    (reference implementation after Shen et al. 2026; same passage count and token budget)
Ablations: M7tax / M7geo (one edge group), M8bin (binary h + penalty), M8nopen (graded, no penalty).
M3-M8 share the candidate set and the text score; M6/M7 share events, names and lambda.
"""
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

from common import (code_manifest, digest, filehash, lines, new_run, platform_record,
                    read_json, save_json, save_lines, table, words, write_table)
from semantics import Ontology

SYSTEMS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8")
ABLATIONS = ("M7tax", "M7geo", "M8bin", "M8nopen")
LLM = ("M9", "M9ev")      # zero-shot LLM reranker (tools/llm_rerank.py) and LLM + event term; added after the run
HYBRID = ("M6h", "M7h", "M8h")   # M6-M8 on the rules-first classifier's event index (tools/merge_events_variant.py)
RERANKED = ("M3", "M4", "M5", "M6", "M7", "M8") + ABLATIONS + LLM + HYBRID
LEGACY = {"A": "M3", "B": "M5", "C": "M6", "D": "M7"}
STOP = set("a an the of to with and or for on in by from were was is are that where which studies study articles find papers".split())
PASSAGE_WORDS = 112
SECTION_WEIGHT = {"methods": 1.0, "results": 0.8, "abstract": 0.6, "other": 0.0}


def tokens(text):
    return [t for t in words(text) if t not in STOP]


class BM25:
    def __init__(self, texts):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.length = [sum(d.values()) for d in self.docs]
        self.mean = sum(self.length) / max(1, len(texts)) or 1
        df = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        self.idf = {t: math.log1p((len(texts) - n + .5) / (n + .5)) for t, n in df.items()}

    def scores(self, query):
        q = set(tokens(query))
        out = []
        for doc, size in zip(self.docs, self.length):
            norm = 1.2 * (.25 + .75 * size / self.mean)
            out.append(sum(self.idf[t] * 2.2 * doc[t] / (doc[t] + norm) for t in sorted(q) if t in doc))
        return out


def read_queries(path, onto):
    qs = table(path)
    if not qs:
        raise ValueError("Add independent natural information needs to the query file first.")
    ids, families = set(), {}
    for q in qs:
        for k in ("qid", "family", "split", "kind", "query"):
            if not (q.get(k) or "").strip():
                raise ValueError(f"Missing query column or value: {k}")
            q[k] = q[k].strip()
        if q["qid"] in ids:
            raise ValueError("Duplicate query ID: " + q["qid"])
        ids.add(q["qid"])
        if q["split"] not in {"train", "dev", "test", "external", "engineering"} or q["kind"] not in {"natural", "challenge", "engineering"}:
            raise ValueError("Invalid split or query kind.")
        if (q["kind"] == "engineering") != (q["split"] == "engineering"):
            raise ValueError("Engineering queries require the engineering split.")
        if families.setdefault(q["family"], q["split"]) != q["split"]:
            raise ValueError("Query family crosses splits: " + q["family"])
        raw = (q.get("constraints_json") or "").strip()
        q["constraint_source"] = "manual" if raw else "parser"
        q["constraints"] = onto.validate(json.loads(raw) if raw else onto.parse_query(q["query"]))
    return qs


def read_corpus(path):
    docs = lines(path)
    if not docs:
        raise ValueError("The corpus is empty.")
    ids, dois, titles = set(), set(), set()
    for d in docs:
        for key in ("id", "title", "abstract", "paragraphs", "url", "source", "license"):
            if key not in d:
                raise ValueError("Missing document field " + key)
        if not d["id"] or d["id"] in ids:
            raise ValueError("Missing or duplicated document ID.")
        doi = (d.get("doi") or "").strip().casefold()
        norm = " ".join(words(d["title"]))
        if (doi and doi in dois) or norm in titles:
            raise ValueError("Duplicate DOI or normalized title: " + d["id"])
        if not d["paragraphs"] or any(not all(k in p for k in ("type", "section", "text")) for p in d["paragraphs"]):
            raise ValueError("Invalid passages: " + d["id"])
        ids.add(d["id"]); dois.add(doi); titles.add(norm)
    return sorted(docs, key=lambda d: d["id"])


# ---------------- passages ----------------
def passages(d):
    """M3 passage units: abstract plus 112-word windows of every paragraph (v1)."""
    arr = [("abstract", d["abstract"])] if d["abstract"] else []
    for i, p in enumerate(d["paragraphs"]):
        seq = p["text"].split()
        for start in range(0, len(seq), PASSAGE_WORDS):
            arr.append((f"p{i+1}.{start // PASSAGE_WORDS + 1}", " ".join(seq[start:start + PASSAGE_WORDS])))
    return arr or [("title", d["title"])]


def lexical(query, text, idf):
    q = set(tokens(query))
    t = tokens(text)
    return sum(idf.get(w, 0) for w in sorted(q.intersection(t))) / (1 + .004 * len(t))


def top_passages(query, items, idf):
    return sorted(items, key=lambda pair: lexical(query, pair[1], idf), reverse=True)[:3]


def entity_units(d, onto):
    """M4 units: entity-bearing sentences (+ following sentence) labelled with the section heading."""
    from semantics import sentences
    units = []
    if d["abstract"]:
        keys = entity_keys(onto, d["abstract"])
        units.append({"ref": "abstract", "kind": "abstract", "heading": "Abstract", "text": d["abstract"], "keys": keys})
    for i, p in enumerate(d["paragraphs"]):
        sents = sentences(p["text"])
        for j, (_, _, s) in enumerate(sents):
            keys = entity_keys(onto, s)
            if not keys:
                continue
            window = s
            k = j + 1
            while k < len(sents) and len((window + " " + sents[k][2]).split()) <= PASSAGE_WORDS:
                window += " " + sents[k][2]
                k += 1
            window = " ".join(window.split()[:PASSAGE_WORDS])
            heading = p["section"].split(" / ")[-1]
            units.append({"ref": f"p{i+1}.s{j+1}", "kind": p["type"], "heading": heading, "text": window, "keys": keys})
    return units


def entity_keys(onto, text):
    m = onto.mentions(text)
    keys = set()
    for g in ("taxa", "regions", "gears", "systems", "quantities"):
        keys.update(k for k, _, _ in m[g])
    keys.update("generic:" + k for k, _, _ in m["generic"])
    return keys


def m4_passages(query, qkeys, units, fallback, idf):
    if not units:
        return [(ref, text) for ref, text in fallback]
    def score(u):
        return (lexical(query, u["text"], idf) + 1.0 * len(qkeys & u["keys"]) + .25 * min(3, len(u["keys"]))
                + .5 * SECTION_WEIGHT.get(u["kind"], 0.0))
    best = sorted(units, key=lambda u: (-score(u), u["ref"]))[:3]
    return [(u["ref"], f"{u['heading']}: {u['text']}") for u in best]


# ---------------- systems ----------------
def normalise(row):
    """Accept v1 feature rows (A-D flags) as well as v2 rows."""
    if "flat" not in row:
        row = dict(row, flat=row["B"], direct=row["C"], inferred=row["D"], inferred_tax=None, inferred_geo=None,
                   graded=float(row["D"]), violation=0, m4=None)
    return row


def system_score(row, system, lam, mu=1.0):
    system = LEGACY.get(system, system)
    b = row["base"]
    if system == "M3":
        return b
    if system == "M4":
        return row.get("m4")
    if system == "M5":
        return b + lam * row["flat"]
    if system == "M6":
        return b + lam * row["direct"]
    if system == "M7":
        return b + lam * row["inferred"]
    if system == "M7tax":
        return None if row.get("inferred_tax") is None else b + lam * row["inferred_tax"]
    if system == "M7geo":
        return None if row.get("inferred_geo") is None else b + lam * row["inferred_geo"]
    if system == "M8":
        return b + lam * (row["graded"] - mu * row["violation"])
    if system == "M8bin":
        return b + lam * (row["inferred"] - mu * row["violation"])
    if system == "M8nopen":
        return b + lam * row["graded"]
    if system in HYBRID:
        if row.get("direct_h") is None:
            return None
        if system == "M6h":
            return b + lam * row["direct_h"]
        if system == "M7h":
            return b + lam * row["inferred_h"]
        return b + lam * (row["graded_h"] - mu * row["violation_h"])
    if system in LLM:              # M9: log-odds of the LLM; M9ev: log-odds scaled to [0, 1] in the question + event term
        if row.get("llm") is None:
            return None
        if system == "M9":
            return row.get("llm_logit", row["llm"])
        return row.get("llm_norm", row["llm"]) + lam * row["inferred"]
    raise ValueError("Unknown system " + system)


def sorted_rows(rows, system, weight, mu=1.0):
    """Ranking of one query's candidates. Ties keep the text order, then candidate rank, then ID.
    Returns [] when the system is not available in this run (e.g. M4 with frozen text scores)."""
    rows = [normalise(r) for r in rows]
    if not rows or system_score(rows[0], system, weight, mu) is None:
        return []
    tie = "m4" if LEGACY.get(system, system) == "M4" else "base"   # LLM systems also break ties by the text score
    return sorted(rows, key=lambda r: (-system_score(r, system, weight, mu), -r[tie], r["candidate_rank"], r["id"]))


def invariance(rows_by_q, weight, mu):
    """Guards for the matched comparison: lambda = 0 makes M5-M8 identical to M3, and M7 without
    any inference edge is identical to M6 (same events, names, candidates and text scores)."""
    ok_lambda, ok_edges = True, True
    for rows in rows_by_q.values():
        ref = [r["id"] for r in sorted_rows(rows, "M3", 0.0)]
        for s in ("M5", "M6", "M7", "M8", "M8bin", "M8nopen"):
            ok_lambda &= [r["id"] for r in sorted_rows(rows, s, 0.0, mu)] == ref
        ok_edges &= all(r["inferred_noedge"] == r["direct"] for r in rows)
        alt = [dict(r, inferred=r["inferred_noedge"]) for r in rows]
        ok_edges &= [r["id"] for r in sorted_rows(alt, "M7", weight)] == [r["id"] for r in sorted_rows(rows, "M6", weight)]
    return {"lambda0_M5_M8_equal_M3": ok_lambda, "M7_without_edges_equals_M6": ok_edges}


# ---------------- text scoring backends ----------------
def frozen_scores(run, docs, qs, corpus):
    """Reuse candidate sets and text scores from an earlier ranking run (e.g. the v1 neural run)."""
    run = Path(run)
    man = read_json(run / "manifest.json")
    if man["corpus_sha256"] != filehash(corpus):
        raise ValueError("--base-from run used a different corpus.")
    old_q = {q["qid"]: q["query"] for q in lines(run / "queries.jsonl")}
    if any(old_q.get(q["qid"]) != q["query"] for q in qs):
        raise ValueError("--base-from run used different query texts.")
    feats = {(r["qid"], r["id"]): r for r in lines(run / "features.jsonl")}
    return man, feats


def rank(corpus, queries, backend="neural", weight=.25, limit=100, batch=8, threads=4, events_file=None,
         base_from=None, ontology=None, profile="pinned", tau=.5, mu=1.0, fp16=False):
    if not (0 <= weight <= 1 and limit >= 1 and batch >= 1 and threads >= 1 and 0 <= tau <= 1 and mu >= 0):
        raise ValueError("Invalid ranking options.")
    code = code_manifest()
    onto = Ontology(ontology)
    errors, warnings = onto.check()
    if errors:
        raise ValueError("Ontology check failed: " + "; ".join(errors[:5]))
    docs = read_corpus(corpus)
    qs = read_queries(queries, onto)
    neural = None
    frozen = None
    if base_from:
        backend = "frozen"
        frozen_man, frozen = frozen_scores(base_from, docs, qs, corpus)
    elif backend in ("neural", "onnx"):
        from neural import Neural
        neural = Neural(threads, batch)
    elif backend == "torch":
        from neural_torch import TorchNeural
        neural = TorchNeural(batch, profile=profile, fp16=fp16)
    elif backend != "lexical":
        raise ValueError("Unknown backend " + backend)
    try:
        t0 = time.perf_counter()
        bm = BM25([d["title"] + " " + d["abstract"] + " " + " ".join(p["text"] for p in d["paragraphs"]) for d in docs])
        ps = [passages(d) for d in docs]
        diag = {}
        if events_file:
            supplied = lines(events_file)
            events = {r["id"]: r["events"] for r in supplied}
            if set(events) != {d["id"] for d in docs} or len(events) != len(supplied):
                raise ValueError("Event import must cover each document exactly once; [] is permitted.")
            for d in docs:
                body = " ".join(p["text"] for p in d["paragraphs"])
                for e in events[d["id"]]:
                    if not e.get("id") or not e.get("section") or not e.get("text") or e["text"] not in body:
                        raise ValueError("An event lacks a verifiable source span in " + d["id"])
            ev = [events[d["id"]] for d in docs]
        else:
            ev = []
            for d in docs:
                diag[d["id"]] = {}
                ev.append(onto.extract(d, diag[d["id"]]))
        units = [entity_units(d, onto) for d in docs] if backend != "frozen" else None
        inventories = [onto.inventory(d) for d in docs]
        index_seconds = time.perf_counter() - t0
        vectors = qvectors = None
        if neural:
            import neural as neural_module
            vectors = neural.compute(neural.dense, [d["title"] + " " + d["abstract"] for d in docs])
            qvectors = neural.compute(neural.dense, [neural_module.PREFIX + q["query"] for q in qs])
        stage, dest = new_run("rank_" + backend)
        allrows, rankings, first, explain, latency = [], [], [], [], []
        rows_by_q = {}
        for iq, q in enumerate(qs):
            tq = time.perf_counter()
            text = q["query"]
            scores = bm.scores(text)
            lex = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i]["id"]))
            first += [{"qid": q["qid"], "system": "M1", "rank": r, "id": docs[i]["id"], "score": scores[i]}
                      for r, i in enumerate(lex[:limit], 1)]
            dense = None
            if neural:
                cosine = vectors @ qvectors[iq]
                dense = sorted(range(len(docs)), key=lambda i: (-float(cosine[i]), docs[i]["id"]))
                first += [{"qid": q["qid"], "system": "M2", "rank": r, "id": docs[i]["id"], "score": float(cosine[i])}
                          for r, i in enumerate(dense[:limit], 1)]
            # Shared candidate set for M3-M8.
            if frozen:
                index = {d["id"]: i for i, d in enumerate(docs)}
                cand = sorted((r for (qid, _), r in frozen.items() if qid == q["qid"]), key=lambda r: r["candidate_rank"])
                candidates = [index[r["id"]] for r in cand][:limit]
            elif dense is not None:
                fusion = Counter()
                for order in (lex, dense):
                    for pos, i in enumerate(order[:max(2 * limit, 100)], 1):
                        fusion[i] += 1 / (60 + pos)
                candidates = sorted(fusion, key=lambda i: (-fusion[i], docs[i]["id"]))[:limit]
            else:
                candidates = lex[:limit]
            t_first = time.perf_counter() - tq
            qps = [top_passages(text, ps[i], bm.idf) for i in candidates]
            qkeys = entity_keys(onto, text)
            m4ps = [m4_passages(text, qkeys, units[i], qps[k], bm.idf) for k, i in enumerate(candidates)] if units else None
            tc = time.perf_counter()
            if neural:
                pairs = [(text, docs[i]["title"] + " [SEP] " + v) for i, refs in zip(candidates, qps) for _, v in refs]
                preds = neural.compute(neural.cross, pairs).ravel()
                pairs4 = [(text, docs[i]["title"] + " [SEP] " + v) for i, refs in zip(candidates, m4ps) for _, v in refs]
                preds4 = neural.compute(neural.cross, pairs4).ravel()
            t_cross = time.perf_counter() - tc
            te = time.perf_counter()
            rows, off, off4 = [], 0, 0
            for pos, (i, refs) in enumerate(zip(candidates, qps), 1):
                did = docs[i]["id"]
                if frozen:
                    old = frozen[(q["qid"], did)]
                    base, span, m4, span4 = old["base"], old.get("best_text_span"), old.get("m4"), old.get("m4_span")
                elif neural:
                    s3 = preds[off:off + len(refs)]; j = int(s3.argmax()); base = float(s3[j]); off += len(refs)
                    span = refs[j][0]
                    r4 = m4ps[pos - 1]; s4 = preds4[off4:off4 + len(r4)]; j4 = int(s4.argmax()); off4 += len(r4)
                    m4, span4 = float(s4[j4]), r4[j4][0]
                else:   # lexical debug backend
                    base = scores[i] / (scores[i] + 10) if scores[i] > 0 else 0.0
                    span = refs[0][0]
                    r4 = m4ps[pos - 1]; l4 = [lexical(text, v, bm.idf) for _, v in r4]; j4 = max(range(len(l4)), key=l4.__getitem__)
                    m4, span4 = l4[j4] / (l4[j4] + 10), r4[j4][0]
                full = onto.assess(q["constraints"], ev[i], ("taxon", "geo"), tau, inventories[i])
                tax = onto.assess(q["constraints"], ev[i], ("taxon",), tau, inventories[i])
                geo = onto.assess(q["constraints"], ev[i], ("geo",), tau, inventories[i])
                none = onto.assess(q["constraints"], ev[i], (), tau, inventories[i])
                row = {"qid": q["qid"], "id": did, "candidate_rank": pos, "base": base, "m4": m4,
                       "bm25": scores[i], "flat": full["flat"], "direct": full["direct"], "inferred": full["inferred"],
                       "inferred_tax": tax["inferred"], "inferred_geo": geo["inferred"], "inferred_noedge": none["inferred"],
                       "graded": full["graded"], "violation": full["violation"],
                       "A": 0, "B": full["flat"], "C": full["direct"], "D": full["inferred"],
                       "best_text_span": span, "m4_span": span4}
                rows.append(row)
                if full["witness"] or full["conflict"]:
                    explain.append(trace(q, docs[i], ev[i], onto, full, row, weight, mu, tau, inventories[i]))
            t_ev = time.perf_counter() - te
            rows_by_q[q["qid"]] = rows
            for s in RERANKED:
                for j, r in enumerate(sorted_rows(rows, s, weight, mu), 1):
                    rankings.append({"qid": q["qid"], "system": s, "rank": j, "id": r["id"],
                                     "score": system_score(r, s, weight, mu), "candidate_rank": r["candidate_rank"]})
            allrows.extend(rows)
            latency.append({"qid": q["qid"], "first_stage_s": round(t_first, 4), "cross_encoder_s": round(t_cross, 4),
                            "evidence_s": round(t_ev, 4), "candidates": len(rows)})
            print(f"{iq+1}/{len(qs)}  {q['qid']}  |  {len(rows)} candidates", flush=True)
        checks = invariance(rows_by_q, weight, mu)
        if not all(checks.values()):
            raise RuntimeError(f"Matched-comparison guard failed: {checks}")
        save_lines(stage / "features.jsonl", allrows)
        save_lines(stage / "proofs.jsonl", explain)
        save_lines(stage / "queries.jsonl", qs)
        save_lines(stage / "events.jsonl", [{"id": d["id"], "events": e} for d, e in zip(docs, ev)])
        save_lines(stage / "documents.jsonl", [{k: d.get(k, "") for k in ("id", "url", "doi", "title", "abstract", "source", "stratum")} for d in docs])
        write_table(stage / "rankings.tsv", ["qid", "system", "rank", "id", "score", "candidate_rank"], rankings)
        write_table(stage / "first_stage.tsv", ["qid", "system", "rank", "id", "score"], first)
        write_table(stage / "latency.tsv", list(latency[0]), latency)
        evstats = event_stats(docs, ev, diag)
        save_json(stage / "extraction.json", evstats)
        available = [s for s in SYSTEMS if s in ("M1",) or (s == "M2" and neural) or (s in RERANKED and sorted_rows(allrows[:1], s, weight, mu))]
        save_json(stage / "manifest.json", {
            **platform_record(), "kind": "rank", "schema": 2, "backend": backend, "profile": profile if neural else None,
            "weight": weight, "mu": mu, "tau": tau, "limit": limit,
            "corpus_file": Path(corpus).name, "corpus_sha256": filehash(corpus), "query_sha256": filehash(queries),
            "ontology": {"file": onto.source_path.name, "sha256": filehash(onto.source_path), "version": onto.raw.get("version"),
                         "schema": onto.schema, "pending_edges": sum(1 for w in warnings if w.startswith("pending"))},
            "code": code, "models": neural.info if neural else None,
            "text_scores": f"frozen from {Path(base_from).name}" if base_from else backend,
            "frozen_source_backend": frozen_man.get("backend") if base_from else None,
            "events_input_hash": filehash(events_file) if events_file else None,
            "document_count": len(docs), "query_count": len(qs), "event_count": sum(map(len, ev)),
            "proof_count": len(explain), "systems_available": available,
            "systems_pending": [s for s in SYSTEMS if s not in available],
            "invariance_checks": checks, "common_candidates": True,
            "extractor": "external" if events_file else "rules_v2 (role-typed, linked, negation-aware)",
            "index": "BM25(full text); dense(title+abstract); reciprocal rank fusion, k=60" if neural else "BM25",
            "index_build_seconds": round(index_seconds, 3),
            "evaluation": "awaiting independent relevance labels"})
        os.replace(stage, dest)
        print("Rankings:", dest, flush=True)
        return dest
    finally:
        if neural:
            neural.close()


def trace(q, d, events, onto, full, row, weight, mu, tau, inventory=None):
    """Explanation record: witness event, spans, links, edges, score parts, and deletion checks."""
    c = q["constraints"]
    rec = {"qid": q["qid"], "id": d["id"], "constraints": c, "source": d["url"],
           "base": row["base"], "lambda": weight, "mu": mu, "flat": full["flat"], "direct": full["direct"],
           "inferred": full["inferred"], "graded": full["graded"], "violation": full["violation"],
           "bonus_M7": weight * full["inferred"], "bonus_M8": weight * (full["graded"] - mu * full["violation"]),
           "alternatives": full["alternatives"], "conflict": full["conflict"]}
    if full["witness"]:
        w = full["witness"]
        rec.update({"event": w["event"], "section": w["section"], "passage": w["passage"], "paragraph": w["paragraph"],
                    "sentence": w["sentence"], "steps": w["steps"], "paths": w["paths"], "reliability": w["reliability"],
                    "assertions": w["assertions"], "edges": w["edges"]})
        # Deletion checks at fixed text score: remove ALL evidence for one mandatory role, or an unrelated role.
        deletions = {}
        for role in c:
            altered = [dict(e, roles={k: v for k, v in e["roles"].items() if k != role}) for e in events]
            after = onto.assess(c, altered, tau=tau, inventory=inventory)
            deletions[role] = {"inferred_after": after["inferred"], "graded_after": after["graded"],
                               "score_change_M8": weight * ((after["graded"] - mu * after["violation"]) - (full["graded"] - mu * full["violation"]))}
        rec["deletions"] = deletions
        decisive = next((r for r, p in w["paths"].items() if len(p) > 1), next(iter(c)))
        rec["removed_role"] = decisive
        rec["after_role_removal"] = deletions[decisive]["inferred_after"]
        other = next((k for e in events for k in e["roles"] if k not in c), None)
        rec["control_role"] = other
        if other:
            altered = [dict(e, roles={k: v for k, v in e["roles"].items() if k != other}) for e in events]
            rec["after_control_removal"] = onto.assess(c, altered, tau=tau, inventory=inventory)["inferred"]
        else:
            rec["after_control_removal"] = None
    return rec


def event_stats(docs, ev, diag):
    by_type, by_source, per_stratum = Counter(), Counter(), Counter()
    for d, es in zip(docs, ev):
        per_stratum[d.get("stratum", "")] += len(es)
        for e in es:
            by_type[e["roles"].get("event_type", "?") + (" (negated)" if e.get("negated") else "")] += 1
            for a in e.get("assertions", {}).values():
                by_source[a["source"]] += 1
    totals = Counter()
    for v in diag.values():
        totals.update(v)
    return {"events": sum(map(len, ev)), "documents_with_events": sum(1 for e in ev if e),
            "by_type": dict(by_type), "assertions_by_source": dict(by_source),
            "events_by_stratum": dict(per_stratum), "diagnostics": dict(totals)}
