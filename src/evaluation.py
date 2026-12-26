"""Blinded assessment pools and paired, family-level inference for adjudicated labels (M1-M8).

Primary endpoint (fixed before test labels are read): mean paired difference in nDCG@10, M7 - M6,
natural queries of the test split with >= 1 judged positive document; gains 0/1/3 for grades 0/1/2;
95% interval from 2,000 bootstrap draws over query families. Secondary contrasts use a Wilcoxon
signed-rank test on family-mean differences with Holm adjustment within each split/kind block.
"""
import itertools
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from common import (ROOT, code_manifest, digest, filehash, lines, new_run, platform_record,
                    read_json, save_json, save_lines, table, write_table)
from ranking import ABLATIONS, HYBRID, LEGACY, LLM, RERANKED, SYSTEMS, sorted_rows, system_score

WEIGHTS = (0.0, .1, .25, .5, 1.0)
MUS = (0.0, .5, 1.0)
FIELDS = ["qid", "id", "query", "title", "article_url", "abstract", "grade", "violation", "notes"]
KEYS = ("qid", "id")
PRIMARY = "M7-M6"
SECONDARY = ("M6-M5", "M5-M3", "M8-M7", "M8-M3", "M7-M3", "M4-M3", "M7tax-M6", "M7geo-M6", "M3-M1", "M3-M2")
# Declared before judging, outside the Holm family: LLM baseline, and M6-M8 on the classifier's event index.
EXPLORATORY = ("M9-M3", "M7-M9", "M9ev-M9", "M7h-M6h", "M7h-M7", "M6h-M6", "M8h-M3")
LEGACY_NAMES = {"M7-M6": "D-C", "M7-M3": "D-A", "M6-M5": "C-B", "M5-M3": "B-A"}


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def key(row):
    return row["qid"], row["id"]


def run_systems(run):
    """Systems that a ranking run can score (legacy A-D runs: M3, M5, M6, M7)."""
    man = read_json(run / "manifest.json")
    if man.get("schema") == 2:
        avail = set(man["systems_available"])
        return [s for s in SYSTEMS + ABLATIONS + LLM + HYBRID if s in avail or (s in ABLATIONS and "M7" in avail)
                or (s == "M9ev" and "M9" in avail)]
    return ["M3", "M5", "M6", "M7"]


def first_stage(run):
    path = run / "first_stage.tsv"
    out = defaultdict(list)
    if path.exists():
        for r in table(path):
            out[(r["qid"], r["system"])].append(r["id"])
    return out


def ordered(system, rows, first, qid, weight, mu):
    if system in ("M1", "M2"):
        return first.get((qid, system), [])
    return [r["id"] for r in sorted_rows(rows, system, weight, mu)]


def mk_pool(run, depth, background, qids=None, settings=None, tag=None):
    """Pool of the top `depth` papers of every system and (weight, mu) setting, plus `background` random papers.
    qids restricts the questions (staged judging, e.g. training and development families first); settings replaces
    the weight x mu grid (e.g. the one setting selected on the training families for the test pool); tag names it."""
    if depth < 1 or background < 0:
        raise ValueError("Invalid pool settings.")
    run = Path(run)
    manifest = read_json(run / "manifest.json")
    if manifest["kind"] != "rank":
        raise ValueError("Choose a ranking run.")
    path = ROOT / "annotations" / (run.name + f"_k{depth}_bg{background}" + (f"_{tag}" if tag else ""))
    if (path / "pool.json").exists():
        return path
    docs = {i["id"]: i for i in lines(run / "documents.jsonl")}
    queries = {q["qid"]: q for q in lines(run / "queries.jsonl")}
    systems = run_systems(run)
    first = first_stage(run)
    pools = []
    grid = settings or list(itertools.product(sorted(set(WEIGHTS) | {manifest["weight"]}), MUS))
    for qid, rows in grouped(lines(run / "features.jsonl"), "qid").items():
        if qids is not None and qid not in qids:
            continue
        keep = set()
        for system, (weight, mu) in itertools.product(systems, grid):
            keep.update(ordered(system, rows, first, qid, weight, mu)[:depth])
        outside = sorted(set(docs) - {r["id"] for r in rows} - keep)
        rand = random.Random("background-2026-" + qid)
        keep.update(rand.sample(outside, min(background, len(outside))))
        for did in sorted(keep):
            d = docs[did]
            pools.append({"qid": qid, "id": did, "query": queries[qid]["query"], "title": d["title"],
                          "article_url": d["url"], "abstract": d["abstract"], "grade": "", "violation": "", "notes": ""})
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    staging = Path(tempfile.mkdtemp(prefix=".pool-", dir=path.parent))
    # Carry over judgments only for the same frozen queries and corpus. Assessor slots are stable across runs.
    previous = []
    for mp in sorted(path.parent.glob("*/pool.json"), key=lambda p: p.stat().st_mtime_ns):
        earlier = read_json(mp)
        if (earlier.get("corpus_sha256") == manifest["corpus_sha256"] and
                earlier.get("input_query_sha256") == manifest["query_sha256"]):
            previous.append(mp.parent)
    for index in (1, 2):
        old = {}
        for parent in previous:
            old.update({key(r): r for r in table(parent / f"assessor_{index}.csv") if r["grade"].strip()})
        order = []
        for r in pools:
            rec = dict(r)
            if key(r) in old:
                rec.update({k: old[key(r)][k] for k in ("grade", "violation", "notes")})
            order.append(rec)
        random.Random(f"blind-assessor-{index}").shuffle(order)
        write_table(staging / f"assessor_{index}.csv", FIELDS, order)
    historical = {}
    keep_ids = {key(r) for r in pools}
    for parent in previous:
        if (parent / "adjudication.csv").is_file():
            historical.update({key(r): r for r in table(parent / "adjudication.csv") if r.get("final_grade") and key(r) in keep_ids})
    if historical:
        write_table(staging / "adjudication.csv", list(next(iter(historical.values()))), historical.values())
    write_table(staging / "pool_ids.tsv", ["qid", "id"], pools)
    save_json(staging / "pool.json", {"run": run.name, "features_sha256": filehash(run / "features.jsonl"),
                                      "queries_sha256": filehash(run / "queries.jsonl"), "run_weight": manifest["weight"],
                                      "corpus_sha256": manifest["corpus_sha256"], "input_query_sha256": manifest["query_sha256"],
                                      "pool_ids_sha256": filehash(staging / "pool_ids.tsv"), "depth": depth, "background": background,
                                      "systems": systems, "n_pairs": len(pools), "assessment_unit": "query and document",
                                      "weight_grid": WEIGHTS, "mu_grid": MUS, "settings": [list(x) for x in grid],
                                      "qids": sorted(qids) if qids is not None else None, "tag": tag})
    try:
        os.rename(staging, path)
    except OSError:
        if not (path / "pool.json").exists():
            raise
        import shutil
        shutil.rmtree(staging)
    return path


def read_assessor(path, expected):
    rows = table(path)
    result = {key(r): r for r in rows}
    if len(rows) != len(result) or set(result) != expected:
        raise ValueError(f"Rows/IDs changed in {path.name}.")
    for r in result.values():
        if r["grade"].strip() not in ("", "0", "1", "2"):
            raise ValueError(f"Invalid grade at {key(r)}")
        r["grade"] = r["grade"].strip(); r["violation"] = r["violation"].strip().lower()
        if r["violation"] not in ("", "yes", "no", "unknown"):
            raise ValueError(f"Invalid violation at {key(r)}")
    return result


def kappa(a, b):
    if not a:
        return None
    ca, cb = Counter(a), Counter(b)
    actual = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
    expected = sum(abs(x - y) * nx * ny for x, nx in ca.items() for y, ny in cb.items()) / len(a) ** 2
    return 1 - actual / expected if expected else None


def consensus(pool):
    expected = {key(r) for r in table(pool / "pool_ids.tsv")}
    one = read_assessor(pool / "assessor_1.csv", expected); two = read_assessor(pool / "assessor_2.csv", expected)
    path = pool / "adjudication.csv"
    previous_rows = table(path) if path.exists() else []
    saved = {key(r): r for r in previous_rows}
    qrels = defaultdict(dict); conflicts = []; missing = 0; pending = 0; first = []; second = []
    for k in sorted(expected):
        a, b = one[k], two[k]
        if not a["grade"] or not b["grade"]:
            missing += 1; continue
        first.append(int(a["grade"])); second.append(int(b["grade"]))
        ga, gb = a["grade"], b["grade"]
        va, vb = a["violation"] or "unknown", b["violation"] or "unknown"
        if (ga, va) == (gb, vb):
            grade, vio = ga, va
        else:
            old = saved.get(k, {})
            sig = digest([ga, gb, va, vb])
            valid = old.get("signature") == sig
            grade = old.get("final_grade", "").strip() if valid else ""
            vio = old.get("final_violation", "").strip().lower() if valid else ""
            record = {"qid": k[0], "id": k[1], "query": a["query"], "title": a["title"], "article_url": a["article_url"],
                      "grade_1": ga, "grade_2": gb, "violation_1": va, "violation_2": vb, "signature": sig,
                      "final_grade": grade, "final_violation": vio}
            conflicts.append(record)
            if grade == "" or vio == "":
                pending += 1; continue
            if grade not in ("0", "1", "2") or vio not in ("yes", "no", "unknown"):
                raise ValueError(f"Invalid adjudication at {k}")
        qrels[k[0]][k[1]] = (int(grade), vio)
    if conflicts and previous_rows != conflicts:
        if path.exists():
            from common import atomic
            backup = pool / "history" / ("adjudication_" + filehash(path)[:12] + ".csv")
            if not backup.exists():
                atomic(backup, path.read_bytes())
        write_table(path, list(conflicts[0]), conflicts)
    return qrels, {"expected_pairs": len(expected), "missing_from_either_assessor": missing,
                   "disagreements": len(conflicts), "pending_adjudication": pending,
                   "weighted_kappa_before_adjudication": kappa(first, second)}


# ---------------- metrics ----------------
def dcg(grades):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg(order, labels, k):
    ideal = dcg(sorted((v[0] for v in labels.values()), reverse=True)[:k])
    return dcg([labels.get(d, (0, ""))[0] for d in order[:k]]) / ideal if ideal else ""


def binary_metrics(order, labels, threshold):
    rel = {d for d, (g, _) in labels.items() if g >= threshold}
    if not rel:
        return "", "", ""
    top = order[:10]
    p5 = sum(d in rel for d in order[:5]) / 5
    mrr = next((1 / i for i, d in enumerate(top, 1) if d in rel), 0.0)
    hits, ap = 0, 0.0
    for i, d in enumerate(top, 1):
        if d in rel:
            hits += 1
            ap += hits / i
    return p5, mrr, ap / min(len(rel), 10)


def query_metrics(order, labels, flags=None):
    top = order[:10]
    known = [labels[d] for d in top if d in labels]
    known_v = [v for g, v in known if v != "unknown"]
    positive = {i for i, (g, v) in labels.items() if g > 0}
    condensed = [d for d in order if d in labels]
    out = {"ndcg10": ndcg(order, labels, 10), "ndcg5": ndcg(order, labels, 5), "ndcg10_condensed": ndcg(condensed, labels, 10)}
    for t in (2, 1):
        p5, mrr, ap = binary_metrics(order, labels, t)
        out.update({f"p5_g{t}": p5, f"mrr10_g{t}": mrr, f"map10_g{t}": ap})
    out.update({"judged10": len(known) / len(top) if top else "",
                "violation_rate10": sum(v == "yes" for v in known_v) / len(known_v) if known_v else "",
                "violation_known_n": len(known_v), "top_n": len(top),
                "pooled_recall100": len(positive.intersection(order[:100])) / len(positive) if positive else ""})
    if flags is not None:
        out["proof_coverage10"] = sum(flags.get(d, 0) for d in top) / len(top) if top else ""
    return out


def choose_weight(features, qs, qrels, fallback):
    """lambda on train families with pairwise logistic loss of M6 (direct event matching); never dev/test."""
    batches = []
    for q in qs:
        if q["split"] != "train" or q["kind"] != "natural":
            continue
        qid = q["qid"]; labels = qrels[qid]
        rows = [(r, labels[r["id"]][0]) for r in features[qid] if r["id"] in labels]
        pairs = [(a["base"] - b["base"], a["C"] - b["C"]) for a, ga in rows for b, gb in rows if ga > gb]
        if pairs:
            batches.append(pairs)
    if not batches:
        return fallback, "prespecified (no graded training pairs)"
    if not any(x for pairs in batches for _, x in pairs):
        return fallback, "prespecified (training pairs uninformative for M6)"

    def loss(w):
        return statistics.mean(statistics.mean(math.log1p(math.exp(-(s + w * h))) for s, h in pairs) for pairs in batches)
    return min(WEIGHTS, key=lambda w: (loss(w), w)), "pairwise logistic on train-M6; frozen for M5-M8"


def choose_mu(features, qs, qrels, weight, fallback=1.0):
    """mu (M8 penalty) on train families with lambda already locked; same loss."""
    batches = []
    for q in qs:
        if q["split"] != "train" or q["kind"] != "natural":
            continue
        labels = qrels[q["qid"]]
        rows = [(r, labels[r["id"]][0]) for r in features[q["qid"]] if r["id"] in labels and "graded" in r]
        pairs = [(a, b) for a, ga in rows for b, gb in rows if ga > gb]
        if pairs:
            batches.append(pairs)
    if not batches or not any(a["violation"] != b["violation"] for p in batches for a, b in p):
        return fallback, "prespecified (training pairs uninformative for the M8 penalty)"

    def loss(m):
        return statistics.mean(statistics.mean(math.log1p(math.exp(-(system_score(a, "M8", weight, m) - system_score(b, "M8", weight, m))))
                                               for a, b in pairs) for pairs in batches)
    return min(MUS, key=lambda m: (loss(m), m)), "pairwise logistic on train-M8 with lambda locked"


# ---------------- inference ----------------
def interval(per, seed, reps=2000):
    fam = grouped(per, "family")
    if len(fam) < 2:
        return "", ""
    groups = [(sum(x["difference"] for x in g), len(g)) for g in fam.values()]
    rng = random.Random(seed); vals = []
    for _ in range(reps):
        sample = rng.choices(groups, k=len(groups))
        vals.append(sum(x[0] for x in sample) / sum(x[1] for x in sample))
    vals.sort()
    return vals[int(.025 * (reps - 1))], vals[int(.975 * (reps - 1))]


def wilcoxon(values):
    """Two-sided Wilcoxon signed-rank test (zeros dropped). Exact permutation distribution of the
    (average-tied) ranks for n <= 60, normal approximation with tie correction otherwise."""
    d = [v for v in values if abs(v) > 1e-12]
    n = len(d)
    if n == 0:
        return {"n": 0, "w_plus": "", "p": ""}
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-12:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    w = sum(r for r, v in zip(ranks, d) if v > 0)
    if n <= 60:
        twice = [int(round(2 * r)) for r in ranks]
        total = sum(twice)
        dist = [0] * (total + 1)
        dist[0] = 1
        for r in twice:
            for s in range(total, r - 1, -1):
                dist[s] += dist[s - r]
        allc = 2 ** n
        w2 = int(round(2 * w))
        lo = sum(dist[:w2 + 1]) / allc
        hi = sum(dist[w2:]) / allc
        p = min(1.0, 2 * min(lo, hi))
    else:
        mean = n * (n + 1) / 4
        ties = Counter(ranks)
        var = n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in ties.values()) / 48
        z = (abs(w - mean) - .5) / math.sqrt(var) if var > 0 else 0.0
        p = math.erfc(z / math.sqrt(2))
    return {"n": n, "w_plus": w, "p": p}


def holm(pvals):
    items = sorted((p, i) for i, p in enumerate(pvals) if p != "")
    m = len(items)
    adj = [""] * len(pvals)
    running = 0.0
    for rank_, (p, i) in enumerate(items):
        running = max(running, min(1.0, (m - rank_) * p))
        adj[i] = running
    return adj


# ---------------- evaluation ----------------
def read_qrels(path, expected):
    """{qid: {id: (grade, violation)}} from a TSV with qid, id, grade[, violation] (e.g. LLM relevance labels); every
    pooled pair must be labelled."""
    rows = table(path)
    q = defaultdict(dict)
    for r in rows:
        g = str(r["grade"]).strip()
        if g not in ("0", "1", "2"):
            raise ValueError(f"Invalid grade {g!r} in {path} for {r['qid']} {r['id']}")
        q[r["qid"]][r["id"]] = (int(g), (r.get("violation") or "unknown").strip().lower() or "unknown")
    missing = [k for k in expected if k[1] not in q.get(k[0], {})]
    return q, {"expected_pairs": len(expected), "missing_from_qrels": len(missing), "source": str(path),
               "qrels_sha256": filehash(path), "disagreements": None, "pending_adjudication": 0,
               "missing_from_either_assessor": len(missing)}


def evaluate(run, pool, calibration=None, qrels=None):
    """Evaluation of a ranking run on its pool, with the adjudicated expert labels or, with qrels=<tsv>, with an external
    label set covering the pool (LLM relevance labels; the output records the source and its checksum)."""
    run, pool = Path(run), Path(pool)
    meta = read_json(pool / "pool.json")
    if (meta["features_sha256"] != filehash(run / "features.jsonl") or meta["queries_sha256"] != filehash(run / "queries.jsonl")
            or meta["run"] != run.name or meta["pool_ids_sha256"] != filehash(pool / "pool_ids.tsv")):
        raise ValueError("The assessment pool does not match this ranking run.")
    if qrels:
        qrels, status = read_qrels(Path(qrels), {key(r) for r in table(pool / "pool_ids.tsv")})
        if status["missing_from_qrels"]:
            raise ValueError(f"The label file does not cover the pool: {status}")
    else:
        qrels, status = consensus(pool)
    if status["missing_from_either_assessor"] or status["pending_adjudication"]:
        print("Awaiting expert labels:", status)
        return None
    pooled = {r["qid"] for r in table(pool / "pool_ids.tsv")}
    qs = [q for q in lines(run / "queries.jsonl") if q["qid"] in pooled]       # staged pools hold a subset
    features = grouped(lines(run / "features.jsonl"), "qid")
    man = read_json(run / "manifest.json")
    systems = run_systems(run)
    first = first_stage(run)
    if calibration:
        c = read_json(calibration); weight = float(c["selected_weight"]); mu = float(c.get("selected_mu", 1.0))
        how = how_mu = "locked from " + Path(calibration).name
        if not (0 <= weight <= 1 and mu >= 0):
            raise ValueError("Invalid frozen weight.")
    else:
        weight, how = choose_weight(features, qs, qrels, man["weight"])
        mu, how_mu = choose_mu(features, qs, qrels, weight, man.get("mu", 1.0))
    out, dest = new_run("evaluation")
    per = []; final_order = []; exclusion = Counter(); counts = Counter()
    for q in qs:
        qid = q["qid"]; labels = qrels[qid]; group = (q["split"], q["kind"]); counts[group] += 1
        if not any(g for g, _ in labels.values()):
            exclusion[group] += 1
        flags = {r["id"]: r.get("inferred", r.get("D", 0)) for r in features[qid]}
        for sys in systems:
            order = ordered(sys, features[qid], first, qid, weight, mu)
            if not order:
                continue
            final_order.extend({"qid": qid, "system": sys, "rank": j, "id": d} for j, d in enumerate(order, 1))
            per.append({"qid": qid, "family": q["family"], "split": group[0], "kind": group[1], "system": sys,
                        **query_metrics(order, labels, flags)})
    metric_names = [k for k in per[0] if k not in ("qid", "family", "split", "kind", "system", "violation_known_n", "top_n")]
    summaries, contrasts, checks, depth_rows = [], [], [], []
    for (split, kind), num in sorted(counts.items()):
        subset = [r for r in per if r["split"] == split and r["kind"] == kind]
        series = {s: {r["qid"]: r for r in subset if r["system"] == s and r["ndcg10"] != ""} for s in systems}
        for s in systems:
            entries = [r for r in subset if r["system"] == s]
            summary = {"split": split, "kind": kind, "system": s, "queries": num, "excluded_no_relevant": exclusion[(split, kind)]}
            for metric in metric_names:
                vals = [r[metric] for r in entries if r.get(metric, "") != ""]
                summary[metric] = statistics.mean(vals) if vals else ""
            summaries.append(summary)
        block = []
        for comp in (PRIMARY,) + SECONDARY + EXPLORATORY:
            a, b = comp.split("-")
            if a not in series or b not in series:
                continue
            diffs = [{"family": r["family"], "difference": r["ndcg10"] - series[b][qid]["ndcg10"]}
                     for qid, r in series[a].items() if qid in series[b]]
            lo, hi = interval(diffs, 1417)
            fam = grouped(diffs, "family")
            wx = wilcoxon([statistics.mean(x["difference"] for x in g) for g in fam.values()])
            block.append({"split": split, "kind": kind, "comparison": comp, "legacy": LEGACY_NAMES.get(comp, ""),
                          "role": "primary" if comp == PRIMARY else ("secondary" if comp in SECONDARY else "exploratory"), "queries": len(diffs), "families": len(fam),
                          "delta_ndcg10": statistics.mean(r["difference"] for r in diffs) if diffs else "",
                          "ci95_low": lo, "ci95_high": hi, "wilcoxon_n_nonzero": wx["n"], "wilcoxon_p": wx["p"]})
        adj = holm([c["wilcoxon_p"] if c["role"] == "secondary" else "" for c in block])
        for c, p in zip(block, adj):
            c["holm_p"] = p if c["role"] == "secondary" else ""
        contrasts.extend(block)
        # Family check table for the primary contrast.
        if "M7" in series and "M6" in series:
            for fam, members in sorted(grouped([r for r in subset if r["system"] == "M7"], "family").items()):
                ids = [m["qid"] for m in members]
                m6 = [series["M6"][i]["ndcg10"] for i in ids if i in series["M6"]]
                m7 = [series["M7"][i]["ndcg10"] for i in ids if i in series["M7"]]
                j6 = sum(round(r["judged10"] * r["top_n"]) for r in subset if r["system"] == "M6" and r["qid"] in ids)
                j7 = sum(round(r["judged10"] * r["top_n"]) for r in subset if r["system"] == "M7" and r["qid"] in ids)
                checks.append({"split": split, "kind": kind, "family": fam, "variants": len(ids), "eligible": len(m7),
                               "M6_ndcg10": statistics.mean(m6) if m6 else "", "M7_ndcg10": statistics.mean(m7) if m7 else "",
                               "difference": statistics.mean(m7) - statistics.mean(m6) if m6 and m7 else "",
                               "judged_top10_M6": j6, "judged_top10_M7": j7})
            # Sensitivity to pooling depth: labels outside the depth-k pool are treated as unjudged.
            for k in sorted({5, 10, int(meta["depth"])}):
                diffs = []
                for q in qs:
                    if (q["split"], q["kind"]) != (split, kind):
                        continue
                    qid = q["qid"]
                    pool_k = set()
                    for s in systems:
                        pool_k.update(ordered(s, features[qid], first, qid, weight, mu)[:k])
                    lab = {d: v for d, v in qrels[qid].items() if d in pool_k}
                    o7 = ordered("M7", features[qid], first, qid, weight, mu)
                    o6 = ordered("M6", features[qid], first, qid, weight, mu)
                    n7, n6 = ndcg(o7, lab, 10), ndcg(o6, lab, 10)
                    if n7 != "" and n6 != "":
                        diffs.append({"family": q["family"], "difference": n7 - n6})
                lo, hi = interval(diffs, 1417)
                depth_rows.append({"split": split, "kind": kind, "pool_depth": k, "queries": len(diffs),
                                   "delta_ndcg10_M7_M6": statistics.mean(d["difference"] for d in diffs) if diffs else "",
                                   "ci95_low": lo, "ci95_high": hi})
    for name, rows in (("per_query.tsv", per), ("metrics.tsv", summaries), ("contrasts.tsv", contrasts),
                       ("family_check.tsv", checks), ("depth_sensitivity.tsv", depth_rows)):
        if rows:
            write_table(out / name, list(rows[0]), rows)
    # Consistency of the family table with per_query.tsv (no query dropped or double-counted).
    for c in checks:
        n = sum(1 for r in per if r["system"] == "M7" and r["family"] == c["family"] and r["split"] == c["split"]
                and r["kind"] == c["kind"] and r["ndcg10"] != "")
        if n != c["eligible"]:
            raise RuntimeError(f"Family table mismatch for {c['family']}")
    write_table(out / "rankings_final.tsv", ["qid", "system", "rank", "id"], final_order)
    write_table(out / "qrels.tsv", ["qid", "id", "grade", "violation"],
                [{"qid": q, "id": i, "grade": g, "violation": v} for q, ds in qrels.items() for i, (g, v) in ds.items()])
    lat = table(run / "latency.tsv") if (run / "latency.tsv").exists() else []
    latency = {k: statistics.mean(float(r[k]) for r in lat) for k in ("first_stage_s", "cross_encoder_s", "evidence_s")} if lat else None
    save_json(out / "evaluation.json", {**platform_record(), **status, "kind": "evaluation", "source_run": run.name,
                                        "backend": man["backend"], "systems": systems,
                                        "selected_weight": weight, "weight_source": how, "selected_mu": mu, "mu_source": how_mu,
                                        "code": code_manifest(), "pool": pool.name, "pool_depth": meta["depth"],
                                        "calibration_sha256": filehash(calibration) if calibration else None,
                                        "label_hashes": {n: filehash(pool / n) for n in ("assessor_1.csv", "assessor_2.csv", "adjudication.csv") if (pool / n).exists()},
                                        "mean_latency_seconds_per_query": latency,
                                        "endpoint": "M7-M6 (legacy D-C), natural test, nDCG@10, gains 0/1/3; 2,000 family bootstrap draws",
                                        "secondary": "Wilcoxon signed-rank on family means, Holm within split/kind",
                                        "binary_metrics": "P@5, MRR@10, MAP@10 at grade>=2 (g2, primary) and grade>=1 (g1)"})
    os.replace(out, dest); print("Evaluation:", dest)
    return dest


def power(evaluation, delta=.05, comparison=PRIMARY, sims=2000, seed=7):
    """Sample-size planning from pilot variability (train/dev natural only; test is never read)."""
    evaluation = Path(evaluation)
    per = table(evaluation / "per_query.tsv")
    a, b = comparison.split("-")
    rows = [r for r in per if r["kind"] == "natural" and r["split"] in ("train", "dev") and r["ndcg10"] != ""]
    by = {(r["qid"], r["system"]): r for r in rows}
    fam = defaultdict(list)
    for r in rows:
        if r["system"] == a and (r["qid"], b) in by:
            fam[r["family"]].append(float(r["ndcg10"]) - float(by[(r["qid"], b)]["ndcg10"]))
    means = [statistics.mean(v) for v in fam.values()]
    if len(means) < 3:
        raise ValueError("Need at least three labelled train/dev families to plan the sample size.")
    sd = statistics.stdev(means)
    centred = [m - statistics.mean(means) + delta for m in means]
    rng = random.Random(seed)
    out = []
    for n in (20, 30, 40, 60, 80, 100, 150, 200):
        hits = 0
        for _ in range(sims):
            s = [rng.choice(centred) for _ in range(n)]
            m, se = statistics.mean(s), statistics.stdev(s) / math.sqrt(n)
            hits += (m - 1.96 * se) > 0
        out.append({"families": n, "power": hits / sims})
    stage, dest = new_run("power")
    write_table(stage / "power.tsv", ["families", "power"], out)
    save_json(stage / "power.json", {"source": evaluation.name, "comparison": comparison, "assumed_delta": delta,
                                     "pilot_families": len(means), "pilot_mean": statistics.mean(means), "pilot_sd_family_means": sd,
                                     "method": "resampling of centred pilot family means shifted to delta; 95% normal interval lower bound > 0"})
    os.replace(stage, dest)
    print("Power analysis:", dest)
    for r in out:
        print(f"  {r['families']:>4} families: power {r['power']:.2f}")
    return dest
