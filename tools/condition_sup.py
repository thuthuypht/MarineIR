"""Condition-level supervision: a language model learns from human judgments of single conditions and is applied to new query types.

The assessors of TREC Precision Medicine 2017-2019 judged not only whether an abstract is relevant but also, separately, its disease,
its genes and whether it is about precision medicine (2019: which treatments it names). These labels train the condition verifier of
tools/graph_rag.py. The comparison is a 2 x 2 design on identical training pairs, model and number of steps:

  arm overall   one statement ("the paper is relevant to this search"), trained on the relevance grade
  arm cond      one statement per condition, trained on the label of that condition, followed by the overall statement
  facts 0 | 1   without or with graph facts that the abstract does not state itself: other names, subclasses, relations

  data     --run RUN --out OUT                 training pairs from the judgments of 2017-2019 (RUN: output of tools/graph_rag.py with 2020)
  train    --run RUN --out OUT --arm A --facts F     LoRA training on 2017-2019; saves the adapter and scores the candidates of 2020
  score    --adapter DIR --arm A --facts F --pairs P --docs D --to J     any other pair file (no adapter: zero-shot verifier)
  rerank   --pairs P --docs D --to J           Qwen3-Reranker, zero-shot
  devreport --run RUN --out OUT                all arms on the 2020 topics
  devfuse  --run RUN --out OUT                 combinations with the text systems on the 2020 topics

DATA USE. The 2020 topics were the frozen test of an earlier system (tools/graph_rag.py, Kaggle version 18). They are spent as a test set
and serve here as DEVELOPMENT data for the transfer to a new query type (disease + gene + treatment). Every choice is made on
2017-2020. The new test collection is TREC Genomics 2005 (tools/genomics2005.py); its judgments are not used in this file.
"""
import argparse
import csv
import io
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
import graph_rag as gr  # noqa: E402
import trec_pm as pm  # noqa: E402

norm = pm.norm
Y_PM = {"Human PM": 1.0, "Animal PM": .5, "Not PM": 0.0}
Y_DIS = {"Exact": 1.0, "More Specific": 1.0, "More General": .5, "Not Disease": 0.0}
Y_GEN = {"Exact": 1.0, "Missing Variant": .5, "Different Variant": .5, "Missing Gene": 0.0}
SYSTEM = "You check whether a research paper satisfies the conditions of a literature search. Be strict: a condition holds only if the paper itself supports it."


# ---------------- statements, facts, prompt ----------------
def statements(t):
    return gr.conditions(t)


def overall(question):
    return f"The paper is relevant to this search: {question}."


def pick(ms, title):
    """Most frequent mention, mentions of the title first."""
    c = Counter(ms); return max(c, key=lambda m: (norm(m) in title, c[m], len(m)))


def name_facts(kind, wanted, same, sub, text, title):
    """Facts on names: only what the abstract does not say itself. same / sub: mentions of the requested concept / (mention, class)."""
    out = []
    if same and f" {norm(wanted)} " not in f" {text} ":
        m = pick(same, title); out.append((kind, f'"{m}" is another name of {wanted}'))
    if sub:
        m = pick([x for x, _ in sub], title); out.append((kind, f'"{m}" is a kind of {wanted}'))
    return out


def facts(T, doc, ann, ev):
    """Knowledge facts of a TREC-PM pair. ev: evidence lines of tools/graph_rag.py (its relation line is taken over)."""
    text, title = norm(doc["title"] + ". " + doc["abstract"]), norm(doc["title"]); same, sub = [], []; g, c = defaultdict(list), []
    for k, cid, ms in ann["entities"]:
        ids = set(gr.ids_of(cid)) if k != "V" else set()
        if k == "D":
            for m in ms:
                lv, lab = T.dis.level(m, ids)
                if lv == 3:
                    same.append(m)
                elif lv == 2:
                    sub.append((m, lab))
        elif k == "G":
            for n, s, _ in T.genes:
                if s & ids:
                    g[n] += ms
        elif k == "C" and T.drug and T.drug[1] & ids:
            c += ms
    out = name_facts("disease", T.t["disease"].lower(), same, sub, text, title)
    for n, *_ in T.genes:
        if g[n]:
            out += name_facts("gene", n, g[n], [], text, title)
    if T.drug and c:
        out += name_facts("treatment", T.drug[0], c, [], text, title)
    rel = next((s for k, s in ev if k == "relations"), "")
    return out + ([("the paper reports", "; ".join(rel.split("; ")[:3]))] if rel else [])


def prompt(stm, doc, fact, abstract):
    g = "\nFacts from a knowledge graph:\n" + "\n".join(f"- {k}: {s}" for k, s in fact) + "\n" if fact else ""
    return (f"Title: {doc['title']}\n\nAbstract: {abstract or '(no abstract)'}\n{g}\nCheck each statement against the paper:\n" + "\n".join(f"{i}. {c}" for i, c in enumerate(stm, 1)) +
            "\n\nAnswer every statement with Yes or No, one per line, in the form \"1: Yes\".")


def encode(tok, stm, doc, fact, max_doc):
    return gr.chain_seq(tok, SYSTEM, prompt(stm, doc, fact, gr.cut(tok, doc["abstract"], max_doc)), len(stm))


def arm_view(stm, y, ques, y_all, arm):
    """Statements and labels of one pair in one arm (None: no human label)."""
    return ([*stm, overall(ques)], [*y, y_all]) if arm == "cond" else ([overall(ques)], [y_all])


# ---------------- training pairs ----------------
def judgments():
    """(topic, paper) -> labels of the single conditions."""
    out = {}
    for y, (_, _, fj) in pm.FILES.items():
        for r in csv.DictReader(io.StringIO(pm.get(pm.NIST + fj).decode("utf-8", "replace"))):
            if not r["trec_doc_id"].isdigit() or r["pm_rel_desc"] not in Y_PM:
                continue
            g = [Y_GEN[r[f"gene{i}_annotation_desc"]] for i in (1, 2, 3) if r.get(f"gene{i}_annotation_desc") in Y_GEN]
            tr = [x.strip().strip("'\"").strip() for x in (r.get("treatments") or "").strip("[] ").split(",")]
            out[(f"{y}-{r['trec_topic_number']}", r["trec_doc_id"])] = {"pm": Y_PM[r["pm_rel_desc"]], "disease": Y_DIS.get(r["disease_desc"]), "gene": max(g) if g else None, "treatments": [x for x in tr if len(x) > 3]}
    return out


def cmd_data(a):
    a.out.mkdir(parents=True, exist_ok=True); t0 = time.time(); topics = json.loads((a.run / "topics.json").read_text()); qrels = json.loads((a.run / "qrels.json").read_text()); links = json.loads((a.run / "links.json").read_text())
    vocab = json.loads(gr.VOCAB.read_text(encoding="utf-8")); D = {d["id"]: d for d in gr.jl(a.run / "pubmed.jsonl.gz")}; ann = {r["id"]: r for r in gr.jl(a.run / "annotations.jsonl.gz")}
    J = judgments(); bg = {}; Ts = {q: gr.Topic(q, t, vocab, links, bg) for q, t in topics.items()}; rng = random.Random(7); rows = []; drugs = Counter(x.lower() for v in J.values() for x in set(v["treatments"]))
    pool = sorted(x for x, n in drugs.items() if n >= 3); txt = lambda d: (D[d]["title"] + " " + D[d]["abstract"]).lower()

    def add(q, t, d, y, y_all, kind, T=None):
        T = T or Ts[q]; ev = gr.analyse_doc(T, D[d], ann[d])[1]
        rows.append({"qid": q, "id": d, "kind": kind, "stm": statements(t), "y": y, "question": gr.question(t), "y_all": y_all, "facts": facts(T, D[d], ann[d], ev)})
    for q in sorted(q for q, t in topics.items() if t["year"] < 2020):
        t = topics[q]; P = defaultdict(list)
        for d, g in sorted(qrels[q].items()):
            j = J.get((q, d))
            if d in D and D[d]["abstract"] and j:
                P["g2" if g == 2 else "g1" if g == 1 else "hard" if j["pm"] else "easy"].append((d, g, j))
        for k, n in (("g2", a.n[0]), ("g1", a.n[1]), ("hard", a.n[2]), ("easy", a.n[3])):
            for d, g, j in rng.sample(P[k], min(n, len(P[k]))):
                add(q, t, d, [j["disease"], j["gene"], j["pm"]], g / 2, k)
        # treatment condition: a treatment that the assessors listed (same grade) or one that the paper does not name (grade 0)
        tr = [x for k in ("g2", "g1") for x in P[k] if x[2]["treatments"]]; rng.shuffle(tr)
        for i, (d, g, j) in enumerate(tr[:a.n[4]]):
            true = [x for x in j["treatments"] if x.lower() in txt(d)]
            if i % 2 == 0 and true:
                x, y = rng.choice(true), 1.0
            else:
                x, y = rng.choice([z for z in pool if z not in txt(d)]), 0.0
            t2 = {**t, "treatment": x}; T = gr.Topic(q, t, vocab, links, bg); add(q, t2, d, [j["disease"], j["gene"], y], g / 2 if y else 0.0, "treatment+" if y else "treatment-", T)
        # gene swapped for a gene that the paper does not name
        for d, g, j in rng.sample(P["g2"], min(a.n[5], len(P["g2"]))):
            z = topics[rng.choice([x for x in topics if topics[x]["year"] < 2020 and topics[x]["gene"] != t["gene"]])]; t2 = {**t, "gene": z["gene"]}; T = gr.Topic(q, t2, vocab, links, bg)
            if gr.analyse_doc(T, D[d], ann[d])[0]["tar_mean"] == 0:
                add(q, t2, d, [j["disease"], 0.0, j["pm"]], 0.0, "gene-", T)
    rng.shuffle(rows); gr.save_jl(a.out / "train.jsonl.gz", rows); need = {r["id"] for r in rows}
    # candidates of the 2020 topics with their knowledge facts
    dev = [r for r in gr.jl(a.run / "pairs.jsonl.gz") if topics[r["qid"]]["year"] == 2020]
    for r in dev:
        r["facts"] = facts(Ts[r["qid"]], D[r["id"]], ann[r["id"]], r["ev"]); r["stm"] = statements(topics[r["qid"]]); r["question"] = gr.question(topics[r["qid"]])
    gr.save_jl(a.out / "dev.jsonl.gz", dev); need |= {r["id"] for r in dev}; gr.save_jl(a.out / "documents.jsonl.gz", (D[d] for d in sorted(need, key=int)))
    st = {"train": len(rows), "kinds": dict(Counter(r["kind"] for r in rows)), "with_facts": round(sum(bool(r["facts"]) for r in rows) / len(rows), 3), "labels": sum(y is not None for r in rows for y in r["y"]),
          "mean_label": [round(sum(v) / len(v), 3) for i in range(3) for v in [[r["y"][i] for r in rows if r["y"][i] is not None]]], "mean_overall": round(sum(r["y_all"] for r in rows) / len(rows), 3), "dev": len(dev), "dev_with_facts": round(sum(bool(r["facts"]) for r in dev) / len(dev), 3)}
    pm.dump(a.out / "data.json", st); print("SUP data", st, f"({time.time() - t0:.0f}s)")
    for r in rows[:3]:
        print("SUP example", r["qid"], r["id"], r["kind"], r["y"], r["y_all"], r["facts"])


# ---------------- LoRA training ----------------
def lora(model):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))


def slot_logits(lm, x, m, pos, yes, no):
    """log P(yes) - log P(no) at (row, position) pairs."""
    import torch
    h = lm.model(input_ids=x, attention_mask=m, use_cache=False).last_hidden_state; z = lm.lm_head(h[pos[0], pos[1]]).float()
    return torch.logsumexp(z[:, yes], -1) - torch.logsumexp(z[:, no], -1)


def cmd_train(a):
    import torch
    rows = gr.jl(a.out / "train.jsonl.gz")[:a.limit or None]; docs = {d["id"]: d for d in gr.jl(a.out / "documents.jsonl.gz")}; name = f"{a.arm}{a.facts}"; t0 = time.time()
    tok, base = gr.load_lm(a.model); torch.manual_seed(a.seed); rng = random.Random(a.seed); model = lora(base); lm = model.base_model.model; dev = next(base.parameters()).device; model.train()
    yes, no = gr.firsts(tok, [" Yes", "Yes"]), gr.firsts(tok, [" No", "No"]); pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id; X = []
    for r in rows:
        stm, y = arm_view(r["stm"], r["y"], r["question"], r["y_all"], a.arm); ids, pl = encode(tok, stm, docs[r["id"]], r["facts"] if a.facts else [], a.max_doc)
        X.append((ids, [(len(ids) - p, v) for p, v in zip(pl, y) if v is not None]))
    print("SUP prompt", name, tok.decode(X[0][0])[-900:].replace("\n", " / "), [v for _, v in X[0][1]], flush=True)

    def batches():
        """Micro-batches of similar length below a token budget; the optimiser steps after about a.batch pairs."""
        o = list(range(len(X))); rng.shuffle(o); out = []
        for k in range(0, len(o), 64):
            c = sorted(o[k:k + 64], key=lambda i: -len(X[i][0])); b = []
            for i in c:
                if b and (len(b) + 1) * len(X[b[0]][0]) > a.tokens:
                    out.append(b); b = []
                b.append(i)
            out.append(b)
        rng.shuffle(out); return out
    par = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=.01); cuda = dev.type == "cuda"; sc = torch.amp.GradScaler("cuda", enabled=cuda)
    total = math.ceil(len(X) * a.epochs / a.batch); step, seen, acc, run = 0, 0, 0, []; ck = False
    for ep in range(a.epochs):
        for b in batches():
            L = len(X[b[0]][0]); x = torch.tensor([X[i][0] + [pad] * (L - len(X[i][0])) for i in b], device=dev); m = torch.tensor([[1] * len(X[i][0]) + [0] * (L - len(X[i][0])) for i in b], device=dev)
            pos = [[r for r, i in enumerate(b) for _ in X[i][1]], [p for i in b for p, _ in X[i][1]]]; y = torch.tensor([v for i in b for _, v in X[i][1]], device=dev); w = torch.tensor([1 / len(X[i][1]) for i in b for _ in X[i][1]], device=dev)
            for attempt in (0, 1):
                try:
                    with torch.autocast(dev.type, dtype=torch.float16 if cuda else torch.bfloat16, enabled=cuda):
                        z = slot_logits(lm, x, m, pos, yes, no)
                    loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * w).sum(); sc.scale(loss / a.batch).backward(); break          # every pair has weight 1, however many labels it has
                except torch.OutOfMemoryError:
                    if attempt:
                        raise
                    z = loss = None; torch.cuda.empty_cache(); print("  out of memory: gradient checkpointing switched on", flush=True); lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); lm.enable_input_require_grads(); ck = True
            run.append(loss.item() / len(b)); acc += len(b); seen += len(b)
            if acc >= a.batch:
                step += 1; lr = a.lr * min(step / max(1, .1 * total), max(0.02, (total - step) / max(1, .9 * total)))
                for g in opt.param_groups:
                    g["lr"] = lr
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(par, 1.0); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); acc = 0
                if step % 25 == 0:
                    print(f"  sup {name} step {step}/{total} loss {sum(run[-60:]) / len(run[-60:]):.3f} ({time.time() - t0:.0f}s)", flush=True)
    if any(not torch.isfinite(p).all() for p in par):
        raise RuntimeError("training diverged")
    model.save_pretrained(str(a.out / f"adapter_{name}")); mins = (time.time() - t0) / 60; print(f"SUP trained {name}: {len(X)} pairs, {step} steps, checkpointing {ck}, final loss {sum(run[-100:]) / len(run[-100:]):.3f} ({mins:.1f} min)", flush=True)
    pm.dump(a.out / f"train_{name}.json", {"model": a.model, "pairs": len(X), "steps": step, "epochs": a.epochs, "lr": a.lr, "seed": a.seed, "minutes": round(mins, 1), "loss_first": round(sum(run[:60]) / len(run[:60]), 4), "loss_last": round(sum(run[-60:]) / len(run[-60:]), 4)})
    model.eval(); lm = model.merge_and_unload().eval(); score_pairs(tok, lm, gr.jl(a.out / "dev.jsonl.gz")[:a.limit or None], docs, a, a.out / f"dev_{name}.json")


def score_pairs(tok, lm, rows, docs, a, path):
    seqs, places = [], []
    for r in rows:
        stm, _ = arm_view(r["stm"], [None] * len(r["stm"]), r["question"], None, a.arm); s, p = encode(tok, stm, docs[r["id"]], r["facts"] if a.facts else [], a.max_doc); seqs.append(s); places.append(p)
    s = gr.slots(tok, lm, seqs, places, gr.firsts(tok, [" Yes", "Yes"]), gr.firsts(tok, [" No", "No"]), a.score_batch)
    pm.dump(path, {"arm": a.arm, "facts": a.facts, "scores": {f"{r['qid']}|{r['id']}": v for r, v in zip(rows, s)}}); print(f"SUP scored {path.name}: {len(rows)} pairs", flush=True)


def cmd_score(a):
    """Applies a saved adapter to any pair file with the fields stm, question and facts."""
    from peft import PeftModel
    tok, base = gr.load_lm(a.model); lm = PeftModel.from_pretrained(base, str(a.adapter)).merge_and_unload().eval() if a.adapter else base
    rows = gr.jl(a.pairs); rows = [r for i, r in enumerate(rows) if i % a.shards == a.shard]; docs = {d["id"]: d for d in gr.jl(a.docs)}; score_pairs(tok, lm, rows, docs, a, a.to)


def cmd_rerank(a):
    """Qwen3-Reranker, zero-shot, with its own prompt (as in tools/graph_rag.py) on a pair file."""
    rows = [r for i, r in enumerate(gr.jl(a.pairs)) if i % a.shards == a.shard]; docs = {d["id"]: d for d in gr.jl(a.docs)}; tok, model = gr.load_lm(a.model)
    pre = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suf = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; ins = "Given a biomedical question that names several conditions, retrieve research papers that address all of its conditions"
    seqs = [tok.encode(pre + f"<Instruct>: {ins}\n<Query>: {r['question']}\n<Document>: " + gr.cut(tok, docs[r["id"]]["title"] + ". " + docs[r["id"]]["abstract"], a.max_doc) + suf, add_special_tokens=False) for r in rows]
    s = gr.slots(tok, model, seqs, [[1]] * len(seqs), gr.firsts(tok, ["yes"]), gr.firsts(tok, ["no"]), a.score_batch)
    pm.dump(a.to, {"model": a.model, "scores": {f"{r['qid']}|{r['id']}": v[0] for r, v in zip(rows, s)}}); print(f"SUP reranker {a.to.name}: {len(rows)} pairs")


# ---------------- development report ----------------
def zscore(s):
    """Standardised within the topic."""
    g = defaultdict(dict)
    for k, v in s.items():
        g[k.split("|")[0]][k] = v
    out = {}
    for v in g.values():
        m = sum(v.values()) / len(v); sd = (sum((x - m) ** 2 for x in v.values()) / len(v)) ** .5 or 1; out.update({k: (x - m) / sd for k, x in v.items()})
    return out


def order(s):
    g = defaultdict(list)
    for k, v in s.items():
        q, d = k.split("|"); g[q].append((-v, int(d), d))
    return {q: [d for *_, d in sorted(v)] for q, v in g.items()}


def views(name, S):
    """Score variants of one model: all statements, conditions only, overall statement only, weakest statement."""
    ls = gr.logsig
    if len(next(iter(S.values()))) == 1:
        return {name: {k: v[0] for k, v in S.items()}}
    return {name: {k: sum(map(ls, v)) for k, v in S.items()}, name + ":conditions": {k: sum(map(ls, v[:-1])) for k, v in S.items()}, name + ":overall": {k: v[-1] for k, v in S.items()}, name + ":min": {k: min(v) for k, v in S.items()}}


def cmd_devreport(a):
    topics = json.loads((a.run / "topics.json").read_text()); qrels = json.loads((a.run / "qrels.json").read_text()); rows = [r for r in gr.jl(a.out / "dev.jsonl.gz") if r["text"]]; keys = {f"{r['qid']}|{r['id']}": r for r in rows}
    qs = sorted({r["qid"] for r in rows}); clus = {q: topics[q]["disease"].lower() for q in qs}; runs = {}; mean = lambda v: sum(v) / len(v)
    old = json.loads(gr.openz(a.run / "fuse.json.gz").read())["runs"] if list(a.run.glob("fuse.json*")) else {}
    base = {n: {q: old[n][q] for q in qs} for n in ("cross-encoder", "Qwen3-Reranker", "chain", "chain+graph", "CE text", "LTR text single", "LIN text single", "LTR text+graph") if n in old}
    for f in sorted(a.out.glob("dev_*.json")):
        S = json.loads(f.read_text())["scores"]; S = {k: v for k, v in S.items() if k in keys}
        if len(S) == len(keys):
            runs |= views(f.stem[4:], S)
        else:
            print("SUP WARNING", f.name, len(S), "of", len(keys))
    txt = zscore({k: sum(zz[k] for zz in Z) for Z in [[zscore({k: r[c] for k, r in keys.items()}) for c in ("bm25", "dense", "cross")]] for k in keys})
    for n in [n for n in runs if ":" not in n]:
        z = zscore(runs[n])
        for w in (.25, .5):
            runs[f"{n}+{w}text"] = {k: z[k] + w * txt[k] for k in keys}
        runs[f"{n}+.25text+.5E"] = {k: z[k] + .25 * txt[k] + .5 * keys[k]["f"].get("all_sub", 0) for k in keys}
    for p, q in (("cond1", "overall0"), ("cond0", "overall0"), ("cond1", "overall1")):
        if p in runs and q in runs:
            A, B = zscore(runs[p]), zscore(runs[q]); runs[f"{p}&{q}"] = {k: A[k] + B[k] for k in keys}
    O = {**base, **{n: order(s) for n, s in runs.items()}}; N = {n: {q: pm.ndcg(o[q], qrels[q]) for q in qs} for n, o in O.items()}; P = {n: {q: pm.p10(o[q], qrels[q]) for q in qs} for n, o in O.items()}
    for n in O:
        print(f"SUP dev2020 | {n} | nDCG10 {mean(list(N[n].values())):.4f} | P10 {mean(list(P[n].values())):.4f}")
    C = [("cond0", "overall0"), ("cond1", "overall1"), ("cond1", "cond0"), ("overall1", "overall0"), ("cond1", "overall0"), ("cond0", "chain"), ("cond1", "chain+graph"), ("overall0", "Qwen3-Reranker"), ("cond1", "CE text"), ("overall0", "CE text"),
         ("cond1", "LTR text single"), ("cond1", "LIN text single"), ("cond1+.25text+.5E", "LTR text single"), ("cond1+0.25text", "overall0+0.25text"), ("cond1+.25text+.5E", "cond1+0.25text")]
    for x, y in C:
        if x in N and y in N:
            c = pm.cluster_test({q: N[x][q] - N[y][q] for q in qs}, clus); p = pm.cluster_test({q: P[x][q] - P[y][q] for q in qs}, clus, B=2000)
            print(f"SUP dev2020 | {x} - {y} | {c['delta']:+.4f} {c['ci95']} p {c['p']} nonzero {c['nonzero']} | P10 {p['delta']:+.4f} {p['ci95']}")


def cmd_devfuse(a):
    """Development only: does a trained verifier add to the text systems? Equal-weight sums of standardised scores on the 2020 topics (CPU)."""
    import itertools
    topics = json.loads((a.run / "topics.json").read_text()); qrels = json.loads((a.run / "qrels.json").read_text()); rows = [r for r in gr.jl(a.run / "pairs.jsonl.gz") if topics[r["qid"]]["year"] == 2020 and r["text"]]
    K = {f"{r['qid']}|{r['id']}": r for r in rows}; qs = sorted({r["qid"] for r in rows}); clus = {q: topics[q]["disease"].lower() for q in qs}; mean = lambda v: sum(v) / len(v); Z = {c: zscore({k: r[c] for k, r in K.items()}) for c in ("bm25", "dense", "cross")}
    for n, stem in (("rr", "rerank"), ("ce", "ce_text"), ("ce2", "ce_text2"), ("ceg", "ce_graph")):
        m = gr.merged(a.run, stem)
        if any(k not in m for k in K):
            print("SUP WARNING", stem, "incomplete"); continue
        Z[n] = zscore({k: (sum(m[k]) / len(m[k]) if isinstance(m[k], list) else m[k]) for k in K})
    single = {}
    for f in sorted(a.run.glob("ce_text.*.json")):
        m = json.loads(f.read_text())["scores"]; single[f.name.split(".")[1]] = {k: m[k] for k in K if k in m}
    for x in ("cond0", "cond1", "overall0", "overall1"):
        m = json.loads((a.out / f"dev_{x}.json").read_text())["scores"]; v = views(x, {k: m[k] for k in K}); Z[x] = zscore(v[x])
        for part in ("conditions", "overall"):
            if f"{x}:{part}" in v:
                Z[f"{x}:{part}"] = zscore(v[f"{x}:{part}"])
    E = {k: float(r["f"].get("all_sub", 0)) for k, r in K.items()}; old = json.loads(gr.openz(a.run / "fuse.json.gz").read())["runs"]
    ev = lambda o: ({q: pm.ndcg(o[q], qrels[q]) for q in qs}, {q: pm.p10(o[q], qrels[q]) for q in qs}); sumz = lambda w: {k: sum(c * Z[n][k] for n, c in w.items()) for k in K}; R = {}
    for f, m in single.items():
        if len(m) == len(K):
            R[f"CE text, model {f} alone"] = ev(order(m))
    for n in (n for n in ("CE text", "LTR text single", "LIN text single", "LTR text", "LIN text", "LTR text+graph") if n in old):
        R[n] = ev({q: old[n][q] for q in qs})
    T = {"ce": {"ce": 1}, "ce+cross": {"ce": 1, "cross": .5}, "T": {"ce": 1, "cross": .25, "bm25": .25, "dense": .25}, "T5": {"ce": 1, "cross": .5, "bm25": .5, "dense": .5}}
    for t, w in T.items():
        R[t] = ev(order(sumz(w)))
        for x in ("cond0", "cond1", "overall0", "overall1"):
            for c in (.5, 1.0):
                R[f"{t}+{c}*{x}"] = ev(order(sumz({**w, x: c})))
        R[f"{t}+.5*cond1+.5*overall1"] = ev(order(sumz({**w, "cond1": .5, "overall1": .5}))); R[f"{t}+.5*cond0+.5*overall0"] = ev(order(sumz({**w, "cond0": .5, "overall0": .5}))); R[f"{t}+all4"] = ev(order(sumz({**w, **{x: .35 for x in ("cond0", "cond1", "overall0", "overall1")}})))
        s = sumz({**w, "cond1": 1.0})
        for lam in (.25, .5):
            R[f"{t}+1.0*cond1+{lam}E"] = ev(order({k: s[k] + lam * E[k] for k in K}))
    for n, (g, p) in R.items():
        print(f"SUP fuse2020 | {n} | nDCG10 {mean(list(g.values())):.4f} | P10 {mean(list(p.values())):.4f}")
    for x, y in itertools.chain([("T+1.0*cond1", "T"), ("T+1.0*overall1", "T"), ("T+1.0*cond0", "T"), ("T+1.0*overall0", "T"), ("T+1.0*cond1", "T+1.0*overall1"), ("T+1.0*cond0", "T+1.0*overall0"), ("T+1.0*cond1", "T+1.0*overall0"), ("T+1.0*cond1", "LIN text single"), ("T+1.0*cond1", "LTR text single"), ("T+1.0*cond1", "CE text"), ("T+all4", "T"), ("T+all4", "LIN text single")]):
        c = pm.cluster_test({q: R[x][0][q] - R[y][0][q] for q in qs}, clus); print(f"SUP fuse2020 | {x} - {y} | {c['delta']:+.4f} {c['ci95']} p {c['p']} nonzero {c['nonzero']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("data"); p.add_argument("--run", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, nargs=6, default=(7, 5, 5, 3, 8, 2), help="pairs per topic: grade 2, grade 1, grade 0 with condition labels, not PM, treatment pairs, swapped genes")
    for n in ("train", "score"):
        p = s.add_parser(n); p.add_argument("--arm", choices=("overall", "cond"), required=True); p.add_argument("--facts", type=int, choices=(0, 1), required=True); p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--max-doc", type=int, default=448); p.add_argument("--score-batch", type=int, default=16)
        if n == "train":
            p.add_argument("--run", type=Path); p.add_argument("--out", type=Path, required=True); p.add_argument("--epochs", type=int, default=1); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--batch", type=int, default=8); p.add_argument("--tokens", type=int, default=1300); p.add_argument("--seed", type=int, default=0); p.add_argument("--limit", type=int, default=0)
        else:
            p.add_argument("--adapter", type=Path); p.add_argument("--pairs", type=Path, required=True); p.add_argument("--docs", type=Path, required=True); p.add_argument("--to", type=Path, required=True); p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1)
    p = s.add_parser("rerank"); p.add_argument("--model", default="Qwen/Qwen3-Reranker-4B"); p.add_argument("--pairs", type=Path, required=True); p.add_argument("--docs", type=Path, required=True); p.add_argument("--to", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1); p.add_argument("--max-doc", type=int, default=448); p.add_argument("--score-batch", type=int, default=16)
    for n in ("devreport", "devfuse"):
        p = s.add_parser(n); p.add_argument("--run", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
