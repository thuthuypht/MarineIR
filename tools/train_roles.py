"""Supervised role classifier (GPU) compared with the v2 rules on held-out ARTICLES.

Input : a role_annotation.csv whose gold_label column has been filled by experts
        (python run.py annotate-roles --run <rank run>  ->  results/<id>_role_sheet/role_annotation.csv)
Model : a BERT-style encoder over a sentence pair:
          first  = the sentence with the ⟦mention⟧ (cut to a window around the mention if very long)
          second = [rule: <rule label> |] section | previous sentence | next sentence   (truncated first)
        predicting one EVENT:ROLE label (or 'none') per mention. Labels that cannot apply to the mention type are
        masked (a taxon mention can only be *:taxon, *:target_taxon or none; a place only a place role; ...).
Loss  : cross-entropy with class weights (default: inverse square root of the class frequency, so that 'none',
        about half of the units, is not ignored); best epoch by dev micro-F1 with early stopping.
Optim : AdamW with layer-wise learning-rate decay (lower encoder layers learn more slowly), linear warmup over 20% of
        the steps and a modest peak rate; with these settings fine-tuning on ~600 examples does not collapse after the
        warmup (Kaggle run 2 with lr 3e-5 / 10% warmup / no decay collapsed in 2 of 10 runs).
Reject: the abstention threshold on max-probability is chosen on DEV to maximise micro-F1; abstentions count as 'none'.
Output: predictions.csv (unit,label,prob) for every unit, metrics.json, and the comparison with rules via
        python run.py score-roles --sheet <sheet> --predictions <predictions.csv>
--rule-hint adds the rule label to the input (a learned corrector of the rules); without it the model sees text only.
--marker punct (default) writes the mention as  @ * taxon * Penaeus vannamei @  (typed entity marker with punctuation
        the tokenizer already knows, Zhou & Chen 2022); --marker brackets keeps the sheet's ⟦ ⟧ (an unknown token for
        DeBERTa-v3 and BERT vocabularies; used in Kaggle runs 1-3).
--design-weights role_sampling.json weights every unit by the inverse of its sentence's sampling fraction (sheet 1
        over-samples rule-positive sentences), in the loss and in the dev F1 used to pick the epoch and threshold, so
        the model is fitted to the population of candidate sentences rather than to the enriched sample.
predictions.csv also carries 'raw' (arg-max label before abstention) and 'probs' (all label probabilities, JSON) so
that tools/role_combine.py can build seed ensembles and rules-first hybrids after training.

Plumbing check without expert labels:  --silver  copies rule labels into gold (never report these numbers).
Example (Kaggle):  python tools/train_roles.py --sheet annotations/roles/role_annotation_gold.csv --seed 13
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import new_run, save_json, table, write_table  # noqa: E402
from roles import LABELS, prf  # noqa: E402

# role part of a label -> mention type that can carry it (gold labels of the expert sheet obey this exactly)
ROLE_TYPE = {"taxon": "taxon", "target_taxon": "taxon", "observed_at": "place", "reared_at": "place",
             "origin": "place", "destination": "place", "fished_in": "place", "landed_at": "place",
             "gear": "gear", "system": "system", "quantity": "quantity"}
WINDOW = 600   # characters of the marked sentence kept around the mention


def allowed(mention_type):
    """Boolean list over LABELS: 'none' plus the labels whose role fits the mention type (all labels if unknown)."""
    if mention_type not in set(ROLE_TYPE.values()):
        return [True] * len(LABELS)
    return [lab == "none" or ROLE_TYPE.get(lab.split(":")[-1]) == mention_type for lab in LABELS]


def window(sentence, width=WINDOW):
    """Keep the ⟦mention⟧ and its surroundings when a 'sentence' is very long (tables, run-on text)."""
    if len(sentence) <= width:
        return sentence
    a = sentence.find("⟦")
    b = sentence.find("⟧", a)
    if a < 0 or b < 0:
        return sentence[:width]
    mid = (a + b) // 2
    start = max(0, min(mid - width // 2, len(sentence) - width))
    return ("…" if start else "") + sentence[start:start + width] + ("…" if start + width < len(sentence) else "")


def mark(sentence, mention_type="", style="punct"):
    """Rewrite the ⟦mention⟧ marker. 'punct': typed entity marker  @ * type * mention @ ; 'brackets': unchanged."""
    if style == "brackets" or "⟦" not in sentence:
        return sentence
    a = sentence.find("⟦")
    b = sentence.find("⟧", a)
    if b < 0:
        return sentence
    t = mention_type or "entity"
    return sentence[:a] + f"@ * {t} * " + sentence[a + 1:b] + " @" + sentence[b + 1:]


def pair_of(r, rule_hint=False, marker="brackets"):
    first = mark(window(r["sentence"]), r.get("mention_type", ""), marker)
    ctx = [r.get("section", ""), r.get("previous", ""), r.get("next", "")]
    if rule_hint:
        ctx = [f"rule: {r.get('rule_label') or 'none'}"] + ctx
    return first, " | ".join(c for c in ctx if c)


def class_weights(labels, scheme="sqrt"):
    """Per-label weights (mean 1 over labels present). 'inverse' was the earlier default and made the model avoid
    'none'; 'sqrt' softens it; 'none' disables weighting."""
    counts = [labels.count(l) + 1 for l in LABELS]
    if scheme == "none":
        w = [1.0] * len(LABELS)
    else:
        total = sum(counts)
        power = 1.0 if scheme == "inverse" else 0.5
        w = [(total / c) ** power for c in counts]
    m = sum(w) / len(w)
    return [x / m for x in w]


def param_groups(named_params, lr, decay=0.9, weight_decay=0.01):
    """AdamW parameter groups with layer-wise learning-rate decay: the top encoder layer and the head get lr, layer k
    from the top gets lr * decay**k, the embeddings the smallest rate. Bias and LayerNorm weights get no weight decay.
    named_params: iterable of (name, parameter) as from model.named_parameters()."""
    import re
    named = [(n, p) for n, p in named_params if getattr(p, "requires_grad", True)]
    layer = lambda n: re.search(r"encoder\.layer\.(\d+)\.", n)
    n_layers = max((int(layer(n).group(1)) for n, _ in named if layer(n)), default=-1) + 1
    groups = {}
    for n, p in named:
        m = layer(n)
        if m:
            depth = int(m.group(1)) + 1              # 1 .. n_layers
        elif "embeddings" in n:
            depth = 0
        else:
            depth = n_layers + 1                     # pooler, classifier, encoder-level norms
        scale = decay ** (n_layers + 1 - depth) if decay < 1 else 1.0
        no_wd = n.endswith(".bias") or "layernorm" in n.lower()
        key = (round(scale, 12), no_wd)
        g = groups.setdefault(key, {"params": [], "lr": lr * scale, "weight_decay": 0.0 if no_wd else weight_decay})
        g["params"].append(p)
    return list(groups.values())


def design_weights(rows, frame):
    """Inverse sampling fraction of each unit's sentence: N_pos/n_pos for sentences in which the rules found an event,
    N_neg/n_neg otherwise (N: candidate sentences of the article, n: its sampled sentences of that kind).
    rows: sheet rows (unit, doc); frame: role_sampling.json. Returns a list of weights aligned with rows."""
    pos = set(frame["sampled_with_rule_event"])
    key = lambda r: "|".join(r["unit"].split("|")[:2])
    sent = {}
    for r in rows:
        sent.setdefault(r["doc"], {True: set(), False: set()})[key(r) in pos].add(key(r))
    out = []
    for r in rows:
        k, a = key(r), frame["articles"].get(r["doc"])
        if a is None:
            out.append(1.0)
            continue
        is_pos = k in pos
        n = len(sent[r["doc"]][is_pos])
        out.append((a["candidates_with_rule_event"] if is_pos else a["candidates_without"]) / n if n else 1.0)
    return out


def micro_f1(gold, pred, w=None):
    w = w or [1.0] * len(gold)
    tp = sum(x for g, p, x in zip(gold, pred, w) if g == p != "none")
    npred = sum(x for p, x in zip(pred, w) if p != "none")
    ngold = sum(x for g, x in zip(gold, w) if g != "none")
    pr = tp / npred if npred else 0
    rc = tp / ngold if ngold else 0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def row_of(r, probs, theta, split_name):
    """One predictions.csv row: thresholded label, its probability, the arg-max label and all probabilities."""
    i = int(probs.argmax())
    m = float(probs[i])
    return {"unit": r["unit"], "split": split_name, "label": LABELS[i] if m >= theta else "none", "prob": m,
            "raw": LABELS[i], "probs": json.dumps([round(float(x), 5) for x in probs])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=5, help="stop after this many epochs without a better dev F1")
    ap.add_argument("--min-epochs", type=int, default=5, help="never stop before this epoch")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.2, help="fraction of the steps with linear warmup")
    ap.add_argument("--llrd", type=float, default=0.9, help="layer-wise learning-rate decay (1 = none)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--class-weight", choices=["sqrt", "none", "inverse"], default="sqrt")
    ap.add_argument("--no-type-mask", action="store_true", help="do not restrict labels by mention type")
    ap.add_argument("--rule-hint", action="store_true", help="give the rule label to the model as input")
    ap.add_argument("--marker", choices=["punct", "brackets"], default="punct", help="how the mention is marked")
    ap.add_argument("--design-weights", type=Path, help="role_sampling.json: weight units by inverse sampling fraction")
    ap.add_argument("--silver", action="store_true", help="plumbing test: use rule labels as gold")
    ap.add_argument("--extra-sheet", type=Path, help="another role sheet (gold not needed) to label with the trained "
                                                         "model, e.g. the uniform sample; -> predictions_extra.csv")
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    rows = table(args.sheet)
    for r in rows:
        if args.silver:
            r["gold_label"] = r["rule_label"]
    rows = [r for r in rows if (r.get("gold_label") or "").strip()]
    unknown = sorted({r["gold_label"] for r in rows} - set(LABELS))
    if unknown:
        raise SystemExit(f"Labels not in roles.LABELS: {unknown}")
    if not args.no_type_mask:
        bad = [r["unit"] for r in rows if not allowed(r.get("mention_type", ""))[LABELS.index(r["gold_label"])]]
        if bad:
            raise SystemExit(f"{len(bad)} gold labels do not fit their mention type (e.g. {bad[0]}); use --no-type-mask")
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "dev", "test")}
    if not split["train"] or not split["dev"]:
        raise SystemExit("Need gold labels in train and dev articles.")
    wts = {}
    if args.design_weights:
        w_all = design_weights(rows, json.loads(args.design_weights.read_text()))
        for name in ("train", "dev", "test"):
            ws = [w for r, w in zip(rows, w_all) if r["split"] == name]
            m = sum(ws) / len(ws) if ws else 1.0
            wts.update({r["unit"]: w / m for r, w in zip(rows, w_all) if r["split"] == name})
        tw = [wts[r["unit"]] for r in split["train"]]
        print(f"design weights: train mean 1, min {min(tw):.2f}, max {max(tw):.2f}; weighted share of roles "
              f"{sum(w for r, w in zip(split['train'], tw) if r['gold_label'] != 'none') / sum(tw):.3f} "
              f"(unweighted {sum(r['gold_label'] != 'none' for r in split['train']) / len(tw):.3f})", flush=True)
    wof = lambda part: [wts.get(r["unit"], 1.0) for r in part] if wts else None
    lab2id = {l: i for i, l in enumerate(LABELS)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tok = AutoTokenizer.from_pretrained(args.model)
    except Exception as err:   # e.g. DeBERTa-v3 fast-tokenizer conversion without protobuf
        print("Fast tokenizer unavailable, using the slow one:", type(err).__name__)
        tok = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    # transformers >= 5 loads the checkpoint dtype (fp16 for DeBERTa-v3); fine-tune in fp32 for stable AdamW updates
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(LABELS)).float().to(dev)

    def mask_of(part):
        if args.no_type_mask:
            return torch.zeros((len(part), len(LABELS)), device=dev)
        m = torch.tensor([allowed(r.get("mention_type", "")) for r in part], dtype=torch.bool, device=dev)
        return torch.where(m, torch.zeros_like(m, dtype=torch.float), torch.full_like(m, -1e4, dtype=torch.float))

    def batches(data, shuffle):
        idx = list(range(len(data)))
        if shuffle:
            random.shuffle(idx)
        for s in range(0, len(idx), args.batch):
            part = [data[i] for i in idx[s:s + args.batch]]
            firsts, seconds = zip(*[pair_of(r, args.rule_hint, args.marker) for r in part])
            enc = tok(list(firsts), list(seconds), truncation="longest_first", max_length=args.max_length,
                      padding=True, return_tensors="pt")
            y = torch.tensor([lab2id[r["gold_label"]] for r in part]) if all(r.get("gold_label") for r in part) else None
            yield part, enc.to(dev), (y.to(dev) if y is not None else None)

    f0, s0 = pair_of(split["train"][0], args.rule_hint, args.marker)
    print("input example:", f0[:160], "||", s0[:80])
    print("tokens:", tok.tokenize(f0)[:40], flush=True)

    weights = torch.tensor(class_weights([r["gold_label"] for r in split["train"]], args.class_weight),
                           dtype=torch.float, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, reduction="none")
    opt = torch.optim.AdamW(param_groups(model.named_parameters(), args.lr, args.llrd), lr=args.lr)
    steps = args.epochs * ((len(split["train"]) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)

    def predict(data):
        model.eval(); probs = []
        with torch.no_grad():
            for part, enc, _ in batches(data, False):
                logits = model(**enc).logits.float() + mask_of(part)
                probs.append(torch.softmax(logits, -1).cpu().numpy())
        model.train()
        return np.vstack(probs) if probs else np.zeros((0, len(LABELS)))

    best, best_state, best_epoch, waited, history = -1, None, 0, 0, []
    for epoch in range(args.epochs):
        for part, enc, y in batches(split["train"], True):
            out = model(**enc)
            per = loss_fn(out.logits.float() + mask_of(part), y)            # class weight * CE, per unit
            dw = torch.tensor(wof(part) or [1.0] * len(part), dtype=torch.float, device=dev)
            loss = (dw * per).sum() / (dw * weights[y]).sum()                # = mean CE when dw == 1
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        p = predict(split["dev"])
        f = micro_f1([r["gold_label"] for r in split["dev"]], [LABELS[i] for i in p.argmax(1)], wof(split["dev"]))
        history.append(f)
        print(f"epoch {epoch + 1}: dev micro-F1 {f:.3f}", flush=True)
        if f > best:
            best, best_epoch, waited = f, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= args.patience and epoch + 1 >= args.min_epochs:
                print(f"early stop after epoch {epoch + 1} (best epoch {best_epoch})", flush=True)
                break
    model.load_state_dict(best_state)
    # Rejection threshold on dev.
    p = predict(split["dev"])
    gold = [r["gold_label"] for r in split["dev"]]
    grid = [0.0, .3, .4, .5, .6, .7, .8, .9]
    scores = {t: micro_f1(gold, [LABELS[i] if m >= t else "none" for i, m in zip(p.argmax(1), p.max(1))], wof(split["dev"]))
              for t in grid}
    theta = max(grid, key=lambda t: (scores[t], t))
    out_rows = []
    for name in ("train", "dev", "test"):
        if not split[name]:
            continue
        pr = predict(split[name])
        for r, v in zip(split[name], pr):
            out_rows.append(row_of(r, v, theta, name))
    stage, dest = new_run("role_classifier")
    cols = ["unit", "split", "label", "prob", "raw", "probs"]
    write_table(stage / "predictions.csv", cols, out_rows)
    if args.extra_sheet:
        extra = table(args.extra_sheet)
        pe = predict(extra)
        write_table(stage / "predictions_extra.csv", cols, [row_of(r, v, theta, r.get("split", "")) for r, v in zip(extra, pe)])
    test = {r["unit"]: r for r in split["test"]}
    tp = [o for o in out_rows if o["split"] == "test"]
    report = {"model": args.model, "silver_plumbing_test": args.silver, "train_units": len(split["train"]),
              "dev_units": len(split["dev"]), "test_units": len(split["test"]), "dev_micro_f1_by_threshold": scores,
              "dev_micro_f1_by_epoch": history, "best_epoch": best_epoch,
              "threshold": theta, "epochs": args.epochs, "patience": args.patience, "min_epochs": args.min_epochs,
              "lr": args.lr, "warmup": args.warmup, "llrd": args.llrd, "seed": args.seed,
              "class_weight": args.class_weight, "type_mask": not args.no_type_mask, "rule_hint": args.rule_hint,
              "max_length": args.max_length, "marker": args.marker,
              "design_weights": str(args.design_weights) if args.design_weights else None, "extra_sheet": str(args.extra_sheet) if args.extra_sheet else None}
    if tp:
        g = [test[o["unit"]]["gold_label"] for o in tp]; q = [o["label"] for o in tp]; rl = [test[o["unit"]]["rule_label"] for o in tp]
        report["test_micro_f1_learned"] = micro_f1(g, q)
        report["test_micro_f1_rules"] = micro_f1(g, rl)
        report["test_predicted_roles_learned"] = sum(x != "none" for x in q)
        report["test_by_label_learned"] = {k: v for k, v in prf(g, q, [l for l in LABELS if l != "none"]).items() if v["support"] or v["predicted"]}
    save_json(stage / "metrics.json", report)
    import os
    os.replace(stage, dest)
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("test_by")}, indent=1))
    print("Role classifier:", dest)


if __name__ == "__main__":
    main()
