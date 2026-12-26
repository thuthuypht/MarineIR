"""Blinded role annotation for two experts, agreement, adjudication and the final gold sheet.

  python tools/role_sheets.py blind    --sheet <role_annotation.csv> [--overlap 15] [--out annotations/roles]
  python tools/role_sheets.py merge    --sheet <role_annotation.csv> --a roles_A.xlsx --b roles_B.xlsx [--out ...]
  python tools/role_sheets.py finalize --sheet <role_annotation.csv> --a roles_A.xlsx --b roles_B.xlsx
                                       [--adjudication adjudication.xlsx] [--run results/<rank run>] [--out ...]

blind     Two workbooks (roles_A.xlsx, roles_B.xlsx) WITHOUT the rule extractor's labels, so that the gold labels
          are not anchored on the system being evaluated. `--overlap` articles go to both annotators (agreement);
          the other articles are split between them. `--overlap 0` gives no agreement; `--overlap 60` = everything
          double-annotated.
merge     Cohen's kappa and raw agreement on the overlap; adjudication.xlsx lists every disagreement.
finalize  Gold sheet in the original format (rule columns restored), ready for `python run.py score-roles`.
          With --run, link_correct is filled for mentions the rules linked across sentences, by comparing the
          annotator's referent with the taxon the rules chose.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import lines, table, write_table  # noqa: E402
from roles import LABELS  # noqa: E402

YES_NO = ["yes", "no"]
# display order: context, then the four columns the expert fills, then the unit key (read back by header name)
SHOWN = ["doc", "section", "previous", "sentence", "next", "mention", "mention_type"]
ANSWER = ["gold_label", "gold_negated", "gold_referent", "notes"]
KEY = ["unit"]
WIDTH = {"unit": 24, "doc": 13, "section": 18, "previous": 32, "sentence": 55, "next": 32, "mention": 14,
         "mention_type": 10, "gold_label": 25, "gold_negated": 11, "gold_referent": 18, "notes": 24}
PMC_URL = "https://pmc.ncbi.nlm.nih.gov/articles/{}/"


def _need_openpyxl():
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        sys.exit("openpyxl is required: pip install openpyxl")


def assign(rows, overlap, seed=2026):
    docs = sorted({r["doc"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(docs)
    overlap = max(0, min(overlap, len(docs)))
    both, rest = docs[:overlap], docs[overlap:]
    a = set(both) | set(rest[0::2])
    b = set(both) | set(rest[1::2])
    return {"both": sorted(both), "A": sorted(a), "B": sorted(b)}


def _marked(sentence):
    """Sentence as rich text with the ⟦mention⟧ in bold red (plain string if rich text is unavailable)."""
    try:
        from openpyxl.cell.rich_text import CellRichText, TextBlock
        from openpyxl.cell.text import InlineFont
    except ImportError:
        return sentence
    a, b = sentence.find("⟦"), sentence.find("⟧")
    if a < 0 or b < a:
        return sentence
    plain, mark = InlineFont(rFont="Arial"), InlineFont(rFont="Arial", b=True, color="C00000")
    parts = [TextBlock(plain, sentence[:a])] if a else []
    parts.append(TextBlock(mark, sentence[a:b + 1]))
    if sentence[b + 1:]:
        parts.append(TextBlock(plain, sentence[b + 1:]))
    return CellRichText(parts)


def write_guide(ws, n_rows, who=""):
    sys.path.insert(0, str(ROOT / "tools"))
    import expert_text as T
    from xlsx_util import Guide
    g = Guide(ws, widths=(30, 62, 62))
    g.title("MarineIR – Gán nhãn vai trò của mention" + (f" (chuyên gia {who})" if who else ""))
    g.p(T.ROLE_INTRO)
    g.h("Tiến độ")
    total = g.kv("Số mention trong phiếu", f"=COUNTA(Annotate!A2:A{n_rows + 1})")
    done = g.kv("Đã gán nhãn", f"=COUNTA(Annotate!H2:H{n_rows + 1})")
    g.kv("Hoàn thành", f"=IF({total.coordinate}=0,0,{done.coordinate}/{total.coordinate})", number_format="0%")
    g.h("Cần điền gì (bốn cột nền vàng trong sheet Annotate, cột H đến K)")
    g.table(["Cột", "Cách điền", ""], [(a, b, "") for a, b in T.ROLE_FILL])
    g.p("Các cột còn lại chỉ để đọc. Bấm vào mã PMC ở cột doc để mở toàn văn bài báo khi cần thêm ngữ cảnh.")
    g.h("Cách quyết định: trả lời lần lượt ba câu")
    g.numbered(T.ROLE_STEPS)
    g.h("Danh sách nhãn (ví dụ tự đặt, không lấy từ phiếu)")
    g.table(["Nhãn", "Dùng khi", "Ví dụ (mention trong ⟦⟧)"], list(T.LABEL_TABLE))
    g.h("Các ca khó")
    g.bullets(T.HARD_CASES)
    g.h("Ví dụ điền phiếu")
    g.table(["Câu (mention trong ⟦⟧)", "gold_label / gold_negated", "gold_referent"],
            [(s, lab + (f" / {neg}" if neg else ""), ref) for s, _, lab, neg, ref in T.ROLE_EXAMPLES])
    g.h("Trước khi gửi lại")
    g.bullets(T.ROLE_CHECKS)


def reading_order(row):
    """Sort key: article, then paragraph, sentence and character position taken from the unit (doc|pN.sM|a-b)."""
    try:
        doc, loc, span = row["unit"].split("|")
        para, sent = loc[1:].split(".s")
        return doc, int(para), int(sent), int(span.split("-")[0])
    except (KeyError, ValueError):
        return row.get("doc", ""), 0, 0, 0


def write_workbook(path, rows, who=""):
    rows = sorted(rows, key=reading_order)
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    sys.path.insert(0, str(ROOT / "tools"))
    from xlsx_util import fit_height, link, table as xtable
    wb = Workbook()
    guide = wb.active
    guide.title = "Hướng dẫn"
    ws = wb.create_sheet("Annotate")
    cols = SHOWN + ANSWER + KEY
    body = [[r.get(c, "") for c in SHOWN] + ["", "", "", ""] + [r.get("unit", "")] for r in rows]
    xtable(ws, cols, body, widths=WIDTH, fill_cols=ANSWER, freeze=False, heights=False)
    ws.freeze_panes = "B2"
    widths = {j: WIDTH[c] for j, c in enumerate(cols, 1)}
    s_col, d_col = cols.index("sentence") + 1, cols.index("doc") + 1
    for i, r in enumerate(rows, 2):
        ws.cell(row=i, column=s_col).value = _marked(r.get("sentence", ""))
        link(ws.cell(row=i, column=d_col), PMC_URL.format(r.get("doc", "")))
        fit_height(ws, i, widths, {j: v for j, v in enumerate(body[i - 2], 1)})
    labels = wb.create_sheet("Labels")
    import expert_text as T
    meaning = {lab: use for lab, use, _ in T.LABEL_TABLE}
    xtable(labels, ["label", "dùng khi"], [[lab, meaning.get(lab, "")] for lab in LABELS],
           widths={"label": 28, "dùng khi": 80}, freeze=False, autofilter=False)
    n = len(rows) + 1
    col = {c: ws.cell(row=1, column=i).column_letter for i, c in enumerate(cols, 1)}
    dv = DataValidation(type="list", formula1=f"=Labels!$A$2:$A${len(LABELS) + 1}", allow_blank=True,
                        showErrorMessage=True, errorTitle="Nhãn không hợp lệ",
                        error="Chọn một nhãn trong danh sách (sheet Labels).")
    dv.add(f"{col['gold_label']}2:{col['gold_label']}{n}")
    neg = DataValidation(type="list", formula1='"yes,no"', allow_blank=True, showErrorMessage=True,
                         error="Chỉ chọn yes hoặc no (hoặc để trống).")
    neg.add(f"{col['gold_negated']}2:{col['gold_negated']}{n}")
    ws.add_data_validation(dv)
    ws.add_data_validation(neg)
    write_guide(guide, len(rows), who)
    from xlsx_util import print_fit
    for sheet in wb.worksheets:
        print_fit(sheet)
    ws.print_title_rows = "1:1"
    wb.save(path)


def read_workbook(path):
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True, data_only=True, rich_text=False)["Annotate"]
    it = ws.iter_rows(values_only=True)
    head = [str(h) for h in next(it)]
    out = {}
    for vals in it:
        r = {h: ("" if v is None else str(v).strip()) for h, v in zip(head, vals)}
        if r.get("unit"):
            out[r["unit"]] = r
    return out


def kappa(x, y):
    n = len(x)
    if not n:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def check_labels(ann, who):
    bad = sorted({r["gold_label"] for r in ann.values() if r["gold_label"] and r["gold_label"] not in LABELS})
    if bad:
        sys.exit(f"{who}: unknown labels {bad}")
    missing = sum(1 for r in ann.values() if not r["gold_label"])
    return missing


def cmd_blind(args):
    _need_openpyxl()
    rows = table(args.sheet)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = assign(rows, args.overlap)
    for who in ("A", "B"):
        mine = [r for r in rows if r["doc"] in set(plan[who])]
        write_workbook(out / f"roles_{who}.xlsx", mine, who)
        print(f"roles_{who}.xlsx: {len(mine)} mentions, {len(plan[who])} articles")
    (out / "assignment.json").write_text(json.dumps({**plan, "sheet": str(args.sheet), "overlap": args.overlap},
                                                    indent=1), encoding="utf-8")
    print(f"Overlap (both annotators): {len(plan['both'])} articles, "
          f"{sum(r['doc'] in set(plan['both']) for r in rows)} mentions -> {out / 'assignment.json'}")


def _same_referent(x, y, onto):
    x, y = (x or "").strip().lower(), (y or "").strip().lower()
    if x == y:
        return True
    if onto is None or not x or not y:
        return False
    kx, ky = _referent_key(x, onto), _referent_key(y, onto)
    return kx is not None and kx == ky        # synonyms, e.g. Litopenaeus vannamei / Penaeus vannamei


def disagreements(a, b, units, onto=None):
    """unit -> list of kinds (label, negated, referent) on which the two annotators differ."""
    out = {}
    for u in units:
        kinds = []
        if (a[u]["gold_label"] or "none") != (b[u]["gold_label"] or "none"):
            kinds.append("label")
        if (a[u]["gold_negated"] == "yes") != (b[u]["gold_negated"] == "yes"):
            kinds.append("negated")
        if not _same_referent(a[u].get("gold_referent"), b[u].get("gold_referent"), onto):
            kinds.append("referent")
        if kinds:
            out[u] = kinds
    return out


def _ontology():
    try:
        from semantics import Ontology
        return Ontology()
    except Exception:                         # noqa: BLE001 - agreement still works without the ontology
        return None


def cmd_merge(args):
    _need_openpyxl()
    rows = {r["unit"]: r for r in table(args.sheet)}
    a, b = read_workbook(args.a), read_workbook(args.b)
    for who, ann in (("A", a), ("B", b)):
        miss = check_labels(ann, who)
        if miss:
            print(f"WARNING: annotator {who} left {miss} mentions without gold_label")
    common = sorted(set(a) & set(b) & set(rows))
    la = [a[u]["gold_label"] or "none" for u in common]
    lb = [b[u]["gold_label"] or "none" for u in common]
    role = lambda s: s.split(":")[-1]
    by_type = {}
    for t in sorted({rows[u]["mention_type"] for u in common}):
        idx = [i for i, u in enumerate(common) if rows[u]["mention_type"] == t]
        by_type[t] = {"units": len(idx), "kappa": kappa([la[i] for i in idx], [lb[i] for i in idx])}
    report = {"overlap_units": len(common),
              "agreement": sum(x == y for x, y in zip(la, lb)) / len(common) if common else None,
              "kappa_label": kappa(la, lb), "kappa_role_only": kappa([role(x) for x in la], [role(y) for y in lb]),
              "kappa_negated": kappa([a[u]["gold_negated"] == "yes" for u in common], [b[u]["gold_negated"] == "yes" for u in common]),
              "by_mention_type": by_type}
    onto = _ontology()
    dis = disagreements(a, b, common, onto)
    both_ref = [u for u in common if a[u].get("gold_referent") and b[u].get("gold_referent")]
    report["disagreements"] = {"units": len(dis), **{k: sum(k in v for v in dis.values())
                                                      for k in ("label", "negated", "referent")}}
    report["referent_agreement"] = {"both_filled": len(both_ref), "agree": sum(
        _same_referent(a[u]["gold_referent"], b[u]["gold_referent"], onto) for u in both_ref)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    write_adjudication(out / "adjudication.xlsx", [(u, dis[u]) for u in common if u in dis], rows, a, b)
    print(json.dumps({k: v for k, v in report.items() if k != "by_mention_type"}, indent=1))
    print(f"{len(dis)} disagreements -> {out / 'adjudication.xlsx'} (fill final_label / final_negated / final_referent)")


ADJ_COLS = ["unit", "kind", "doc", "previous", "sentence", "next", "mention", "label_A", "label_B", "negated_A",
            "negated_B", "referent_A", "referent_B", "final_label", "final_negated", "final_referent", "notes"]


ROUND1_QUESTIONS = [
    "Phân tích phân tử hoặc di truyền trên mẫu của chính nghiên cứu (giải trình tự, BLAST, genotyping, kiểm tra nhãn "
    "sản phẩm): có tính là quan sát loài (observation:taxon) không? Có khác với trường hợp tên loài chỉ dùng để tra "
    "cơ sở dữ liệu tham chiếu (genome annotation files of … were downloaded) không?",
    "Nơi chốn trong nghiên cứu khảo sát xã hội hoặc kinh tế (cộng đồng ngư dân ở một bang): là nơi quan sát "
    "(observation:observed_at) hay chỉ là bối cảnh (none)?",
    "Từ chung trong cụm danh từ (commercial shrimp diet): có ghi final_referent không?",
    "Quyết định cho mỗi câu hỏi được áp dụng nhất quán cho mọi dòng cùng loại; ghi quy tắc đã thống nhất vào notes "
    "của dòng đầu tiên thuộc loại đó."]


def write_adjudication(path, items, rows, a, b, questions=None, agreed_rules=None):
    """Adjudication workbook: guide sheet in Vietnamese, the disagreements with both answers, dropdowns.
    agreed_rules: rules the annotators already settled (shown as such); questions: open questions, phrased neutrally."""
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    sys.path.insert(0, str(ROOT / "tools"))
    from xlsx_util import Guide, arial_everywhere, fit_height, link, table as xtable
    wb = Workbook()
    guide = wb.active
    guide.title = "Hướng dẫn"
    ws = wb.create_sheet("Adjudicate")
    body = []
    for u, kinds in items:
        r = rows[u]
        body.append([u, ", ".join(kinds), r["doc"], r["previous"], r["sentence"], r["next"], r["mention"],
                     a[u]["gold_label"], b[u]["gold_label"], a[u]["gold_negated"], b[u]["gold_negated"],
                     a[u].get("gold_referent", ""), b[u].get("gold_referent", ""), "", "", "", ""])
    widths = {"unit": 22, "kind": 10, "doc": 13, "previous": 30, "sentence": 55, "next": 30, "mention": 14,
              "label_A": 20, "label_B": 20, "negated_A": 9, "negated_B": 9, "referent_A": 16, "referent_B": 16,
              "final_label": 22, "final_negated": 10, "final_referent": 18, "notes": 30}
    xtable(ws, ADJ_COLS, body, widths=widths, fill_cols=["final_label", "final_negated", "final_referent", "notes"],
           freeze=False, heights=False)
    ws.freeze_panes = "D2"
    wcol = {j: widths[c] for j, c in enumerate(ADJ_COLS, 1)}
    for i, (u, _) in enumerate(items, 2):
        ws.cell(row=i, column=5).value = _marked(rows[u]["sentence"])
        link(ws.cell(row=i, column=3), PMC_URL.format(rows[u]["doc"]))
        fit_height(ws, i, wcol, {j: v for j, v in enumerate(body[i - 2], 1)})
    labels = wb.create_sheet("Labels")
    for i, lab in enumerate(LABELS, 1):
        labels.cell(row=i, column=1, value=lab)
    n = len(items) + 1
    dv = DataValidation(type="list", formula1=f"=Labels!$A$1:$A${len(LABELS)}", allow_blank=True, showErrorMessage=True,
                        error="Chọn một nhãn trong danh sách.")
    dv.add(f"N2:N{max(n, 2)}")
    neg = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    neg.add(f"O2:O{max(n, 2)}")
    ws.add_data_validation(dv)
    ws.add_data_validation(neg)
    g = Guide(guide, widths=(26, 64, 64))
    g.title("MarineIR – Hòa giải các mention hai chuyên gia gán khác nhau")
    g.p(f"Sheet Adjudicate liệt kê {len(items)} mention trong phần hai chuyên gia cùng làm mà câu trả lời khác nhau "
        "(cột kind: label = khác nhãn, negated = khác phủ định, referent = khác loài được chỉ tới). Hai chuyên gia "
        "cùng ngồi (hoặc một chuyên gia thứ ba) đọc lại câu, thống nhất và điền bốn cột nền vàng. Quyết định theo "
        "hướng dẫn gán nhãn đã dùng; nếu cần một quy tắc mới, ghi quy tắc đó vào notes để đưa vào bài báo.")
    g.h("Cần điền")
    g.table(["Cột", "Cách điền", ""], [
        ("final_label (bắt buộc)", "Nhãn thống nhất, chọn từ danh sách (có thể là label_A, label_B hoặc nhãn khác).", ""),
        ("final_negated", "yes nếu sự việc bị phủ định; để trống nếu không.", ""),
        ("final_referent", "Tên khoa học loài được chỉ tới, multiple hoặc unclear; để trống nếu mention không phải từ chung.", ""),
        ("notes", "Lý do ngắn, nhất là khi đặt ra quy tắc mới.", "")])
    if agreed_rules:
        g.h("Quy tắc hai chuyên gia đã thống nhất ở lần hòa giải trước")
        g.bullets(agreed_rules)
    g.h("Các câu hỏi cần thống nhất (hai chuyên gia tự quyết định)")
    g.bullets(questions or ROUND1_QUESTIONS)
    arial_everywhere(wb)
    wb.save(path)


def read_adjudication(path):
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True, data_only=True)["Adjudicate"]
    it = ws.iter_rows(values_only=True)
    head = [str(h) for h in next(it)]
    adj = {}
    for vals in it:
        r = {h: ("" if v is None else str(v).strip()) for h, v in zip(head, vals)}
        if r.get("unit"):
            adj[r["unit"]] = r
    return adj


def _referent_key(text, onto):
    t = (text or "").strip()
    if not t or t.lower() in ("unclear", "multiple", "unknown"):
        return None
    m = onto.mentions(t)
    keys = [k for k, _, _ in m["taxa"]] + [onto.generic[k] for k, _, _ in m["generic"]]
    return keys[0] if keys else "unknown:" + t.lower()


def _rule_values(run):
    """(doc, paragraph, sentence) -> [(start, end, value)] of linked assertions in the run's events (same span
    rule as roles.rule_label: the mention starts inside the assertion's span)."""
    vals = {}
    for rec in lines(Path(run) / "events.jsonl"):
        for e in rec["events"]:
            if e.get("negated"):
                continue
            for role, a in (e.get("assertions") or {}).items():
                if a and a.get("span") and role != "event_type" and str(a.get("source", "")).startswith("linked"):
                    vals.setdefault((rec["id"], e.get("paragraph"), e.get("sentence")), []).append(
                        (a["span"][0], a["span"][1], a.get("value")))
    return vals


def _rule_value(vals, unit):
    doc, loc, span = unit.split("|")
    p, s = loc[1:].split(".s")
    start = int(span.split("-")[0])
    return next((v for a, b, v in vals.get((doc, int(p), int(s)), []) if a <= start < b), None)


def cmd_finalize(args):
    _need_openpyxl()
    rows = table(args.sheet)
    a, b = read_workbook(args.a), read_workbook(args.b)
    adj = read_adjudication(args.adjudication) if args.adjudication else {}
    adj = {u: r for u, r in adj.items() if r.get("final_label")}
    dis = disagreements(a, b, sorted(set(a) & set(b)), _ontology())
    pending = sorted(set(dis) - set(adj))
    if pending and not args.provisional:
        sys.exit(f"{len(pending)} disagreements are not adjudicated (fill final_label in adjudication.xlsx), or pass "
                 "--provisional to leave them out of the gold sheet for now.")
    onto = rule_vals = None
    if args.run:
        from semantics import Ontology
        onto, rule_vals = Ontology(), _rule_values(args.run)
    out_rows, missing = [], 0
    for r in rows:
        u = r["unit"]
        src = adj.get(u)
        ann = a.get(u) if u in a else b.get(u)
        if src:
            label, neg, ref = src["final_label"], src.get("final_negated", ""), src.get("final_referent", "")
        elif u in pending:
            label = neg = ref = ""                # disputed, not adjudicated yet: left out of scoring
        elif ann:
            label, neg, ref = ann["gold_label"], ann["gold_negated"], ann.get("gold_referent", "")
        else:
            label = neg = ref = ""
        if label and label not in LABELS:
            sys.exit(f"Unknown label {label} for {u}")
        missing += not label
        r = dict(r, gold_label=label, gold_negated=neg, notes=(ann or {}).get("notes", r.get("notes", "")))
        r["gold_referent"] = ref
        if rule_vals is not None and r.get("rule_source", "").startswith("linked") and r["rule_label"] != "none":
            chosen = _rule_value(rule_vals, u)
            gold = _referent_key(ref, onto)
            r["link_correct"] = "unknown" if gold is None or chosen is None else ("yes" if gold == chosen else "no")
        out_rows.append(r)
    dest = Path(args.out) / "role_annotation_gold.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0]) + (["gold_referent"] if "gold_referent" not in rows[0] else [])
    write_table(dest, cols, out_rows)
    status = {"labelled": len(out_rows) - missing, "empty": missing, "disagreements": len(dis),
              "adjudicated": len(set(dis) & set(adj)), "pending_adjudication": len(pending), "provisional": bool(pending)}
    (dest.parent / "gold_status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    print(f"Gold sheet: {dest} ({len(out_rows) - missing} labelled, {missing} empty; "
          f"{len(pending)} disagreements pending adjudication)")
    print(f"Next: python run.py score-roles --sheet \"{dest}\"")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("blind"); p.add_argument("--sheet", required=True); p.add_argument("--overlap", type=int, default=15)
    p.add_argument("--out", default=str(ROOT / "annotations" / "roles"))
    p = sub.add_parser("merge"); p.add_argument("--sheet", required=True); p.add_argument("--a", required=True)
    p.add_argument("--b", required=True); p.add_argument("--out", default=str(ROOT / "annotations" / "roles"))
    p = sub.add_parser("finalize"); p.add_argument("--sheet", required=True); p.add_argument("--a", required=True)
    p.add_argument("--b", required=True); p.add_argument("--adjudication"); p.add_argument("--run")
    p.add_argument("--provisional", action="store_true", help="leave unadjudicated disagreements out of the gold sheet")
    p.add_argument("--out", default=str(ROOT / "annotations" / "roles"))
    args = ap.parse_args()
    {"blind": cmd_blind, "merge": cmd_merge, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
