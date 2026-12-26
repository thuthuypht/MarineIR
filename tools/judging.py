"""Relevance judging for the natural-query pilot (Part C): blinded Excel workbooks, import, agreement, adjudication.

  python tools/judging.py practice --run results/<rank run> --qids P03 P05 [--depth 5 --background 1] --out <dir>
  python tools/judging.py practice-score --a <C2 ... ChuyenGia1.xlsx> --b <C2 ... ChuyenGia2.xlsx> [--out <dir>]
  python tools/judging.py build  --run results/<rank run of the natural queries> [--depth 10 --background 3] --out <dir>
  python tools/judging.py import --pool annotations/<run>_k10_bg3 --a <C3 ... 1.xlsx> --b <C3 ... 2.xlsx> --out <dir>
  python tools/judging.py import-adjudication --pool annotations/<run>_k10_bg3 --xlsx <C4_HoaGiai returned.xlsx>
  then: python run.py evaluate --run results/<rank run> --pool annotations/<run>_k10_bg3

build pools the top `depth` papers of every system (M1-M8 and ablations, over the lambda/mu grid) plus `background`
random papers per query (src/evaluation.py mk_pool), and writes one workbook per assessor. Rows are grouped by query;
queries and papers within a query are shuffled with a different seed for each assessor, and nothing in the workbook
names a system or a rank. Each paper shows its title, abstract, a link and up to four sentences chosen only by
matching the words of the query (no system involved). import writes assessor_1.csv / assessor_2.csv in the pool, runs
the consensus of src/evaluation.py (weighted kappa before adjudication) and writes the adjudication workbook.
"""
import argparse
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import expert_text as T  # noqa: E402
from xlsx_util import FONT, Guide, arial_everywhere, fit_height  # noqa: E402

GRADES = ("0", "1", "2")
VIOLATIONS = ("yes", "no", "unknown")
COLS = ["ma_cap", "tieu_de", "nam", "tom_tat", "doan_trich", "lien_ket", "diem", "mau_thuan", "ghi_chu", "kiem_tra",
        "qid", "id"]
WIDTHS = {"ma_cap": 9, "tieu_de": 34, "nam": 6, "tom_tat": 70, "doan_trich": 60, "lien_ket": 9, "diem": 7,
          "mau_thuan": 10, "ghi_chu": 24, "kiem_tra": 10, "qid": 6, "id": 12}
STOP = set("""a an the of in on at to for from by with and or not no is are was were be been being which what who whom
whose where when why how do does did that this these those than then there their its it as into onto over under about
any all some each per via using used use studies study article articles paper papers report reports reported research
experiment experiments experimental investigate investigated examine examined evaluate evaluated effect effects find
found show shown""".split())
ABSTRACT_MAX = 1800
SNIPPETS, SNIPPET_LEN = 4, 360


# --------------------------------------------------------------------------------------------- texts
def stems(text):
    out = set()
    for w in re.findall(r"[A-Za-z][A-Za-z\-]+", text or ""):
        w = w.lower().strip("-")
        if len(w) < 3 or w in STOP:
            continue
        out.add(w[:5] if len(w) >= 6 else w)
    return out


def sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text or "") if len(x.strip()) > 25]


def snippets(doc, query, k=SNIPPETS, width=SNIPPET_LEN):
    """Up to k sentences of the body that share the most query words (ties: earlier first); words are matched by a
    5-letter prefix. Nothing here depends on a ranking system."""
    q = stems(query)
    if not q:
        return []
    scored = []
    for pi, para in enumerate(doc.get("paragraphs") or []):
        sec = (para.get("section") or "").lower()
        if any(x in sec for x in ("reference", "acknowledg", "funding", "author contribution", "conflict")):
            continue
        for si, s in enumerate(sentences(para.get("text", ""))):
            hit = q & stems(s)
            if hit:
                scored.append((-len(hit), pi, si, s))
    out = []
    for _, _, _, s in sorted(scored)[:k]:
        out.append(s if len(s) <= width else s[:width - 1].rsplit(" ", 1)[0] + "…")
    return out


def corpus_index(corpus, ids):
    """documents of the frozen corpus (with paragraphs) for the pooled ids."""
    want, docs = set(ids), {}
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["id"] in want:
                docs[d["id"]] = d
    return docs


def default_corpus_file():
    snap = ROOT / "data" / "snapshots" / "pmc_census.json"
    if snap.exists():
        p = ROOT / "data" / "corpora" / json.loads(snap.read_text(encoding="utf-8"))["dataset"] / "documents.jsonl"
        if p.exists():
            return p
    return None


def narratives():
    p = ROOT / "data" / "queries" / "natural_authors.csv"
    out = dict(T.PRACTICE_NARRATIVES)
    if p.exists():
        import csv
        with open(p, encoding="utf-8-sig", newline="") as f:
            out.update({r["qid"]: r.get("relevance", "") for r in csv.DictReader(f)})
    return out


# --------------------------------------------------------------------------------------------- workbook
def write_book(path, pairs, queries, docs, narr, index, label, practice=False):
    """pairs: list of (qid, id). One workbook for assessor `index` (1 or 2)."""
    from openpyxl import Workbook
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    by_q = defaultdict(list)
    for qid, did in pairs:
        by_q[qid].append(did)
    qorder = sorted(by_q)
    random.Random(f"judge-queries-{index}").shuffle(qorder)
    wb = Workbook()
    gws = wb.active
    gws.title = "Hướng dẫn"
    qws = wb.create_sheet("Truy vấn")
    ws = wb.create_sheet("ChamDiem")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    wrap = Alignment(wrap_text=True, vertical="top")
    head_fill, fill_in = PatternFill("solid", fgColor="D9E2F3"), PatternFill("solid", fgColor="FFF2CC")
    qfill = PatternFill("solid", fgColor="DDEBF7")
    for j, h in enumerate(COLS, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font, c.border = Font(name=FONT, bold=True), border
        c.fill = fill_in if h in ("diem", "mau_thuan", "ghi_chu") else head_fill
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = WIDTHS[h]
    for h in ("qid", "id"):
        ws.column_dimensions[get_column_letter(COLS.index(h) + 1)].hidden = True
    col = {h: COLS.index(h) + 1 for h in COLS}
    dl = get_column_letter(col["diem"])
    vl = get_column_letter(col["mau_thuan"])
    row, data_rows, qrows = 2, [], []
    bold = InlineFont(rFont=FONT, b=True)
    plain = InlineFont(rFont=FONT)
    for qi, qid in enumerate(qorder, 1):
        q = queries[qid]
        code = f"T{qi:02d}"
        qrows.append((code, q, narr.get(qid, ""), len(by_q[qid])))
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=col["kiem_tra"])
        c = ws.cell(row=row, column=1, value=f"{code}  ·  {q}" + (f"\nMô tả liên quan: {narr[qid]}" if narr.get(qid) else ""))
        c.font, c.fill, c.alignment = Font(name=FONT, bold=True, size=11), qfill, wrap
        ws.cell(row=row, column=col["qid"], value=qid)
        ws.row_dimensions[row].height = 18 * (2 + len(narr.get(qid, "")) // 170)
        row += 1
        dids = sorted(by_q[qid])
        random.Random(f"judge-docs-{index}-{qid}").shuffle(dids)
        qst = stems(q)
        for di, did in enumerate(dids, 1):
            d = docs.get(did, {})
            ab = (d.get("abstract") or "").strip()
            ab = ab if len(ab) <= ABSTRACT_MAX else ab[:ABSTRACT_MAX].rsplit(" ", 1)[0] + " …"
            sn = snippets(d, q)
            vals = {"ma_cap": f"{code}-{di:02d}", "tieu_de": d.get("title", did), "nam": d.get("year", ""), "tom_tat": ab,
                    "doan_trich": "", "lien_ket": "Mở bài", "diem": None, "mau_thuan": None, "ghi_chu": None,
                    "kiem_tra": f'=IF(AND({dl}{row}=2,{vl}{row}="yes"),"xem lại",IF(AND({dl}{row}<>"",{vl}{row}=""),"thiếu mau_thuan",""))',
                    "qid": qid, "id": did}
            for h, v in vals.items():
                c = ws.cell(row=row, column=col[h], value=v)
                c.font, c.alignment, c.border = Font(name=FONT), wrap, border
                if h in ("diem", "mau_thuan", "ghi_chu"):
                    c.fill = fill_in
            if sn:   # bold the query words in the snippets
                parts = []
                for k, s in enumerate(sn):
                    if k:
                        parts.append(TextBlock(plain, "\n• "))
                    else:
                        parts.append(TextBlock(plain, "• "))
                    for tok in re.split(r"(\W+)", s):
                        if not tok:
                            continue
                        w = tok.lower()
                        hit = re.fullmatch(r"[a-z][a-z\-]+", w) and (w[:5] if len(w) >= 6 else w) in qst
                        parts.append(TextBlock(bold if hit else plain, tok))
                ws.cell(row=row, column=col["doan_trich"]).value = CellRichText(parts)
            lc = ws.cell(row=row, column=col["lien_ket"])
            if d.get("url"):
                lc.hyperlink = d["url"]
                lc.font = Font(name=FONT, color="0563C1", underline="single")
            fit_height(ws, row, {col[h]: WIDTHS[h] for h in COLS},
                       {col["tom_tat"]: ab, col["doan_trich"]: "\n".join(sn), col["tieu_de"]: vals["tieu_de"]}, cap=409)
            data_rows.append(row)
            row += 1
    last = row - 1
    dv1 = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True, error="Chọn 0, 1 hoặc 2.")
    dv2 = DataValidation(type="list", formula1='"yes,no,unknown"', allow_blank=True, showErrorMessage=True,
                         error="Chọn yes, no hoặc unknown.")
    dv1.add(f"{dl}2:{dl}{last}")
    dv2.add(f"{vl}2:{vl}{last}")
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    ws.freeze_panes = "B2"
    # queries sheet
    for j, (h, w) in enumerate((("ma", 7), ("truy_van", 60), ("mo_ta_lien_quan", 80), ("so_bai", 8)), 1):
        c = qws.cell(row=1, column=j, value=h)
        c.font, c.fill, c.border = Font(name=FONT, bold=True), head_fill, border
        qws.column_dimensions[get_column_letter(j)].width = w
    for i, r in enumerate(qrows, 2):
        for j, v in enumerate(r, 1):
            c = qws.cell(row=i, column=j, value=v)
            c.font, c.alignment, c.border = Font(name=FONT), wrap, border
        fit_height(qws, i, {2: 60, 3: 80}, {2: r[1], 3: r[2]})
    qws.freeze_panes = "A2"
    # guide
    n = len(data_rows)
    g = Guide(gws, widths=(34, 60, 60))
    g.title(f"MarineIR – Chấm mức liên quan ({label})")
    if practice:
        g.p(T.PRACTICE_NOTE, bold=True, fill="FCE4D6")
    g.p(T.JUDGE_INTRO)
    g.h("Tiến độ")
    done = g.kv("Đã chấm (cột diem)", f"=COUNT(ChamDiem!{dl}2:{dl}{last})")
    g.kv("Tổng số cặp truy vấn–bài", n)
    g.kv("Hoàn thành", f"={done.coordinate}/{n}", number_format="0%")
    g.kv("Dòng cần xem lại (cột kiem_tra)", f'=COUNTIF(ChamDiem!{get_column_letter(col["kiem_tra"])}2:'
                                             f'{get_column_letter(col["kiem_tra"])}{last},"?*")')
    g.kv("Số truy vấn", len(qorder))
    g.h("Thang điểm (cột diem)")
    g.table(["Điểm", "Tên", "Khi nào"], list(T.JUDGE_GRADES))
    g.h("Mâu thuẫn rõ ràng (cột mau_thuan)")
    g.table(["Giá trị", "Khi nào", ""], [(a, b, "") for a, b in T.JUDGE_VIOLATION])
    g.h("Cách làm")
    g.numbered(T.JUDGE_STEPS)
    g.h("Quy tắc")
    g.bullets(T.JUDGE_RULES)
    g.h("Ước lượng thời gian")
    g.p(f"Khoảng 40–60 giây mỗi cặp khi tóm tắt và đoạn trích đủ để quyết định; lâu hơn khi phải mở bài. Với {n} cặp: "
        f"khoảng {max(1, round(n * 50 / 3600))} giờ, nên chia thành nhiều buổi theo nhóm truy vấn (T01–T10, T11–T20…).")
    arial_everywhere(wb)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return n


def read_book(path):
    """{(qid, id): {grade, violation, notes}} from a returned workbook; checks values."""
    from openpyxl import load_workbook
    ws = load_workbook(path, data_only=True)["ChamDiem"]
    it = ws.iter_rows(values_only=True)
    head = [str(h).strip() if h is not None else "" for h in next(it)]
    out, bad, qtext = {}, [], {}
    for vals in it:
        r = dict(zip(head, vals))
        if not r.get("id"):
            if r.get("qid") and r.get("ma_cap"):           # query header row: "T01  ·  query\nMô tả liên quan: ..."
                qtext[str(r["qid"])] = str(r["ma_cap"]).split("\n")[0].split("·", 1)[-1].strip()
            continue
        g = "" if r.get("diem") is None else str(r["diem"]).strip()
        g = g[:-2] if g.endswith(".0") else g
        v = "" if r.get("mau_thuan") is None else str(r["mau_thuan"]).strip().lower()
        if g not in ("",) + GRADES:
            bad.append(f"{r.get('ma_cap')}: diem={g!r}")
        if v not in ("",) + VIOLATIONS:
            bad.append(f"{r.get('ma_cap')}: mau_thuan={v!r}")
        out[(str(r["qid"]), str(r["id"]))] = {"grade": g, "violation": v, "notes": "" if r.get("ghi_chu") is None else str(r["ghi_chu"]),
                                             "ma_cap": r.get("ma_cap"), "title": r.get("tieu_de") or ""}
    if bad:
        raise SystemExit(f"{path.name}: invalid values\n  " + "\n  ".join(bad[:30]))
    read_book.queries = qtext
    return out


# --------------------------------------------------------------------------------------------- pools
def practice_pairs(run, qids, depth, background):
    import evaluation as ev
    from common import lines, read_json
    man = read_json(run / "manifest.json")
    systems, first = ev.run_systems(run), ev.first_stage(run)
    feats = ev.grouped(lines(run / "features.jsonl"), "qid")
    all_ids = [d["id"] for d in lines(run / "documents.jsonl")]
    pairs = []
    for qid in qids:
        rows = feats[qid]
        keep = set()
        for s, w, mu in itertools.product(systems, sorted(set(ev.WEIGHTS) | {man["weight"]}), ev.MUS):
            keep.update(ev.ordered(s, rows, first, qid, w, mu)[:depth])
        outside = sorted(set(all_ids) - {r["id"] for r in rows} - keep)
        keep.update(random.Random("background-2026-" + qid).sample(outside, min(background, len(outside))))
        pairs += [(qid, d) for d in sorted(keep)]
    return pairs


def run_queries(run):
    from common import lines
    return {q["qid"]: q["query"] for q in lines(run / "queries.jsonl")}


def agreement(a, b, keys):
    import evaluation as ev
    both = [k for k in keys if a[k]["grade"] and b[k]["grade"]]
    ga, gb = [int(a[k]["grade"]) for k in both], [int(b[k]["grade"]) for k in both]
    conf = Counter(zip(ga, gb))
    return {"pairs": len(keys), "judged_by_both": len(both),
            "exact": round(sum(x == y for x, y in zip(ga, gb)) / len(both), 3) if both else None,
            "weighted_kappa": round(ev.kappa(ga, gb), 3) if both and ev.kappa(ga, gb) is not None else None,
            "confusion_1x2": {f"{x}-{y}": conf[(x, y)] for x in range(3) for y in range(3)},
            "grade_counts_1": dict(Counter(ga)), "grade_counts_2": dict(Counter(gb)),
            "violation_agree": round(sum(a[k]["violation"] == b[k]["violation"] for k in both) / len(both), 3) if both else None}


def compare_book(path, a, b, queries, narr, title, final_cols):
    """Disagreements side by side (practice comparison or adjudication workbook)."""
    from openpyxl import Workbook
    from xlsx_util import table as xtable
    keys = sorted(k for k in a if (a[k]["grade"], a[k]["violation"]) != (b[k]["grade"], b[k]["violation"]))
    rows = []
    for k in keys:
        rows.append([k[0], queries.get(k[0], ""), k[1], a[k].get("title", ""), a[k]["grade"], b[k]["grade"], a[k]["violation"],
                     b[k]["violation"], a[k]["notes"], b[k]["notes"]] + [""] * len(final_cols))
    wb = Workbook()
    gws = wb.active
    gws.title = "Hướng dẫn"
    ws = wb.create_sheet("BatDong")
    head = ["qid", "truy_van", "id", "tieu_de", "diem_1", "diem_2", "mau_thuan_1", "mau_thuan_2", "ghi_chu_1", "ghi_chu_2"] + final_cols
    xtable(ws, head, rows, widths={"truy_van": 34, "id": 13, "tieu_de": 34, "ghi_chu_1": 30, "ghi_chu_2": 30, "final_grade": 10,
                                   "final_violation": 12, "ly_do": 36}, fill_cols=final_cols)
    for i, k in enumerate(keys, 2):
        c = ws.cell(row=i, column=3)
        c.hyperlink = f"https://europepmc.org/articles/{k[1]}"
    if final_cols:
        from openpyxl.worksheet.datavalidation import DataValidation
        dv1 = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True)
        dv2 = DataValidation(type="list", formula1='"yes,no,unknown"', allow_blank=True)
        dv1.add(f"K2:K{len(rows) + 1}")
        dv2.add(f"L2:L{len(rows) + 1}")
        ws.add_data_validation(dv1)
        ws.add_data_validation(dv2)
    g = Guide(gws, widths=(24, 62, 62))
    g.title(title)
    g.p(f"{len(keys)} cặp truy vấn–bài mà hai người chấm khác nhau về điểm hoặc về mâu thuẫn rõ ràng. Mỗi dòng có điểm và "
        "ghi chú của cả hai; bấm mã bài (cột id) để mở bài.")
    if final_cols:
        g.p("Hai chuyên gia cùng xem từng dòng (họp trực tiếp hoặc trực tuyến), thống nhất và điền final_grade (0/1/2), "
            "final_violation (yes/no/unknown) và một câu lý do (ly_do). Không sửa các cột khác.")
        g.h("Thang điểm")
        g.table(["Điểm", "Tên", "Khi nào"], list(T.JUDGE_GRADES))
    else:
        g.p("Dùng cho buổi hiệu chỉnh sau vòng luyện tập: thảo luận từng dòng để thống nhất cách hiểu thang điểm. Không cần "
            "điền gì; nếu rút ra quy tắc chung, người điều phối ghi lại và gửi cho cả hai trước vòng chấm chính.")
    arial_everywhere(wb)
    wb.save(path)
    return len(keys)


# --------------------------------------------------------------------------------------------- commands
def cmd_practice(a):
    from common import lines
    run = Path(a.run)
    queries = run_queries(run)
    pairs = practice_pairs(run, a.qids, a.depth, a.background)
    corpus = Path(a.corpus) if a.corpus else default_corpus_file()
    docs = corpus_index(corpus, {d for _, d in pairs}) if corpus else {d["id"]: d for d in lines(run / "documents.jsonl")}
    narr = narratives()
    out = Path(a.out)
    for i in (1, 2):
        n = write_book(out / f"C2_LuyenTap_ChamDiem_ChuyenGia{i}.xlsx", pairs, queries, docs, narr, i,
                       f"luyện tập, Chuyên gia {i}", practice=True)
    print(f"Practice workbooks: {out} ({n} pairs, queries {', '.join(a.qids)}, depth {a.depth}, background {a.background})")


def cmd_practice_score(a):
    A, B = read_book(Path(a.a)), read_book(Path(a.b))
    queries = dict(read_book.queries)
    if set(A) != set(B):
        raise SystemExit("The two practice workbooks hold different pairs.")
    rep = agreement(A, B, sorted(A))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    out = Path(a.out or Path(a.a).parent)
    n = compare_book(out / "C2_SoSanh_LuyenTap.xlsx", A, B, queries, {}, "MarineIR – So sánh vòng luyện tập", [])
    (out / "C2_agreement.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{n} disagreements -> {out / 'C2_SoSanh_LuyenTap.xlsx'}")


def cmd_build(a):
    import evaluation as ev
    from common import lines, table
    run = Path(a.run)
    qids, settings, tag = None, None, None
    if a.splits:                                   # staged judging: a subset of the families
        want = set(a.splits.split(","))
        qids = {q["qid"] for q in lines(run / "queries.jsonl") if q.get("split") in want}
        tag = "-".join(sorted(want))
    if a.calibration:                              # one (weight, mu) setting, selected on the training families
        c = json.loads(Path(a.calibration).read_text())
        settings = [(float(c["selected_weight"]), float(c.get("selected_mu", 1.0)))]
        tag = (tag or "all") + "-selected"
    pool = ev.mk_pool(run, a.depth, a.background, qids=qids, settings=settings, tag=tag)
    pairs = [(r["qid"], r["id"]) for r in table(pool / "pool_ids.tsv")]
    queries = run_queries(run)
    corpus = Path(a.corpus) if a.corpus else default_corpus_file()
    docs = corpus_index(corpus, {d for _, d in pairs}) if corpus else {d["id"]: d for d in lines(run / "documents.jsonl")}
    missing = {d for _, d in pairs} - set(docs)
    if missing:
        raise SystemExit(f"{len(missing)} pooled papers are not in {corpus}")
    narr = narratives()
    lacking = sorted({q for q, _ in pairs if not narr.get(q)})
    if lacking:
        print("WARNING: no relevance description for", ", ".join(lacking))
    out = Path(a.out)
    for i in (1, 2):
        n = write_book(out / f"C3_ChamDiem_ChuyenGia{i}.xlsx", pairs, queries, docs, narr, i, f"Chuyên gia {i}")
    per_q = Counter(q for q, _ in pairs)
    print(f"Pool: {pool}\nWorkbooks: {out} ({n} pairs, {len(per_q)} queries, {min(per_q.values())}-{max(per_q.values())} "
          f"papers per query)")


def cmd_import(a):
    import evaluation as ev
    from common import table, write_table
    pool = Path(a.pool)
    A, B = read_book(Path(a.a)), read_book(Path(a.b))
    for idx, book in ((1, A), (2, B)):
        rows = table(pool / f"assessor_{idx}.csv")
        if {(r["qid"], r["id"]) for r in rows} != set(book):
            raise SystemExit(f"Workbook {idx} does not hold the pairs of {pool.name}.")
        for r in rows:
            j = book[(r["qid"], r["id"])]
            r.update(grade=j["grade"], violation=j["violation"], notes=j["notes"])
        write_table(pool / f"assessor_{idx}.csv", ev.FIELDS, rows)
    qrels, stats = ev.consensus(pool)
    stats.update(agreement(A, B, sorted(A)))
    (pool / "judging_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    out = Path(a.out or pool)
    queries = {r["qid"]: r["query"] for r in table(pool / "assessor_1.csv")}
    n = compare_book(out / "C4_HoaGiai.xlsx", A, B, queries, narratives(), "MarineIR – Hòa giải điểm liên quan",
                     ["final_grade", "final_violation", "ly_do"])
    print(f"{n} disagreements -> {out / 'C4_HoaGiai.xlsx'}")


def cmd_import_adjudication(a):
    import evaluation as ev
    from common import table, write_table
    from openpyxl import load_workbook
    pool = Path(a.pool)
    ws = load_workbook(a.xlsx, data_only=True)["BatDong"]
    it = ws.iter_rows(values_only=True)
    head = [str(h) for h in next(it)]
    dec = {}
    for vals in it:
        r = dict(zip(head, vals))
        g = "" if r.get("final_grade") is None else str(r["final_grade"]).strip().removesuffix(".0")
        v = "" if r.get("final_violation") is None else str(r["final_violation"]).strip().lower()
        if g or v:
            if g not in GRADES or v not in VIOLATIONS:
                raise SystemExit(f"Invalid decision for {r['qid']} {r['id']}: {g!r} {v!r}")
            dec[(str(r["qid"]), str(r["id"]))] = (g, v)
    rows = table(pool / "adjudication.csv")
    for r in rows:
        if (r["qid"], r["id"]) in dec:
            r["final_grade"], r["final_violation"] = dec[(r["qid"], r["id"])]
    write_table(pool / "adjudication.csv", list(rows[0]), rows)
    qrels, stats = ev.consensus(pool)
    print(json.dumps(stats, indent=1))
    if stats["pending_adjudication"]:
        print(f"{stats['pending_adjudication']} disagreements still without a decision.")
    else:
        run = json.loads((pool / "pool.json").read_text())["run"]
        print(f"All pairs decided. Next: python run.py evaluate --run results/{run} --pool {pool}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("practice")
    p.add_argument("--run", required=True)
    p.add_argument("--qids", nargs="+", default=["P03", "P05"])
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--background", type=int, default=1)
    p.add_argument("--corpus")
    p.add_argument("--out", required=True)
    s = sub.add_parser("practice-score")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.add_argument("--out")
    b = sub.add_parser("build")
    b.add_argument("--run", required=True)
    b.add_argument("--depth", type=int, default=10)
    b.add_argument("--background", type=int, default=3)
    b.add_argument("--corpus")
    b.add_argument("--out", required=True)
    b.add_argument("--splits", help="comma list of splits to pool, e.g. train,dev (staged judging); default: all")
    b.add_argument("--calibration", help="JSON with selected_weight and selected_mu (e.g. the evaluation of the "
                                          "training families): pool only that setting instead of the grid")
    i = sub.add_parser("import")
    i.add_argument("--pool", required=True)
    i.add_argument("--a", required=True)
    i.add_argument("--b", required=True)
    i.add_argument("--out")
    j = sub.add_parser("import-adjudication")
    j.add_argument("--pool", required=True)
    j.add_argument("--xlsx", required=True)
    a = ap.parse_args()
    {"practice": cmd_practice, "practice-score": cmd_practice_score, "build": cmd_build, "import": cmd_import,
     "import-adjudication": cmd_import_adjudication}[a.cmd](a)


if __name__ == "__main__":
    main()
