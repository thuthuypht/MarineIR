"""Expert package: the Excel files sent to experts, the coordinator workbook, and the import of returned queries.

  python tools/expert_package.py build [--sheet <role_annotation.csv>] [--corpus <corpus dir>] [--out expert_package]
  python tools/expert_package.py import-queries --dir data/queries/incoming      (or --xlsx a.xlsx b.xlsx)

build writes
  <out>/1_Gui_chuyen_gia/   A1/A2 blinded role sheets, B blinded eligibility audit, C query template,
                            D corpus + author attribution (xlsx and csv)
  <out>/2_Dieu_phoi/        MarineIR_DieuPhoi.xlsx (steps, tracker, answers for experts, file map)
  <out>/annotations/...     keys the coordinator keeps (assignment.json, eligibility_key.csv); copy this folder
                            into the project folder. The same keys are also written under the project's annotations/.
Everything is seeded (role split 2026, audit sample 2026), so a rebuild gives the same files.
"""
import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import expert_text as T  # noqa: E402
from xlsx_util import FONT, Guide, arial_everywhere, link, table as xtable  # noqa: E402

STRATA = ["shrimp", "salmon", "tuna", "capture", "general"]
ROLE_FILES = ("A1_GanNhan_VaiTro_ChuyenGia1.xlsx", "A2_GanNhan_VaiTro_ChuyenGia2.xlsx")
AUDIT_FILE = "B_KiemTra_Corpus.xlsx"
QUERY_FILE = "C_VietTruyVan_TuNhien.xlsx"
COORD_FILE = "MarineIR_DieuPhoi.xlsx"
Q_COLS = ["ma_ho", "thu_tu", "stratum", "query", "mo_ta_lien_quan", "nguoi_viet", "ghi_chu"]
PART_C_QUERY_FILES = (  # file, families, preset strata (Part C: one file per expert)
    ("C1_VietTruyVan_ChuyenGia1.xlsx", range(1, 11), ["shrimp"] * 7 + ["salmon"] * 3),
    ("C1_VietTruyVan_ChuyenGia2.xlsx", range(11, 21), ["salmon"] * 3 + ["tuna"] * 3 + ["capture"] * 2 + ["general"] * 2),
)


def rd(path, **kw):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, **kw))


def newest(pattern):
    hits = sorted(ROOT.glob(pattern))
    return hits[-1] if hits else None


def default_corpus():
    snap = ROOT / "data" / "snapshots" / "pmc_census.json"
    if snap.exists():
        d = ROOT / "data" / "corpora" / json.loads(snap.read_text(encoding="utf-8"))["dataset"]
        if d.exists():
            return d
    dirs = [d for d in (ROOT / "data" / "corpora").glob("*") if (d / "attribution.csv").exists()]
    return max(dirs, key=lambda d: len(rd(d / "attribution.csv")), default=None)


def licence_name(url):
    u = (url or "").lower()
    if "publicdomain/zero" in u:
        return "CC0 1.0"
    m = re.search(r"licenses/([a-z-]+)/(\d\.\d)", u)
    return f"CC {m.group(1).upper()} {m.group(2)}" if m else (url or "")


# --------------------------------------------------------------------------------------------- workbooks
def workbook():
    from openpyxl import Workbook
    wb = Workbook()
    return wb, wb.active


def build_roles(sheet, out_send, keys, overlap):
    import role_sheets
    rows = rd(sheet)
    plan = role_sheets.assign(rows, overlap)
    info = {}
    for who, name, label in (("A", ROLE_FILES[0], "1"), ("B", ROLE_FILES[1], "2")):
        mine = [r for r in rows if r["doc"] in set(plan[who])]
        role_sheets.write_workbook(out_send / name, mine, label)
        info[who] = {"file": name, "mentions": len(mine), "articles": len(plan[who])}
    overlap_units = sum(r["doc"] in set(plan["both"]) for r in rows)
    for k in keys:
        (k / "roles").mkdir(parents=True, exist_ok=True)
        (k / "roles" / "assignment.json").write_text(json.dumps(
            {**plan, "sheet": str(sheet), "overlap": overlap, "files": {w: info[w]["file"] for w in info}},
            indent=1), encoding="utf-8")
    return {"total": len(rows), "articles": len({r["doc"] for r in rows}), "overlap_articles": len(plan["both"]),
            "overlap_mentions": overlap_units, **info}


def build_audit(corpus, out_send, keys, seed):
    import audit_sample
    from openpyxl.worksheet.datavalidation import DataValidation
    if not (corpus / "excluded.tsv").exists():
        print("No excluded.tsv: the eligibility audit is skipped.")
        return None
    rows = audit_sample.sample(corpus, seed, None, write_files=False)
    for k in keys:
        (k / "audit").mkdir(parents=True, exist_ok=True)
        audit_sample.write(k / "audit" / "eligibility_key.csv", rows, ["item", "pmcid", "doi", "decision", "reason"])
    wb, guide = workbook()
    guide.title = "Hướng dẫn"
    ws = wb.create_sheet("Audit")
    head = ["item", "title", "url"] + [q for q, _ in T.AUDIT_QUESTIONS]
    widths = {"item": 7, "title": 60, "url": 16, "q1_primary": 11, "q2_topic": 11, "q3_disease_or_lab_focus": 13,
              "q4_methods": 11, "expert_decision": 14, "note": 40}
    xtable(ws, head, [[r["item"], r["title"], "mở bài"] + [""] * 6 for r in rows], widths=widths,
           fill_cols=[q for q, _ in T.AUDIT_QUESTIONS])
    for i, r in enumerate(rows, 2):
        link(ws.cell(row=i, column=3), r["url"])
    n = len(rows) + 1
    yn = DataValidation(type="list", formula1='"yes,no"', allow_blank=True, showErrorMessage=True,
                        error="Chọn yes hoặc no.")
    yn.add(f"D2:G{n}")
    dec = DataValidation(type="list", formula1='"include,exclude"', allow_blank=True, showErrorMessage=True,
                         error="Chọn include hoặc exclude.")
    dec.add(f"H2:H{n}")
    ws.add_data_validation(yn)
    ws.add_data_validation(dec)
    ws.freeze_panes = "C2"
    g = Guide(guide, widths=(40, 56, 56))
    g.title("MarineIR – Kiểm tra tính đủ điều kiện của corpus (làm mù)")
    g.p(T.AUDIT_INTRO)
    g.h("Tiến độ")
    total = g.kv("Số bài trong phiếu", f"=COUNTA(Audit!A2:A{n})")
    done = g.kv("Đã quyết định", f"=COUNTA(Audit!H2:H{n})")
    g.kv("Hoàn thành", f"=IF({total.coordinate}=0,0,{done.coordinate}/{total.coordinate})", number_format="0%")
    g.h("Cần điền gì (các cột nền vàng trong sheet Audit)")
    g.table(["Cột", "Câu hỏi / cách điền", ""], [(a, b, "") for a, b in T.AUDIT_QUESTIONS])
    g.h("Lưu ý")
    g.bullets(["Trả lời theo nội dung bài, không theo việc tiêu đề có chứa từ khóa nào. Ví dụ: một bài về tăng trưởng "
               "tôm có nhắc tới vibrio trong tóm tắt vẫn có q3 = no nếu bệnh không phải trọng tâm.",
               "Methods chỉ có trong tài liệu bổ sung (Supplementary) → q4 = no.",
               "Không mở tệp D (danh sách corpus) trước khi làm xong phiếu này.",
               "Lưu lại dưới dạng .xlsx, giữ nguyên tên sheet Audit, rồi gửi người điều phối."])
    g.h("Ví dụ điền (tự đặt)")
    g.table(["Bài", "q1 / q2 / q3 / q4", "expert_decision"],
            [("Nghiên cứu tăng trưởng tôm thẻ chân trắng nuôi trong ao, có mục Materials and Methods",
              "yes / yes / no / yes", "include"),
             ("Thử thách cảm nhiễm WSSV trên tôm trong phòng thí nghiệm", "yes / yes / yes / yes", "exclude")])
    arial_everywhere(wb)
    wb.save(out_send / AUDIT_FILE)
    return {"items": len(rows), "included": sum(r["decision"] == "include" for r in rows)}


def ontology_tables():
    onto = json.loads((ROOT / "config" / "ontology.json").read_text(encoding="utf-8"))
    tax_par = {e["child"]: e["parent"] for e in onto["edges"] if e["relation"] == "taxon_parent"}
    geo_par = {e["child"]: e["parent"] for e in onto["edges"] if e["relation"] != "taxon_parent"}
    taxa = [(v["accepted"], v["rank"], "; ".join(n for n in v["names"] + v.get("synonyms", []) if n != v["accepted"]),
             onto["taxa"][tax_par[k]]["accepted"] if k in tax_par else "") for k, v in onto["taxa"].items()]
    regions = [(v["names"][0], v["type"], "; ".join(v["names"][1:]),
                onto["regions"][geo_par[k]]["names"][0] if k in geo_par else "") for k, v in onto["regions"].items()]
    generic = [(w, onto["taxa"][t]["accepted"]) for w, t in onto["generic_taxa"].items()]
    other = []
    for group, label in (("gears", "Ngư cụ"), ("systems", "Hệ thống nuôi"), ("quantities", "Đại lượng đo")):
        for k, v in onto[group].items():
            other.append((label, v["names"][0], "; ".join(v["names"][1:])))
    return taxa, regions, generic, other


def build_queries(out_send, fname=None, families=range(1, 21), strata=None, owner=""):
    from openpyxl.worksheet.datavalidation import DataValidation
    wb, guide = workbook()
    guide.title = "Hướng dẫn"
    ws = wb.create_sheet("Queries")
    fams = list(families)
    strata = strata or [""] * len(fams)
    rows = [[f"H{f:02d}", o, strata[i], "", "", owner, ""] for i, f in enumerate(fams) for o in (1, 2)]
    n = len(rows)
    widths = {"ma_ho": 8, "thu_tu": 8, "stratum": 11, "query": 60, "mo_ta_lien_quan": 60, "nguoi_viet": 18, "ghi_chu": 34}
    xtable(ws, Q_COLS, rows, widths=widths, fill_cols=["stratum", "query", "mo_ta_lien_quan", "nguoi_viet", "ghi_chu"],
           heights=False)
    for i in range(2, n + 2):
        ws.row_dimensions[i].height = 60
    dv = DataValidation(type="list", formula1='"' + ",".join(STRATA) + '"', allow_blank=True, showErrorMessage=True,
                        error="Chọn shrimp, salmon, tuna, capture hoặc general.")
    dv.add(f"C2:C{n + 1}")
    ws.add_data_validation(dv)
    ws.freeze_panes = "D2"
    g = Guide(guide, widths=(26, 64, 64))
    g.title("MarineIR – Viết truy vấn tự nhiên" + (f" ({owner}: họ H{fams[0]:02d}–H{fams[-1]:02d}, {n} truy vấn)" if owner else ""))
    g.p(T.QUERY_INTRO)
    if owner:
        g.p(f"Tệp này dành cho {owner}: {len(fams)} họ, {n} truy vấn. Chuyên gia còn lại viết các họ khác trong tệp riêng; "
            "tổng cộng 20 họ, 40 truy vấn. Stratum đã điền sẵn theo phân công đề xuất; có thể đổi nếu có nhu cầu thật "
            "khác, miễn hai truy vấn của một họ cùng stratum.", bold=True)
        g.table(["Người viết", "Họ", "Stratum đề xuất"], list(T.QUERY_ASSIGN))
    g.h("Tiến độ")
    done = g.kv("Đã viết truy vấn", f"=COUNTA(Queries!D2:D{n + 1})")
    g.kv("Đã viết mô tả liên quan", f"=COUNTA(Queries!E2:E{n + 1})")
    g.kv("Hoàn thành", f"={done.coordinate}/{n}", number_format="0%")
    g.h("Cần điền gì (cột nền vàng trong sheet Queries)")
    g.table(["Cột", "Cách điền", ""], [
        ("ma_ho, thu_tu", f"Đã điền sẵn: {len(fams)} họ H{fams[0]:02d}–H{fams[-1]:02d}, mỗi họ hai truy vấn (thứ tự 1 và 2). "
                          "Không sửa.", ""),
        ("stratum", "Chủ đề của họ, chọn từ danh sách: shrimp, salmon, tuna, capture, general. Hai truy vấn của "
                    "một họ cùng stratum.", ""),
        ("query", "Truy vấn tiếng Anh.", ""),
        ("mo_ta_lien_quan", "2–4 câu: bài thế nào đạt mức 2 (đủ mọi điều kiện), mức 1 (một phần), điều gì không tính. "
                            "Người chấm dùng mô tả này.", ""),
        ("nguoi_viet", "Tên người viết.", ""),
        ("ghi_chu", "Không bắt buộc: điều anh/chị muốn tìm, hoặc tên loài/vùng cần bổ sung.", "")])
    if not owner:
        g.p("Nếu có nhiều người viết, người điều phối giao cho mỗi người một số họ (ví dụ H01–H05); mỗi người chỉ điền các "
            "dòng của họ mình và để trống các dòng khác.")
    g.h("Quy tắc")
    g.bullets(T.QUERY_RULES)
    g.h("Họ truy vấn")
    g.p(T.QUERY_FAMILY)
    g.h("Phân bổ đề xuất theo stratum")
    g.table(["Stratum", "Số họ / số truy vấn", "Nội dung"], [(s, f"{f} / {q}", note) for s, f, q, note in T.QUERY_MIX])
    g.h("Phân bổ đề xuất theo loại điều kiện (một truy vấn có thể thuộc nhiều nhóm)")
    g.table(["Loại điều kiện", "Mục tiêu trên 40 truy vấn", "Ghi chú"], list(T.QUERY_CONDITIONS))
    g.h("Ví dụ đúng định dạng (chỉ minh họa, không dùng lại)")
    g.table(["ma_ho / thu_tu / stratum", "query", ""], [(f"{f} / {o} / {s}", q, "") for f, o, s, q in T.QUERY_EXAMPLES])
    g.p("Ví dụ mo_ta_lien_quan cho truy vấn thứ tự 1 ở trên: " + T.QUERY_NARRATIVE_EXAMPLE)
    g.h("Lỗi hay gặp")
    g.table(["Truy vấn", "Vấn đề", ""], [(q, why, "") for q, why in T.QUERY_BAD])
    g.h("Từ chỉ loại sự việc mà hệ thống nhận ra (xét theo thứ tự, dừng ở dòng đầu tiên khớp)")
    g.table(["Sự việc", "Từ trong truy vấn", "Nơi chốn được hiểu là"], [(f"{o}. {e}", w, r) for o, e, w, r in T.EVENT_WORDS])
    g.p("Danh sách loài, vùng, ngư cụ, hệ thống nuôi mà hệ thống nhận ra: sheet Từ vựng.")
    taxa, regions, generic, other = ontology_tables()
    voc = wb.create_sheet("Từ vựng")
    gv = Guide(voc, widths=(30, 16, 60, 30))
    gv.title("Từ vựng hệ thống nhận ra (từ ontology của dự án)")
    gv.p("Cột 'thuộc' cho biết cấp trên: truy vấn ở cấp trên có thể tìm thấy bài chỉ nêu cấp dưới, không có chiều ngược lại.")
    gv.h(f"Loài và nhóm loài ({len(taxa)})")
    gv.table(["Tên khoa học", "Bậc", "Tên khác được nhận ra", "Thuộc"], taxa)
    gv.h("Từ chung (được hiểu theo nhóm rộng)")
    gv.table(["Từ", "Được hiểu là", "", ""], [(w, t, "", "") for w, t in generic])
    gv.h(f"Vùng và địa điểm ({len(regions)})")
    gv.table(["Tên", "Loại", "Tên khác", "Nằm trong"], regions)
    gv.h("Ngư cụ, hệ thống nuôi, đại lượng đo")
    gv.table(["Nhóm", "Tên", "Tên khác được nhận ra", ""], [(a, b, c, "") for a, b, c in other])
    arial_everywhere(wb)
    wb.save(out_send / (fname or QUERY_FILE))


def build_corpus(corpus, out_send):
    att = rd(corpus / "attribution.csv")
    n = len(att)
    name = f"D_Corpus{n}_NguonTacGia"
    shutil.copyfile(corpus / "attribution.csv", out_send / f"{name}.csv")
    wb, guide = workbook()
    guide.title = "Hướng dẫn"
    ws = wb.create_sheet("Corpus")
    head = ["stt", "pmcid", "doi", "title", "authors", "year", "stratum", "license", "url"]
    widths = {"stt": 6, "pmcid": 13, "doi": 26, "title": 60, "authors": 45, "year": 7, "stratum": 10, "license": 11, "url": 14}
    order = sorted(att, key=lambda r: (STRATA.index(r["stratum"]) if r["stratum"] in STRATA else 9, r["year"], r["id"]))
    body = [[i, r["id"], r["doi"], r["title"], r["authors"], int(r["year"]) if r["year"].isdigit() else r["year"],
             r["stratum"], licence_name(r["license"]), "mở bài"] for i, r in enumerate(order, 1)]
    xtable(ws, head, body, widths=widths, heights=False)
    for i, r in enumerate(order, 2):
        ws.row_dimensions[i].height = 30
        link(ws.cell(row=i, column=3), f"https://doi.org/{r['doi']}" if r["doi"] else None)
        link(ws.cell(row=i, column=8), r["license"])
        link(ws.cell(row=i, column=9), r["url"])
    ws.freeze_panes = "C2"
    last = n + 1
    st = wb.create_sheet("Thống kê")
    gs = Guide(st, widths=(28, 14, 40))
    gs.title("Thống kê corpus (tính bằng công thức trên sheet Corpus)")
    tot = gs.kv("Tổng số bài", f"=COUNTA(Corpus!B2:B{last})")
    gs.h("Theo stratum")
    cells = [gs.kv(s, f'=COUNTIF(Corpus!G2:G{last},"{s}")') for s in STRATA[:4]]
    gs.h("Theo năm")
    for y in sorted({r["year"] for r in att}):
        gs.kv(str(y), f"=COUNTIF(Corpus!F2:F{last},{int(y)})" if y.isdigit() else f'=COUNTIF(Corpus!F2:F{last},"{y}")')
    gs.h("Theo giấy phép")
    for lic in sorted({licence_name(r["license"]) for r in att}):
        gs.kv(lic, f'=COUNTIF(Corpus!H2:H{last},"{lic}")')
    gs.gap()
    rng = f"{cells[0].coordinate}:{cells[-1].coordinate}"
    gs.kv("Kiểm tra tổng theo stratum", f'=IF(SUM({rng})={tot.coordinate},"khớp","KHÔNG khớp")')
    g = Guide(guide, widths=(26, 64, 64))
    g.title(f"MarineIR – Corpus {n} bài và bảng ghi nguồn tác giả")
    g.p(T.CORPUS_INTRO)
    g.h("Dùng tệp này thế nào")
    g.bullets(T.CORPUS_USE)
    g.h("Các sheet")
    g.table(["Sheet", "Nội dung", ""], [
        ("Corpus", "Mỗi bài một dòng: mã PMC, DOI (bấm để mở), tiêu đề, tác giả, năm, stratum, giấy phép, đường dẫn. "
                   "Có bộ lọc ở dòng tiêu đề.", ""),
        ("Thống kê", "Số bài theo stratum, năm và giấy phép.", ""),
        ("Ghi nguồn", "Nghĩa vụ ghi nguồn khi công bố corpus.", "")])
    gn = wb.create_sheet("Ghi nguồn")
    gg = Guide(gn, widths=(26, 64, 64))
    gg.title("Ghi nguồn tác giả (attribution) khi công bố corpus")
    gg.bullets(T.ATTRIBUTION_TEXT)
    ex = order[0]
    gg.h("Ví dụ ghi nguồn một bài (dòng đầu sheet Corpus)")
    gg.p(f"{ex['authors']} ({ex['year']}). {ex['title']}. DOI: {ex['doi']}. Giấy phép: {licence_name(ex['license'])} "
         f"({ex['license']}).")
    arial_everywhere(wb)
    wb.save(out_send / f"{name}.xlsx")
    return {"file": f"{name}.xlsx", "csv": f"{name}.csv", "articles": n,
            "by_stratum": dict(Counter(r["stratum"] for r in att))}


def build_coordinator(out_coord, info, sheet, corpus, run_hint):
    from openpyxl.worksheet.datavalidation import DataValidation
    roles, audit, corp = info["roles"], info["audit"], info["corpus"]
    a1, a2 = ROLE_FILES
    sheet_rel = sheet_rel_path(sheet)
    wb, steps = workbook()
    steps.title = "Quy trình"
    g = Guide(steps, widths=(8, 40, 52, 70))
    g.title("MarineIR – Quy trình điều phối chuyên gia")
    g.p("Mọi lệnh chạy trong cửa sổ Command Prompt tại D:\\INFORMATICA_MarineIR. Lệnh của run.py chạy qua .\\RUN.cmd; "
        "công cụ trong tools\\ chạy bằng cùng Python mà RUN.cmd dùng (.venv\\Scripts\\python.exe nếu có thư mục .venv; "
        "dưới đây viết tắt là python). Ghi ngày gửi/nhận vào sheet Theo dõi.")
    g.p(f"Phiếu vai trò: {roles['total']} mention từ {roles['articles']} bài. Chuyên gia 1 nhận {roles['A']['mentions']} "
        f"mention ({roles['A']['articles']} bài), chuyên gia 2 nhận {roles['B']['mentions']} mention "
        f"({roles['B']['articles']} bài); {roles['overlap_articles']} bài ({roles['overlap_mentions']} mention) do cả hai "
        f"cùng làm để đo độ đồng thuận.", bold=True)
    rows = [
        ("0", "Chuẩn bị máy", "Giải nén code 2.0.14 (hoặc mới hơn) và marineir_outputs.zip vào D:\\INFORMATICA_MarineIR. "
                              "Chép thư mục annotations của gói này vào cùng thư mục (giữ khóa của phiếu A và B).",
         "python -m pip install -r requirements-cpu.txt\n.\\RUN.cmd test"),
        ("1", "Chọn người", "2 người gán nhãn vai trò (A1, A2); 1 người kiểm tra corpus (B), chưa xem tệp D; 2–4 người "
                            "viết truy vấn (C), không tham gia code hay ontology. Nếu cùng một người vừa viết truy vấn "
                            "vừa gán nhãn, cho viết truy vấn TRƯỚC (phiếu A chứa câu từ corpus).", ""),
        ("2", "Gửi tệp", f"{a1} → chuyên gia 1; {a2} → chuyên gia 2 (cùng lúc; dặn không trao đổi về từng câu). "
                         f"{AUDIT_FILE} → người kiểm tra corpus. {QUERY_FILE} → người viết truy vấn (mỗi người một bản, "
                         f"ghi rõ các họ được giao). {corp['file']} chỉ gửi người viết truy vấn SAU khi họ nộp bản nháp, "
                         "và gửi người kiểm tra corpus sau khi xong phiếu B.", ""),
        ("3", "Hỗ trợ trong lúc làm", "Sau buổi làm đầu tiên, xem nhanh 20 dòng đầu của mỗi người gán nhãn để chắc họ hiểu "
                                      "cách điền (không sửa nhãn). Trả lời câu hỏi theo sheet Hỗ trợ chuyên gia. Mọi quy "
                                      "tắc mới gửi cho CẢ HAI người gán nhãn bằng cùng một văn bản và ghi ngày; không bao "
                                      "giờ nói nhãn của một câu cụ thể.", ""),
        ("4", "Nhận phiếu A, đo đồng thuận", "Lưu hai tệp trả về vào annotations\\roles\\ với đúng tên gốc. Kết quả: "
                                             "agreement.json (κ trên nhãn, κ chỉ trên vai trò, κ phủ định, κ theo loại "
                                             "mention) và adjudication.xlsx (các dòng hai người lệch nhau). Mục tiêu "
                                             "κ ≥ 0,70; nếu κ < 0,60, họp hai người về các nhãn lệch nhiều nhất, bổ sung "
                                             "quy tắc rồi làm lại phần chung.",
         f"python tools/role_sheets.py merge --sheet {sheet_rel} --a annotations/roles/{a1} --b annotations/roles/{a2}"),
        ("5", "Hòa giải, tạo nhãn vàng, chấm hệ thống", "Người thứ ba (hoặc hai người cùng ngồi) điền final_label, "
                                                         "final_negated, final_referent trong adjudication.xlsx. Sau đó "
                                                         "tạo role_annotation_gold.csv và chấm luật trích xuất: P/R/F1 "
                                                         "theo nhãn và vai trò trên tập test, độ chính xác liên kết.",
         f"python tools/role_sheets.py finalize --sheet {sheet_rel} --a annotations/roles/{a1} --b annotations/roles/{a2} "
         f"--adjudication annotations/roles/adjudication.xlsx --run {run_hint}\n"
         ".\\RUN.cmd score-roles --sheet annotations/roles/role_annotation_gold.csv"),
        ("6", "DeBERTa trên nhãn vàng (Kaggle)", "Tải role_annotation_gold.csv lên Kaggle thành dataset (vd. "
                                                 "marineir-roles-gold). Trong ô công tắc: RUN_ROLES = True, "
                                                 "ROLE_SHEET_WITH_GOLD = '/kaggle/input/marineir-roles-gold/"
                                                 "role_annotation_gold.csv', các công tắc khác False. So luật với DeBERTa "
                                                 "trên cùng tập test.", ""),
        ("7", "Nhận phiếu B (kiểm tra corpus)", "Lưu tệp trả về vào annotations\\audit\\. Lệnh in bảng hệ thống → "
                                                "chuyên gia, tỷ lệ đồng thuận và từng ca lệch kèm lý do loại; báo các số "
                                                "này trong phần corpus/hạn chế của bài báo. Corpus không bị sửa.",
         f"python tools/audit_sample.py --compare --sheet annotations/audit/{AUDIT_FILE}"),
        ("8", "Nhận truy vấn (C)", "Lưu mọi tệp C trả về vào data\\queries\\incoming\\. Lệnh import gộp, đánh số "
                                   "N01–N40 / F01–F20, kiểm tra mỗi họ đủ hai truy vấn và cùng stratum, in điều kiện hệ "
                                   "thống đọc được, rồi ghi natural.csv, natural_families.csv, natural_authors.csv. Sau "
                                   "đó rút thăm tập (một lần duy nhất) và kiểm tra.",
         "python tools/expert_package.py import-queries --dir data/queries/incoming\npython tools/assign_splits.py\n"
         "python tools/check_queries.py"),
        ("9", "Sửa truy vấn bị gắn cờ", "Gửi truy vấn có cờ NO-CONDITIONS (ngoài nhóm general) hoặc UNKNOWN-TERM lại cho "
                                        "đúng người viết; họ sửa câu chữ trong tệp C của mình (giữ nguyên họ). Lưu đè vào "
                                        "incoming rồi import lại: tập train/dev/test được giữ nguyên. Chốt bằng một commit "
                                        "git có ghi ngày trước khi chạy bất kỳ lệnh xếp hạng nào.",
         "python tools/expert_package.py import-queries --dir data/queries/incoming\npython tools/check_queries.py\n"
         "git add data/queries && git commit -m \"natural queries frozen\""),
        ("10", "Xếp hạng và phiếu chấm", "Trên Kaggle: thêm natural.csv vào dataset code, đặt RUN_PILOT = True. Notebook "
                                        "tạo assessor_1.csv và assessor_2.csv (mù với hệ thống) trong annotations\\. Gửi "
                                        "cho hai người chấm; điểm 2 = đáp ứng mọi điều kiện, 1 = đúng chủ đề nhưng một "
                                        "phần, 0 = không liên quan.", ""),
        ("11", "Đánh giá", "Khi nhận đủ hai phiếu chấm, chạy lại pilot để có evaluation.json; power cho biết với số truy "
                           "vấn hiện có thì phát hiện được chênh lệch M7 − M6 cỡ nào; report sinh bảng cho bản thảo.",
         ".\\RUN.cmd pilot\n.\\RUN.cmd power --evaluation <thư mục đánh giá>\\evaluation.json\n"
         ".\\RUN.cmd report --run <thư mục rank> --evaluation <thư mục đánh giá>\\evaluation.json"),
        ("12", "Lưu trữ và công bố", "Giữ mọi tệp gửi đi và nhận về (không sửa tay). Khi công bố: code, corpus kèm "
                                     "attribution.csv, nhãn vàng, truy vấn và qrels lên Zenodo để có DOI.", ""),
    ]
    g.table(["Bước", "Việc", "Chi tiết", "Lệnh"], rows)
    # tracker
    tr = wb.create_sheet("Theo dõi")
    head = ["Tệp", "Gửi cho", "Ngày gửi", "Hạn", "Ngày nhận", "Còn (ngày)", "Trạng thái", "Ghi chú"]
    items = [a1, a2, AUDIT_FILE, QUERY_FILE + " (người viết 1)", QUERY_FILE + " (người viết 2)", corp["file"],
             "adjudication.xlsx (hòa giải)", "assessor_1.csv (chấm mức liên quan)", "assessor_2.csv (chấm mức liên quan)"]
    xtable(tr, head, [[it, "", None, None, None, None, "chưa gửi", ""] for it in items],
           widths={"Tệp": 42, "Gửi cho": 20, "Ngày gửi": 12, "Hạn": 12, "Ngày nhận": 12, "Còn (ngày)": 10,
                   "Trạng thái": 14, "Ghi chú": 40}, fill_cols=["Gửi cho", "Ngày gửi", "Hạn", "Ngày nhận", "Trạng thái",
                                                               "Ghi chú"])
    for i in range(2, len(items) + 2):
        for col in "CDE":
            tr[f"{col}{i}"].number_format = "dd/mm/yyyy"
        tr[f"F{i}"] = f'=IF(OR(D{i}="",E{i}<>""),"",D{i}-TODAY())'
        tr[f"F{i}"].number_format = "0"
    st = DataValidation(type="list", formula1='"chưa gửi,đã gửi,đang làm,đã nhận,đã xử lý"', allow_blank=True)
    st.add(f"G2:G{len(items) + 1}")
    tr.add_data_validation(st)
    tr.cell(row=len(items) + 3, column=1, value="Điền các cột nền vàng; cột 'Còn (ngày)' tự tính từ Hạn và hôm nay, "
                                                "để trống khi đã nhận.")
    # FAQ
    faq = wb.create_sheet("Hỗ trợ chuyên gia")
    gf = Guide(faq, widths=(14, 62, 70))
    gf.title("Câu hỏi thường gặp và câu trả lời thống nhất")
    gf.p("Trả lời đúng theo bảng này cho mọi chuyên gia. Câu hỏi mới: trả lời theo nguyên tắc của hướng dẫn, thêm vào "
         "bảng và gửi cùng một văn bản cho cả hai người gán nhãn.")
    gf.table(["Phiếu", "Câu hỏi", "Trả lời"], [
        ("A", "Câu có hai sự việc thì chọn nhãn nào?", "Theo động từ chi phối trực tiếp mention. Vẫn phân vân: chọn một "
                                                       "nhãn, ghi lý do vào notes."),
        ("A", "Câu kể phương pháp lấy từ nghiên cứu trước (as described by Smith et al.) nhưng chính nghiên cứu này cũng "
              "làm vậy?", "Gán nhãn bình thường: câu thuật lại việc nghiên cứu này đã làm. Chỉ chọn none khi việc hay kết "
                          "quả thuộc nghiên cứu khác."),
        ("A", "Câu trong Abstract hoặc Introduction tóm tắt chính nghiên cứu này (Here we measured…)?",
         "Gán nhãn bình thường."),
        ("A", "Từ chung (fish) mà đoạn có hai loài?", "Gán nhãn theo vai trò; gold_referent = multiple."),
        ("A", "Mention là tên tổ chức, dự án, cơ sở dữ liệu (FAO database, Norwegian Directorate…)?", "none."),
        ("A", "tank trong tank effect, pond trong pond-level variance (thuật ngữ thống kê)?", "none."),
        ("A", "Câu là dòng của bảng hoặc chứa công thức, không đọc được?", "none, ghi unreadable vào notes."),
        ("A", "Có được xem toàn văn bài không?", "Có: bấm mã PMC ở cột doc. Không dùng thông tin ngoài bài."),
        ("B", "Bài có nhắc bệnh nhưng trọng tâm là sản xuất?", "q3 theo mục tiêu chính của nghiên cứu → no."),
        ("B", "Methods chỉ có trong Supplementary?", "q4 = no."),
        ("B", "Bài về cá hồi nước ngọt (trout) có thuộc chủ đề salmon không?", "Có, nếu là salmonid nuôi; q2 = yes."),
        ("C", "Viết truy vấn tiếng Việt được không?", "Không: tiếng Anh, vì corpus là bài tiếng Anh."),
        ("C", "Muốn dùng tên loài hay vùng không có trong sheet Từ vựng?", "Ghi vào ghi_chu; người điều phối quyết định "
                                                                         "bổ sung ontology (đối chiếu WoRMS hoặc Marine "
                                                                         "Regions) trước mọi lần xếp hạng."),
        ("C", "Có được xem kết quả tìm kiếm để chỉnh truy vấn?", "Không. Chỉ được xem danh sách tiêu đề (tệp D) sau khi "
                                                                 "nộp bản nháp, để bỏ nhu cầu corpus không có."),
        ("C", "Một họ phải có đúng hai truy vấn?", "Đúng: cùng một nhu cầu ở hai mức cụ thể khác nhau, cùng stratum."),
    ])
    # files
    fs = wb.create_sheet("Tệp")
    xtable(fs, ["Tệp", "Gửi cho / giữ ở đâu", "Khi nhận về lưu vào"], [
        (a1, f"Chuyên gia gán nhãn 1 ({roles['A']['mentions']} mention)", f"annotations\\roles\\{a1}"),
        (a2, f"Chuyên gia gán nhãn 2 ({roles['B']['mentions']} mention)", f"annotations\\roles\\{a2}"),
        (AUDIT_FILE, f"Người kiểm tra corpus ({audit['items'] if audit else 0} bài)", f"annotations\\audit\\{AUDIT_FILE}"),
        (QUERY_FILE, "Người viết truy vấn (mỗi người một bản)", "data\\queries\\incoming\\ (đổi tên theo người viết)"),
        (corp["file"], f"Người viết truy vấn sau bản nháp; tra cứu ({corp['articles']} bài)", "Không cần nhận về"),
        (corp["csv"], "Bản CSV của bảng ghi nguồn (máy đọc)", "Không cần nhận về"),
        ("annotations\\roles\\assignment.json", "Người điều phối giữ: bài nào giao cho ai", "Đã có sẵn"),
        ("annotations\\audit\\eligibility_key.csv", "Người điều phối giữ, KHÔNG gửi: khóa phiếu B", "Đã có sẵn"),
    ], widths={"Tệp": 44, "Gửi cho / giữ ở đâu": 50, "Khi nhận về lưu vào": 50}, autofilter=False)
    arial_everywhere(wb)
    wb.save(out_coord / COORD_FILE)


def build_part_c_coordinator(out_coord, info):
    from openpyxl.worksheet.datavalidation import DataValidation
    wb, guide = workbook()
    guide.title = "Quy trình"
    g = Guide(guide, widths=(18, 30, 60, 40, 60, 18))
    g.title("MarineIR – Phần C: truy vấn tự nhiên và chấm mức liên quan (người điều phối)")
    g.p("Mục tiêu: đo lợi ích xếp hạng của phương pháp (M7 so với M6 và các so sánh phụ) trên nhu cầu tìm tài liệu thật "
        "của chuyên gia. Truy vấn phải được viết trước khi xem bất kỳ kết quả nào; người chấm không biết bài đến từ hệ "
        "thống nào. Các bước có ghi 'Claude làm được' có thể giao cho Claude trong cuộc trò chuyện này.", bold=True)
    g.h("Thiết kế")
    g.table(["Mục", "Giá trị", "", "", "", ""], [(a, b, "", "", "", "") for a, b in T.PARTC_DESIGN])
    g.h("Các bước")
    g.table(["Bước", "Ai", "Làm gì", "Tệp", "Lệnh / thao tác", "Thời gian"], list(T.PARTC_STEPS))
    g.h("Lưu ý")
    g.bullets([
        "Không gửi tệp C3 (chấm chính) trước khi bộ truy vấn đã khóa và đã chạy xếp hạng; không sửa truy vấn sau khi rút thăm.",
        "Hai chuyên gia không trao đổi điểm trước khi cả hai gửi tệp C3; chỉ hỏi người điều phối về quy tắc.",
        "Nếu chuyên gia hỏi một trường hợp khó, trả lời cho CẢ HAI bằng cùng một câu và ghi vào sheet Câu hỏi.",
        "Khi nhận tệp về: lưu nguyên tệp (không mở và sửa), đặt trong data/queries/incoming (C1) hoặc annotations/judging (C2, C3).",
        "Vòng luyện tập dùng truy vấn kỹ thuật P03 và P05, không bao giờ dùng để đánh giá; kết quả chỉ để hiệu chỉnh.",
    ])
    tr = wb.create_sheet("Theo dõi")
    rows = [[f, who, "", "", ""] for f, who in (
        ("C1_VietTruyVan_ChuyenGia1.xlsx", "Chuyên gia 1"), ("C1_VietTruyVan_ChuyenGia2.xlsx", "Chuyên gia 2"),
        ("C2_LuyenTap_ChamDiem_ChuyenGia1.xlsx", "Chuyên gia 1"), ("C2_LuyenTap_ChamDiem_ChuyenGia2.xlsx", "Chuyên gia 2"),
        ("Họp hiệu chỉnh", "Cả hai"), ("C3_ChamDiem_ChuyenGia1.xlsx", "Chuyên gia 1"),
        ("C3_ChamDiem_ChuyenGia2.xlsx", "Chuyên gia 2"), ("C4_HoaGiai.xlsx", "Cả hai"))]
    xtable(tr, ["Tệp / việc", "Ai", "Ngày gửi", "Ngày nhận", "Ghi chú"], rows,
           widths={"Tệp / việc": 40, "Ai": 16, "Ngày gửi": 14, "Ngày nhận": 14, "Ghi chú": 50},
           fill_cols=["Ngày gửi", "Ngày nhận", "Ghi chú"])
    qa = wb.create_sheet("Câu hỏi")
    xtable(qa, ["Ngày", "Ai hỏi", "Câu hỏi", "Trả lời (gửi cả hai)"], [["", "", "", ""] for _ in range(15)],
           widths={"Ngày": 12, "Ai hỏi": 16, "Câu hỏi": 60, "Trả lời (gửi cả hai)": 70},
           fill_cols=["Ngày", "Ai hỏi", "Câu hỏi", "Trả lời (gửi cả hai)"], heights=False)
    lt = wb.create_sheet("Thư mời")
    gl = Guide(lt, widths=(110,))
    gl.title("Thư mẫu gửi chuyên gia (sửa ngày hạn trước khi gửi)")
    for para in T.PARTC_LETTER.split("\n\n"):
        gl.p(para)
    fm = wb.create_sheet("Tệp")
    xtable(fm, ["Tệp", "Gửi cho", "Khi nhận về lưu vào"], [
        ["1_Gui_ChuyenGia1/C1_VietTruyVan_ChuyenGia1.xlsx", "Chuyên gia 1", "data/queries/incoming/"],
        ["1_Gui_ChuyenGia2/C1_VietTruyVan_ChuyenGia2.xlsx", "Chuyên gia 2", "data/queries/incoming/"],
        ["1_Gui_ChuyenGia{1,2}/C2_LuyenTap_ChamDiem_ChuyenGia{1,2}.xlsx", "Mỗi người một tệp", "annotations/practice/"],
        [f"1_Gui_ChuyenGia{{1,2}}/{info['file']}", "Cả hai (mở sau khi viết xong truy vấn)", "Không cần gửi lại"],
        ["C3_ChamDiem_ChuyenGia{1,2}.xlsx (tạo ở bước C5)", "Mỗi người một tệp", "annotations/judging/"],
        ["C4_HoaGiai.xlsx (tạo ở bước C7)", "Cả hai, làm chung", "annotations/judging/"],
    ], widths={"Tệp": 60, "Gửi cho": 34, "Khi nhận về lưu vào": 34}, autofilter=False)
    arial_everywhere(wb)
    wb.save(out_coord / "HuongDan_DieuPhoi_PhanC.xlsx")


def cmd_part_c(args):
    import judging
    corpus = Path(args.corpus) if args.corpus else default_corpus()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    coord = out / "2_Dieu_phoi"
    coord.mkdir(parents=True)
    owners = ("Chuyên gia 1 (nuôi trồng thủy sản)", "Chuyên gia 2 (khai thác thủy sản)")
    info = None
    for k, (fname, fams, strata) in enumerate(PART_C_QUERY_FILES, 1):
        send = out / f"1_Gui_ChuyenGia{k}"
        send.mkdir(parents=True)
        build_queries(send, fname, fams, strata, owners[k - 1])
        info = build_corpus(corpus, send)
        (send / info["csv"]).unlink()                       # the xlsx is enough for the experts
    run = Path(args.run)
    tmp = out / "_practice"
    judging.cmd_practice(argparse.Namespace(run=str(run), qids=args.practice, depth=5, background=1, corpus=None,
                                            out=str(tmp)))
    for k in (1, 2):
        shutil.move(str(tmp / f"C2_LuyenTap_ChamDiem_ChuyenGia{k}.xlsx"), out / f"1_Gui_ChuyenGia{k}")
    shutil.rmtree(tmp)
    build_part_c_coordinator(coord, info)
    readme = ["GOI PHAN C MarineIR (truy van tu nhien va cham muc lien quan)", "",
              "Mo truoc: 2_Dieu_phoi/HuongDan_DieuPhoi_PhanC.xlsx (quy trinh, thiet ke, theo doi, thu moi).", "",
              "1_Gui_ChuyenGia1/  gui chuyen gia 1 (nuoi trong): C1 viet 20 truy van (H01-H10), C2 cham luyen tap, D corpus",
              "1_Gui_ChuyenGia2/  gui chuyen gia 2 (khai thac): C1 viet 20 truy van (H11-H20), C2 cham luyen tap, D corpus",
              "", "Tep cham chinh C3 va tep hoa giai C4 duoc tao sau, khi da co truy van va ket qua xep hang."]
    (out / "README.txt").write_text("\n".join(readme), encoding="utf-8")
    print("Part C package:", out)


def sheet_rel_path(sheet):
    p = Path(sheet)
    parts = p.parts
    if "results" in parts:
        return "/".join(parts[parts.index("results"):])
    return p.as_posix()


def cmd_build(args):
    sheet = Path(args.sheet) if args.sheet else newest("results/*_role_sheet_*/role_annotation.csv")
    corpus = Path(args.corpus) if args.corpus else default_corpus()
    if not sheet or not Path(sheet).exists():
        sys.exit("Role sheet not found: pass --sheet results/<run>_role_sheet_<id>/role_annotation.csv")
    if not corpus or not (corpus / "attribution.csv").exists():
        sys.exit("Corpus not found: pass --corpus data/corpora/<corpus>")
    out = Path(args.out)
    send, coord = out / "1_Gui_chuyen_gia", out / "2_Dieu_phoi"
    for d in (send, coord):
        d.mkdir(parents=True, exist_ok=True)
    keys = [out / "annotations"] + ([] if args.no_project_keys else [ROOT / "annotations"])
    info = {"roles": build_roles(sheet, send, keys, args.overlap),
            "audit": build_audit(corpus, send, keys, args.seed),
            "corpus": build_corpus(corpus, send)}
    build_queries(send)
    run_hint = args.run or "results/<thư mục rank có events.jsonl, vd. 20261217T050116Z_rank_torch_b5cc8858>"
    build_coordinator(coord, info, sheet, corpus, run_hint)
    (out / "build.json").write_text(json.dumps({"sheet": str(sheet), "corpus": str(corpus), **info}, indent=1,
                                               ensure_ascii=False), encoding="utf-8")
    r = info["roles"]
    readme = [
        "GOI CHUYEN GIA MarineIR",
        "",
        "Mo truoc: 2_Dieu_phoi/MarineIR_DieuPhoi.xlsx (quy trinh tung buoc, theo doi, cau tra loi cho chuyen gia).",
        "",
        "1_Gui_chuyen_gia/  cac tep gui di:",
        f"  {ROLE_FILES[0]}  -> chuyen gia gan nhan 1 ({r['A']['mentions']} mention, {r['A']['articles']} bai)",
        f"  {ROLE_FILES[1]}  -> chuyen gia gan nhan 2 ({r['B']['mentions']} mention, {r['B']['articles']} bai)",
        f"     ({r['overlap_articles']} bai, {r['overlap_mentions']} mention do ca hai cung lam de do do dong thuan)",
        f"  {AUDIT_FILE}  -> nguoi kiem tra corpus (lam mu)",
        f"  {QUERY_FILE}  -> nguoi viet truy van (moi nguoi mot ban)",
        f"  {info['corpus']['file']} va .csv  -> corpus {info['corpus']['articles']} bai + bang ghi nguon tac gia "
        "(gui nguoi viet truy van SAU khi ho nop ban nhap)",
        "",
        "annotations/  khoa cua nguoi dieu phoi (KHONG gui): chep ca thu muc nay vao D:\\INFORMATICA_MarineIR",
        "",
        "Tao lai dung goi nay: python tools/expert_package.py build (seed co dinh).",
    ]
    (out / "README.txt").write_text("\r\n".join(readme) + "\r\n", encoding="utf-8")
    print(json.dumps(info, indent=1, ensure_ascii=False))
    print(f"Package: {out}")


# --------------------------------------------------------------------------------------------- import queries
def read_query_book(path):
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True, data_only=True)["Queries"]
    it = ws.iter_rows(values_only=True)
    head = [str(h).strip() if h is not None else "" for h in next(it)]
    out = []
    for vals in it:
        r = {h: ("" if v is None else str(v).strip()) for h, v in zip(head, vals)}
        if r.get("query"):
            out.append(r)
    return out


def cmd_import(args):
    files = [Path(x) for x in (args.xlsx or [])]
    if args.dir:
        files += sorted(p for p in Path(args.dir).glob("*.xlsx") if not p.name.startswith("~$"))
    if not files:
        sys.exit("No query workbooks: pass --dir <folder> or --xlsx <file> ...")
    fams, errors, warnings = OrderedDict(), [], []
    for f in files:
        for r in read_query_book(f):
            key = (f.name, r.get("ma_ho", ""))
            fams.setdefault(key, []).append(r)
    rows, families, authors = [], [], []
    qn = 0
    for fn, ((fname, local), qs) in enumerate(fams.items(), 1):
        fam = f"F{fn:02d}"
        strata = {q.get("stratum", "").lower() for q in qs}
        if len(qs) != 2:
            warnings.append(f"{fname} {local}: {len(qs)} queries (a family should have exactly 2)")
        if len(strata) != 1 or not strata <= set(STRATA):
            errors.append(f"{fname} {local}: stratum must be one of {STRATA} and the same for both queries, got {sorted(strata)}")
        if len({q['query'].lower() for q in qs}) < len(qs):
            errors.append(f"{fname} {local}: the two queries are identical")
        families.append({"family": fam, "stratum": next(iter(strata), "")})
        for q in sorted(qs, key=lambda q: q.get("thu_tu", "")):
            qn += 1
            if re.search(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", q["query"].lower()):
                warnings.append(f"{fname} {local}: query looks Vietnamese; queries must be in English")
            rows.append({"qid": f"N{qn:02d}", "family": fam, "split": "", "kind": "natural", "query": q["query"],
                         "constraints_json": ""})
            authors.append({"qid": f"N{qn:02d}", "family": fam, "author": q.get("nguoi_viet", ""), "source_file": fname,
                            "local_family": local, "note": q.get("ghi_chu", ""), "relevance": q.get("mo_ta_lien_quan", "")})
            if not q.get("mo_ta_lien_quan"):
                warnings.append(f"{fname} {local}/{q.get('thu_tu', '')}: no mo_ta_lien_quan (assessors need it)")
    if errors:
        sys.exit("Fix these before importing:\n  " + "\n  ".join(errors))
    qdir = Path(args.queries).parent
    qdir.mkdir(parents=True, exist_ok=True)
    old = rd(args.queries) if Path(args.queries).exists() else []
    if any(r.get("split") for r in old):
        same = [(r["qid"], r["family"]) for r in old] == [(r["qid"], r["family"]) for r in rows]
        if not same and not args.force:
            sys.exit("natural.csv already has splits and the families/queries changed in number or order. Re-import only "
                     "reworded queries (same families, same order), or use --force before any ranking was run.")
        if same:
            split = {r["qid"]: r["split"] for r in old}
            for r in rows:
                r["split"] = split[r["qid"]]
    with open(args.queries, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ["qid", "family", "split", "kind", "query", "constraints_json"])
        w.writeheader()
        w.writerows(rows)
    for name, data, cols in (("natural_families.csv", families, ["family", "stratum"]),
                             ("natural_authors.csv", authors, ["qid", "family", "author", "source_file", "local_family", "note", "relevance"])):
        with open(qdir / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(data)
    from semantics import Ontology
    onto = Ontology()
    strat = {x["family"]: x["stratum"] for x in families}
    print(f"{len(rows)} queries in {len(families)} families from {len(files)} file(s) -> {args.queries}")
    flagged = 0
    for r in rows:
        c = onto.parse_query(r["query"])
        flag = ""
        if not c and strat[r["family"]] != "general":
            flag, flagged = "  <- NO-CONDITIONS: rephrase (see the guide's common mistakes)", flagged + 1
        print(f"  {r['qid']} {r['family']} [{strat[r['family']]}] {r['query']}\n      {c or '{}'}{flag}")
    for wmsg in warnings:
        print("WARNING:", wmsg)
    print(f"Count by stratum: {dict(Counter(strat.values()))}; flagged: {flagged}")
    if not any(r["split"] for r in rows):
        print("Next: python tools/assign_splits.py  (once), then python tools/check_queries.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sheet")
    b.add_argument("--corpus", type=Path)
    b.add_argument("--run", help="rank run with events.jsonl, shown in the coordinator commands")
    b.add_argument("--out", default=str(ROOT / "expert_package"))
    b.add_argument("--overlap", type=int, default=15)
    b.add_argument("--seed", type=int, default=2026)
    b.add_argument("--no-project-keys", action="store_true", help="write the keys only inside the package")
    c = sub.add_parser("part-c", help="Part C package: query writing (one file per expert), practice judging, coordinator")
    c.add_argument("--run", default=str(ROOT / "results" / "20261217T050116Z_rank_torch_b5cc8858"),
                   help="rank run with the engineering probes (practice round)")
    c.add_argument("--practice", nargs="+", default=["P03", "P05"])
    c.add_argument("--corpus", type=Path)
    c.add_argument("--out", default=str(ROOT / "expert_package_partC"))
    i = sub.add_parser("import-queries")
    i.add_argument("--dir")
    i.add_argument("--xlsx", nargs="*")
    i.add_argument("--queries", default=str(ROOT / "data" / "queries" / "natural.csv"))
    i.add_argument("--force", action="store_true")
    args = ap.parse_args()
    {"build": cmd_build, "import-queries": cmd_import, "part-c": cmd_part_c}[args.cmd](args)


if __name__ == "__main__":
    main()
