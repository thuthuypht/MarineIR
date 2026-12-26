"""Coordinator package for the main relevance judging round (Part C3): guide, calibration-meeting agenda, letter.

  python tools/c3_package.py --pool annotations/<run>_k10_bg3 --out <dir> [--workbooks <dir with C3_ChamDiem_*.xlsx>]

Writes <dir>/2_Dieu_phoi/C3_HuongDan_DieuPhoi.xlsx (process, calibration agenda with the decisions still to take,
letter to the experts, tracking and question log) and README.txt; with --workbooks also copies the two blinded
workbooks to <dir>/1_Gui_ChuyenGia1/ and <dir>/1_Gui_ChuyenGia2/ and zips everything as <dir>.zip.
"""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import table  # noqa: E402
from xlsx_util import Guide, arial_everywhere, table as xtable  # noqa: E402

PRACTICE = [  # practice pairs on which the assessors differed (P03, whiteleg shrimp in ponds), from C2_SoSanh_LuyenTap
    ("PMC12303657", "2 / 1", "no / unknown", "Giai (lưới) nuôi tôm cố định trong ao bê tông nhỏ; CG2 chưa rõ là ao nuôi hay bể thử nghiệm."),
    ("PMC8498051", "2 / 1", "no / no", "12 'hồ' thí nghiệm 30 m³; CG2 cho là chưa đủ căn cứ xếp vào ao nuôi thương phẩm."),
    ("PMC8985884", "1 / 1", "unknown / yes", "Tóm tắt viết 'pond' nhưng Methods mô tả bể bạt tròn đường kính 2 m – cả hai thấy là bể."),
]
DECISIONS = [  # question, options, suggestion
    ("1. Hệ thống nuôi xác định theo đâu?", "Theo mô tả vật lý trong Methods / theo từ tác giả dùng",
     "Đã thống nhất qua luyện tập: theo mô tả vật lý (bể bạt 2 m gọi là 'pond' vẫn là bể)."),
    ("2. Giai, lồng lưới hay hapa đặt trong ao có tính là 'nuôi trong ao' không?", "Có / Không / Mức 1",
     "Cần quyết định (CG1 chấm 2, CG2 chấm 1 ở PMC12303657)."),
    ("3. 'Hồ' hoặc 'ao' thí nghiệm nhỏ (vd. 30 m³) có tính là ao nuôi thương phẩm không?", "Ao / Bể thí nghiệm / Tùy mô tả",
     "Cần quyết định (CG1 chấm 2, CG2 chấm 1 ở PMC8498051). Mô tả liên quan của N01–N02 nói 'nuôi thương phẩm ở ao'."),
    ("4. Mô tả không đủ để biết hệ thống nuôi thì chấm thế nào?", "Mức 1 và mau_thuan = unknown / Mức 0",
     "Gợi ý: mức 1 và mau_thuan = unknown (đúng thang điểm hiện có)."),
    ("5. Áp dụng cùng quy tắc cho các hệ thống khác?", "biofloc (N05–N06), bể (N13–N14), lồng biển (N15–N16), RAS (N19–N20)",
     "Gợi ý: có – luôn theo mô tả trong Methods."),
]
LETTER = """Kính gửi anh/chị,

Cảm ơn anh/chị đã viết truy vấn (C1) và chấm vòng luyện tập (C2). Kết quả luyện tập rất tốt: hai người chấm trùng điểm ở 94,6% số cặp (weighted kappa 0,93). Các chỗ khác nhau đều xoay quanh việc thế nào là "ao", và chúng ta đã thống nhất quy tắc trong buổi họp hiệu chỉnh.

Đính kèm là tệp chấm chính C3_ChamDiem_ChuyenGia<số>.xlsx của anh/chị, gồm {pairs} cặp truy vấn–bài của 40 truy vấn (khoảng {mean} bài mỗi truy vấn). Cách chấm giống vòng luyện tập: đọc sheet Hướng dẫn, chấm cột diem (0, 1, 2) và cột mau_thuan (yes, no, unknown) ở sheet ChamDiem. Truy vấn được ghi bằng mã T01–T40 theo thứ tự riêng của mỗi người; mô tả liên quan của từng truy vấn nằm ở dòng tiêu đề màu xanh và ở sheet Truy vấn.

Xin anh/chị chấm độc lập, không trao đổi điểm với người còn lại trước khi cả hai gửi tệp, và không dùng công cụ AI để chấm. Anh/chị có thể chấm làm nhiều buổi và gửi lại tệp giữa chừng nếu muốn; tiến độ hiện ở đầu sheet Hướng dẫn. Thời gian dự kiến khoảng 15–20 giờ; xin gửi lại trước ngày ...... (điền hạn, khoảng 2–3 tuần).

Nếu gặp trường hợp khó, xin hỏi tôi; tôi sẽ trả lời cả hai người bằng cùng một câu.

Trân trọng,"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workbooks", type=Path)
    a = ap.parse_args()
    pj = json.loads((a.pool / "pool.json").read_text())
    per = Counter(r["qid"] for r in table(a.pool / "pool_ids.tsv"))
    pairs, mean = pj["n_pairs"], round(pj["n_pairs"] / len(per))
    out = a.out
    (out / "2_Dieu_phoi").mkdir(parents=True, exist_ok=True)
    from openpyxl import Workbook
    wb = Workbook()
    g = Guide(wb.active, widths=(16, 34, 62, 40, 34))
    wb.active.title = "Quy trình"
    g.title("MarineIR – Phần C3: chấm mức liên quan (người điều phối)")
    g.p(f"Bộ 40 truy vấn đã khóa trước khi chạy xếp hạng. Pool một vòng: {pairs} cặp truy vấn–bài cho mỗi chuyên gia "
        f"({min(per.values())}–{max(per.values())} bài mỗi truy vấn, trung bình {mean}), gồm 10 bài đầu của mọi hệ thống "
        f"và mọi thiết lập tham số cộng 3 bài ngẫu nhiên. Hai chuyên gia chấm cùng các cặp, thứ tự xáo trộn riêng, không "
        f"biết bài đến từ hệ thống nào. Chấm theo đợt (train/dev trước, test sau) chỉ bớt khoảng 2% số cặp nên không dùng.",
        bold=True)
    g.h("Các bước")
    g.table(["Bước", "Ai", "Làm gì", "Tệp", "Thời gian"], [
        ("C3.0", "Điều phối + 2 chuyên gia", "Họp hiệu chỉnh 30–45 phút theo sheet 'Họp hiệu chỉnh'; ghi quyết định vào "
         "cột 'Quyết định' và gửi lại cho cả hai cùng một văn bản.", "2_Dieu_phoi/C3_HuongDan_DieuPhoi.xlsx", "45 phút"),
        ("C3.1", "Điều phối", "Gửi mỗi chuyên gia ĐÚNG tệp của mình kèm thư ở sheet 'Thư gửi'.",
         "1_Gui_ChuyenGia1/C3_ChamDiem_ChuyenGia1.xlsx; 1_Gui_ChuyenGia2/C3_ChamDiem_ChuyenGia2.xlsx", "10 phút"),
        ("C3.2", "Mỗi chuyên gia", "Chấm độc lập cột diem và mau_thuan; có thể gửi lại giữa chừng.", "tệp C3 của mình",
         "15–20 giờ, 2–3 tuần"),
        ("C3.3", "Điều phối → Claude", "Nhận hai tệp, lưu nguyên tệp, gửi cho Claude: nhập điểm, tính kappa, tạo tệp hòa "
         "giải C4 cho các cặp lệch.", "C4_HoaGiai.xlsx", "Claude làm"),
        ("C3.4", "2 chuyên gia", "Họp hòa giải các cặp lệch, điền final_grade, final_violation, ly_do.", "C4_HoaGiai.xlsx",
         "1–2 giờ"),
        ("C3.5", "Claude", "Nhập hòa giải, chạy đánh giá (nDCG@10, M7–M6, tập eligible, so sánh khám phá), cập nhật bản thảo.",
         "results/…_evaluation_…", "Claude làm"),
    ])
    g.h("Lưu ý")
    g.bullets([
        "Không sửa, sắp xếp hay xóa dòng trong tệp C3; chỉ điền các cột tô vàng.",
        "Trả lời câu hỏi của một chuyên gia cho CẢ HAI bằng cùng một câu và ghi vào sheet 'Câu hỏi'.",
        "Tệp C3 chứa mã bài (PMC) ở cột ẩn để nhập lại; không gửi thêm thông tin về hệ thống hay kết quả.",
        "Nếu một chuyên gia không thể chấm hết: chấm trọn từng truy vấn một (đừng chấm rải rác), để có thể đánh giá trên "
        "các truy vấn đã đủ.",
    ])
    m = wb.create_sheet("Họp hiệu chỉnh")
    gm = Guide(m, widths=(52, 40, 60, 40))
    gm.title("Họp hiệu chỉnh trước vòng chấm chính (30–45 phút)")
    gm.p("Vòng luyện tập: 37 cặp, trùng điểm 94,6%, weighted kappa 0,93, trùng cờ mâu thuẫn 94,6%. Ba cặp khác nhau, cùng "
         "một truy vấn (tôm thẻ chân trắng nuôi trong ao):")
    gm.table(["Bài", "Điểm CG1 / CG2", "Mâu thuẫn CG1 / CG2", "Ghi chú"], [(a_, b_, c_, d_) for a_, b_, c_, d_ in PRACTICE])
    gm.h("Cần thống nhất (điền cột Quyết định, rồi gửi cho cả hai)")
    gm.table(["Câu hỏi", "Phương án", "Gợi ý / căn cứ", "Quyết định"], [(q, o, s, "") for q, o, s in DECISIONS],
             fill_cols=["Quyết định"])
    gm.h("Nhắc lại các quy tắc khác (đã có trong sheet Hướng dẫn của tệp C3)")
    gm.bullets([
        "Chỉ tính dữ liệu của chính nghiên cứu; nhắc trong tổng quan hay bàn luận không đạt mức 2.",
        "Truy vấn hỏi nhóm rộng (penaeid shrimp, salmonids…) thì một loài trong nhóm vẫn đủ; hỏi một loài cụ thể thì loài "
        "khác cùng nhóm không đủ.",
        "Bài tổng quan, mô hình không có dữ liệu thực hay chỉ dự báo: tối đa mức 1, trừ khi mô tả liên quan cho phép.",
        "Mức 2 không đi cùng mau_thuan = yes.",
    ])
    lt = wb.create_sheet("Thư gửi")
    gl = Guide(lt, widths=(110,))
    gl.title("Thư mẫu gửi kèm tệp C3 (điền hạn trước khi gửi)")
    for para in LETTER.format(pairs=pairs, mean=mean).split("\n\n"):
        gl.p(para)
    tr = wb.create_sheet("Theo dõi")
    xtable(tr, ["Việc / tệp", "Ai", "Ngày gửi", "Ngày nhận", "Ghi chú"], [
        ["Họp hiệu chỉnh", "Cả hai", "", "", ""], ["C3_ChamDiem_ChuyenGia1.xlsx", "Chuyên gia 1", "", "", ""],
        ["C3_ChamDiem_ChuyenGia2.xlsx", "Chuyên gia 2", "", "", ""], ["C4_HoaGiai.xlsx", "Cả hai", "", "", ""]],
        widths={"Việc / tệp": 40, "Ai": 16, "Ngày gửi": 14, "Ngày nhận": 14, "Ghi chú": 50},
        fill_cols=["Ngày gửi", "Ngày nhận", "Ghi chú"])
    qa = wb.create_sheet("Câu hỏi")
    xtable(qa, ["Ngày", "Ai hỏi", "Câu hỏi", "Trả lời (gửi cả hai)"], [["", "", "", ""] for _ in range(15)],
           widths={"Ngày": 12, "Ai hỏi": 16, "Câu hỏi": 60, "Trả lời (gửi cả hai)": 70},
           fill_cols=["Ngày", "Ai hỏi", "Câu hỏi", "Trả lời (gửi cả hai)"], heights=False)
    arial_everywhere(wb)
    wb.save(out / "2_Dieu_phoi" / "C3_HuongDan_DieuPhoi.xlsx")
    (out / "README.txt").write_text(
        "MarineIR – Phần C3 (chấm mức liên quan)\n\n"
        "1_Gui_ChuyenGia1/ và 1_Gui_ChuyenGia2/: mỗi chuyên gia chỉ nhận thư mục của mình.\n"
        "2_Dieu_phoi/C3_HuongDan_DieuPhoi.xlsx: quy trình, chương trình họp hiệu chỉnh, thư mẫu, theo dõi, câu hỏi.\n"
        f"Pool: {a.pool.name} ({pairs} cặp, 40 truy vấn).\n"
        "Khi nhận tệp về: gửi nguyên hai tệp cho Claude để nhập điểm và tạo tệp hòa giải C4.\n", encoding="utf-8")
    if a.workbooks:
        for k in (1, 2):
            d = out / f"1_Gui_ChuyenGia{k}"
            d.mkdir(exist_ok=True)
            shutil.copyfile(a.workbooks / f"C3_ChamDiem_ChuyenGia{k}.xlsx", d / f"C3_ChamDiem_ChuyenGia{k}.xlsx")
        shutil.make_archive(str(out), "zip", out.parent, out.name)
        print(f"Package: {out}.zip")
    print(f"Coordinator guide: {out / '2_Dieu_phoi' / 'C3_HuongDan_DieuPhoi.xlsx'} ({pairs} pairs)")


if __name__ == "__main__":
    main()
