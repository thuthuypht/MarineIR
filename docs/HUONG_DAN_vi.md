# MarineIR v2 – Hướng dẫn chạy trên Windows, Claude desktop và Kaggle

Thư mục làm việc cố định: **D:\INFORMATICA_MarineIR**. Mã nguồn có lịch sử Git (`git log` xem các phiên bản v1 → v2).
Kết quả CPU đã chạy sẵn: xem `KET_QUA_CHAY_THU.md`.

## 1. Cập nhật từ v1 lên v2 (một lần)

1. Đổi tên thư mục cũ thành `D:\INFORMATICA_MarineIR_v1` (giữ nguyên để đối chiếu).
2. Giải nén `marineir-v2-code.zip` vào `D:\` → được `D:\INFORMATICA_MarineIR`.
3. Chép lại từ thư mục v1 sang v2 các thư mục thuộc về máy: `cache\` (mô hình ONNX đã tải, ~160 MB), `annotations\`,
   và các lần chạy trong `results\` mà v2 chưa có. Không chép đè `src\`, `config\`, `tests\`.
4. Kiểm tra: `.\RUN.cmd test` (26 test đạt) và `.\RUN.cmd smoke` (6 ca logic đạt).

## 2. Lệnh chính (PowerShell tại D:\INFORMATICA_MarineIR)

| Lệnh | Việc làm |
|---|---|
| `.\RUN.cmd test` / `.\RUN.cmd smoke` | 26 unit test; sáu ca logic của bản thảo |
| `.\RUN.cmd ontology-check` | Kiểm tra chu trình, nút cha không tồn tại, trùng tên, nguồn và ngày của cạnh |
| `.\RUN.cmd starter` | 32 bài, 8 truy vấn kỹ thuật, M1–M8 bằng ONNX/CPU (lần đầu tải mô hình) |
| `.\RUN.cmd starter --backend lexical` | Như trên nhưng không cần mô hình (BM25, chỉ để kiểm tra mã) |
| `.\RUN.cmd rank --queries examples\engineering.tsv --base-from results\20261206T064850Z_rank_neural_e5938462` | Giữ nguyên điểm văn bản v1, chỉ thay bộ trích xuất/ontology: phép so sánh công bằng |
| `.\RUN.cmd compare --old <run cũ> --new <run mới>` | Bảng trước/sau theo truy vấn: bài tăng/giảm hạng, câu nguồn, lý do |
| `.\RUN.cmd collect --target 1000` | Thu 1.000 bài PMC Open Access (cần Internet; nên chạy trên Kaggle). Europe PMC trước; nếu dịch vụ tìm kiếm của Europe PMC lỗi 5xx kéo dài thì tự chuyển sang NCBI E-utilities. Mọi bài, từ nguồn nào, đều phải chứa thuật ngữ của nhóm trong tiêu đề/tóm tắt và xuất bản 2020–2025; nguồn thực dùng ghi ở `collection.json` (`source_used`) |
| `.\RUN.cmd pilot` | Truy vấn tự nhiên → phiếu chấm mù → đánh giá khi đủ nhãn |
| `.\RUN.cmd annotate-roles --run <run>` | Phiếu gán nhãn vai trò (tách train/dev/test theo bài báo) |
| `.\RUN.cmd score-roles --sheet <csv>` | P/R/F1 theo vai trò của luật (và mô hình học, nếu có) trên bài giữ riêng |
| `.\RUN.cmd audit --run <run> --n 30 [--evaluation <eval>]` | Phiếu kiểm chứng lời giải thích; tính lại phần thưởng theo λ, μ cuối |
| `.\RUN.cmd power --evaluation <eval> --delta 0.05` | Ước lượng số họ truy vấn cần thu (chỉ dùng train/dev) |
| `.\RUN.cmd report --run <run> [--compare <c>] [--evaluation <e>]` | Sinh `tables.tex` (macro LaTeX) cho bản thảo |
| `.\RUN.cmd status` | Liệt kê các lần chạy |

### Tám hệ thống

| Hệ | Cách tính | So sánh |
|---|---|---|
| M1 | BM25 toàn văn (toàn kho) | đối chứng từ khóa |
| M2 | BGE tiêu đề + tóm tắt (toàn kho) | đối chứng ngữ nghĩa |
| M3 (=A) | RRF(BM25, BGE) top 100 + MiniLM trên 3 đoạn | mốc văn bản mạnh; M3–M8 dùng chung ứng viên |
| M4 | M3 nhưng chọn đoạn theo thực thể và tiêu đề mục (triển khai tham chiếu theo Shen và cs., 2026) | hiệu quả chọn đoạn |
| M5 (=B) | M3 + λ·(đủ giá trị xuất hiện trong bài) | M6 − M5: vai trò + gom sự kiện |
| M6 (=C) | M3 + λ·(một sự kiện khớp trực tiếp đúng vai trò) | |
| M7 (=D) | M6 + suy luận taxon cha/vùng chứa | **M7 − M6: chỉ số chính** |
| M8 | M3 + λ·(h − μ·vi phạm), h = max_e min_c độ tin cậy (Eq. 1) | M8 − M7, M8 − M3 |
| M7tax / M7geo | chỉ bật cạnh phân loại / địa lý | tách hai loại suy luận |

Chương trình tự kiểm tra trong mỗi lần xếp hạng: λ = 0 thì M5–M8 trùng M3; bỏ mọi cạnh thì M7 trùng M6
(`invariance_checks` trong `manifest.json`).

## 3. Làm việc với Claude desktop

**Cách 1 – ngay trong cuộc trò chuyện này.** Mở cuộc trò chuyện trong ứng dụng Claude desktop trên máy có ổ D:, bấm
**+ → Add folder** và chọn `D:\INFORMATICA_MarineIR`. Sau đó Claude đọc/ghi được tệp trong thư mục đó (và chạy lệnh nếu
ứng dụng cho phép), ví dụ: "Chạy `.\RUN.cmd test` trong thư mục đã thêm và báo kết quả".

**Cách 2 – Claude Code trong Claude desktop.** Mở Claude Code với thư mục làm việc `D:\INFORMATICA_MarineIR`. Claude
Code tự đọc `CLAUDE.md` (quy tắc dự án: không xóa `data\`, `results\`; chạy test trước/sau khi sửa; giữ giao thức thí
nghiệm). Mẫu yêu cầu:

- "Tạo nhánh `v3-extractor`, sửa `src/semantics.py` để …, chạy `python run.py test`, rồi chạy `rank --base-from` với
  run v1 và `compare`; báo các truy vấn có bài tăng/giảm hạng kèm câu nguồn."
- "Đọc `results/<run>/proofs.jsonl`, liệt kê 20 bằng chứng dùng liên kết cấp mục (linked-section) để tôi kiểm tra."
- "Sau khi chuyên gia điền `assessor_1.csv` và `assessor_2.csv`, chạy lại `.\RUN.cmd pilot` và sinh `report` cho bản thảo."

## 4. Chạy trên Kaggle (GPU + Internet)

1. **Tạo dataset**: kaggle.com → Datasets → New Dataset → tải lên `marineir-v2-code.zip` (giữ nguyên tệp zip), đặt tên
   ví dụ `marineir-v2-code`.
2. **Tạo notebook**: Code → New Notebook → File → Import Notebook → chọn `MarineIR_v2_kaggle.ipynb`.
3. **Cài đặt notebook**: Accelerator = GPU T4 ×2 (hoặc P100); Internet = On (tài khoản cần xác minh số điện thoại);
   Add Input → dataset vừa tạo.
4. Ô thứ hai chứa các công tắc (`RUN_SYNC`, `RUN_COLLECT`, `TARGET`, `RUN_STRONG`, `RUN_PILOT`, …). Lần đầu giữ mặc định
   rồi **Run All** (khoảng 1–1,5 giờ, phần lớn là thu 1.000 bài).
5. Tải `marineir_outputs.zip` và `kaggle_summary.json` ở khung Output. Giải nén zip vào `D:\INFORMATICA_MarineIR`
   (chỉ thêm thư mục mới trong `results\`, `data\corpora\`, `data\snapshots\`, `annotations\` và `config\ontology_lock.json`).
6. Gửi lại cho Claude (đính kèm vào cuộc trò chuyện, hoặc thêm thư mục như mục 3) `kaggle_summary.json` và các thư mục run mới
   để cập nhật bảng số liệu và bản thảo.

Khi có bản code mới: vào dataset → **New Version** → tải zip mới; trong notebook kiểm tra Input đang dùng phiên bản mới
nhất rồi import lại notebook mới. Ô cài đặt luôn chép code của dataset đè lên `/kaggle/working` (giữ `results`, `cache`,
`data`) và in ra `Code version`, nên chạy lại sau lỗi không cần khởi động lại phiên.

Ghi chú: Kaggle xóa `/kaggle/working` khi phiên kết thúc; muốn dùng lại kho 1.000 bài cho lần sau, lưu output thành một
phiên bản dataset (Save Version → Output) và thêm làm Input.

## 5. Việc của chuyên gia

1. **Truy vấn tự nhiên** (`data\queries\natural.csv`, viết trước khi xem thứ hạng): `qid`, `family`, `split`
   (train/dev/test, cùng họ cùng tập), `kind` (natural/challenge), `query` (tiếng Anh), `constraints_json` (để trống cho bộ
   phân tích tự động, `{}` cho câu hỏi chủ đề rộng). Kiểm tra điều kiện tự động trong `queries.jsonl` trước khi khóa.
2. **Chấm mức liên quan**: hai người, mỗi người một phiếu `assessor_1.csv`/`assessor_2.csv`; `grade` 0/1/2; `violation`
   yes/no/unknown (thiếu bằng chứng ≠ xác nhận vi phạm). Phân xử trong `adjudication.csv`.
3. **Nhãn vai trò** (`role_annotation.csv`): mỗi dòng là một mention được đánh dấu ⟦ ⟧. Điền `gold_label` theo dạng
   `SỰ_KIỆN:VAI_TRÒ` (ví dụ `capture:fished_in`, `landing:landed_at`, `observation:taxon`, `rearing:system`,
   `transfer:origin`, `capture_intent:target_taxon`) hoặc `none`; `gold_negated` yes/no; với dòng có `rule_source` bắt đầu
   bằng `linked`, điền `link_correct` yes/no/unknown. Danh sách nhãn đầy đủ ở `src/roles.py` (LABELS).
4. **Kiểm chứng lời giải thích** (`proof_audit.csv`): `event_correct`, `roles_correct`, `links_correct`,
   `all_steps_supported` (yes/no/unknown) và `error_type` (wrong_place, wrong_taxon, wrong_event_merge,
   background_statement, negation_missed, intent_not_catch, link_wrong, other).
5. **Ontology**: duyệt `results\*_ontology_sync_*\ontology_sync.tsv`; các cạnh `pending` chỉ được dùng làm kết quả chính sau
   khi WoRMS xác nhận hoặc chuyên gia chấp nhận (sửa `tools/build_ontology.py` rồi chạy lại).

## 6. Quy tắc kết luận (đặt trước khi xem tập test)

Chỉ số chính: trung bình chênh lệch nDCG@10 của **M7 − M6** trên truy vấn tự nhiên tập test có ít nhất một bài
liên quan; gain 0/1/3; khoảng tin cậy 95% bằng 2.000 lần bootstrap theo họ. λ chọn trên train với M6 rồi khóa; μ chọn
sau đó với λ đã khóa. Các so sánh phụ dùng Wilcoxon trên trung bình theo họ, hiệu chỉnh Holm. Báo kèm P@5, nDCG@5,
MRR@10, MAP@10 (ngưỡng grade 2 và grade 1), nDCG@10 trên danh sách rút gọn (chỉ bài đã chấm), độ phủ nhãn top 10,
độ nhạy theo độ sâu pool và thời gian xử lý mỗi truy vấn.

## 7. Ngoại kiểm AquaDocs (giữ như v1)

    .\RUN.cmd import-external --input data\external_aquadocs.jsonl --reference data\corpora\<tập_PMC>\documents.jsonl
    .\RUN.cmd rank --corpus data\corpora\<tập_external>\documents.jsonl --queries data\queries\external.tsv
    .\RUN.cmd pool --run results\<run_external>
    .\RUN.cmd evaluate --run results\<run_external> --pool annotations\<pool_external> --calibration results\<evaluation_phat_trien>\evaluation.json

Nguồn: [Europe PMC REST](https://www.ebi.ac.uk/europepmc/webservices/rest/), [WoRMS](https://www.marinespecies.org/),
[Marine Regions](https://marineregions.org/), [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5),
[MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). Ghi công từng bài trong `attribution.csv`.

## Công cụ cho chuyên gia (2.0.12–2.0.15)

- **Gói gửi chuyên gia (2.0.14)**: `python tools/expert_package.py build` → `expert_package/` gồm phiếu vai trò A1/A2 (mù, có hướng dẫn tiếng Việt), phiếu kiểm tra corpus B, mẫu viết truy vấn C, corpus + bảng ghi nguồn D, và `2_Dieu_phoi/MarineIR_DieuPhoi.xlsx` (quy trình, theo dõi, câu trả lời thống nhất). Nhận truy vấn về: `python tools/expert_package.py import-queries --dir data/queries/incoming`.
- Gán nhãn vai trò, mù với đầu ra của luật: `python tools/role_sheets.py blind --sheet <role_annotation.csv> --overlap 15`
  → `annotations/roles/roles_A.xlsx`, `roles_B.xlsx`; sau đó `merge` (κ, danh sách bất đồng) và `finalize --run <rank run>` (sheet gold cho `run.py score-roles`).
- Kiểm tra truy vấn tự nhiên trước khi xếp hạng: `python tools/check_queries.py` (không chạy xếp hạng, không lộ kết quả hệ thống).
- Kiểm tra mù tính đủ điều kiện của corpus (30 bài chọn + 30 bài loại): `python tools/audit_sample.py`
  → `annotations/audit/eligibility_audit.csv` (gửi chuyên gia) và `eligibility_key.csv`; khi nhận lại: `python tools/audit_sample.py --compare`.
- Chia họ truy vấn vào train/dev/test (rút thăm phân tầng, một lần, trước mọi lần xếp hạng): tạo `data/queries/natural_families.csv`
  (cột `family,stratum`), rồi `python tools/assign_splits.py`; hạt giống ghi vào `data/queries/natural_split_seed.txt`.
- Cần `pip install openpyxl` (đã thêm vào requirements-cpu.txt).

### Sau khi nhận phiếu vai trò (2.0.15)

    python tools/role_sheets.py merge    --sheet results/20261217T050158Z_role_sheet_79f21181/role_annotation.csv --a annotations/roles/A1_GanNhan_VaiTro_ChuyenGia1.xlsx --b annotations/roles/A2_GanNhan_VaiTro_ChuyenGia2.xlsx
    python tools/role_sheets.py finalize --sheet results/20261217T050158Z_role_sheet_79f21181/role_annotation.csv --a annotations/roles/A1_GanNhan_VaiTro_ChuyenGia1.xlsx --b annotations/roles/A2_GanNhan_VaiTro_ChuyenGia2.xlsx --adjudication annotations/roles/adjudication.xlsx --run results/20261217T050116Z_rank_torch_b5cc8858
    python tools/role_sampling.py --sheet results/20261217T050158Z_role_sheet_79f21181/role_annotation.csv --corpus data/corpora/pmc498_accd9e_cf6ccbb7/documents.jsonl --run results/20261217T050116Z_rank_torch_b5cc8858
    python tools/role_summary.py --sheet annotations/roles/role_annotation_gold.csv
    cd manuscript_v4 && python evidence/roles_from_json.py

- `finalize` không còn lặng lẽ lấy nhãn của chuyên gia A cho dòng bất đồng: hoặc có `--adjudication` đã điền, hoặc thêm
  `--provisional` (dòng bất đồng để trống, không chấm).
- `role_summary.py`: P/R/F1 của luật trên toàn bộ và trên tập test, KTC bootstrap theo bài, ước lượng có trọng số theo
  khung lấy mẫu (`role_sampling.json`), lỗi hay gặp; với `--runs` (một run DeBERTa mỗi seed): trung bình ± SD và bootstrap
  ghép cặp so với luật. Với mẫu ngẫu nhiên: `--pred-name predictions_extra.csv`.
- `uniform_sheet.py`: mẫu câu ngẫu nhiên đều (không ưu tiên câu có sự kiện) trong các bài test, để đo recall không thiên lệch.
- `score-roles --split all|test|dev|train`.

### Bộ phân loại vai trò trên Kaggle (2.0.19)

- Đóng gói code cho dataset Kaggle: `python tools/pack_kaggle.py` → `../kaggle_upload/marineir-v2-code.zip` (không có .git,
  bản thảo, cache; phải < 3,8 MB). Dataset `marineir-v2-code` → New version → bỏ tệp cũ khỏi phiên bản mới → tải tệp mới.
- Notebook giai đoạn H chạy mỗi mục trong `ROLE_VARIANTS` × 5 seed: `text` (DeBERTa-v3-base, đánh dấu mention kiểu
  `@ * taxon * … @`), `design` (thêm trọng số nghịch đảo xác suất chọn câu, `--design-weights`), `biomed` (BiomedBERT).
  Với mỗi biến thể, `tools/role_combine.py` tạo thêm *hybrid* (luật trước, mô hình gán phần còn lại; một bản mỗi seed),
  *ensemble* (trung bình xác suất 5 seed) và *hybrid_ensemble*; mỗi hệ được chấm bằng `role_summary.py` (tập test của
  sheet 1) và `role_population.py` (ước lượng hai pha trên mọi câu ứng viên của bài test).
- `tools/role_results.py` in một dòng `RESULT <tên> | test F1 … | pop F1 … d [KTC] p …` cho mỗi hệ và ghi
  `/kaggle/working/role_results.json` (đọc ở tab Output, không cần mở log dài).
- Số liệu chép vào `annotations/roles/kaggle_learned_results.json`; `cd manuscript_v5 && python evidence/roles_from_json.py`
  sinh Bảng 9 (`tab:rolelearn`) và các macro `\roleL…`.

### Mẫu ngẫu nhiên: hòa giải E2 và chấm lại (2.0.20)

    python tools/role_sheets.py finalize --sheet results/20261224T145732Z_role_sheet_uniform_86b4bbb3/role_annotation.csv --a annotations/roles_uniform/F1_MauNgauNhien_ChuyenGia1_returned.xlsx --b annotations/roles_uniform/F2_MauNgauNhien_ChuyenGia2_returned.xlsx --adjudication annotations/roles_uniform/adjudication_returned_E2.xlsx --out annotations/roles_uniform
    bash tools/rescore_run4_population.sh          # ước lượng hai pha cho luật và 12 hệ của Kaggle lần 4 (CPU)
    python tools/role_results.py --runs <các run role_summary của Kaggle> <các run role_population mới>
    cd manuscript_v6 && python evidence/roles_from_json.py

- Các run của Kaggle lần 4 (dự đoán của 15 mô hình, hybrid, ensemble) nằm trong `results/20261224T19*` và `results/20261224T20*`.
- `tools/pack_kaggle.py` không đóng gói các run mô hình (Kaggle tự sinh lại), để zip luôn < 3,8 MB.

## Phần C: truy vấn tự nhiên và chấm mức liên quan (2.0.21)

Gói gửi chuyên gia: `python tools/expert_package.py part-c` → `expert_package_partC/` (C1 viết truy vấn, mỗi chuyên gia
một tệp 10 họ; C2 chấm luyện tập trên truy vấn kỹ thuật P03, P05; D corpus; `2_Dieu_phoi/HuongDan_DieuPhoi_PhanC.xlsx`).

    # C2b  so sánh vòng luyện tập
    python tools/judging.py practice-score --a annotations/practice/C2_..._ChuyenGia1.xlsx --b annotations/practice/C2_..._ChuyenGia2.xlsx --out annotations/practice
    # C3   nhập truy vấn, rút thăm một lần, kiểm tra
    python tools/expert_package.py import-queries --dir data/queries/incoming
    python tools/assign_splits.py
    python tools/check_queries.py
    # C4   Kaggle: dataset marineir-v2-code + marineir-corpus-498 (documents.jsonl.gz), RUN_PILOT = True, các stage khác False
    # C5   tệp chấm chính từ run xếp hạng tải về
    python tools/judging.py build --run results/<rank run> --depth 10 --background 3 --out annotations/judging/send
    # C7   nhập hai tệp, kappa, tệp hòa giải
    python tools/judging.py import --pool annotations/<rank run>_k10_bg3 --a <C3 ...1.xlsx> --b <C3 ...2.xlsx> --out annotations/judging
    # C9   nhập hòa giải, đánh giá, công suất
    python tools/judging.py import-adjudication --pool annotations/<rank run>_k10_bg3 --xlsx <C4_HoaGiai returned.xlsx>
    python run.py evaluate --run results/<rank run> --pool annotations/<rank run>_k10_bg3
    python run.py power --evaluation results/<evaluation run>

- Tệp chấm: các cặp nhóm theo truy vấn; thứ tự truy vấn và bài trộn riêng cho từng người chấm; không có tên hệ thống
  hay thứ hạng. Mỗi bài có tiêu đề, tóm tắt, liên kết và tối đa bốn câu được chọn chỉ bằng khớp từ của truy vấn.
- Độ sâu gộp 10 (đủ cho nDCG@10, MAP@10, MRR@10 của mọi cấu hình) + 3 bài ngẫu nhiên mỗi truy vấn: khoảng 32 bài mỗi
  truy vấn, 1.200–1.400 cặp mỗi người chấm với 40 truy vấn.
- Corpus 498 bài đã khóa: `data/corpora/pmc498_accd9e_cf6ccbb7/documents.jsonl` (không đưa vào git; checksum trong
  `data/snapshots/pmc_census.json`); trên Kaggle là dataset riêng `marineir-corpus-498`.
