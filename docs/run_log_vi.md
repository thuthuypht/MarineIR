# Kết quả chạy thử v2 (CPU, 16/12/2026)

Chạy trong môi trường Linux CPU của Claude. Bộ dữ liệu: `pmc32_469e680c14` (32 bài, 8 truy vấn kỹ thuật P01–P08).
Điểm văn bản (BGE + MiniLM ONNX INT8) được **đóng băng** từ lần chạy v1 `20261206T064850Z_rank_neural_e5938462`
bằng `--base-from`, nên mọi khác biệt dưới đây chỉ do bộ trích xuất, ontology và hàm điểm. M2 và M4 cần mô hình
neural (chạy trên Kaggle).

## Kiểm tra mã

| Kiểm tra | Kết quả |
|---|---|
| Unit test (`python run.py test`) | 24/24 đạt (19 ca trích xuất/suy luận mới + 5 ca giao thức, gồm 1 ca end-to-end M1–M8) |
| Sáu ca logic v1 (`python run.py smoke`) | 6/6 khớp |
| `ontology-check` | 0 lỗi; 58 cạnh `pending` chờ đối chiếu WoRMS/chuyên gia |
| Bảo toàn phép đối chứng | λ = 0 ⇒ M5–M8 trùng M3; M7 không có cạnh ⇒ trùng M6 (đúng cho cả 8 truy vấn) |
| Vị trí ký tự của 358 khẳng định có span | 358/358 trỏ đúng đoạn gốc |

## Bộ trích xuất v1 và v2 trên cùng 32 bài

| | v1 | v2 + ontology v1 | v2 + ontology v2 |
|---|---:|---:|---:|
| Sự kiện | 75 | 103 | 315 |
| Khẳng định nối câu (linked) | 0 | 2 | 145 |
| Cặp truy vấn–bài có bằng chứng sự kiện (D/M7) | 3 | 5 | 15 |
| ...trong đó cần suy luận (D không C / M7 không M6) | 2 | 3 | 9 |
| Cặp bị M8 phạt do xung đột tường minh | – | 29 | 46 |

Nguồn của 383 khẳng định (v2 + ontology v2): explicit 51,7%, coordinated 10,4%, linked-paragraph 9,4%,
linked-section 22,2%, linked-document 6,3%. 92 mệnh đề rào đón/nhắc nghiên cứu trước bị bỏ qua, 18 trigger bị phủ định,
80 liên kết bị giữ ở trạng thái chưa xác định do có nhiều ứng viên, 67 mệnh đề chỉ nêu ý định khai thác (targeting).

## Hai lỗi Guide yêu cầu sửa trước

- **P05 – nhắm tới ≠ đã bắt.** v1 dùng câu "fishing grounds of longline fleets *targeting* Thunnus albacares" làm bằng chứng
  đánh bắt. v2 xếp câu đó vào `capture_intent` và chỉ giữ bằng chứng từ ghi nhận đánh bắt thật: "Based on longline logbook
  records, ... the number of individuals caught" (gear tường minh, loài nối trong đoạn, độ tin cậy 0,8).
- **P07 – nối câu.** v1 đẩy PMC12586779 từ hạng 1 xuống 3. v2 nối "Eggs ... collected" và "half the fish were collected ...
  measured" với *Atlantic salmon* (đúng loài duy nhất trong phần Methods) nên M7 giữ bài ở hạng 1. M8 xếp hạng 3 vì
  bằng chứng nối ở cấp mục có độ tin cậy 0,7 thấp hơn hai bài có câu tường minh.

## Thay đổi thứ hạng (8 truy vấn)

M7 đổi thứ tự ở 2/8 truy vấn (P05, P07) nhưng không đổi tập top 10 ở truy vấn nào: trên 32 bài, các bài được thưởng đã
nằm ở đầu danh sách theo điểm văn bản. M8 đổi tập top 10 ở 6/8 truy vấn vì phạt các bài mô tả rõ loài, ngư cụ hoặc hệ
thống nuôi khác (ví dụ bài cá ngừ khi hỏi cá hồi nuôi bể). Đây là thay đổi cơ chế, **chưa phải bằng chứng chất lượng truy
hồi**: cần nhãn độc lập của chuyên gia.

## Tự kiểm tra của Claude (không dùng làm kết quả bài báo)

Đọc toàn bộ 9 đoạn bằng chứng phân biệt (15 cặp): cả 9 mô tả đúng sự kiện được hỏi; 2 trường hợp ở mức biên (lấy mẫu trứng
cá hồi cho P07; sổ nhật ký đánh bắt có thành phần loài hỗn hợp cho P05). Các cặp bị phạt đều mô tả loài/ngư cụ khác hẳn.
Cần chuyên gia chấm `role_annotation.csv` (509 mention, 30 bài, tách theo bài báo) để có P/R/F1 thật.

## Thư mục kết quả

- `results/20261216T161847Z_rank_frozen_ed72ebfe/` – v2 + ontology v2 (features, proofs có vết suy luận, events, tables.tex)
- `results/20261216T161851Z_rank_frozen_55f5115b/` – v2 + ontology v1 (tách đóng góp của ontology)
- `results/20261216T161858Z_compare_2056cab4/` – bảng trước/sau theo truy vấn (`compare.md`, `compare_pairs.tsv`)
- `results/20261216T161859Z_compare_1d454a0f/` – so sánh tương tự với ontology v1
- `results/20261216T161930Z_role_sheet_ee7973fd/role_annotation.csv` – phiếu gán nhãn vai trò cho chuyên gia
- `results/20261216T161842Z_smoke_ed79f6ec/` – sáu ca logic v1

# Kết quả chạy trên Kaggle (GPU T4 x2, 17/12/2026)

Notebook `informatica-1`, Version 7 (code 2.0.7, dataset `marineir-2` v7), chạy hết trong 1.813 s. Kết quả nằm trong
`marineir_outputs.zip` (tab Output). Europe PMC search trả HTTP 503 suốt ngày 16–17/12, nên bộ thu thập dùng nhánh NCBI.

| Giai đoạn | Kết quả |
|---|---|
| A. Test | 27/27 đạt; `ontology-check` 0 lỗi (57 cạnh `pending`) |
| B. WoRMS sync | 49/49 taxa khớp chính xác; 38/38 cạnh phân loại được WoRMS xác nhận (gồm *Thunnus*/*Katsuwonus* → Scombridae, sau khi bỏ Thunnini) |
| C. Starter GPU | Spearman(ONNX INT8, torch FP32) = 0,9981 trên 256 cặp; λ=0 ⇒ M5–M8 = M3 và M7 không cạnh = M6: đúng |
| D. Thu thập | **495 bài** (salmon 178, shrimp 239, tuna 58, capture 20); 1.398 ứng viên PubMed `[tiab]` có toàn văn PMC; 516 toàn văn tải về, 437 bị loại trước khi tải |
| E. M1–M8, 8 probe | 3.690 sự kiện trong 425/495 bài; 288 proof; sheet vai trò 933 mention / 60 bài cho chuyên gia |
| H. Role classifier (silver, 1 epoch) | chạy hết end-to-end (chỉ kiểm tra đường ống, **không báo cáo**) |

Lý do loại chính (D): ngoài phạm vi theo tiêu đề/tóm tắt (bệnh, nhiễm trùng, vaccine…) 614; không phải CC BY/CC0 167;
thiếu từ khóa stratum trong tiêu đề/tóm tắt 48; trùng giữa các stratum 35; review 25 + nghiên cứu thứ cấp 22.
Tuna (58) và capture (20) trùng khớp với kết quả của nhánh tìm kiếm PMC (Version 6), nên hai stratum này đã bão hòa:
mục tiêu 1.000 bài **không đạt được** với giao thức hiện tại, vì phần lớn tạp chí thủy sản không nằm trong PMC.

Sự kiện theo loại: observation 1.936, rearing 1.023, capture 296, transfer 286, capture_intent 72, landing 55, phủ định 22.
Nguồn khẳng định: explicit 2.133, linked-section 1.178, linked-paragraph 809, linked-document 507, coordinated 106;
793 liên kết giữ ở trạng thái chưa xác định; 658 mệnh đề rào đón bị bỏ qua.

# Lần chạy cuối cho bản thảo v3 (Kaggle Version 9, code 2.0.10, 17/12/2026)

Chọn phương án A: giữ giao thức, dùng **toàn bộ bài đủ điều kiện trong PMC** (census). Notebook `informatica-1` Version 9 ("Final census run 2.0.10", scriptVersionId 383977361): ALL STAGES OK trong 3.433 s. Log đầy đủ: `manuscript_v3/evidence/kaggle_census_log.txt`; macro của bản thảo: `manuscript_v3/evidence/census.tex` (sinh bằng `evidence/census_from_log.py`).

- Corpus: **498 bài** (salmon 179, shrimp 242, tuna 57, capture 20), frozen tại `data/snapshots/pmc_census.json`, protocol `accd9e1722ee`.
- Nhánh PubMed `[tiab]`: 1.398 bản ghi → 462 đủ điều kiện. Nhánh PMC (bổ sung cho đủ): 18.689 bản ghi → thêm 4.
- Năm 2020–2025: 54/75/93/77/88/111; giấy phép CC BY 490, CC0 8.
- Trích xuất: 3.723 sự kiện trong 428 bài; 53% khẳng định vai trò dựa trên liên kết qua câu; sheet vai trò 947 mention / 60 bài.
- 8 probe (100 ứng viên/probe, λ = 0,25, μ = 1, τ = 0,5, không tinh chỉnh): bài có bằng chứng trong top 10 tăng từ 38 (M3) lên 50 (M7); bài có xung đột tường minh trong top 10 giảm từ 4 (M3) xuống 0 (M8). Baseline văn bản mạnh hơn (stage F): 37 → 47 và 5 → 2.
- Hai kiểm tra invariance đều đúng cho cả hai baseline.

Version 8 (code 2.0.9) cho kết quả gần như trùng (497 bài), nhưng nhánh PMC của shrimp bị bỏ qua vì NCBI trả JSON có ký tự điều khiển; lỗi này được sửa ở 2.0.10.

# Gán nhãn vai trò của chuyên gia (24/12/2026, code 2.0.15)

Hai tiến sĩ của Trường ĐH Nha Trang (A1: nuôi trồng thủy sản, A2: khai thác thủy sản) gán nhãn mù 947 mention trong 60 bài
(15 bài mỗi stratum). Tệp trả về: `annotations/roles/A1_…xlsx` (631 mention), `A2_…xlsx` (562 mention), đủ nhãn, không sửa cột khóa.

- Đồng thuận trên 15 bài chung (246 mention): 93,5%; κ = 0,90 (nhãn đầy đủ), 0,89 (chỉ vai trò); theo loại mention:
  taxon 0,89 (195), place 0,76 (26), system 0,91 (20), gear 1,00 (5). Loài được chỉ tới: 133/136 khớp.
- 21 mention bất đồng (16 nhãn, 6 loài được chỉ tới) → `annotations/roles/adjudication.xlsx`, **đang chờ hòa giải**.
  Gold tạm (`--provisional`) gồm 926 mention; 21 dòng bất đồng để trống và không được chấm.
- Luật trích xuất trên 926 mention (không huấn luyện nên dùng cả 60 bài): P 0,66, R 0,39, F1 0,49 (KTC 95% 0,40–0,57,
  bootstrap theo bài). Trên 15 bài test: P 0,83, R 0,54, F1 0,66 (0,47–0,79).
- **Hiệu chỉnh lấy mẫu**: phiếu ưu tiên câu mà luật đã tìm thấy sự kiện (51,9% câu trong phiếu so với 16,6% trong toàn bộ
  2.483 câu ứng viên của 60 bài). Ước lượng có trọng số trên toàn bộ câu ứng viên: P 0,63, **R 0,17 (0,12–0,22)**,
  F1 0,26 (0,20–0,34). Đây là con số đưa vào bản thảo.
- Lỗi: 296 bỏ sót (193 là observation:taxon), 65 sai sự kiện/vai trò, 49 gán thừa. Liên kết qua câu: 149/160 đúng (93,1%).
- Theo nhóm: nuôi trồng P 0,68 / R 0,42; khai thác P 0,63 / R 0,33 (trên mẫu).
- Mẫu bổ sung không thiên lệch: `results/20261224T145732Z_role_sheet_uniform_86b4bbb3` (188 mention, 127 câu, 14 bài test),
  phiếu `annotations/roles_uniform/F1_…xlsx`, `F2_…xlsx` cho cả hai chuyên gia.
- Bản thảo v4: mục 8 "Expert evaluation of event-role extraction"; số liệu sinh bằng `manuscript_v4/evidence/roles_from_json.py`.

# DeBERTa trên nhãn chuyên gia – lần chạy 1 (Kaggle `informatica-2`, code 2.0.15, 24/12/2026) – KHÔNG BÁO CÁO

GPU T4 ×2, 1.263 s, không stage nào lỗi. 5 seed, gold tạm 926 mention, tập test 226 mention / 15 bài.

| seed | 13 | 21 | 42 | 77 | 2026 | trung bình |
|---|---|---|---|---|---|---|
| F1 test | 0,261 | 0,254 | 0,271 | 0,363 | 0,254 | **0,281 ± 0,046** (P 0,24, R 0,35) |

Luật trên cùng tập test: F1 0,657. Chênh lệch DeBERTa − luật: KTC 95% [−0,52; −0,24].
Chẩn đoán (lỗi cấu hình của train_roles.py, không phải giới hạn của mô hình):
- trọng số lớp nghịch đảo tần suất làm lớp `none` (~47% mention) gần như mất trọng số: seed 21 và 2026 gán vai trò cho
  cả 226/226 mention (P = 44/226), các seed khác cũng gán thừa; ngưỡng từ chối chọn trên dev = 0;
- 6 epoch quá ít (dev F1 ≈ 0 sau 3 epoch, đỉnh 0,56 ở epoch 5);
- đầu vào đặt mục và câu trước lên trước câu chứa mention nên câu dài có thể bị cắt mất mention.
Sửa ở 2.0.16: cặp câu (câu có mention trước, ngữ cảnh sau, cắt ngữ cảnh trước), cửa sổ 600 ký tự quanh mention,
mặt nạ nhãn theo loại mention (gold khớp 100%), trọng số căn bậc hai, tối đa 12 epoch với dừng sớm (patience 3),
thêm biến thể `--rule-hint` (mô hình thấy nhãn của luật, học cách sửa luật).

# Đợt 2 của chuyên gia (25/12/2026, code 2.0.17)

- **Hòa giải đợt 1**: hai chuyên gia cùng thống nhất 21/21 dòng (hai bản trả về giống hệt). Quy tắc đã thống nhất: phân tích
  kiểu gen/định danh bằng trình tự trên mẫu của chính nghiên cứu → observation:taxon; loài chỉ dùng làm tham chiếu trong cơ sở
  dữ liệu → none; địa danh trong phân tích xã hội → none; từ chung bổ nghĩa cho thức ăn → none; số liệu landings → landing:taxon.
  Gold đợt 1 chốt: 947/947 mention (`annotations/roles/role_annotation_gold.csv`, `gold_status.json`).
- **Mẫu ngẫu nhiên** (188 mention, 127 câu, 14 bài test; cả hai chuyên gia làm hết): đồng thuận 95.2%, κ = 0.92
  (chỉ vai trò 0.91); 10 bất đồng (9 nhãn, 1 loài được chỉ tới) → `annotations/roles_uniform/adjudication.xlsx`
  (phiếu E2, chờ hòa giải). Gold tạm 178 mention.
- **Luật trên mẫu ngẫu nhiên**: chỉ gán 4 vai trò, đúng cả 4, trong khi chuyên gia xác định 67 → recall 0,06.
- **Ước lượng hai pha trên toàn bộ câu ứng viên của 15 bài test** (`tools/role_population.py`): P 0.85
  (0.69–0.94), R 0.23 (0.15–0.33),
  F1 0.36 (0.25–0.47). Khớp với ước lượng ngoại suy trên 60 bài (R 0,17).

# DeBERTa – lần chạy 2 (Kaggle `informatica-2` Version #2, code 2.0.16, gold tạm 926) – sơ bộ

Test F1 (226 mention, mẫu thiên lệch có lợi cho luật; luật 0,657):
- chỉ văn bản: 0,706; 0,618; 0,626; 0,651; 0,318 (seed 2026 sụp)
- có nhãn luật: 0,624; 0,629; 0,348 (sụp); 0,617; ≈0,441 (suy từ trung bình)
- tổng hợp (role_summary): chỉ văn bản F1 0,584 ± 0,152 (P 0,570, R 0,607); có nhãn luật F1 0,532 ± 0,130
  (P 0,539, R 0,527). Luật trên cùng 226 mention: P 0,833, R 0,542. Lần chạy 2 hoàn tất sau 3.398 s, không stage nào lỗi.
Hai lần sụp đều "early stop after epoch 4 (best epoch 1)": dev F1 ≈ 0,65–0,72 sau epoch 1 rồi rơi còn 0,26–0,32 ở epoch 2
khi learning rate lên đỉnh (3e-5, warmup 10%). Sửa ở 2.0.18: lr 2e-5, warmup 20%, layer-wise LR decay 0,9,
tối đa 15 epoch, patience 5, không dừng trước epoch 5.

## Kaggle lần 3 (Version 3, mã 2.0.18, gold vòng 1 cuối cùng) — 24/12/2026

- Cấu hình ổn định (lr 2e-5, warmup 20%, LLRD 0,9, tối đa 15 epoch, patience 5): **không còn seed nào sụp**; SD giữa 5 seed 0,02–0,04 (lần 2: 0,13–0,15).
- Tập test của sheet 1 (232 mention, 15 bài; mẫu thiên về câu luật bắt được): luật F1 0,653; DeBERTa text 0,587±0,019 (P 0,546, R 0,637); rule-hint 0,615±0,040 (P 0,581, R 0,655). Trên mẫu này mô hình học **chưa** vượt luật (p(Δ≤0) 0,75 và 0,64).
- Ước lượng hai pha trên toàn bộ 556 câu ứng viên của 15 bài test (338,6 vai trò có trọng số): luật P 0,849, R 0,232, F1 0,365 [0,25–0,47]; text F1 0,585±0,023 (P 0,517, R 0,679), Δ [−0,05; +0,40], p 0,051; rule-hint F1 0,605±0,020 (P 0,554, R 0,671), Δ [−0,03; +0,42], p 0,039.
- Nhận xét: recall tăng gấp ~3 lần so với luật nhưng precision chỉ ~0,55 → cần kết hợp độ chính xác của luật. Lần 4 (2.0.19) thử: typed entity marker, trọng số thiết kế (design weights), BiomedBERT, hybrid luật-trước và ensemble 5 seed.
- Số liệu: `annotations/roles/kaggle_run3_results.json`.

## Kaggle lần 4 (Version 4, mã 2.0.19) — 24/12/2026 — ĐẠT

Luật: test F1 0,653 (P 0,82, R 0,54); hai pha P 0,85, R 0,23, F1 0,365 [0,25–0,47].

| Hệ (5 seed) | Test F1 | Hai pha P | R | F1 | Δ F1 vs luật [KTC 95%] | p(Δ≤0) |
|---|---|---|---|---|---|---|
| DeBERTa-v3-base (typed marker) | 0,632±0,027 | 0,55 | 0,69 | 0,609±0,023 | [−0,04; +0,43] | 0,043 |
|   + luật trước (hybrid) | 0,727±0,022 | 0,59 | 0,76 | 0,660±0,021 | [+0,06; +0,45] | 0,008 |
| DeBERTa + design weights | 0,446±0,112 | 0,45 | 0,58 | 0,504±0,065 | [−0,15; +0,34] | 0,16 |
| **BiomedBERT** | 0,674±0,013 | 0,60 | 0,71 | 0,647±0,011 | [+0,01; +0,45] | 0,022 |
|   + ensemble 5 seed | 0,686 | 0,63 | 0,73 | 0,673 | [+0,03; +0,48] | 0,015 |
|   **+ luật trước (hybrid)** | **0,754±0,010** (P 0,75, R 0,76; p 0,005) | **0,68** | **0,73** | **0,703±0,010** | **[+0,13; +0,47]** | **0,002** |
|   + luật trước, ensemble | 0,750 | 0,69 | 0,72 | 0,702 | [+0,13; +0,47] | 0,002 |

- Typed entity marker: +0,045 test, +0,024 hai pha so với lần 3. BiomedBERT tốt hơn DeBERTa và ổn định hơn (SD 0,01).
- Design weights làm hỏng huấn luyện (2 seed yếu) → không dùng; ghi trong bài như một thử nghiệm âm tính.
- Hệ chính cho bài báo: **BiomedBERT + luật trước**: vượt luật trên cả mẫu thứ nhất (p 0,005) lẫn ước lượng hai pha (Δ [+0,13; +0,47]), precision 0,68.
- Số liệu: `annotations/roles/kaggle_run4_results.json`, `kaggle_learned_results.json` (bảng trong bản thảo).

## Gold cuối cùng của mẫu ngẫu nhiên (E2) và chấm lại — 25/12/2026

- E2: 10/10 mention bất đồng đã hòa giải → mẫu ngẫu nhiên đủ 188 mention, 74 vai trò (trước: 178 mention, 67 vai trò). Luật vẫn chỉ đưa 4 vai trò (đều đúng) → recall trên mẫu 0,054.
- Ước lượng hai pha (556 câu ứng viên, 354 vai trò có trọng số): luật P 0,849 [0,69–0,94], R 0,222 [0,15–0,30], F1 0,352 [0,24–0,45].
- Các hệ của Kaggle lần 4 (chấm lại bằng CPU từ bảng dự đoán, không chạy lại GPU):

| Hệ | Hai pha P | R | F1 | Δ F1 vs luật [KTC] | p |
|---|---|---|---|---|---|
| DeBERTa-v3-base | 0,54 | 0,66 | 0,594±0,020 | [−0,03; +0,43] | 0,036 |
|   + luật trước | 0,58 | 0,73 | 0,643±0,017 | [+0,07; +0,44] | 0,006 |
| BiomedBERT | 0,59 | 0,69 | 0,635±0,009 | [+0,04; +0,44] | 0,013 |
|   **+ luật trước** | **0,67** | **0,70** | **0,686±0,010** (KTC F1 0,48–0,79) | **[+0,13; +0,46]** | **0,002** |
|   + luật trước, ensemble | 0,68 | 0,69 | 0,687 | [+0,14; +0,46] | 0,001 |

- Hệ chính (BiomedBERT + luật trước), trên 232 mention test của mẫu 1: taxon R 0,57 → 0,85 (F1 0,69 → 0,80); holding system F1 0,75 → 0,81; place F1 0,30 và gear 0,42 (mỗi loại chỉ 10 vai trò). Lỗi còn lại (5 seed): 42% gán vai trò cho mention không thuộc sự kiện, 40% bỏ sót, 18% sai sự kiện/vai trò.
- Bản thảo v6 dùng các số này.

## Phần C — nhận lần 1 (26/12/2026)

- C1 Chuyên gia 2: đủ 10 họ (H11–H20), 20 truy vấn, đều có mô tả liên quan. Parser nhận điều kiện cho 13/16 truy vấn
  ngoài nhóm general; N15–N16 ("giant manta rays"): parser không nhận dạng số nhiều của tên loài trong ontology
  ("giant manta ray") → N16 không có điều kiện; "drifting fish aggregating devices" không có trong ontology. Đề xuất giữ
  nguyên câu chữ (không sửa truy vấn hay ontology cho khớp hệ thống); ghi nhận là giới hạn của parser trong pilot.
- C1 Chuyên gia 1: chưa nhận → chưa rút thăm train/dev/test.
- C2 luyện tập: 37 cặp, khớp 94,6%, kappa có trọng số 0,93; 3 bất đồng đều về định nghĩa "ao" (ao xi măng/hồ thí
  nghiệm/bể bạt gọi là pond) → đem ra buổi hiệu chỉnh. Tệp của chuyên gia 2 có tên "MoPhong": cần xác nhận đây là bài
  làm thật trước khi dùng con số này.
- Bản thảo v7: Hình 1 vẽ lại (kiến trúc hai luồng, ontology, ví dụ proof, M3–M8), 5 bảng số liệu chuyển thành hình
  (thu thập corpus, thành phần sự kiện, probe, độ chính xác vai trò, bộ phân loại học); mô tả quy trình Phần C.

## Kaggle run 5–7 (25/12/2026): Phần C pilot run, baseline LLM, index sự kiện từ classifier

- **Run 5 (code 2.0.22, 66 phút, ALL STAGES OK).** Stage G: pilot run `20261225T175707Z_rank_torch_5b079b19` (40 truy vấn × 100 ứng viên); reranker LLM M9 (Qwen2.5-7B-Instruct fp16, 2×T4) `20261225T182350Z_rank_llm_3a6186ca`, 4.000 cặp trong 1.358 giây. Stage I: gán vai trò bằng LLM theo guideline. 0-shot: test F1 0,551 (P 0,425, R 0,783), population F1 0,485 (P 0,352, R 0,777). 8-shot: 0,544 / 0,473. Rules: 0,653 / 0,352. Hybrid BiomedBERT: 0,754 / 0,686.
- **Run 6.** Stage I2 (rules trước, LLM sau): 0-shot+hybrid 0,598 / 0,499; 8-shot+hybrid 0,660 / 0,511. Stage J/K lỗi vì setup lấy nhầm code 2.0.22 trong notebook output → đã sửa ở 2.0.26.
- **Run 7 (code 2.0.26, 58 phút).** Stage J: ensemble 5 seed BiomedBERT rules-first gán nhãn 20.249 unit; index sự kiện tăng từ 3.723 lên 10.123 sự kiện (số bài có sự kiện: 428 → 455); merged run `20261225T200147Z_rank_merged_e5420ab4` (M1–M9, M9ev, M6h–M8h). Stage K: pool `..._k10_bg3` gồm 1.147 cặp (18–37 cặp/truy vấn); workbook C3 nằm trong `/kaggle/working/C3_ChamDiem.zip`.
- **Thống kê trước khi chấm.** Witness trong top-100: direct 11/40, có inference 19/40. M7 khác M6 về thứ tự top-10 ở 7 truy vấn (4 thuộc test), khác tập top-10 ở 3 truy vấn. Mức trùng top-10 giữa M9 và M3 là 0,73.

## Kaggle run 9 (26/12/2026, code 2.0.29): M9 chấm bằng log-odds, gói C3

- Lỗi phát hiện trong run 5: M9 lưu P(Yes) làm tròn 6 chữ số, nên 3.751/4.000 điểm bằng 0 và M9 trên thực tế xếp theo điểm văn bản (top-10 trùng M3 0,73). Đã sửa: M9 = log P(Yes) − log P(No); M9ev = log-odds chuẩn hóa [0,1] trong mỗi truy vấn + event term.
- Run 9: LLM `20261226T001541Z_rank_llm_2c349ffb` (4.000 cặp, 1.444 giây), merged `20261226T001547Z_rank_merged_109d9ccf`. Top-10 của M9 chỉ trùng M3 0,36. Pool C3: 1.255 cặp (23–39 cặp/truy vấn). Gói `MarineIR_PhanC3.zip` nằm trong Output của Version 9.
- Chấm theo đợt (train/dev chấm trên lưới tham số, test chỉ chấm thiết lập đã chọn) chỉ bớt được khoảng 2% số cặp, nên chấm một vòng.
- Index classifier: witness direct ở 12/40 truy vấn, witness bất kỳ ở 21/40; số ứng viên có witness 196 (rules: 158); M7h khác M6h ở top-10 của 8 truy vấn (5 thuộc test).

## Kaggle run 10–12 (26/12/2026, code 2.0.30–2.0.32): nhãn liên quan bằng LLM, kiểm chứng ngoài trên TREC-COVID

- Run 10 bị hủy khi còn xếp hàng (bổ sung stage L2 rồi chạy lại).
- **Run 11 (2.0.31, 107 phút).** Xếp hạng 40 câu hỏi bằng profile văn bản mạnh (bge-base + bge-reranker-v2-m3) → `20261226T062801Z_rank_torch_dfccbfee`, pool 1.104 cặp. TREC-COVID (171.332 bài, 50 topic, 66.334 nhãn NIST): nDCG@10 với nhãn NIST: BM25 0,643 (BEIR công bố 0,656), BM25 + MiniLM 0,729 (0,757), BM25 + bge-reranker-v2-m3 0,790. Hai judge (Llama-3.1-8B, Granite-3.3-8B, prompt thường) chấm 1.573 cặp MarineIR; Granite gần như không dùng mức 1. Stage L dừng giữa chừng vì lỗi `eval_report.py` (câu hỏi không có bài liên quan) → đã sửa ở 2.0.32.
- **Run 12 (2.0.32, 193 phút, ALL STAGES OK).** Năm cấu hình judge được đo trên nhãn người trước: kappa có trọng số so với NIST (mẫu phân tầng 900 cặp) 0,31–0,42; tương quan nDCG@10 theo topic ≈ 0,79; so với chuyên gia (37 cặp hiệu chỉnh): Llama 0,54, Phi-4 0,33, Granite 0,15–0,21. Judge chính theo quy tắc định trước: Phi-4 4-bit, prompt "Grade:" (kappa 0,42). Kết quả MarineIR (tạm thời, nhãn LLM): M7−M6 trên test +0,006 [−0,022; +0,032]; M6−M5 +0,016 [+0,005; +0,031]; M4−M3 +0,04–0,05; M9−M3 trên toàn bộ câu hỏi +0,122 [+0,022; +0,227]. Mẫu kiểm chứng chuyên gia C3b: 180 cặp (60/40/80 theo nhãn của judge chính).
- Kiểm tra lại cục bộ (CPU): chạy lại evaluation của judge chính cho đúng các số trên Kaggle; `evidence/verify_judge_numbers.py` so 1.153 giá trị với thư mục run, không sai lệch. Kiểm tra bổ sung (sau khi có kết quả): nhãn trung vị của ba judge cho cùng một kết luận.

## Kaggle run 13 (27–28/12/2026, code 2.0.34): TREC Precision Medicine, nhãn người (NIST)

- **ALL STAGES OK, 2 giờ 40 phút.** 120 topic (2017–2019), 41.803 abstract PubMed; λ chọn trên 2017, test trên 90 topic 2018–2019; protocol ở đầu `tools/trec_pm.py`, cố định trước khi có kết quả.
- Profile chính: M7−M3 +0,049 [+0,024; +0,088]; M7−M6 (primary) +0,011 [−0,004; +0,036]; M6−M5 −0,007 [−0,025; +0,012]; M9−M7 −0,015 [−0,065; +0,020]; M9ev−M9 +0,024 [+0,005; +0,049]. Profile mạnh: M7−M6 +0,020 [+0,006; +0,043], p = 0,018.
- Đối chứng M6n (khớp chuỗi lồng) chỉ kém M7 0,003–0,004: phần lớn lợi ích của subclass có thể đạt bằng khớp chuỗi.
- Nhãn LLM so với nhãn người trên cùng 2.005 cặp: kappa 0,33 (Phi-4), 0,16 (Llama). Phi-4 thổi phồng M9−M3 lên 0,150 (nhãn người: 0,036).
- Nhãn liên quan của pool thủy sản chưa được chuyên gia kiểm chứng; bài báo nêu đây là hạn chế.

## Kaggle version 14–19 (28–29/12/2026, code 2.1.x–2.2.1): witness graph (knowledge graph + GraphRAG)

- **Phát triển (version 14–17, chỉ dùng topic 2017–2019).** Version 14: lỗi annotation không có mention; version 15: dùng nhầm KG cũ (đã thêm kiểm tra phiên bản KG); version 16: hết bộ nhớ GPU ở một shard; version 17: chạy đủ. Đánh giá chéo 5 phần, các topic cùng bệnh nằm trong một phần.
- **Khóa cấu hình.** Protocol ở đầu `tools/graph_rag.py`, commit `33191f5` (28/12/2026, 20:06 giờ Việt Nam), trước khi tải dữ liệu TREC-PM 2020.
- **Test (version 18, 4 giờ 10 phút, chạy một lần, 31 topic).** Primary: thêm đồ thị vào hệ văn bản mạnh nhất +0,006 [−0,008; +0,024], p = 0,476, **không đạt ý nghĩa**. Còn giữ được sau Holm: verifier theo từng điều kiện so với Qwen3-Reranker +0,120; fact đúng bài so với fact của bài khác +0,090; hệ đầy đủ so với Qwen3-Reranker +0,229. Không lặp lại được: PageRank kết hợp theo điều kiện (dev +0,060; test −0,013).
- **Version 18, stage marine lỗi kỹ thuật:** Kaggle tự giải nén `pairs.jsonl.gz`. Đã sửa ở 2.2.1 và chạy lại riêng stage này ở version 19, giữ nguyên cấu hình.
- **Version 19:** ba biến thể verifier chạy xong, bước chấm nhãn dừng vì notebook thiếu biến `TARGET`. **Version 20 (code 2.2.2, 25 phút, chạy đủ):** dùng lại điểm verifier của version 19, hai judge chấm thêm 365 bài.
- **Kết quả trên 40 câu hỏi thủy sản (nhãn LLM, tạm thời, judge chính Phi-4, mọi câu hỏi):** verifier có fact so với M3 −0,014 [−0,125; +0,095]; fact so với không fact −0,020 [−0,136; +0,092]; verifier không fact so với M9 −0,091 [−0,168; −0,015]; fact đúng so với fact của bài khác +0,248 [+0,148; +0,355]. Với 61% số bài được chấm mức 2, fact phủ nhận ít nhất một điều kiện (index sự kiện còn thiếu).

## Kaggle version 21–26 (29/12/2026, code 2.3.x–2.4.1): học từ nhãn từng điều kiện, test thứ hai trên TREC Genomics 2005

- **Version 21, 22:** lỗi kỹ thuật (Kaggle luôn gắn output mới nhất của notebook; `torchao` cũ xung đột với `peft`). **Version 23 (2 giờ 10 phút):** huấn luyện 4 verifier LoRA trên 2.692 cặp của 2017–2019, đánh giá trên 31 topic 2020 (dữ liệu phát triển). **Version 24 (CPU):** so các cách kết hợp với hệ văn bản.
- **Khóa cấu hình.** Protocol ở đầu `tools/genomics2005.py`, commit `ca27b54` (29/12/2026), trước khi tải nhãn của TREC Genomics 2005.
- **Test (version 25, 2 giờ 5 phút, chạy một lần, 39 topic có bài liên quan, 27 nhóm).** Primary: thêm verifier đã huấn luyện vào hệ kết hợp văn bản +0,024 [+0,003; +0,052], p = 0,036, **đạt ý nghĩa**. Nhãn từng điều kiện không hơn một nhãn chung (−0,021 khi đứng riêng; −0,009 trong hệ kết hợp); fact không tạo khác biệt (−0,000). Luật bằng chứng cộng vào cross-encoder chưa huấn luyện: +0,063 [+0,032; +0,095], p = 0,0006 (so sánh mô tả).
- **Version 26 (CPU, phân tích thăm dò sau test):** thêm BM25 hoặc Qwen3-Reranker chưa huấn luyện vào cùng hệ văn bản cũng tăng +0,020 và +0,019; vì vậy một phần đáng kể của mức tăng có thể đến từ việc kết hợp nhiều hệ xếp hạng.

## Bản 2.4.2 (30/12/2026): hình kết quả, bổ sung dữ liệu còn thiếu

- Thêm `evidence/make_result_figures.py`: vẽ các hình kết quả của bài báo và phụ lục từ `evidence/*.tex`; không chạy thêm thí nghiệm nào.
- Bổ sung `data/marine_graph/` (đầu vào của `tools/graph_marine.py`: tiêu đề và tóm tắt CC BY/CC0, thứ hạng, nhãn LLM) và `evidence/judge.tex`, hai phần README có nhắc tới nhưng bản trước chưa có.
