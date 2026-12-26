"""Vietnamese guide text for the expert workbooks (role labelling, eligibility audit, natural queries, corpus).
Kept in one place so the Excel guides and the project doc say the same thing."""

# ----------------------------------------------------------------------------------------------- role labelling
ROLE_INTRO = (
    "Mỗi dòng trong sheet Annotate là MỘT mention (cụm từ được đánh dấu ⟦…⟧ trong cột sentence) lấy từ một bài báo "
    "khoa học tiếng Anh về nuôi trồng hoặc khai thác thủy sản. Việc của anh/chị: đọc ba câu previous, sentence, next "
    "rồi cho biết mention đó đóng vai trò gì trong sự việc mà CHÍNH nghiên cứu này đã làm hoặc quan sát. Nhãn của "
    "anh/chị là nhãn vàng (gold) để đo độ chính xác của hệ thống tự động; hệ thống không được hiển thị để không ảnh "
    "hưởng tới quyết định của anh/chị."
)

ROLE_FILL = [
    ("gold_label (bắt buộc)", "Chọn từ danh sách thả xuống: EVENT:ROLE, hoặc none nếu mention không tham gia sự việc nào."),
    ("gold_negated", "Chọn yes nếu câu PHỦ ĐỊNH sự việc đó (vd. fish were NOT fed; no albacore were caught). Ngược lại để trống."),
    ("gold_referent", "Chỉ điền khi mention là từ chung hoặc đại từ (fish, salmon, shrimp, larvae, smolts, the species…): "
                      "tên khoa học của loài mà nó chỉ tới, xét trong đoạn và mục của bài. Ghi multiple nếu chỉ nhiều "
                      "loài cùng lúc, unclear nếu không xác định được."),
    ("notes", "Ghi ngắn khi phân vân, khi mention bị cắt sai (ghi span) hoặc câu không đọc được (ghi unreadable)."),
]

ROLE_STEPS = [
    "Câu có thuật lại việc mà CHÍNH nghiên cứu này đã làm hoặc quan sát không (nuôi, chuyển, đo/lấy mẫu, bắt, cập bến)? "
    "Nếu là kết quả của nghiên cứu khác (có trích dẫn [12], et al., has been reported), giả thuyết, mô phỏng, kế hoạch "
    "hay khuyến nghị → none.",
    "Mention có tham gia việc đó không? Nếu chỉ là bối cảnh, tên tổ chức, nguồn dữ liệu hay tính từ "
    "(farmed salmon market) → none.",
    "Nếu có: chọn sự việc theo động từ chi phối trực tiếp mention (cùng mệnh đề hoặc cụm từ), rồi chọn vai trò.",
]

# label, use when, invented example (not taken from the sheet)
LABEL_TABLE = [
    ("none", "Mention không tham gia sự việc nào của nghiên cứu này", "Atlantic ⟦salmon⟧ farming is a major industry in Norway."),
    ("observation:taxon", "Sinh vật được đo, cân, lấy mẫu, theo dõi, phân tích", "⟦Fish⟧ were weighed every two weeks."),
    ("observation:observed_at", "Địa điểm hoặc vùng nơi đo, lấy mẫu", "Samples were collected at ⟦Gudmundset⟧."),
    ("observation:system", "Loại đơn vị chứa nơi đo (bể, ao, lồng)", "Oxygen uptake was measured in ⟦tanks⟧."),
    ("observation:quantity", "(Không có trong phiếu này; bỏ qua)", ""),
    ("rearing:taxon", "Sinh vật được nuôi, ương, thả, cho ăn", "⟦Shrimp⟧ were stocked at 100 ind./m²."),
    ("rearing:reared_at", "Địa điểm hoặc cơ sở nuôi", "Smolts were reared at a farm in ⟦Norway⟧."),
    ("rearing:system", "Đơn vị nuôi: ao, bể, lồng biển, RAS, biofloc, raceway", "Larvae were reared in ⟦biofloc⟧ tanks."),
    ("transfer:taxon", "Sinh vật được vận chuyển, cung cấp, mua về", "⟦Post-smolts⟧ were transferred to sea."),
    ("transfer:origin", "Nơi cung cấp hoặc xuất phát (địa danh, cơ sở)", "Fish were supplied by ⟦Hjelvik Settefisk⟧."),
    ("transfer:destination", "Nơi đến, khi đó là một địa danh", "Juveniles were moved to a farm in ⟦Chile⟧."),
    ("transfer:system", "Nơi đi hoặc đến, khi đó là một loại đơn vị (không phải địa danh)", "Fish were moved into ⟦sea cages⟧."),
    ("capture:taxon", "Loài có kết quả bắt thật (sản lượng, hồ sơ bắt, CPUE)", "⟦Yellowfin tuna⟧ were caught by longliners."),
    ("capture:target_taxon", "Loài mục tiêu của chuyến khai thác có báo cáo sản lượng, khi loài bắt được là loài khác",
     "In the ⟦tuna⟧-directed fishery, 120 sharks were caught."),
    ("capture:gear", "Ngư cụ của lần bắt có kết quả", "Catches were recorded by ⟦longline⟧ vessels."),
    ("capture:fished_in", "Vùng biển nơi bắt", "Skipjack were caught in the ⟦western Indian Ocean⟧."),
    ("capture_intent:target_taxon", "Loài được nhắm tới, câu không báo cáo bắt được", "The fleet targets ⟦albacore⟧."),
    ("capture_intent:gear", "Ngư cụ trong câu chỉ nói về ý định hoặc nghề khai thác nói chung", "The ⟦purse seine⟧ fleet targets skipjack."),
    ("capture_intent:fished_in", "Vùng trong câu chỉ nói về ý định", "Vessels target tunas in the ⟦Atlantic Ocean⟧."),
    ("landing:taxon", "Loài được cập bến, dỡ hàng", "⟦Tuna⟧ landed at Port Victoria were sampled."),
    ("landing:landed_at", "Cảng hoặc nơi cập bến", "Catches were landed at ⟦Port Victoria⟧."),
    ("landing:gear", "Ngư cụ của sản lượng cập bến", "⟦Purse seine⟧ landings rose in 2021."),
]

HARD_CASES = [
    "Ý định và bắt thật: targets, directed at, aims at → capture_intent; caught, catch records, CPUE of, landed → capture hoặc landing.",
    "Kết quả của nghiên cứu khác: câu có trích dẫn ([12], et al.) hoặc has been reported, is known to → none, kể cả khi động từ là measured.",
    "Giả thuyết, mô phỏng, kế hoạch: will be, could, simulated, projected, scenario → none.",
    "Tính từ và tên gọi: farmed salmon market, wild-caught shrimp prices, Norwegian Institute of Marine Research → none.",
    "Nguồn dữ liệu không phải vận chuyển: Data were obtained from the Directorate of Fisheries → none. Nhưng Juveniles were "
    "purchased from a hatchery in Hainan → juveniles = transfer:taxon, nơi bán = transfer:origin.",
    "Một câu, hai sự việc: gắn mention với động từ chi phối trực tiếp. Fish reared in tanks were sampled weekly → tanks = "
    "rearing:system, fish = observation:taxon. Vẫn phân vân: chọn một nhãn, ghi lý do vào notes.",
    "Phủ định: Fish were not fed for 24 h before sampling → fish = rearing:taxon, gold_negated = yes. No albacore were "
    "caught → capture:taxon, gold_negated = yes.",
    "Từ chung và đại từ (fish, the species, larvae, smolts, salmon, shrimp): gán nhãn theo vai trò như bình thường, rồi ghi "
    "gold_referent. Không dùng thông tin ngoài bài.",
    "Mention bị cắt sai: ⟦salmon⟧ trong salmon lice (ký sinh trùng) → none, ghi span vào notes.",
    "Vùng rộng và vùng hẹp: gán vai trò cho đúng địa danh được nêu; không tự suy ra vùng lớn hơn (hệ thống làm việc đó).",
    "Chú thích bảng và hình: nếu thuật lại việc của nghiên cứu, gán nhãn như câu bình thường.",
]

ROLE_EXAMPLES = [  # sentence, mention, gold_label, gold_negated, gold_referent
    ("Post-smolts were transferred to ⟦sea cages⟧ in March.", "sea cages", "transfer:system", "", ""),
    ("The ⟦fish⟧ were not fed for 24 h before sampling.", "fish", "rearing:taxon", "yes", "Salmo salar"),
    ("Growth of ⟦shrimp⟧ in ponds has been reported to decline at high density [14].", "shrimp", "none", "", ""),
    ("Skipjack were caught by ⟦purse seiners⟧ in the western Indian Ocean.", "purse seiners", "capture:gear", "", ""),
]

ROLE_CHECKS = [
    "Không để trống gold_label. Câu không đọc được (lỗi trích xuất, công thức) → none và ghi unreadable vào notes.",
    "Không đổi thứ tự dòng, không xóa hay thêm dòng, không sửa cột unit (mã để ghép kết quả).",
    "Làm từng buổi khoảng 45 phút; nghỉ giữa các buổi. Không trao đổi với người gán nhãn kia về từng câu.",
    "Lưu lại dưới dạng .xlsx (giữ nguyên tên sheet Annotate) và gửi lại người điều phối.",
]

# ----------------------------------------------------------------------------------------------- eligibility audit
AUDIT_INTRO = (
    "Phiếu gồm 60 bài báo xếp ngẫu nhiên. Một số bài đã được hệ thống chọn vào corpus, một số đã bị loại; phiếu cố ý "
    "không cho biết bài nào thuộc nhóm nào. Với mỗi bài, mở đường dẫn url, đọc tiêu đề, tóm tắt và lướt mục Methods, "
    "rồi trả lời bốn câu hỏi theo NỘI DUNG bài (không theo từ khóa). Kết quả dùng để ước tính độ sai của bộ lọc tự động "
    "và được báo cáo trong bài báo; corpus không bị sửa theo kết quả này."
)
AUDIT_QUESTIONS = [
    ("q1_primary", "Đây có phải bài nghiên cứu gốc không (không phải review, meta-analysis, bibliometric)?"),
    ("q2_topic", "Bài có thực sự thuộc một trong bốn chủ đề không: nuôi cá hồi Đại Tây Dương hoặc salmonid; nuôi tôm; "
                 "cá ngừ; khai thác thủy sản biển?"),
    ("q3_disease_or_lab_focus", "Trọng tâm chính của bài có phải sinh học bệnh hoặc thí nghiệm phòng lab (mầm bệnh, nhiễm "
                                "bệnh, vaccine, thử thách cảm nhiễm, chỉnh sửa gen, nuôi cấy tế bào) thay vì sản xuất, "
                                "sinh thái hay khai thác không?"),
    ("q4_methods", "Bài có mục Methods hoặc Materials and Methods không?"),
    ("expert_decision", "include nếu q1 = yes, q2 = yes, q3 = no và q4 = yes; còn lại exclude."),
    ("note", "Một câu khi phân vân, hoặc ý kiến về chính tiêu chí (vd. nên giữ các bài về bệnh)."),
]

# ----------------------------------------------------------------------------------------------- natural queries
QUERY_INTRO = (
    "Mục tiêu: 40 truy vấn tiếng Anh mô tả nhu cầu tìm tài liệu THẬT của anh/chị trong nuôi trồng hoặc khai thác thủy "
    "sản. Hệ thống sẽ tìm trong 498 bài báo mở của PubMed Central (2020–2025) và hai người chấm độc lập sẽ đánh giá kết "
    "quả. Truy vấn phải được viết TRƯỚC khi xem bất kỳ kết quả tìm kiếm nào của hệ thống."
)
QUERY_RULES = [
    "Một câu hỏi hoặc mệnh đề tìm kiếm, khoảng 8–25 từ, bằng tiếng Anh.",
    "Mỗi truy vấn cần ít nhất HAI điều kiện, thường là một loại sự việc (measured, reared, transferred, caught, landed…) "
    "cộng với một thực thể (loài, nơi chốn, ngư cụ hoặc hệ thống nuôi). Dùng một động từ sự việc rõ ràng.",
    "Mỗi loại điều kiện chỉ MỘT giá trị: một loài, một nơi, một ngư cụ, một hệ thống. Viết ponds and tanks, salmon and "
    "trout, tunas of the genus Thunnus… sẽ làm hệ thống bỏ toàn bộ điều kiện của truy vấn đó.",
    "Không viết truy vấn so sánh hai nghiên cứu hay hai sự việc.",
    "Chỉ dùng tên loài và tên vùng có trong sheet Tu vung. Tên khác hệ thống không nhận ra; nếu thật sự cần, ghi vào "
    "ghi_chu để người điều phối xem xét bổ sung.",
    "Từ chung được hiểu rộng: shrimp = cả bộ Decapoda (gồm tôm hùm, tôm càng); tuna = cả họ Scombridae (gồm cá thu); "
    "salmon = cả họ Salmonidae. Muốn hẹp hơn thì viết penaeid shrimp, whiteleg shrimp, Thunnus, Atlantic salmon…",
    "Vận chuyển: nơi đến phải đứng ngay sau to/into (transferred to Norway). Viết transferred to sea cages in Norway sẽ bị "
    "hiểu Norway là nơi đi.",
    "Quốc gia không nằm trong đại dương nào trong hệ thống: truy vấn về Indian Ocean không tìm thêm được bài chỉ nêu "
    "Seychelles. Quan hệ chứa trong chỉ có giữa đại dương, vùng FAO và biển (vd. North Sea ⊂ north-east Atlantic ⊂ "
    "North Atlantic ⊂ Atlantic Ocean).",
    "Không chạy hệ thống, không mở thư mục kết quả. Sau khi viết xong mới được xem danh sách tiêu đề corpus (tệp D), chỉ "
    "để bỏ nhu cầu mà corpus rõ ràng không có; không sửa câu chữ cho khớp với một bài cụ thể.",
    "Mỗi truy vấn kèm cột mo_ta_lien_quan: 2–4 câu (tiếng Việt hoặc tiếng Anh) nói bài thế nào là ĐỦ (mức 2), thế nào chỉ "
    "MỘT PHẦN (mức 1) và điều gì KHÔNG tính. Cả hai người chấm, kể cả người không viết truy vấn đó, sẽ dựa vào mô tả này "
    "khi chấm, nên phải viết đủ rõ cho người khác dùng được.",
]
QUERY_NARRATIVE_EXAMPLE = (
    "Mức 2: bài đo hoặc báo cáo tỷ lệ sống của tôm thẻ chân trắng (Penaeus/Litopenaeus vannamei) nuôi trong hệ thống "
    "biofloc, có số liệu của chính nghiên cứu. Mức 1: tôm thẻ nuôi biofloc nhưng không báo cáo tỷ lệ sống, hoặc có tỷ lệ "
    "sống nhưng hệ thống nuôi không rõ là biofloc. Không tính: chỉ nhắc biofloc trong phần tổng quan; loài tôm khác (với "
    "truy vấn thứ tự 1)."
)
QUERY_ASSIGN = [  # expert, families, suggested strata
    ("Chuyên gia 1 (nuôi trồng thủy sản)", "H01–H10", "shrimp ×7, salmon ×3"),
    ("Chuyên gia 2 (khai thác thủy sản)", "H11–H20", "salmon ×3, tuna ×3, capture ×2, general ×2"),
]
QUERY_FAMILY = (
    "Viết theo HỌ: mỗi họ hai truy vấn cùng một nhu cầu ở hai mức cụ thể khác nhau, ví dụ loài và họ (Atlantic salmon / "
    "salmonids), vùng hẹp và rộng (western Indian Ocean / Indian Ocean), loài và nhóm (whiteleg shrimp / penaeid shrimp). "
    "Mức rộng thường là mức hệ thống phải suy luận, nên cặp này cho thấy suy luận có giúp ích hay không. Hai họ (4 "
    "truy vấn) là nhu cầu theo chủ đề không có điều kiện thực thể (stratum = general), làm nhóm đối chứng."
)
QUERY_MIX = [  # stratum, families, queries, note
    ("shrimp", 7, 14, "nuôi tôm"),
    ("salmon", 6, 12, "cá hồi Đại Tây Dương và salmonid"),
    ("tuna", 3, 6, "cá ngừ"),
    ("capture", 2, 4, "khai thác thủy sản biển"),
    ("general", 2, 4, "nhu cầu theo chủ đề, không có điều kiện thực thể (đối chứng)"),
]
QUERY_CONDITIONS = [  # condition, target over 40 queries, note
    ("Nêu rõ loại sự việc", "≥ 30", "đo/lấy mẫu, nuôi, chuyển, bắt, cập bến; ít nhất 3 truy vấn về chuyển và 2 về cập bến"),
    ("Loài cụ thể", "khoảng 16", "khớp trực tiếp"),
    ("Chi, họ hoặc nhóm loài", "khoảng 14", "cần suy luận phân loại (salmonids, penaeid shrimp, Thunnus)"),
    ("Nơi chốn", "khoảng 12", "trong đó khoảng 6 ở mức vùng rộng (Indian Ocean, North Atlantic): cần suy luận chứa trong"),
    ("Ngư cụ", "khoảng 6", "chủ yếu ở tuna và capture"),
    ("Hệ thống nuôi", "khoảng 10", "pond, tank, sea cage, RAS, biofloc, raceway"),
    ("Không điều kiện thực thể", "4–6", "nhóm đối chứng (stratum = general)"),
]
QUERY_EXAMPLES = [  # family, order, stratum, query  (format only; do not reuse)
    ("H01", 1, "shrimp", "Which studies measured survival of whiteleg shrimp reared in biofloc systems?"),
    ("H01", 2, "shrimp", "Which studies measured survival of penaeid shrimp reared in biofloc systems?"),
]
QUERY_BAD = [  # query, problem
    ("Growth of salmon and trout in tanks and raceways", "Hai loài và hai hệ thống → hệ thống bỏ hết điều kiện."),
    ("Atlantic salmon in Norway", "Không có động từ sự việc → hệ thống không đọc được điều kiện nào; nói rõ reared, measured, transferred…"),
    ("Post-smolts transferred to sea cages in Norway", "Norway bị hiểu là nơi đi; viết transferred to Norway."),
    ("Tuna caught in the Seychelles", "Đúng cú pháp, nhưng hệ thống không biết Seychelles nằm trong Indian Ocean; nếu muốn "
                                      "thử suy luận không gian, dùng western Indian Ocean / Indian Ocean."),
]
EVENT_WORDS = [  # order, event_type, words, place role
    (1, "landing", "land, landing(s), landed", "landed_at"),
    (2, "capture", "capture…, catch…, caught, fished", "fished_in"),
    (3, "capture_intent", "target… cùng với fishery / fishing / fleet", "fished_in"),
    (4, "transfer", "transferred, transport…, supplied, sourced, obtained, came", "destination nếu ngay sau to/into, còn lại origin"),
    (5, "observation", "measur…, observ…, sampl…, monitor…, weigh…, assess…, growth, survival, mortality, health", "observed_at"),
    (6, "rearing", "reared, rearing, raised, farmed, cultured, cultivated, stocked", "reared_at"),
    (7, "capture", "fishery, fisheries, fishing (khi không có từ nào ở trên)", "fished_in"),
]

# ----------------------------------------------------------------------------------------------- corpus
CORPUS_INTRO = (
    "Corpus gồm toàn bộ 498 bài đủ điều kiện trong PubMed Central tại thời điểm thu thập (17/12/2026), không phải một "
    "mẫu: bài nghiên cứu gốc 2020–2025, giấy phép CC BY hoặc CC0, có mục Methods, thuộc bốn chủ đề (stratum) salmon, "
    "shrimp, tuna, capture. Sheet Corpus là bảng ghi nguồn (attribution) của từng bài: tác giả, tiêu đề, năm, DOI, "
    "đường dẫn, giấy phép."
)
CORPUS_USE = [
    "Người viết truy vấn: chỉ mở tệp này SAU KHI đã viết xong truy vấn, để bỏ nhu cầu mà corpus rõ ràng không có.",
    "Người kiểm tra corpus (phiếu B): làm xong phiếu B rồi mới mở tệp này, để giữ phiếu B làm mù.",
    "Không sửa tệp; đây là bản tra cứu. Bản gốc máy đọc là attribution.csv trong thư mục corpus của dự án.",
]
ATTRIBUTION_TEXT = [
    "Khi công bố corpus (Zenodo, GitHub) phải kèm bảng này: giấy phép CC BY yêu cầu ghi công tác giả, dẫn tới giấy phép "
    "và nói rõ nội dung đã được thay đổi thế nào.",
    "Câu nêu thay đổi đề xuất: \"Text was extracted from the PMC JATS XML of each article and split into section-labelled "
    "passages; no other changes were made. Each article is listed with its authors, DOI and licence in attribution.csv.\"",
    "Bài CC0 không bắt buộc ghi nguồn nhưng vẫn giữ trong bảng.",
    "Mẫu ghi nguồn từng bài: Tác giả (năm). Tiêu đề. DOI: … Giấy phép: CC BY 4.0 (đường dẫn giấy phép).",
]


# ----------------------------------------------------------------------------------------------- relevance judging
JUDGE_INTRO = (
    "Anh/chị chấm mức liên quan giữa từng truy vấn và từng bài báo trong danh sách. Danh sách gồm các bài đứng đầu của "
    "nhiều cách xếp hạng khác nhau, đã trộn ngẫu nhiên và bỏ mọi dấu hiệu cho biết bài đến từ cách nào, cùng vài bài "
    "chọn ngẫu nhiên trong corpus. Hai chuyên gia chấm độc lập cùng một danh sách; các chỗ khác nhau sẽ được hòa giải sau."
)
JUDGE_GRADES = [  # grade, name, rule
    ("2", "Liên quan đầy đủ", "Bài báo cáo dữ liệu hoặc kết quả của CHÍNH nghiên cứu đáp ứng MỌI điều kiện bắt buộc của "
                              "truy vấn (loài hoặc nhóm loài, sự việc, nơi chốn, ngư cụ, hệ thống nuôi…), theo mô tả liên "
                              "quan của truy vấn."),
    ("1", "Liên quan một phần", "Đúng chủ đề nhưng thiếu một điều kiện, chỉ đáp ứng một phần, hoặc không xác định được "
                                "từ bài (vd. đúng loài và sự việc nhưng không nêu nơi chốn; chỉ nhắc trong tổng quan)."),
    ("0", "Không liên quan", "Không đúng chủ đề, hoặc chỉ trùng từ khóa."),
]
JUDGE_VIOLATION = [  # value, rule
    ("yes", "Bài NÊU RÕ một giá trị trái với điều kiện bắt buộc và không có giá trị phù hợp nào (vd. truy vấn hỏi ao, bài "
            "chỉ nuôi trong bể; hỏi câu vàng, bài chỉ dùng lưới vây). Khi đó điểm thường là 0 hoặc 1, không thể là 2."),
    ("no", "Không có mâu thuẫn rõ ràng (kể cả khi bài chỉ thiếu thông tin)."),
    ("unknown", "Không xác định được sau khi đã đọc tóm tắt, đoạn trích và (nếu cần) mục Methods."),
]
JUDGE_STEPS = [
    "Đọc truy vấn và mô tả liên quan ở dòng tiêu đề màu xanh của mỗi nhóm (sheet ChamDiem) hoặc ở sheet Truy vấn.",
    "Với từng bài: đọc tiêu đề, tóm tắt và đoạn trích. Đoạn trích được chọn tự động chỉ bằng cách khớp từ của truy vấn, "
    "không phải từ hệ thống nào; nó giúp tìm nhanh câu liên quan nhưng không thay cho việc đọc bài.",
    "Nếu chưa chắc giữa 1 và 2 (hoặc 0 và 1), bấm 'Mở bài' và đọc mục Methods/Results của bài.",
    "Điền cột diem (0, 1 hoặc 2) và cột mau_thuan (yes, no, unknown). Cột ghi_chu không bắt buộc: một câu khi phân vân.",
    "Chấm từng bài độc lập, không so sánh các bài với nhau, không quan tâm bài đứng ở vị trí nào trong danh sách.",
    "Lưu tệp thường xuyên; có thể chấm làm nhiều buổi. Gửi lại nguyên tệp (không đổi tên sheet, không xóa hay sắp xếp lại "
    "dòng, không sửa các cột không tô vàng).",
]
JUDGE_RULES = [
    "Không trao đổi điểm với chuyên gia còn lại trước khi cả hai gửi tệp; chỉ hỏi người điều phối khi chưa rõ quy tắc.",
    "Không tìm thêm thông tin về hệ thống hay kết quả xếp hạng; không dùng công cụ AI để chấm.",
    "Chỉ tính dữ liệu của chính nghiên cứu: một loài hay nơi chỉ được nhắc trong phần tổng quan hoặc bàn luận không làm "
    "bài đạt mức 2.",
    "Truy vấn hỏi nhóm rộng (salmonids, penaeid shrimp, Indian Ocean…) thì bài về một loài hoặc vùng con trong nhóm vẫn "
    "đủ điều kiện; truy vấn hỏi một loài cụ thể thì bài về loài khác cùng nhóm không đủ.",
    "Bài tổng quan (review), mô hình không có dữ liệu thực, hoặc chỉ dự báo: tối đa mức 1, trừ khi mô tả liên quan của "
    "truy vấn cho phép.",
    "Hệ thống nuôi (ao, bể, lồng, biofloc, RAS…) xác định theo mô tả vật lý trong mục Methods, không theo từ tác giả dùng: "
    "bể bạt tròn đường kính 2 m mà tác giả gọi là 'pond' vẫn là bể (thống nhất sau vòng luyện tập).",
]
PRACTICE_NOTE = (
    "ĐÂY LÀ VÒNG LUYỆN TẬP: hai truy vấn do nhóm phát triển viết, không dùng để đánh giá. Mục đích: làm quen thang điểm "
    "và tệp chấm, đo thời gian, rồi cùng người điều phối so sánh các chỗ hai người chấm khác nhau trước vòng chấm chính."
)
PRACTICE_NARRATIVES = {
    "P03": "Mức 2: nghiên cứu lấy mẫu hoặc đo trên tôm thẻ chân trắng (Penaeus/Litopenaeus vannamei) được nuôi trong ao "
           "(ao đất, ao lót bạt, ao nuôi thương phẩm), có số liệu của chính nghiên cứu. Mức 1: tôm thẻ nhưng nuôi trong bể, "
           "hồ thí nghiệm hoặc không rõ hệ thống nuôi; hoặc ao nuôi tôm nhưng không phải tôm thẻ. Không tính: chỉ nhắc ao "
           "nuôi tôm trong tổng quan.",
    "P05": "Mức 2: nghiên cứu báo cáo cá ngừ vây vàng (Thunnus albacares) bị đánh bắt bằng câu vàng (longline), có dữ "
           "liệu của chính nghiên cứu (sản lượng, mẫu, nhật ký khai thác, quan sát viên). Mức 1: cá ngừ vây vàng đánh bắt "
           "bằng ngư cụ không nêu hoặc chung chung; hoặc câu vàng nhưng loài là cá ngừ khác. Không tính: cá ngừ vây vàng "
           "chỉ nuôi hoặc chỉ mô hình phân bố không gắn với đánh bắt.",
}

# ----------------------------------------------------------------------------------------------- Part C coordinator
PARTC_STEPS = [  # step, who, what, file, command or action, time
    ("C0", "Điều phối", "Gửi gói Phần C cho hai chuyên gia (thư mẫu ở sheet Thư mời); họp ngắn 30 phút giải thích hai việc: "
     "viết truy vấn và chấm điểm.", "1_Gui_ChuyenGia1/, 1_Gui_ChuyenGia2/", "Gửi email kèm tệp", "30 phút"),
    ("C1", "Mỗi chuyên gia", "Viết 10 họ = 20 truy vấn tiếng Anh, mỗi truy vấn có mô tả liên quan. Viết TRƯỚC khi xem kết "
     "quả của hệ thống; chỉ mở tệp D sau khi viết xong.", "C1_VietTruyVan_ChuyenGia{1,2}.xlsx", "Điền sheet Queries",
     "3–5 giờ, trong 1–2 tuần"),
    ("C2", "Mỗi chuyên gia (song song với C1)", "Vòng chấm luyện tập: 37 cặp của 2 truy vấn mẫu, chấm độc lập.",
     "C2_LuyenTap_ChamDiem_ChuyenGia{1,2}.xlsx", "Điền cột diem, mau_thuan", "khoảng 40 phút"),
    ("C2b", "Điều phối + hai chuyên gia", "So sánh vòng luyện tập, họp hiệu chỉnh 30–45 phút; ghi lại quy tắc rút ra.",
     "C2_SoSanh_LuyenTap.xlsx (tạo bằng lệnh)",
     "python tools/judging.py practice-score --a <C2 ...1.xlsx> --b <C2 ...2.xlsx> --out annotations/practice", "1 giờ"),
    ("C3", "Điều phối (Claude làm được)", "Nhập truy vấn, kiểm tra các truy vấn bị gắn cờ NO-CONDITIONS (nhờ tác giả viết "
     "lại câu chữ, giữ nguyên nhu cầu), rút thăm train/dev/test một lần, kiểm tra, rồi khóa bộ truy vấn (commit).",
     "data/queries/natural.csv", "python tools/expert_package.py import-queries --dir data/queries/incoming\n"
     "python tools/assign_splits.py\npython tools/check_queries.py", "1 buổi"),
    ("C4", "Điều phối (Claude làm được)", "Chạy xếp hạng 40 truy vấn trên Kaggle GPU với corpus 498 bài đã khóa (dataset "
     "marineir-corpus-498), RUN_PILOT = True; tải kết quả về.", "notebook stage G", "Kaggle: Save & Run All", "30–60 phút"),
    ("C5", "Điều phối (Claude làm được)", "Tạo tệp chấm chính: gộp 10 bài đầu của mọi hệ thống + 3 bài ngẫu nhiên mỗi truy "
     "vấn, trộn, làm mù; mỗi chuyên gia một tệp có cùng các cặp.", "C3_ChamDiem_ChuyenGia{1,2}.xlsx",
     "python tools/judging.py build --run results/<rank run> --depth 10 --background 3 --out <thư mục gửi>", "15 phút"),
    ("C6", "Mỗi chuyên gia", "Chấm độc lập toàn bộ các cặp (ước tính 1.200–1.400 cặp), chia theo nhóm truy vấn.",
     "C3_ChamDiem_ChuyenGia{1,2}.xlsx", "Điền cột diem, mau_thuan", "15–20 giờ, trong 2–3 tuần"),
    ("C7", "Điều phối (Claude làm được)", "Nhập hai tệp, tính kappa có trọng số trước hòa giải, tạo tệp hòa giải.",
     "C4_HoaGiai.xlsx", "python tools/judging.py import --pool annotations/<run>_k10_bg3 --a <C3 ...1> --b <C3 ...2>",
     "15 phút"),
    ("C8", "Hai chuyên gia cùng nhau", "Hòa giải các cặp bất đồng (điền final_grade, final_violation, ly_do).",
     "C4_HoaGiai.xlsx", "Họp trực tiếp/trực tuyến", "2–4 giờ"),
    ("C9", "Điều phối (Claude làm được)", "Nhập kết quả hòa giải, tính chỉ số: nDCG@10, chênh lệch chính M7 − M6 trên họ "
     "truy vấn test (bootstrap theo họ), các so sánh phụ có hiệu chỉnh Holm; phân tích công suất cho nghiên cứu chính; cập "
     "nhật bản thảo.", "results/<evaluation>", "python tools/judging.py import-adjudication --pool ... --xlsx ...\n"
     "python run.py evaluate --run results/<rank run> --pool annotations/<run>_k10_bg3\n"
     "python run.py power --evaluation results/<evaluation>", "1 buổi"),
]
PARTC_DESIGN = [  # item, value
    ("Số truy vấn", "40 = 20 họ × 2 truy vấn (cùng nhu cầu, hai mức cụ thể: loài/nhóm, vùng hẹp/rộng)"),
    ("Phân công viết", "Chuyên gia 1 (nuôi trồng): H01–H10 (shrimp ×7, salmon ×3); Chuyên gia 2 (khai thác): H11–H20 "
                       "(salmon ×3, tuna ×3, capture ×2, general ×2)"),
    ("Chia tập", "Rút thăm theo họ, phân tầng theo stratum: khoảng 10 họ test, 6 train, 4 dev; làm một lần trước mọi lần chạy"),
    ("Corpus", "498 bài đã khóa (checksum trong data/snapshots/pmc_census.json)"),
    ("Hệ thống được gộp", "M1–M8 và các biến thể ablation, trên lưới tham số λ, μ; 10 bài đầu mỗi cấu hình + 3 bài ngẫu nhiên"),
    ("Người chấm", "Hai chuyên gia, chấm độc lập toàn bộ cặp, mù với hệ thống và thứ hạng; hòa giải chung"),
    ("Thang điểm", "0 không liên quan, 1 một phần/không xác định, 2 đủ mọi điều kiện bắt buộc; thêm cờ mâu thuẫn rõ ràng"),
    ("Chỉ số chính (đặt trước)", "Chênh lệch nDCG@10 trung bình theo cặp, M7 − M6, trên truy vấn test có ít nhất một bài "
                                 "được chấm dương; gain 0/1/3; KTC 95% bootstrap 2.000 lần theo họ"),
    ("Báo cáo kèm", "Độ sâu gộp, độ phủ đã chấm ở hạng 10, phân bố điểm, kappa có trọng số trước hòa giải"),
]
PARTC_LETTER = (
    "Kính gửi Anh/Chị,\n\n"
    "Cảm ơn Anh/Chị đã hoàn thành phần gán nhãn vai trò. Phần tiếp theo (Phần C) dùng để đo xem phương pháp xếp hạng mới "
    "có giúp tìm bài báo tốt hơn hay không, với nhu cầu tìm tài liệu thật của chuyên gia. Gói đính kèm gồm:\n"
    "  1. C1_VietTruyVan_ChuyenGia<số>.xlsx: viết 10 họ = 20 truy vấn tiếng Anh, mỗi truy vấn kèm 2–4 câu mô tả bài thế "
    "nào là liên quan đầy đủ hoặc một phần. Xin viết trước khi xem tệp D và trước khi thấy bất kỳ kết quả nào của hệ "
    "thống. Ước tính 3–5 giờ.\n"
    "  2. C2_LuyenTap_ChamDiem_ChuyenGia<số>.xlsx: vòng chấm luyện tập 37 cặp (khoảng 40 phút), làm độc lập; sau đó "
    "chúng ta họp ngắn để thống nhất cách hiểu thang điểm.\n"
    "  3. D_Corpus498_NguonTacGia.xlsx: danh sách 498 bài trong corpus, chỉ mở sau khi đã viết xong truy vấn.\n\n"
    "Hướng dẫn chi tiết nằm ở sheet đầu tiên của mỗi tệp. Xin gửi lại C1 và C2 trước ngày …/…/2027. Sau khi nhận đủ truy "
    "vấn, nhóm sẽ chạy hệ thống và gửi tệp chấm chính (khoảng 1.200–1.400 cặp mỗi người, chấm trong 2–3 tuần).\n\n"
    "Trân trọng,\nPhạm Thị Thu Thúy"
)
