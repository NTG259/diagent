// Đồ thị tri thức đái tháo đường – DiaAgent
// Sinh tự động bởi `python -m ml.export_cypher` từ knowledge/kg_triples.json và documents.json.
// 44 thực thể, 54 quan hệ y khoa, 16 tài liệu.

// 1. Ràng buộc duy nhất (chạy lại không tạo trùng)
CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE;
CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE;

// 2. Tài liệu nguồn
MERGE (d:Document {id: "doc01"}) SET d += {title: "Đái tháo đường là gì và các thể bệnh", topic: "Tổng quan", source: "WHO - Diabetes fact sheet; Bộ Y tế QĐ 5481/QĐ-BYT (2020)", url: "https://www.who.int/news-room/fact-sheets/detail/diabetes", text: "Đái tháo đường (tiểu đường) là bệnh rối loạn chuyển hóa mạn tính, đặc trưng bởi tình trạng tăng glucose máu do thiếu hụt tiết insulin, giảm tác dụng của insulin hoặc cả hai. Đái tháo đường típ 1 do tế bào beta tuyến tụy bị phá hủy, thường dẫn đến thiếu insulin tuyệt đối và hay gặp ở người trẻ. Đái tháo đường típ 2 chiếm khoảng 90% số ca, liên quan chặt chẽ đến thừa cân, ít vận động và đề kháng insulin, tiến triển âm thầm trong nhiều năm. Đái tháo đường thai kỳ là tình trạng tăng glucose máu được phát hiện lần đầu trong thai kỳ, thường ở quý hai hoặc quý ba. Ngoài ra còn các thể đặc biệt do bệnh tụy ngoại tiết, do thuốc hoặc do đột biến gen đơn lẻ. Tăng glucose máu kéo dài gây tổn thương mạch máu và thần kinh, dẫn đến biến chứng ở mắt, thận, tim, não và bàn chân.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc02"}) SET d += {title: "Triệu chứng thường gặp của đái tháo đường", topic: "Triệu chứng", source: "CDC - Diabetes Symptoms", url: "https://www.cdc.gov/diabetes/signs-symptoms/index.html", text: "Các triệu chứng kinh điển của tăng glucose máu gồm tiểu nhiều (kể cả ban đêm), khát nhiều và uống nhiều, ăn nhiều nhưng vẫn sụt cân không rõ nguyên nhân, thường được gọi là bốn nhiều. Người bệnh còn có thể mệt mỏi, nhìn mờ, da khô, tê bì hoặc châm chích ở bàn tay bàn chân, vết thương lâu lành và hay bị nhiễm trùng như nhiễm nấm sinh dục, nhiễm trùng da hoặc nhiễm trùng tiết niệu. Đái tháo đường típ 1 thường khởi phát nhanh trong vài tuần với triệu chứng rõ rệt. Ngược lại, nhiều người mắc đái tháo đường típ 2 không có triệu chứng trong thời gian dài và chỉ phát hiện khi xét nghiệm sức khỏe định kỳ hoặc khi đã có biến chứng, vì vậy sàng lọc chủ động rất quan trọng.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc03"}) SET d += {title: "Tiêu chuẩn chẩn đoán đái tháo đường và tiền đái tháo đường", topic: "Chẩn đoán", source: "ADA Standards of Care in Diabetes 2025, Section 2", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "Theo Hiệp hội Đái tháo đường Hoa Kỳ (ADA) và hướng dẫn của Bộ Y tế, chẩn đoán đái tháo đường khi có một trong các tiêu chí: glucose huyết tương lúc đói (nhịn ăn ít nhất 8 giờ) từ 126 mg/dL (7,0 mmol/L) trở lên; glucose huyết tương 2 giờ sau nghiệm pháp dung nạp 75 g glucose từ 200 mg/dL (11,1 mmol/L) trở lên; HbA1c từ 6,5% (48 mmol/mol) trở lên với xét nghiệm chuẩn hóa; hoặc glucose huyết tương bất kỳ từ 200 mg/dL trở lên kèm triệu chứng tăng glucose máu. Nếu không có triệu chứng rõ, cần xét nghiệm lần hai để khẳng định. Tiền đái tháo đường khi glucose lúc đói 100 đến 125 mg/dL (rối loạn glucose lúc đói), glucose 2 giờ 140 đến 199 mg/dL (rối loạn dung nạp glucose) hoặc HbA1c 5,7% đến 6,4%. Chẩn đoán phải do nhân viên y tế thực hiện dựa trên xét nghiệm tại cơ sở y tế.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc04"}) SET d += {title: "Yếu tố nguy cơ của đái tháo đường típ 2", topic: "Yếu tố nguy cơ", source: "ADA Standards of Care 2025; Bộ Y tế QĐ 5481/QĐ-BYT", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "Các yếu tố làm tăng nguy cơ đái tháo đường típ 2 gồm: thừa cân hoặc béo phì (với người châu Á, BMI từ 23 kg/m2 trở lên đã được xem là thừa cân), béo bụng, tuổi tăng dần, có cha mẹ hoặc anh chị em ruột mắc đái tháo đường, ít vận động thể lực, tăng huyết áp (từ 130/80 mmHg trở lên hoặc đang điều trị), rối loạn lipid máu (HDL dưới 35 mg/dL hoặc triglycerid trên 250 mg/dL), tiền sử đái tháo đường thai kỳ hoặc sinh con nặng trên 4 kg, hội chứng buồng trứng đa nang, bệnh tim mạch do xơ vữa, hút thuốc lá và chế độ ăn nhiều đồ uống có đường, thực phẩm chế biến sẵn. Tiền đái tháo đường là yếu tố nguy cơ mạnh nhất cho thấy khả năng tiến triển thành đái tháo đường nếu không can thiệp.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc05"}) SET d += {title: "Khi nào nên sàng lọc đái tháo đường", topic: "Sàng lọc", source: "ADA Standards of Care 2025; Bộ Y tế QĐ 5481/QĐ-BYT", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "ADA khuyến nghị sàng lọc đái tháo đường típ 2 cho mọi người trưởng thành từ 35 tuổi, và sàng lọc sớm hơn ở người thừa cân (BMI từ 23 kg/m2 với người châu Á) có thêm ít nhất một yếu tố nguy cơ. Hướng dẫn của Bộ Y tế Việt Nam khuyến cáo sàng lọc ở người từ 45 tuổi trở lên hoặc người có BMI từ 23 kg/m2 kèm một yếu tố nguy cơ. Có thể dùng glucose huyết tương lúc đói, HbA1c hoặc nghiệm pháp dung nạp glucose. Nếu kết quả bình thường nên lặp lại ít nhất mỗi 3 năm; người có tiền đái tháo đường nên xét nghiệm lại hằng năm. Các công cụ ước tính nguy cơ dựa trên bảng hỏi giúp chọn người cần xét nghiệm nhưng không thay thế xét nghiệm máu.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc06"}) SET d += {title: "Chế độ ăn cho người đái tháo đường và tiền đái tháo đường", topic: "Dinh dưỡng", source: "CDC - Diabetes Meal Planning; ADA Standards of Care 2025, Section 5", url: "https://www.cdc.gov/diabetes/healthy-eating/diabetes-meal-planning.html", text: "Không có một chế độ ăn duy nhất cho mọi người; kế hoạch ăn nên được cá thể hóa. Phương pháp đĩa ăn là cách đơn giản: một nửa đĩa là rau không tinh bột, một phần tư là chất đạm nạc như cá, thịt gia cầm bỏ da, đậu phụ, trứng, và một phần tư là tinh bột ưu tiên ngũ cốc nguyên hạt như gạo lứt, yến mạch, khoai. Nên hạn chế đồ uống có đường, nước ngọt, bánh kẹo, tinh bột tinh chế và thực phẩm chế biến sẵn; ưu tiên nước lọc. Ăn đúng giờ, chia bữa hợp lý, kiểm soát khẩu phần tinh bột giúp glucose máu ổn định hơn. Nên tăng chất xơ từ rau, đậu và trái cây nguyên quả thay vì nước ép. Rượu bia nếu dùng phải hạn chế và không uống lúc đói vì có thể gây hạ glucose máu ở người dùng insulin hoặc sulfonylurea.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc07"}) SET d += {title: "Hoạt động thể lực cho người đái tháo đường", topic: "Vận động", source: "ADA Standards of Care 2025, Section 5", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "Người trưởng thành mắc hoặc có nguy cơ đái tháo đường nên vận động ít nhất 150 phút mỗi tuần với cường độ vừa phải như đi bộ nhanh, đạp xe, bơi, chia thành ít nhất 3 ngày và không nghỉ quá 2 ngày liên tiếp. Nên tập thêm bài tập sức bền cơ (kháng lực) 2 đến 3 buổi mỗi tuần vào các ngày không liên tiếp. Cứ mỗi 30 phút ngồi lâu nên đứng dậy vận động nhẹ vài phút. Vận động giúp tăng nhạy cảm insulin, giảm glucose máu, giảm cân và cải thiện huyết áp. Người đang dùng insulin hoặc thuốc kích thích tiết insulin nên kiểm tra glucose máu trước và sau khi tập, mang theo đồ ăn có đường để xử trí hạ glucose máu. Người có biến chứng tim mạch, võng mạc hoặc bàn chân nên hỏi bác sĩ trước khi bắt đầu chương trình tập cường độ cao.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc08"}) SET d += {title: "Phòng ngừa đái tháo đường típ 2 bằng thay đổi lối sống", topic: "Phòng ngừa", source: "NIDDK - Diabetes Prevention Program (DPP); Knowler et al., NEJM 2002", url: "https://www.niddk.nih.gov/about-niddk/research-areas/diabetes/diabetes-prevention-program-dpp", text: "Nghiên cứu Chương trình Phòng ngừa Đái tháo đường (DPP) cho thấy ở người có tiền đái tháo đường, can thiệp lối sống tích cực với mục tiêu giảm khoảng 7% cân nặng và vận động 150 phút mỗi tuần làm giảm 58% nguy cơ tiến triển thành đái tháo đường típ 2 so với nhóm chứng, và giảm 71% ở người từ 60 tuổi trở lên. Hiệu quả của can thiệp lối sống cao hơn so với dùng metformin trong cùng nghiên cứu. Những thay đổi nhỏ nhưng duy trì đều đặn như giảm đồ uống có đường, tăng rau xanh, đi bộ hằng ngày, ngủ đủ giấc và bỏ thuốc lá đều có ích. Đặt mục tiêu nhỏ, theo dõi cân nặng và nhận hỗ trợ từ gia đình hoặc nhóm cộng đồng giúp duy trì thói quen lâu dài.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc09"}) SET d += {title: "Mục tiêu kiểm soát glucose máu và theo dõi tại nhà", topic: "Theo dõi", source: "ADA Standards of Care 2025, Section 6", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "Với đa số người trưởng thành mắc đái tháo đường không mang thai, mục tiêu HbA1c thường là dưới 7%, glucose mao mạch trước ăn từ 80 đến 130 mg/dL và đỉnh glucose sau ăn 1 đến 2 giờ dưới 180 mg/dL. Mục tiêu có thể chặt hơn hoặc nới lỏng hơn tùy tuổi, bệnh kèm, nguy cơ hạ glucose máu và do bác sĩ quyết định. HbA1c nên được xét nghiệm ít nhất 2 lần mỗi năm khi đạt mục tiêu ổn định và mỗi 3 tháng khi thay đổi điều trị hoặc chưa đạt mục tiêu. Tự theo dõi glucose máu tại nhà bằng máy đo hoặc thiết bị đo liên tục (CGM) giúp người bệnh hiểu ảnh hưởng của bữa ăn, vận động và thuốc. Nên ghi nhật ký kết quả để trao đổi với nhân viên y tế.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc10"}) SET d += {title: "Hạ glucose máu: nhận biết và xử trí", topic: "Cấp cứu", source: "ADA Standards of Care 2025, Section 6; CDC - Low Blood Sugar", url: "https://www.cdc.gov/diabetes/about/low-blood-sugar-hypoglycemia.html", text: "Hạ glucose máu khi glucose dưới 70 mg/dL (3,9 mmol/L); dưới 54 mg/dL là hạ glucose máu có ý nghĩa lâm sàng. Dấu hiệu gồm run tay, vã mồ hôi, hồi hộp, đói cồn cào, chóng mặt, lo lắng, nhìn mờ, lú lẫn; nặng có thể co giật hoặc mất ý thức. Khi còn tỉnh, áp dụng quy tắc 15-15: dùng 15 gam carbohydrate hấp thu nhanh (khoảng nửa ly nước trái cây, nước ngọt có đường hoặc 3 đến 4 viên glucose), kiểm tra lại sau 15 phút và lặp lại nếu vẫn dưới 70 mg/dL, sau đó ăn bữa nhẹ. Nếu người bệnh lơ mơ, không nuốt được hoặc mất ý thức thì không cho ăn uống qua miệng, gọi cấp cứu 115 ngay; người nhà được hướng dẫn có thể dùng glucagon. Hạ glucose máu thường gặp ở người dùng insulin hoặc sulfonylurea.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc11"}) SET d += {title: "Biến chứng cấp tính: nhiễm toan ceton và tăng áp lực thẩm thấu", topic: "Cấp cứu", source: "ADA Standards of Care 2025, Section 16; Bộ Y tế QĐ 5481/QĐ-BYT", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "Nhiễm toan ceton do đái tháo đường (DKA) thường gặp ở típ 1, xảy ra khi thiếu insulin nặng: glucose máu tăng cao, cơ thể phân hủy mỡ tạo thể ceton. Dấu hiệu gồm khát và tiểu nhiều tăng lên, buồn nôn, nôn, đau bụng, thở nhanh sâu, hơi thở có mùi trái cây, mệt lả, lơ mơ. Tình trạng tăng glucose máu tăng áp lực thẩm thấu (HHS) hay gặp ở người cao tuổi mắc típ 2 với glucose máu rất cao, mất nước nặng và rối loạn ý thức. Cả hai là cấp cứu nội khoa, cần đến cơ sở y tế ngay hoặc gọi 115, không tự xử trí tại nhà. Nguy cơ tăng khi nhiễm trùng, bỏ thuốc hoặc insulin, uống không đủ nước.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc12"}) SET d += {title: "Biến chứng mạn tính và khám định kỳ", topic: "Biến chứng", source: "ADA Standards of Care 2025, Sections 10-12; WHO fact sheet", url: "https://www.who.int/news-room/fact-sheets/detail/diabetes", text: "Tăng glucose máu kéo dài gây biến chứng mạch máu nhỏ gồm bệnh võng mạc (có thể dẫn đến mù lòa), bệnh thận do đái tháo đường (có thể dẫn đến suy thận) và bệnh thần kinh ngoại biên; cùng biến chứng mạch máu lớn như bệnh mạch vành, đột quỵ và bệnh động mạch ngoại biên. Người bệnh nên khám mắt có soi đáy mắt khi chẩn đoán típ 2 và định kỳ hằng năm hoặc theo chỉ định, xét nghiệm tỉ số albumin/creatinin niệu và mức lọc cầu thận (eGFR) ít nhất mỗi năm, khám bàn chân mỗi lần tái khám và đánh giá toàn diện mỗi năm. Kiểm soát tốt glucose máu, huyết áp, mỡ máu và bỏ thuốc lá làm giảm đáng kể nguy cơ biến chứng.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc13"}) SET d += {title: "Thông tin chung về thuốc điều trị đái tháo đường", topic: "Thuốc", source: "ADA Standards of Care 2025, Section 9; Bộ Y tế QĐ 5481/QĐ-BYT", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "Điều trị đái tháo đường típ 2 luôn dựa trên nền tảng thay đổi lối sống. Metformin thường được dùng là lựa chọn ban đầu cho nhiều người bệnh nếu không có chống chỉ định. Thuốc ức chế SGLT2 hoặc thuốc đồng vận thụ thể GLP-1 được ưu tiên ở người có bệnh tim mạch do xơ vữa, suy tim hoặc bệnh thận mạn, độc lập với HbA1c. Insulin là điều trị bắt buộc với đái tháo đường típ 1 và cần thiết ở nhiều người típ 2 khi glucose máu rất cao hoặc các thuốc khác không đủ hiệu quả. Việc lựa chọn thuốc, liều lượng và thay đổi liều phải do bác sĩ quyết định dựa trên khám lâm sàng và xét nghiệm. Người bệnh không tự ý tăng, giảm hoặc ngừng thuốc, không dùng thuốc theo lời khuyên trên mạng.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc14"}) SET d += {title: "Chăm sóc bàn chân cho người đái tháo đường", topic: "Chăm sóc", source: "CDC - Diabetes and Your Feet; ADA Standards of Care 2025, Section 12", url: "https://www.cdc.gov/diabetes/diabetes-complications/diabetes-and-your-feet.html", text: "Tổn thương thần kinh và giảm tưới máu khiến người đái tháo đường dễ bị loét bàn chân mà không cảm thấy đau. Nên kiểm tra bàn chân mỗi ngày để phát hiện vết xước, phồng rộp, vết đỏ hoặc sưng; rửa chân bằng nước ấm và lau khô kẽ ngón; dùng kem dưỡng nhưng không bôi vào kẽ ngón. Mang giày vừa vặn, tất sạch, không đi chân đất; cắt móng thẳng, không tự cắt chai chân. Khi có vết loét, vết thương lâu lành, đổi màu da hoặc sưng nóng cần đến cơ sở y tế sớm. Bỏ thuốc lá và kiểm soát glucose máu giúp giảm nguy cơ cắt cụt chi.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc15"}) SET d += {title: "Đái tháo đường thai kỳ", topic: "Thai kỳ", source: "ADA Standards of Care 2025, Section 15", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "Đái tháo đường thai kỳ thường được sàng lọc ở tuần thai 24 đến 28 bằng nghiệm pháp dung nạp glucose 75 g. Kiểm soát glucose máu tốt giúp giảm nguy cơ thai to, sinh non, tiền sản giật và hạ glucose máu ở trẻ sơ sinh. Điều trị bắt đầu bằng dinh dưỡng hợp lý, vận động phù hợp và tự theo dõi glucose máu; insulin là thuốc được ưu tiên khi cần dùng thuốc. Phụ nữ từng mắc đái tháo đường thai kỳ có nguy cơ cao mắc đái tháo đường típ 2 về sau, nên xét nghiệm lại sau sinh 4 đến 12 tuần và định kỳ ít nhất mỗi 3 năm.", source_type: "manual", reviewed: true};
MERGE (d:Document {id: "doc16"}) SET d += {title: "Huyết áp, mỡ máu và thuốc lá ở người đái tháo đường", topic: "Tim mạch", source: "ADA Standards of Care 2025, Section 10", url: "https://diabetesjournals.org/care/issue/48/Supplement_1", text: "Bệnh tim mạch là nguyên nhân tử vong hàng đầu ở người đái tháo đường. Mục tiêu huyết áp cho đa số người bệnh là dưới 130/80 mmHg nếu đạt được an toàn. Nên đo huyết áp mỗi lần khám, giảm muối, tăng rau quả, duy trì cân nặng hợp lý và vận động đều. Xét nghiệm mỡ máu khi chẩn đoán và định kỳ; nhiều người bệnh được bác sĩ chỉ định statin để giảm nguy cơ tim mạch. Hút thuốc lá làm tăng mạnh nguy cơ biến chứng tim mạch, thận và bàn chân; bỏ thuốc lá là một trong những can thiệp hiệu quả nhất và nên được hỗ trợ bằng tư vấn chuyên môn.", source_type: "manual", reviewed: true};

// 3. Thực thể (nhãn chung Entity + nhãn theo loại)
MERGE (n:Entity {name: "Đái tháo đường"}) SET n:Disease, n.type = "Disease", n.aliases = ["tiểu đường", "đái tháo đường", "diabetes"];
MERGE (n:Entity {name: "Đái tháo đường típ 1"}) SET n:Disease, n.type = "Disease", n.aliases = ["típ 1", "tuýp 1", "type 1"];
MERGE (n:Entity {name: "Đái tháo đường típ 2"}) SET n:Disease, n.type = "Disease", n.aliases = ["típ 2", "tuýp 2", "type 2"];
MERGE (n:Entity {name: "Đái tháo đường thai kỳ"}) SET n:Disease, n.type = "Disease", n.aliases = ["thai kỳ", "mang thai", "bầu"];
MERGE (n:Entity {name: "Tiền đái tháo đường"}) SET n:Condition, n.type = "Condition", n.aliases = ["tiền tiểu đường", "tiền đái tháo đường", "prediabetes"];
MERGE (n:Entity {name: "Tiểu nhiều"}) SET n:Symptom, n.type = "Symptom", n.aliases = ["tiểu nhiều", "đi tiểu nhiều", "tiểu đêm"];
MERGE (n:Entity {name: "Khát nhiều"}) SET n:Symptom, n.type = "Symptom", n.aliases = ["khát", "uống nhiều", "khát nước"];
MERGE (n:Entity {name: "Sụt cân không rõ nguyên nhân"}) SET n:Symptom, n.type = "Symptom", n.aliases = ["sụt cân", "gầy nhanh", "giảm cân nhanh"];
MERGE (n:Entity {name: "Mệt mỏi"}) SET n:Symptom, n.type = "Symptom", n.aliases = ["mệt mỏi", "mệt"];
MERGE (n:Entity {name: "Nhìn mờ"}) SET n:Symptom, n.type = "Symptom", n.aliases = ["nhìn mờ", "mờ mắt"];
MERGE (n:Entity {name: "Vết thương lâu lành"}) SET n:Symptom, n.type = "Symptom", n.aliases = ["lâu lành", "vết thương"];
MERGE (n:Entity {name: "Tê bì bàn chân"}) SET n:Symptom, n.type = "Symptom", n.aliases = ["tê bì", "tê chân", "châm chích"];
MERGE (n:Entity {name: "Thừa cân béo phì"}) SET n:RiskFactor, n.type = "RiskFactor", n.aliases = ["béo phì", "thừa cân", "bmi", "béo bụng"];
MERGE (n:Entity {name: "Ít vận động"}) SET n:RiskFactor, n.type = "RiskFactor", n.aliases = ["ít vận động", "lười vận động", "ngồi nhiều"];
MERGE (n:Entity {name: "Tiền sử gia đình"}) SET n:RiskFactor, n.type = "RiskFactor", n.aliases = ["gia đình", "di truyền", "bố mẹ"];
MERGE (n:Entity {name: "Tuổi cao"}) SET n:RiskFactor, n.type = "RiskFactor", n.aliases = ["tuổi", "người cao tuổi", "lớn tuổi"];
MERGE (n:Entity {name: "Tăng huyết áp"}) SET n:RiskFactor, n.type = "RiskFactor", n.aliases = ["huyết áp", "cao huyết áp", "tăng huyết áp"];
MERGE (n:Entity {name: "Rối loạn lipid máu"}) SET n:RiskFactor, n.type = "RiskFactor", n.aliases = ["mỡ máu", "cholesterol", "lipid", "triglycerid"];
MERGE (n:Entity {name: "Hút thuốc lá"}) SET n:RiskFactor, n.type = "RiskFactor", n.aliases = ["hút thuốc", "thuốc lá"];
MERGE (n:Entity {name: "Đồ uống có đường"}) SET n:RiskFactor, n.type = "RiskFactor", n.aliases = ["nước ngọt", "đồ uống có đường", "trà sữa"];
MERGE (n:Entity {name: "Glucose huyết tương lúc đói"}) SET n:Test, n.type = "Test", n.aliases = ["đường huyết đói", "glucose đói", "lúc đói", "fpg"];
MERGE (n:Entity {name: "HbA1c"}) SET n:Test, n.type = "Test", n.aliases = ["hba1c", "a1c", "đường huyết trung bình"];
MERGE (n:Entity {name: "Nghiệm pháp dung nạp glucose"}) SET n:Test, n.type = "Test", n.aliases = ["ogtt", "dung nạp glucose", "nghiệm pháp"];
MERGE (n:Entity {name: "Glucose máu bất kỳ"}) SET n:Test, n.type = "Test", n.aliases = ["đường huyết bất kỳ", "glucose bất kỳ"];
MERGE (n:Entity {name: "Hạ glucose máu"}) SET n:AcuteComplication, n.type = "AcuteComplication", n.aliases = ["hạ đường huyết", "hạ glucose", "tụt đường"];
MERGE (n:Entity {name: "Nhiễm toan ceton"}) SET n:AcuteComplication, n.type = "AcuteComplication", n.aliases = ["nhiễm toan ceton", "dka", "ceton"];
MERGE (n:Entity {name: "Tăng áp lực thẩm thấu"}) SET n:AcuteComplication, n.type = "AcuteComplication", n.aliases = ["hhs", "tăng áp lực thẩm thấu"];
MERGE (n:Entity {name: "Bệnh võng mạc"}) SET n:ChronicComplication, n.type = "ChronicComplication", n.aliases = ["võng mạc", "mắt", "mù"];
MERGE (n:Entity {name: "Bệnh thận do đái tháo đường"}) SET n:ChronicComplication, n.type = "ChronicComplication", n.aliases = ["thận", "suy thận", "albumin niệu"];
MERGE (n:Entity {name: "Bệnh thần kinh ngoại biên"}) SET n:ChronicComplication, n.type = "ChronicComplication", n.aliases = ["thần kinh", "biến chứng thần kinh"];
MERGE (n:Entity {name: "Bệnh tim mạch"}) SET n:ChronicComplication, n.type = "ChronicComplication", n.aliases = ["tim mạch", "đột quỵ", "nhồi máu"];
MERGE (n:Entity {name: "Loét bàn chân"}) SET n:ChronicComplication, n.type = "ChronicComplication", n.aliases = ["bàn chân", "loét", "cắt cụt"];
MERGE (n:Entity {name: "Chế độ ăn lành mạnh"}) SET n:Intervention, n.type = "Intervention", n.aliases = ["ăn uống", "chế độ ăn", "dinh dưỡng", "ăn gì", "thực đơn", "đĩa ăn"];
MERGE (n:Entity {name: "Vận động thể lực"}) SET n:Intervention, n.type = "Intervention", n.aliases = ["vận động", "tập thể dục", "tập luyện", "đi bộ"];
MERGE (n:Entity {name: "Giảm cân"}) SET n:Intervention, n.type = "Intervention", n.aliases = ["giảm cân"];
MERGE (n:Entity {name: "Tự theo dõi glucose máu"}) SET n:Intervention, n.type = "Intervention", n.aliases = ["máy đo", "theo dõi đường huyết", "cgm", "tự theo dõi"];
MERGE (n:Entity {name: "Bỏ thuốc lá"}) SET n:Intervention, n.type = "Intervention", n.aliases = ["bỏ thuốc"];
MERGE (n:Entity {name: "Chăm sóc bàn chân"}) SET n:Intervention, n.type = "Intervention", n.aliases = ["chăm sóc bàn chân", "kiểm tra bàn chân"];
MERGE (n:Entity {name: "Khám định kỳ"}) SET n:Intervention, n.type = "Intervention", n.aliases = ["khám định kỳ", "tái khám", "sàng lọc"];
MERGE (n:Entity {name: "Metformin"}) SET n:Drug, n.type = "Drug", n.aliases = ["metformin"];
MERGE (n:Entity {name: "Insulin"}) SET n:Drug, n.type = "Drug", n.aliases = ["insulin"];
MERGE (n:Entity {name: "Ức chế SGLT2"}) SET n:Drug, n.type = "Drug", n.aliases = ["sglt2"];
MERGE (n:Entity {name: "Đồng vận GLP-1"}) SET n:Drug, n.type = "Drug", n.aliases = ["glp-1", "glp1"];
MERGE (n:Entity {name: "Quy tắc 15-15"}) SET n:Guideline, n.type = "Guideline", n.aliases = ["15-15", "15 gam"];

// 4. Liên kết thực thể -> tài liệu hỗ trợ
MATCH (n:Entity {name: "Đái tháo đường"}), (d:Document {id: "doc01"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Đái tháo đường típ 1"}), (d:Document {id: "doc01"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Đái tháo đường típ 2"}), (d:Document {id: "doc01"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Đái tháo đường típ 2"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Đái tháo đường thai kỳ"}), (d:Document {id: "doc15"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tiền đái tháo đường"}), (d:Document {id: "doc03"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tiền đái tháo đường"}), (d:Document {id: "doc08"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tiểu nhiều"}), (d:Document {id: "doc02"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Khát nhiều"}), (d:Document {id: "doc02"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Sụt cân không rõ nguyên nhân"}), (d:Document {id: "doc02"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Mệt mỏi"}), (d:Document {id: "doc02"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Nhìn mờ"}), (d:Document {id: "doc02"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Vết thương lâu lành"}), (d:Document {id: "doc02"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Vết thương lâu lành"}), (d:Document {id: "doc14"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tê bì bàn chân"}), (d:Document {id: "doc02"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tê bì bàn chân"}), (d:Document {id: "doc12"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Thừa cân béo phì"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Ít vận động"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Ít vận động"}), (d:Document {id: "doc07"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tiền sử gia đình"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tuổi cao"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tuổi cao"}), (d:Document {id: "doc05"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tăng huyết áp"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tăng huyết áp"}), (d:Document {id: "doc16"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Rối loạn lipid máu"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Rối loạn lipid máu"}), (d:Document {id: "doc16"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Hút thuốc lá"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Hút thuốc lá"}), (d:Document {id: "doc16"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Đồ uống có đường"}), (d:Document {id: "doc04"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Đồ uống có đường"}), (d:Document {id: "doc06"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Glucose huyết tương lúc đói"}), (d:Document {id: "doc03"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "HbA1c"}), (d:Document {id: "doc03"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "HbA1c"}), (d:Document {id: "doc09"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Nghiệm pháp dung nạp glucose"}), (d:Document {id: "doc03"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Nghiệm pháp dung nạp glucose"}), (d:Document {id: "doc15"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Glucose máu bất kỳ"}), (d:Document {id: "doc03"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Hạ glucose máu"}), (d:Document {id: "doc10"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Nhiễm toan ceton"}), (d:Document {id: "doc11"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tăng áp lực thẩm thấu"}), (d:Document {id: "doc11"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Bệnh võng mạc"}), (d:Document {id: "doc12"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Bệnh thận do đái tháo đường"}), (d:Document {id: "doc12"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Bệnh thần kinh ngoại biên"}), (d:Document {id: "doc12"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Bệnh tim mạch"}), (d:Document {id: "doc12"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Bệnh tim mạch"}), (d:Document {id: "doc16"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Loét bàn chân"}), (d:Document {id: "doc14"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Chế độ ăn lành mạnh"}), (d:Document {id: "doc06"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Vận động thể lực"}), (d:Document {id: "doc07"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Giảm cân"}), (d:Document {id: "doc08"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Tự theo dõi glucose máu"}), (d:Document {id: "doc09"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Bỏ thuốc lá"}), (d:Document {id: "doc16"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Chăm sóc bàn chân"}), (d:Document {id: "doc14"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Khám định kỳ"}), (d:Document {id: "doc05"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Khám định kỳ"}), (d:Document {id: "doc12"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Metformin"}), (d:Document {id: "doc13"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Insulin"}), (d:Document {id: "doc13"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Insulin"}), (d:Document {id: "doc10"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Ức chế SGLT2"}), (d:Document {id: "doc13"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Đồng vận GLP-1"}), (d:Document {id: "doc13"}) MERGE (n)-[:DESCRIBED_IN]->(d);
MATCH (n:Entity {name: "Quy tắc 15-15"}), (d:Document {id: "doc10"}) MERGE (n)-[:DESCRIBED_IN]->(d);

// 5. Quan hệ y khoa
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Đái tháo đường típ 1"}) MERGE (a)-[r:HAS_TYPE]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:HAS_TYPE]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Đái tháo đường thai kỳ"}) MERGE (a)-[r:HAS_TYPE]->(b);
MATCH (a:Entity {name: "Tiền đái tháo đường"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:PROGRESSES_TO]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Tiểu nhiều"}) MERGE (a)-[r:HAS_SYMPTOM]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Khát nhiều"}) MERGE (a)-[r:HAS_SYMPTOM]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Sụt cân không rõ nguyên nhân"}) MERGE (a)-[r:HAS_SYMPTOM]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Mệt mỏi"}) MERGE (a)-[r:HAS_SYMPTOM]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Nhìn mờ"}) MERGE (a)-[r:HAS_SYMPTOM]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Vết thương lâu lành"}) MERGE (a)-[r:HAS_SYMPTOM]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Tê bì bàn chân"}) MERGE (a)-[r:HAS_SYMPTOM]->(b);
MATCH (a:Entity {name: "Thừa cân béo phì"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b) SET r += {note: "BMI ≥ 23 kg/m2 ở người châu Á"};
MATCH (a:Entity {name: "Ít vận động"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b);
MATCH (a:Entity {name: "Tiền sử gia đình"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b);
MATCH (a:Entity {name: "Tuổi cao"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b) SET r += {note: "ADA sàng lọc từ 35 tuổi"};
MATCH (a:Entity {name: "Tăng huyết áp"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b) SET r += {note: "≥ 130/80 mmHg"};
MATCH (a:Entity {name: "Rối loạn lipid máu"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b) SET r += {note: "HDL < 35 hoặc TG > 250 mg/dL"};
MATCH (a:Entity {name: "Hút thuốc lá"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b);
MATCH (a:Entity {name: "Đồ uống có đường"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b);
MATCH (a:Entity {name: "Đái tháo đường thai kỳ"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:INCREASES_RISK]->(b) SET r += {note: "nguy cơ về sau"};
MATCH (a:Entity {name: "Glucose huyết tương lúc đói"}), (b:Entity {name: "Đái tháo đường"}) MERGE (a)-[r:DIAGNOSES]->(b) SET r += {threshold: "≥ 126 mg/dL (7,0 mmol/L)"};
MATCH (a:Entity {name: "Glucose huyết tương lúc đói"}), (b:Entity {name: "Tiền đái tháo đường"}) MERGE (a)-[r:DIAGNOSES]->(b) SET r += {threshold: "100–125 mg/dL"};
MATCH (a:Entity {name: "HbA1c"}), (b:Entity {name: "Đái tháo đường"}) MERGE (a)-[r:DIAGNOSES]->(b) SET r += {threshold: "≥ 6,5%"};
MATCH (a:Entity {name: "HbA1c"}), (b:Entity {name: "Tiền đái tháo đường"}) MERGE (a)-[r:DIAGNOSES]->(b) SET r += {threshold: "5,7–6,4%"};
MATCH (a:Entity {name: "Nghiệm pháp dung nạp glucose"}), (b:Entity {name: "Đái tháo đường"}) MERGE (a)-[r:DIAGNOSES]->(b) SET r += {threshold: "2 giờ ≥ 200 mg/dL"};
MATCH (a:Entity {name: "Nghiệm pháp dung nạp glucose"}), (b:Entity {name: "Tiền đái tháo đường"}) MERGE (a)-[r:DIAGNOSES]->(b) SET r += {threshold: "2 giờ 140–199 mg/dL"};
MATCH (a:Entity {name: "Nghiệm pháp dung nạp glucose"}), (b:Entity {name: "Đái tháo đường thai kỳ"}) MERGE (a)-[r:DIAGNOSES]->(b) SET r += {threshold: "tuần 24–28"};
MATCH (a:Entity {name: "Glucose máu bất kỳ"}), (b:Entity {name: "Đái tháo đường"}) MERGE (a)-[r:DIAGNOSES]->(b) SET r += {threshold: "≥ 200 mg/dL kèm triệu chứng"};
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Hạ glucose máu"}) MERGE (a)-[r:HAS_COMPLICATION]->(b) SET r += {threshold: "< 70 mg/dL"};
MATCH (a:Entity {name: "Đái tháo đường típ 1"}), (b:Entity {name: "Nhiễm toan ceton"}) MERGE (a)-[r:HAS_COMPLICATION]->(b);
MATCH (a:Entity {name: "Đái tháo đường típ 2"}), (b:Entity {name: "Tăng áp lực thẩm thấu"}) MERGE (a)-[r:HAS_COMPLICATION]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Bệnh võng mạc"}) MERGE (a)-[r:HAS_COMPLICATION]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Bệnh thận do đái tháo đường"}) MERGE (a)-[r:HAS_COMPLICATION]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Bệnh thần kinh ngoại biên"}) MERGE (a)-[r:HAS_COMPLICATION]->(b);
MATCH (a:Entity {name: "Đái tháo đường"}), (b:Entity {name: "Bệnh tim mạch"}) MERGE (a)-[r:HAS_COMPLICATION]->(b);
MATCH (a:Entity {name: "Bệnh thần kinh ngoại biên"}), (b:Entity {name: "Loét bàn chân"}) MERGE (a)-[r:LEADS_TO]->(b);
MATCH (a:Entity {name: "Chế độ ăn lành mạnh"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:REDUCES_RISK]->(b);
MATCH (a:Entity {name: "Vận động thể lực"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:REDUCES_RISK]->(b) SET r += {note: "≥ 150 phút/tuần"};
MATCH (a:Entity {name: "Giảm cân"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:REDUCES_RISK]->(b) SET r += {note: "DPP: giảm 7% cân nặng giảm 58% nguy cơ"};
MATCH (a:Entity {name: "Bỏ thuốc lá"}), (b:Entity {name: "Bệnh tim mạch"}) MERGE (a)-[r:REDUCES_RISK]->(b);
MATCH (a:Entity {name: "Chăm sóc bàn chân"}), (b:Entity {name: "Loét bàn chân"}) MERGE (a)-[r:PREVENTS]->(b);
MATCH (a:Entity {name: "Khám định kỳ"}), (b:Entity {name: "Bệnh võng mạc"}) MERGE (a)-[r:DETECTS]->(b) SET r += {note: "soi đáy mắt hằng năm"};
MATCH (a:Entity {name: "Khám định kỳ"}), (b:Entity {name: "Bệnh thận do đái tháo đường"}) MERGE (a)-[r:DETECTS]->(b) SET r += {note: "albumin niệu, eGFR hằng năm"};
MATCH (a:Entity {name: "Tự theo dõi glucose máu"}), (b:Entity {name: "Đái tháo đường"}) MERGE (a)-[r:MONITORS]->(b) SET r += {target: "trước ăn 80–130 mg/dL"};
MATCH (a:Entity {name: "HbA1c"}), (b:Entity {name: "Đái tháo đường"}) MERGE (a)-[r:MONITORS]->(b) SET r += {target: "< 7% với đa số người lớn"};
MATCH (a:Entity {name: "Metformin"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:TREATS]->(b) SET r += {note: "lựa chọn ban đầu thường dùng"};
MATCH (a:Entity {name: "Insulin"}), (b:Entity {name: "Đái tháo đường típ 1"}) MERGE (a)-[r:TREATS]->(b) SET r += {note: "bắt buộc"};
MATCH (a:Entity {name: "Insulin"}), (b:Entity {name: "Đái tháo đường thai kỳ"}) MERGE (a)-[r:TREATS]->(b) SET r += {note: "ưu tiên khi cần thuốc"};
MATCH (a:Entity {name: "Ức chế SGLT2"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:TREATS]->(b) SET r += {note: "ưu tiên khi có bệnh tim/thận"};
MATCH (a:Entity {name: "Đồng vận GLP-1"}), (b:Entity {name: "Đái tháo đường típ 2"}) MERGE (a)-[r:TREATS]->(b) SET r += {note: "ưu tiên khi có bệnh tim mạch"};
MATCH (a:Entity {name: "Insulin"}), (b:Entity {name: "Hạ glucose máu"}) MERGE (a)-[r:MAY_CAUSE]->(b);
MATCH (a:Entity {name: "Quy tắc 15-15"}), (b:Entity {name: "Hạ glucose máu"}) MERGE (a)-[r:MANAGES]->(b);
MATCH (a:Entity {name: "Tăng huyết áp"}), (b:Entity {name: "Bệnh tim mạch"}) MERGE (a)-[r:WORSENS]->(b);
MATCH (a:Entity {name: "Hút thuốc lá"}), (b:Entity {name: "Loét bàn chân"}) MERGE (a)-[r:WORSENS]->(b);

// ---------------------------------------------------------------------------
// Truy vấn mẫu (bỏ dấu // ở đầu dòng để chạy)
// 1) Các yếu tố làm tăng nguy cơ đái tháo đường típ 2
// MATCH (r:Entity)-[:INCREASES_RISK]->(:Entity {name: "Đái tháo đường típ 2"}) RETURN r.name;
// 2) Xét nghiệm nào dùng để chẩn đoán, với ngưỡng bao nhiêu
// MATCH (t:Test)-[d:DIAGNOSES]->(x) RETURN t.name, x.name, d.threshold;
// 3) Toàn bộ lân cận một bước của thực thể Hạ glucose máu
// MATCH (e:Entity {name: "Hạ glucose máu"})-[r]-(n) RETURN e, r, n;
// 4) Tài liệu nguồn hỗ trợ cho thực thể HbA1c
// MATCH (:Entity {name: "HbA1c"})-[:DESCRIBED_IN]->(d:Document) RETURN d.title, d.source, d.url;
// 5) Xem toàn bộ đồ thị
// MATCH (n)-[r]->(m) RETURN n, r, m;
