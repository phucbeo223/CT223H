# Phân loại tổn thương da trên HAM10000

**Đối chiếu 13 mô hình và phân tích ViT-B/16, Swin-T, ResNet-50** · CT223H · 17/12/2026

Chưa tìm thấy bài báo dùng đúng cả 13 dòng mô hình của CT223H và so sánh hai mức đóng băng 0% và 80% trên cùng bộ chia. **Bài phù hợp nhất để tham khảo cho ba mô hình đầu là Pınar và cộng sự (2026), Bảng 4.** Bài này so sánh trực tiếp cả ba trên ảnh 224 × 224, cùng bảy lớp và cũng tách dữ liệu theo mã tổn thương.

## 1. Ba bài nên đọc trước

| Bài báo | Điểm trùng với CT223H | Khác biệt cần ghi khi trích dẫn |
|---|---|---|
| Pınar và cộng sự (2026), [A Reproducible and Explainable Deep Learning Framework for Dermoscopic Image Analysis in Skin Cancer](https://doi.org/10.3390/jcm15197422), *Journal of Clinical Medicine*, [Bảng 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC13666333/) | HAM10000, ViT-B/16, Swin-T, ResNet-50 và DenseNet-121. Báo cáo cả Accuracy và Macro-F1. | Sáu bộ phân loại, kiểm định chéo 5 phần theo tổn thương. Nhóm tác giả không tìm thấy khác biệt có ý nghĩa thống kê giữa sáu cấu hình về balanced accuracy (Friedman, p = 0,216). |
| Sajid và cộng sự (2026), [Morphology-guided attention networks for explainable skin cancer detection under clinical uncertainty](https://doi.org/10.3389/fonc.2026.1804329), *Frontiers in Oncology*, [Bảng 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC13097149/pdf/#page=11) | Năm biến thể trùng tên trên HAM10000 gồm ViT-B/16, Swin-Tiny, ResNet-50, EfficientNet-B0 và DenseNet-121. | So sánh 11 mô hình cơ sở với phương pháp đề xuất. Kiểm định chéo 5 phần, tối đa 150 epoch, chọn theo Accuracy xác thực. ConvNeXt-Tiny khác ConvNeXt V2-Tiny. |
| Fraiwan & Faouri (2022), [On the Automatic Detection and Classification of Skin Cancer Using Deep Transfer Learning](https://doi.org/10.3390/s22134963), *Sensors*, mục phương pháp và Bảng 1–3 | So sánh **13 mô hình** trên 10.015 ảnh thuộc 7 lớp. Bài viết dùng tên “HAM1000” trong phần mô tả bộ dữ liệu. | Danh sách CNN có DenseNet-201, MobileNetV2, DarkNet-53… Các tỷ lệ học/xác thực là 70/30, 80/20 và 90/10. Con số 80% ở đây là tỷ lệ dữ liệu học. |

**Đối chiếu trực tiếp với Bảng 4 của Pınar và cộng sự.** Hai cột đầu là trung bình 5 phần trong bài báo. Hai cột cuối là một lần chia cố định của CT223H, cho phép cập nhật toàn bộ tham số.

| Mô hình | Accuracy bài báo | Macro-F1 bài báo | Accuracy CT223H | Macro-F1 CT223H |
|---|---:|---:|---:|---:|
| ViT-B/16 | 73,20% | 59,60% | 83,43% | 68,96% |
| Swin-T | 72,60% | 59,40% | 82,12% | 70,60% |
| ResNet-50 | 70,90% | 58,50% | 80,91% | 66,96% |

Trong ba mô hình, ViT-B/16 đứng đầu về Accuracy ở cả hai thí nghiệm. Thứ tự Macro-F1 thay đổi giữa ViT và Swin. Cách chia dữ liệu, hàm mất mát và tiêu chí chọn mô hình khác nhau nên không thể dùng chênh lệch giữa hai nghiên cứu để kết luận phương pháp nào tốt hơn.

## 2. Nguồn cho từng dòng trong bảng dự án

Thứ tự theo [skin-comparison.csv](web/docs/skin-comparison.csv). “Trực tiếp” nghĩa là bài báo thử đúng biến thể trên HAM10000 cho phân loại 7 lớp. Trọng số ban đầu, mã nguồn và quy trình huấn luyện vẫn có thể khác. Hai dòng EfficientNet-B0 là hai cách triển khai cùng kiến trúc.

| STT | Mô hình CT223H | Bài báo và vị trí đối chiếu | Mức phù hợp |
|---:|---|---|---|
| 1 | ViT-B/16 | [Pınar và cộng sự, Bảng 4](https://doi.org/10.3390/jcm15197422) và [Aydemir, 2026](https://doi.org/10.56158/jcbcm.2026.1.01.5) | Trực tiếp |
| 2 | Swin-T | [Pınar và cộng sự, Bảng 4](https://doi.org/10.3390/jcm15197422) và [Aydemir, 2026](https://doi.org/10.56158/jcbcm.2026.1.01.5) | Trực tiếp. Aydemir so sánh cả Swin-T và ViT-B/16. |
| 3 | ResNet-50 | [Pınar và cộng sự, Bảng 4](https://doi.org/10.3390/jcm15197422) và [Sajid và cộng sự, Bảng 3](https://doi.org/10.3389/fonc.2026.1804329) | Trực tiếp |
| 4 | ConvNeXt V2-Tiny | [Bipin và cộng sự, 2026, nhánh CNN](https://www.svedbergopen.com/index.php/ijaiml/article/download/2347/1484#page=5) | Đúng biến thể trong hệ thống kết hợp với ViT-B/16 và tiền xử lý bằng GAN. Không gán điểm của toàn hệ thống cho riêng nhánh CNN. |
| 5 | EfficientNet-B0 | [Sajid và cộng sự, Bảng 3](https://doi.org/10.3389/fonc.2026.1804329) | Trực tiếp |
| 6 | EfficientNet-B0 (legacy) | [Gessert và cộng sự, 2020, MethodsX](https://doi.org/10.1016/j.mex.2020.100864) và [mã nguồn](https://github.com/ngessert/isic2019) | Nguồn triển khai. Công trình gốc dùng tổ hợp nhiều mô hình và độ phân giải cho ISIC 2019. CT223H chỉ lấy B0 và điều chỉnh cho 7 lớp. |
| 7 | EfficientNetV2-L | [Roy & Islam, 2026, Comparative Analysis of Transfer Learning Models](https://doi.org/10.2991/978-94-6239-664-7_97) | Trực tiếp. Bài thử sáu mô hình trên HAM10000. |
| 8 | DenseNet-121 | [Pınar và cộng sự, Bảng 4](https://doi.org/10.3390/jcm15197422) và [Sajid và cộng sự, Bảng 3](https://doi.org/10.3389/fonc.2026.1804329) | Trực tiếp |
| 9 | MobileNetV4-Conv-Small | [A Multi-Domain Benchmark of Pretrained Vision Architectures](https://www.mdpi.com/2075-4418/16/23/4111) và [bài gốc về MobileNetV4](https://arxiv.org/abs/2404.10518) | Cùng họ. Nghiên cứu dùng Hybrid-Medium trên DermaMNIST có nguồn từ HAM10000. Chưa xác minh được bản Conv-Small trên đúng bài toán. |
| 10 | MobileNetV3-Small | [Georgiadis và cộng sự, 2025, Bảng 4](https://www.mdpi.com/2075-4418/15/3/352) | Trực tiếp. Xem dòng HAM10000 khi học riêng từng bộ dữ liệu. |
| 11 | YOLO26n-cls | [Vu và cộng sự, 2026, bản thảo arXiv](https://arxiv.org/abs/2610.08570) | Cùng họ. YOLO26n-seg dự đoán lớp và mặt nạ tổn thương. Chưa xác minh được bài dùng bản n-cls trên HAM10000. |
| 12 | YOLO11n-cls | [Wicaksana và cộng sự, 2025](https://doi.org/10.25139/inform.v10i1.9310), [bảng kết quả ở trang 6 của PDF](https://ejournal.unitomo.ac.id/index.php/inform/article/download/9310/4541/#page=6) | Trực tiếp. Tác giả viết YOLOv11n-cls, thử năm kích thước từ n đến x. |
| 13 | YOLOv8n-cls | [Saha và cộng sự, IEEE HealthCom 2024](https://doi.org/10.1109/HealthCom60970.2024.10880715) | Trực tiếp. Có bản n-cls trong năm biến thể. Điểm cao nhất của bản x-cls không đại diện cho bản n-cls. |

Tổng cộng có **9 dòng đối chiếu trực tiếp**, 1 nhánh trong hệ thống kết hợp, 1 nguồn triển khai và 2 biến thể cùng họ. Phạm vi tra cứu gồm các trang nhà xuất bản, PubMed/PMC, IEEE Xplore và arXiv. Kết quả tìm kiếm chưa loại trừ khả năng có công trình khác chưa được lập chỉ mục.

## 3. Điểm mạnh và hạn chế trên dữ liệu CT223H

Ba dòng đầu theo thứ tự tệp là ViT-B/16, Swin-T và ResNet-50. Nếu xếp theo Macro-F1 ở mức 0%, ba vị trí đầu là Swin-T (70,60%), ViT-B/16 (68,96%) và ConvNeXt V2-Tiny (68,11%).

### Khi cho phép cập nhật toàn bộ tham số

Tập kiểm thử có 990 ảnh của 747 tổn thương. Trong đó 669 ảnh là nốt ruồi tế bào hắc tố (`nv`), chiếm 67,58%. Vì vậy, Accuracy chịu ảnh hưởng lớn từ lớp này. Macro-F1 cho bảy lớp trọng số bằng nhau.

| Mô hình | Đúng tổng | Đúng mel / 102 | Bỏ sót mel | Báo nhầm mel | Precision mel | Recall mel | F1 mel |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT-B/16 | 826 | 58 | 44 | 41 | 58,59% | 56,86% | 57,71% |
| Swin-T | 813 | 80 | 22 | 94 | 45,98% | 78,43% | 57,97% |
| ResNet-50 | 801 | 64 | 38 | 64 | 50,00% | 62,75% | 55,65% |

**ViT-B/16 — đúng nhiều ảnh nhất.** [ViT](https://arxiv.org/abs/2010.11929) chia ảnh 224 × 224 thành 196 ô 16 × 16 và dùng cơ chế chú ý để liên hệ các vùng trên ảnh. Mô hình có Accuracy cao nhất trong 13 dòng và ít báo nhầm melanoma nhất trong ba mô hình. ViT nhận đúng 608 ảnh `nv`, hơn Swin-T 30 ảnh. Tuy nhiên, ViT bỏ sót 44 ảnh melanoma, trong đó 26 ảnh bị gán thành `nv` và 14 thành `bkl`. Với 85,8 triệu tham số, đây cũng là mô hình lớn nhất trong ba ứng viên.

**Swin-T — ít bỏ sót melanoma nhất trong ba mô hình.** [Swin](https://arxiv.org/abs/2103.14030) tính chú ý trong từng cửa sổ rồi dịch cửa sổ giữa các lớp để trao đổi thông tin giữa các vùng. Swin-T có Macro-F1 cao nhất trong 13 dòng. So với ViT, số ảnh melanoma bị bỏ sót giảm một nửa, nhưng số ảnh báo nhầm tăng từ 41 lên 94, trong đó có 64 ảnh `nv`. Vì thế F1 riêng của melanoma chỉ hơn ViT 0,26 điểm phần trăm. Khác biệt rõ hơn ở lớp ung thư biểu mô tế bào đáy (`bcc`), với F1 82,47% so với 65,42% của ViT.

**ResNet-50 — phù hợp làm mốc so sánh khi hạn chế thời gian huấn luyện.** [ResNet](https://arxiv.org/abs/1512.03385) dùng kết nối tắt giúp tối ưu mạng tích chập sâu. Với 23,5 triệu tham số, mô hình hoàn tất 23 epoch trong 23,08 phút, so với 36,56 phút cho 15 epoch của ViT và 45,33 phút cho 17 epoch của Swin. ResNet nhận đúng hơn ViT 6 ảnh melanoma, nhưng báo nhầm thêm 23 ảnh. Cả Accuracy và Macro-F1 đều thấp nhất trong ba mô hình. Thời gian này là tổng thời gian học trên máy dự án, không đo tốc độ dự đoán.

### Khi đóng băng 80% tham số backbone

| Mô hình | Accuracy 0% → 80% | Macro-F1 0% → 80% | Thay đổi Macro-F1 (điểm %) | Bỏ sót mel 0% → 80% | Báo nhầm mel 0% → 80% |
|---|---:|---:|---:|---:|---:|
| ViT-B/16 | 83,43% → 79,39% | 68,96% → 66,84% | −2,13 | 44 → 35 | 41 → 86 |
| Swin-T | 82,12% → 70,20% | 70,60% → 55,09% | −15,51 | 22 → 33 | 94 → 167 |
| ResNet-50 | 80,91% → 70,40% | 66,96% → 49,06% | −17,91 | 38 → 53 | 64 → 88 |

Các chênh lệch được tính trước khi làm tròn. ViT giảm Macro-F1 ít nhất, đồng thời nhận ra thêm 9 ảnh melanoma nhưng báo nhầm thêm 45 ảnh. ResNet giảm Macro-F1 nhiều nhất trong ba mô hình. Với mục tiêu cân bằng bảy lớp, kết quả của lần chạy này ủng hộ Swin-T ở mức 0%.

### Những lỗi chung cần kiểm tra

Trong [102 ảnh melanoma của 61 tổn thương](web/docs/skin-mel-102.csv), cả ba mô hình cùng nhận đúng 45 ảnh và cùng bỏ sót 15 ảnh ở mức 0%. Có 13 ảnh mà cả ba cùng dự đoán `nv`. Đây là nhóm đáng xem xét trước khi thử kết hợp mô hình. Riêng ResNet nhận đúng 6 ảnh mà cả hai Transformer đều bỏ sót.

Trong tệp CSV, `dx` là nhãn thật, các cột `freeze_0` và `freeze_80` là nhãn dự đoán. Lọc `correct_count_0 = 0` để xem 15 ảnh cùng bị bỏ sót. Số ảnh bỏ sót tính theo ảnh, không thể quy đổi trực tiếp thành số người bệnh.

**Giới hạn.** Dự án dùng một bộ chia theo mã tổn thương (8.020 ảnh học, 1.005 ảnh xác thực, 990 ảnh kiểm thử), seed 42 và chọn epoch theo Macro-F1 xác thực. Chưa có đánh giá trên bộ dữ liệu độc lập. Để kiểm tra độ ổn định, nên lặp lại với nhiều seed và kiểm định chéo theo mã tổn thương. Các kết quả hiện tại chỉ mô tả thí nghiệm phân loại ảnh.

**Dữ liệu kiểm tra** · [Quy trình học](web/docs/skin-training.md) · [Kiểm tra bộ chia](web/docs/skin-verification.json) · [Tham số và thời gian](web/docs/skin-before-provenance.json) · [Ma trận nhầm lẫn](web/data.js) · [Mã tính lại chỉ số](thu.py)
