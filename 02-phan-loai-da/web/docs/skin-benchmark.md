# Kết quả ngày 17/12/2026 · 13 mô hình trên HAM10000

Mỗi cấu hình được đánh giá trên cùng 990 ảnh. Trong tệp `skin-comparison.csv`, `before` là mức đóng băng 0%, `after` là 80% backbone. Cột `delta_pp` lấy mức 80% trừ 0% theo điểm phần trăm. Trong `skin-summary.csv` và `skin-history.csv`, các chỉ số được ghi dưới dạng tỷ lệ từ 0 đến 1.

| Mô hình | Đóng băng | Epoch chọn / đã chạy | F1 macro xác thực | Accuracy kiểm thử | F1 macro kiểm thử |
| --- | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | 0% | 10/15 | 72,80% | 83,43% | 68,96% |
| ViT-B/16 | 80% | 12/17 | 65,36% | 79,39% | 66,84% |
| Swin-T | 0% | 12/17 | 71,26% | 82,12% | 70,60% |
| Swin-T | 80% | 23/28 | 57,40% | 70,20% | 55,09% |

Ở 0%, ViT-B/16 nhận đúng 826 ảnh, Swin-T đúng 813 ảnh. Với 102 ảnh lớp mel, ViT-B/16 nhận đúng 58 ảnh và gán nhầm 41 ảnh lớp khác thành mel. Swin-T nhận đúng 80 ảnh nhưng gán nhầm 94 ảnh khác thành mel.

Cả 13 mô hình có Macro-F1 cao hơn ở mức 0%. Accuracy giảm ở 12/13 mô hình khi chuyển sang 80%. YOLOv8n-cls là ngoại lệ với Accuracy tăng từ 74,44% lên 75,66%. Đây là quan sát trên một seed và bộ chia cố định.

## Cách đọc 9 chỉ số

- Accuracy là số ảnh đúng chia tổng ảnh. Precision của một lớp là TP/(TP+FP), Recall là TP/(TP+FN), Specificity là TN/(TN+FP).
- F1 từng lớp là 2TP/(2TP+FP+FN). Macro-F1 lấy trung bình 7 lớp, Weighted-F1 cân theo số ảnh thật từng lớp. Các chỉ số macro cho mỗi lớp trọng số bằng nhau.
- ROC-AUC và PR-AUC tính riêng từng lớp so với phần còn lại, rồi lấy trung bình. PR-AUC dùng tích phân hình thang. AP dùng tổng precision có trọng số theo từng bước thay đổi recall.
- Tệp verification ghi phạm vi kiểm tra. Từng ma trận được dựng lại từ các dự đoán, 9 chỉ số được tính lại từ xác suất và đối chiếu với kết quả gốc.

Ảnh ISIC_0024539 có nhãn akiec. ViT-B/16 dự đoán bkl ở cả hai cấu hình, với điểm 99,9982% và 99,61564%. Một điểm dự đoán cao trên ảnh riêng lẻ không bảo đảm dự đoán đó đúng.
