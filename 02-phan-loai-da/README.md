# CT223H · Bài 02 · Phân loại tổn thương da trên HAM10000

[Mã huấn luyện](SkinCancerViT/skincancer_vit/) · [Test](SkinCancerViT/tests/) · [Bảng so sánh](web/docs/skin-comparison.csv) · [Đối chiếu bài báo](DOI_CHIEU_BAI_BAO.md)

## Kiểm tra kết quả không cần GPU hay bộ ảnh

~~~powershell
python -X utf8 thu.py
python -m unittest test_results -v
~~~

Đã tính lại Accuracy, Macro-F1 và F1 có trọng số từ 26 ma trận trong web/data.js. Cả 13 mô hình ở hai mức đóng băng backbone (0% và 80%) đều khớp CSV trên 990 ảnh mỗi lượt. Đây là kiểm tra số liệu đã lưu, chưa chạy lại huấn luyện hoặc suy luận trên ảnh gốc.

ViT-B/16 đạt Accuracy cao nhất (826/990, 83,43%) nhưng chỉ nhận ra 58/102 ảnh lớp mel. Swin-T dẫn đầu Macro-F1 (70,60%). Cả hai kết quả tốt nhất đều ở mức 0%. Xem [kiểm tra bộ chia](web/docs/skin-verification.json) và [lịch sử epoch](web/docs/skin-history.csv).

## Chạy test mã nguồn

Dùng Python 3.12 trong môi trường riêng. Đã chạy thành công [16 test chính](tests.txt) và [32 test của mô-đun bổ sung](vit-tests.txt) trên môi trường có sẵn.

~~~powershell
cd SkinCancerViT
python -m pip install -r requirements-legacy-papers.txt matplotlib
python -m unittest discover -s tests -v
cd vit_four_algorithms
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~

## Huấn luyện

Đợt 80/10/10 dùng [script chạy trên Windows](SkinCancerViT/scripts/run_801010.py) và [benchmark_801010](SkinCancerViT/skincancer_vit/benchmark_801010.py). Xem [quy trình](web/docs/skin-training.md). Các script gốc giả định máy đã có ảnh HAM10000, bộ chia, cache mô hình và môi trường tương ứng. Nhánh này lược bỏ các tệp đó, trọng số, ảnh minh họa và đầu ra lớn. Các tài liệu bên trong dự án gốc có thể tham chiếu tệp ngoài nhánh.
