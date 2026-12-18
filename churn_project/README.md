# Dự báo khách hàng rời bỏ — Cell2Cell

Đồ án Học máy so sánh Logistic Regression, Gaussian Naive Bayes, KNN, Decision Tree và Random Forest, sau đó thử thêm Gradient Boosting (HGB, mô hình cuối) và SVM. App Streamlit trình bày kết quả, dự báo cho một khách hoặc một tệp CSV, và dùng K-means để phân nhóm khách cần theo dõi. Mỗi mục trên trang Tổng quan và So sánh mô hình ghi rõ mục đích, cách làm, script tạo ra kết quả, công thức các chỉ số và phần kết quả và ý nghĩa.

## Chạy trên Windows

1. Giải nén dự án và mở thư mục `churn_project`.
2. Chạy `cai_dat.bat` để cài thư viện vào `.venv`. File cài đặt ưu tiên Python 3.13. Bản này cũng đã được kiểm tra trên Python 3.12 với các phiên bản trong `requirements.txt`.
3. Chạy `mo_app.bat`. Ứng dụng mở tại [localhost:8501](http://localhost:8501).
4. Khi cần tạo lại mô hình và biểu đồ, đóng app rồi chạy `huan_luyen.bat`. Script chạy `eda.py`, `train.py`, `scratch_logreg.py`, `svm.py` và `nang_cap_hgb.py` theo thứ tự (khoảng 20-25 phút).

Trong tab **Dự báo hàng loạt**, bấm **Dùng tệp mẫu** để thử với 20.000 khách, hoặc tải lên CSV có cùng các cột đầu vào. `CustomerID` và `Churn` là tùy chọn. App đọc cả CSV dùng dấu phẩy và CSV của Excel dùng dấu chấm phẩy với dấu phẩy thập phân.

## Dữ liệu và đánh giá

**Nguồn:** bộ Cell2Cell, dữ liệu khách hàng thật của một nhà mạng di động ở Mỹ, do Trung tâm Teradata về Quản trị quan hệ khách hàng (Đại học Duke) công bố cho cuộc thi dự báo khách hàng rời bỏ năm 2003. Hai tệp trong `data/` tải nguyên từ Kaggle: [jpacse/datasets-for-churn-telecom](https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom).

- `cell2celltrain.csv`: 51.047 khách × 58 cột, có nhãn `Churn` (14.711 khách rời bỏ = 28,8%). Tệp này được chia 80/20 có phân tầng (`random_state = 42`): 40.837 khách huấn luyện, 10.210 khách kiểm tra.
- `cell2cellholdout.csv`: 20.000 khách, cột `Churn` để trống. Tệp này chỉ dùng để minh họa dự báo hàng loạt, không dùng để đánh giá.

**Mô hình cuối: Gradient Boosting (HGB)**, do `nang_cap_hgb.py` tạo ra. Trên 10.210 khách của tập kiểm tra, tại ngưỡng **0,245**, mô hình đạt:

| Chỉ số | Giá trị |
|---|---|
| ROC-AUC | **0,6836** |
| Recall | **75,97%** |
| Precision | **37,36%** |
| F1 | **0,5009** |
| Lift top 10% | **1,94** |

Ma trận nhầm lẫn: TP 2.235, FP 3.747, FN 707, TN 3.521. Mô hình, tham số và ngưỡng đều được chọn trên dự báo out-of-fold của tập huấn luyện; tập kiểm tra chỉ dùng một lần. Điểm `predict_proba` là điểm nguy cơ. Mốc ưu tiên lấy từ phân vị 90 trên tập huấn luyện và áp dụng cố định cho các tệp mới.

Random Forest là mô hình tốt nhất trong 5 thuật toán gốc. Nó được giữ ở `models/mo_hinh_churn_rf.joblib` để đối chiếu: trên tập kiểm tra đạt ROC-AUC 0,6718, recall 73,18%, precision 37,20%, F1 0,4933, tại ngưỡng 0,4223.

Các số liệu trên lấy từ `results/tom_tat_huan_luyen.json` và `results/ket_qua_tap_test.csv`. Nếu chạy lại `huan_luyen.bat`, cần cập nhật lại các số này.

Các biểu đồ nằm trong `figures/`, số liệu trong `results/` và mô hình đã huấn luyện trong `models/`.


## Nâng cấp: mô hình thứ 6 — Gradient Boosting (`nang_cap_hgb.py`)

Chạy sau `train.py` (đã có trong `huan_luyen.bat`). 5 thuật toán gốc giữ nguyên; thêm `HistGradientBoostingClassifier`
cùng 11 đặc trưng tỉ lệ (doanh thu/phút, thời gian dùng máy hiện tại/thâm niên, tỉ lệ rớt cuộc gọi…), rồi dùng làm mô hình cuối.
Bản Random Forest cũ được giữ ở `models/mo_hinh_churn_rf.joblib`. Cấu hình chọn bằng CV 5-fold trên tập huấn luyện; tập kiểm tra chỉ dùng một lần.

| Bước (CV 5-fold, cùng fold) | ROC-AUC |
|---|---|
| Random Forest đã tinh chỉnh (gốc) | 0,6753 |
| HGB mặc định, đặc trưng gốc | 0,6814 |
| HGB mặc định + đặc trưng mới | 0,6846 |
| HGB đã tinh chỉnh + đặc trưng mới | 0,6874 |

Tập kiểm tra: ROC-AUC **0,6836** (RF gốc 0,6718), lift top 10% **1,94** (RF gốc 1,84).
Lưu ý: phần tinh chỉnh chỉ thêm ≈ +0,003 và nằm trong nhiễu; phần lớn cải thiện đến từ việc đổi thuật toán.
Nếu đề bài chỉ cho phép đúng 5 thuật toán, xoá bước 4 trong `huan_luyen.bat` hoặc chép `mo_hinh_churn_rf.joblib` đè lên `mo_hinh_churn.joblib`.


## SVM theo bài giảng tuần 2 (`svm.py`)

Chạy sau `train.py` (đã có trong `huan_luyen.bat`). So sánh kernel linear và rbf, thử C = 0.1 / 1 / 10, xem ảnh hưởng của số khách dùng để học, rồi chạy cross-validation 5-fold trên đúng các fold của 5 thuật toán. Kết quả: `results/svm_*.csv`, `figures/20_svm.png`, hiển thị ở trang So sánh mô hình, mục 8. Mô hình dự báo của app không đổi.

## Giao diện

App dùng menu ngang trên cùng (`st.navigation`), mỗi chức năng là một trang. Màu xanh ngọc, bo góc và font Be Vietnam Pro đặt trong `.streamlit/config.toml`; font nằm ở `static/fonts` (giấy phép SIL Open Font License, xem `static/fonts/OFL.txt`) nên app không cần internet để hiện đúng font.
