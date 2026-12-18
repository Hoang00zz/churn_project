# -*- coding: utf-8 -*-
"""
train.py - BƯỚC 3: SO SÁNH, TINH CHỈNH, ĐÁNH GIÁ VÀ LƯU MÔ HÌNH DỰ BÁO CHURN

Ứng với các tiêu chí trong rubric đồ án:
  (3) Chọn thuật toán phân lớp: lý do chọn 5 thuật toán, bảng so sánh kết quả.   -> mục 1-2
  (4) Chia dữ liệu, xây dựng, tinh chỉnh, đánh giá, lưu mô hình.                  -> mục 4-7, 9
  Thêm: thí nghiệm PCA (giảm chiều) và K-means phân nhóm khách nguy cơ cao.      -> mục 3, 8
  Thêm: lịch sử học của Random Forest, Decision Tree, KNN để app phát lại.        -> mục 10
  Thêm: giải thích vì sao các thuật toán chênh lệch nhau, bằng số liệu.          -> mục 11

Chống rò rỉ dữ liệu:
  - Mọi bước tiền xử lý nằm trong Pipeline: mỗi fold chỉ học từ phần huấn luyện của fold đó.
  - So sánh, tinh chỉnh, chọn ngưỡng đều dùng cross-validation 5-fold phân tầng trên tập
    huấn luyện (80%). Tập kiểm tra (20%) chỉ được dùng MỘT lần ở mục 6.
  - Mục 10 chia tập huấn luyện thành 80% sub-train / 20% validation; tập kiểm tra không dùng.
Kết quả (app.py chỉ ĐỌC các tệp này, không huấn luyện lại):
  - results/: bảng CSV và dữ liệu vẽ lại biểu đồ (đường ROC, ma trận nhầm lẫn, Elbow, lịch sử học...),
    results/tom_tat_huan_luyen.json: tóm tắt các con số chính
  - figures/: biểu đồ PNG 08-15, 17-19
  - models/mo_hinh_churn.joblib, models/kmeans_nguy_co_cao.joblib
"""
import json
import time
import warnings

# Import common TRƯỚC matplotlib: common chuyển thư mục cache của matplotlib sang ổ D
from common import (COT_DAU_VAO, COT_PHAN_LOAI, COT_SO, MUC_NGUY_CO, RANDOM_STATE, THU_MUC_HINH,
                    THU_MUC_KET_QUA, THU_MUC_MO_HINH, Winsorizer, doc_va_chia, lam_sach, mo_ta_dieu_kien,
                    tao_bo_tien_xu_ly, tao_pipeline, tao_thu_muc, tham_so_chuan_hoa, xep_muc_nguy_co)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, pairwise_distances, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

plt.switch_backend("Agg")  # chỉ lưu hình ra tệp, không mở cửa sổ

# ================================ CẤU HÌNH ================================
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)   # 5-fold phân tầng
# GridSearchCV: mẫu phân tầng 50% tập huấn luyện + 3-fold để train.py chạy trong vài phút
TI_LE_MAU_TINH_CHINH = 0.5
CV_TINH_CHINH = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
# Lưu ý RAM: mọi vòng cross-validation chạy tuần tự (không mở nhiều tiến trình song song vì mỗi
# tiến trình nạp lại toàn bộ thư viện và dữ liệu); riêng KNN và Random Forest dùng n_jobs=-1 để
# tận dụng nhiều nhân CPU bên trong một tiến trình.

# 10 đặc trưng dễ diễn giải, dùng để phân cụm khách nguy cơ cao (làm căn cứ gợi ý giữ chân)
COT_PHAN_CUM = ["MonthsInService", "CurrentEquipmentDays", "MonthlyMinutes", "PercChangeMinutes",
                "MonthlyRevenue", "OverageMinutes", "DroppedBlockedCalls", "CustomerCareCalls",
                "RetentionCalls", "HandsetWebCapable"]

# Màu cố định cho từng mô hình, dùng chung cho mọi biểu đồ; các màu còn lại giống eda.py
MAU_MO_HINH = {"Logistic Regression": "#2a78d6", "Gaussian Naive Bayes": "#eb6834", "KNN": "#1baf7a",
               "Decision Tree": "#eda100", "Random Forest": "#e87ba4"}
MAU_CHINH, MAU_THU_HAI, MAU_PHU = "#2a78d6", "#1baf7a", "#898781"
MAU_CHU, MAU_CHU_PHU, MAU_LUOI, MAU_TRUC = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
CMAP_XANH = LinearSegmentedColormap.from_list("xanh", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"])
CMAP_PHAN_KY = LinearSegmentedColormap.from_list(
    "xanh_xam_do", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8f1f1f"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
    "axes.edgecolor": MAU_TRUC, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": MAU_LUOI, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.labelcolor": MAU_CHU_PHU, "xtick.color": MAU_CHU_PHU, "ytick.color": MAU_CHU_PHU,
    "text.color": MAU_CHU, "legend.frameon": False,
})
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
PHIEN_BAN = {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}


# ============================ 5 THUẬT TOÁN VÀ LÝ DO CHỌN ============================
LY_DO_CHON = {
    "Logistic Regression": (
        "Mô hình tuyến tính chuẩn cho phân lớp nhị phân, cho ra xác suất rời bỏ; làm mốc so sánh "
        "và là mô hình nhóm tự cài đặt lại trong scratch_logreg.py",
        "Huấn luyện nhanh; hệ số dễ giải thích; điều chuẩn L2 (tham số C) chống quá khớp và giảm ảnh "
        "hưởng của các đặc trưng tương quan mạnh; có class_weight",
        "Chỉ tạo được ranh giới tuyến tính trong khi từng đặc trưng chỉ tương quan yếu với nhãn và quan "
        "hệ có thể phi tuyến; đa cộng tuyến làm hệ số kém ổn định"),
    "Gaussian Naive Bayes": (
        "Mô hình xác suất dựa trên định lý Bayes (nối tiếp học phần Thống kê Bayes), rất nhanh, "
        "đại diện cho nhóm mô hình sinh (generative)",
        "Huấn luyện gần như tức thì, ít tham số, dễ cài đặt",
        "Giả định các đặc trưng độc lập có điều kiện và có phân phối chuẩn; dữ liệu có nhiều cặp đặc "
        "trưng tương quan mạnh, nhiều cột lệch và cột 0/1 nên bằng chứng bị đếm trùng, xác suất bị đẩy "
        "về sát 0 hoặc 1; không có class_weight (bù bằng chọn ngưỡng)"),
    "KNN": (
        "Phương pháp dựa trên khoảng cách, phi tham số, không giả định dạng ranh giới quyết định",
        "Nắm được quan hệ phi tuyến cục bộ; ý tưởng đơn giản, dễ giải thích",
        "Dự đoán chậm vì phải tính khoảng cách tới mọi điểm huấn luyện; kém hiệu quả khi có hơn 100 "
        "chiều (lời nguyền số chiều); nhạy với thang đo (đã chuẩn hóa); không có class_weight; xác "
        "suất là tỉ lệ trong k láng giềng nên rời rạc"),
    "Decision Tree": (
        "Mô hình dạng luật 'nếu - thì' dễ giải thích cho bộ phận kinh doanh, tự học quan hệ phi tuyến "
        "và tương tác giữa các đặc trưng",
        "Không cần chuẩn hóa; không bị ảnh hưởng bởi ngoại lai và đa cộng tuyến; có class_weight; "
        "dự đoán nhanh",
        "Phương sai cao, dễ quá khớp nên phải giới hạn độ sâu và số mẫu ở lá; xác suất dạng bậc thang"),
    "Random Forest": (
        "Tập hợp nhiều cây quyết định (bagging + chọn ngẫu nhiên đặc trưng) để giảm phương sai của cây "
        "đơn; thường mạnh với dữ liệu dạng bảng có tín hiệu yếu và phi tuyến",
        "Thường cho AUC cao nhất; chịu được ngoại lai và đa cộng tuyến, không cần chuẩn hóa; có "
        "class_weight và độ quan trọng đặc trưng",
        "Huấn luyện chậm hơn; tệp mô hình lớn (vài chục MB); khó diễn giải hơn một cây"),
}


def tao_5_mo_hinh():
    """5 thuật toán với tham số ban đầu hợp lý (chưa tinh chỉnh). class_weight='balanced' tăng trọng
    số lớp thiểu số (rời bỏ); NB và KNN không có tham số này nên dựa vào bước chọn ngưỡng."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Gaussian Naive Bayes": GaussianNB(),
        # k = 50: xác suất có bước 1/50, mịn hơn k = 5 mặc định (chỉ 6 mức xác suất)
        "KNN": KNeighborsClassifier(n_neighbors=50, n_jobs=-1),
        # Cây mọc tối đa quá khớp nặng, nên giới hạn độ sâu và số mẫu tối thiểu ở lá ngay từ đầu
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced",
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                class_weight="balanced_subsample", n_jobs=-1,
                                                random_state=RANDOM_STATE),
    }


# Lưới tham số cho GridSearchCV ("mo_hinh__" = tham số của bước "mo_hinh" trong Pipeline).
# Mỗi lưới chứa luôn tham số ban đầu để so sánh công bằng.
LUOI_THAM_SO = {
    "Logistic Regression": {"mo_hinh__C": [0.001, 0.01, 0.1, 1, 10]},
    "Gaussian Naive Bayes": {"mo_hinh__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]},
    "KNN": {"mo_hinh__n_neighbors": [50, 100, 200], "mo_hinh__weights": ["uniform", "distance"]},
    "Decision Tree": {"mo_hinh__max_depth": [4, 6, 8, 12], "mo_hinh__min_samples_leaf": [20, 50, 100]},
    "Random Forest": {"mo_hinh__min_samples_leaf": [5, 10, 20, 50],
                      "mo_hinh__max_features": ["sqrt", 0.3]},
}


# ================================ HÀM TIỆN ÍCH ================================
def tieu_de(noi_dung):
    print("\n" + "=" * 100 + f"\n{noi_dung}\n" + "=" * 100, flush=True)


def luu_hinh(fig, ten_tep):
    fig.savefig(THU_MUC_HINH / ten_tep, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Đã lưu figures/{ten_tep}")


def luu_bang(bang, ten_tep):
    bang.to_csv(THU_MUC_KET_QUA / ten_tep, encoding="utf-8-sig")  # utf-8-sig: Excel mở đúng tiếng Việt
    print(f"  -> Đã lưu results/{ten_tep}")


def danh_gia_cv(pipe, X, y):
    """Cross-validation 5-fold phân tầng. Trả về:
    - xác suất out-of-fold: mỗi khách hàng được dự đoán bởi mô hình KHÔNG học khách hàng đó;
    - ROC-AUC của từng fold."""
    xac_suat = cross_val_predict(pipe, X, y, cv=CV, method="predict_proba")[:, 1]
    auc_tung_fold = np.array([roc_auc_score(y.iloc[va], xac_suat[va]) for _, va in CV.split(X, y)])
    return xac_suat, auc_tung_fold


def chon_nguong_f1(y, xac_suat):
    """Ngưỡng làm F1 lớn nhất. Dự đoán 'rời bỏ' khi xác suất >= ngưỡng."""
    precision, recall, nguong = precision_recall_curve(y, xac_suat)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(nguong[np.argmax(f1[:-1])])   # điểm cuối của đường cong không có ngưỡng


def do_do(y, xac_suat, nguong):
    """Accuracy, Precision, Recall, F1 tại một ngưỡng phân lớp."""
    du_doan = (np.asarray(xac_suat) >= nguong).astype(int)
    return {"accuracy": accuracy_score(y, du_doan),
            "precision": precision_score(y, du_doan, zero_division=0),
            "recall": recall_score(y, du_doan),
            "f1": f1_score(y, du_doan, zero_division=0),
            "ti_le_du_doan_roi_bo": du_doan.mean()}


def ten_tep(ten):
    return ten.lower().replace(" ", "_")


def cot_sau_lam_sach(dac_trung):
    """Tên đặc trưng sau one-hot (vd 'ServiceRegion_NYC') -> cột sau làm sạch ('ServiceRegion')."""
    for c in COT_PHAN_LOAI:
        if dac_trung.startswith(c + "_"):
            return c
    return dac_trung


def roc_noi_suy(y, xac_suat, so_diem=101):
    """Đường ROC nội suy trên lưới FPR cố định: đủ mịn để app vẽ lại mà tệp vẫn nhỏ."""
    fpr, tpr, _ = roc_curve(y, xac_suat)
    luoi = np.linspace(0, 1, so_diem)
    return pd.DataFrame({"fpr": luoi, "tpr": np.interp(luoi, fpr, tpr)})


def lay_mau_deu(bang, so_diem=300):
    """Lấy khoảng so_diem dòng cách đều nhau (giữ hình dạng đường cong, giảm dung lượng tệp)."""
    return bang.iloc[np.unique(np.linspace(0, len(bang) - 1, so_diem).astype(int))]


def truc_auc(ax, gia_tri):
    """Trục ROC-AUC bắt đầu từ 0.5 (= đoán ngẫu nhiên) để thấy rõ chênh lệch."""
    ax.set_xlim(0.5, max(gia_tri) + 0.04)
    ax.set_xlabel("ROC-AUC (gốc 0.5 = đoán ngẫu nhiên)")
    ax.grid(axis="y", visible=False)


# ================================ 1. LÝ DO CHỌN ================================
def in_ly_do_chon():
    tieu_de("1. NĂM THUẬT TOÁN PHÂN LỚP VÀ LÝ DO CHỌN")
    bang = pd.DataFrame(LY_DO_CHON, index=["ly_do_chon", "uu_diem", "nhuoc_diem_voi_du_lieu_nay"]).T
    bang.index.name = "thuat_toan"
    for ten, dong in bang.iterrows():
        print(f"\n* {ten}\n  - Lý do  : {dong['ly_do_chon']}\n  - Ưu điểm: {dong['uu_diem']}"
              f"\n  - Nhược  : {dong['nhuoc_diem_voi_du_lieu_nay']}")
    luu_bang(bang, "ly_do_chon_thuat_toan.csv")


# ================================ 2. SO SÁNH 5 THUẬT TOÁN ================================
def so_sanh_5_thuat_toan(X, y):
    tieu_de("2. SO SÁNH 5 THUẬT TOÁN: CROSS-VALIDATION 5-FOLD TRÊN TẬP HUẤN LUYỆN")
    print("ROC-AUC dùng để xếp hạng (không phụ thuộc ngưỡng). Accuracy/Precision/Recall/F1 tính tại ngưỡng\n"
          "làm F1 lớn nhất của TỪNG mô hình (chọn trên dự đoán out-of-fold), nên NB và KNN không bị thiệt\n"
          "vì thiếu class_weight.")
    dong, ket_qua_cv = [], {}
    for ten, mo_hinh in tao_5_mo_hinh().items():
        bat_dau = time.time()
        xac_suat, auc = danh_gia_cv(tao_pipeline(mo_hinh), X, y)
        nguong = chon_nguong_f1(y, xac_suat)
        ket_qua_cv[ten] = (xac_suat, auc)
        dong.append({"mo_hinh": ten, "roc_auc": auc.mean(), "roc_auc_std": auc.std(),
                     "nguong_toi_uu_f1": nguong, **do_do(y, xac_suat, nguong),
                     **{f"{k}_nguong_0.5": v for k, v in do_do(y, xac_suat, 0.5).items()},
                     "thoi_gian_s": time.time() - bat_dau})
        print(f"  {ten:<22} ROC-AUC = {auc.mean():.4f} ± {auc.std():.4f}   ({time.time() - bat_dau:.0f} giây)")
    bang = pd.DataFrame(dong).set_index("mo_hinh").sort_values("roc_auc", ascending=False)

    # Hai mốc tầm thường để đối chiếu: đoán tất cả 'ở lại' và đoán tất cả 'rời bỏ'
    for ten_moc, gia_tri in (("Mốc: đoán tất cả ở lại", 0.0), ("Mốc: đoán tất cả rời bỏ", 1.0)):
        do_do_moc = do_do(y, np.full(len(y), gia_tri), 0.5)
        bang.loc[ten_moc, "roc_auc"] = 0.5
        bang.loc[ten_moc, list(do_do_moc)] = list(do_do_moc.values())

    cot_chinh = ["roc_auc", "roc_auc_std", "nguong_toi_uu_f1", "accuracy", "precision", "recall", "f1",
                 "ti_le_du_doan_roi_bo", "thoi_gian_s"]
    print("\nBảng so sánh (xếp theo ROC-AUC):")
    print(bang[cot_chinh].round(4).to_string())
    print("\nĐối chiếu: các chỉ số tại ngưỡng mặc định 0.5:")
    print(bang.filter(like="_nguong_0.5").drop(index=[i for i in bang.index if i.startswith("Mốc")])
          .round(4).to_string())
    luu_bang(bang.round(4), "so_sanh_5_thuat_toan.csv")
    ve_so_sanh(bang.drop(index=[i for i in bang.index if i.startswith("Mốc")]), ket_qua_cv, y)
    return bang.drop(index=[i for i in bang.index if i.startswith("Mốc")]), ket_qua_cv


def ve_so_sanh(bang, ket_qua_cv, y):
    duong_roc = pd.concat([roc_noi_suy(y, ket_qua_cv[ten][0]).assign(mo_hinh=ten) for ten in MAU_MO_HINH])
    luu_bang(duong_roc.set_index("mo_hinh").round(5), "duong_roc_5_mo_hinh.csv")   # để app vẽ lại

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    for ten in MAU_MO_HINH:                      # thứ tự cố định -> màu cố định cho từng mô hình
        fpr, tpr, _ = roc_curve(y, ket_qua_cv[ten][0])
        ax1.plot(fpr, tpr, color=MAU_MO_HINH[ten], linewidth=2,
                 label=f"{ten} (AUC {bang.loc[ten, 'roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], color=MAU_PHU, linewidth=1, linestyle="--", label="Đoán ngẫu nhiên (AUC 0.5)")
    ax1.set(xlabel="Tỉ lệ dương tính giả (FPR)", ylabel="Tỉ lệ dương tính thật (Recall)",
            title="a) Đường ROC từ dự đoán out-of-fold (5-fold)")
    ax1.legend(loc="lower right")
    thu_tu = bang.index[::-1]
    ax2.barh(thu_tu, bang.loc[thu_tu, "roc_auc"] - 0.5, left=0.5, height=0.55,
             color=[MAU_MO_HINH[t] for t in thu_tu], xerr=bang.loc[thu_tu, "roc_auc_std"],
             error_kw={"ecolor": MAU_CHU_PHU, "elinewidth": 1, "capsize": 3})
    for i, t in enumerate(thu_tu):
        ax2.text(bang.loc[t, "roc_auc"] + bang.loc[t, "roc_auc_std"] + 0.003, i,
                 f"{bang.loc[t, 'roc_auc']:.3f} ± {bang.loc[t, 'roc_auc_std']:.3f}",
                 va="center", fontsize=8.5, color=MAU_CHU_PHU)
    truc_auc(ax2, bang["roc_auc"] + bang["roc_auc_std"] + 0.02)
    ax2.set_title("b) ROC-AUC trung bình ± độ lệch chuẩn giữa 5 fold")
    fig.tight_layout()
    luu_hinh(fig, "08_so_sanh_5_thuat_toan.png")


# ================================ 3. THÍ NGHIỆM PCA ================================
def thi_nghiem_pca(X, y, bang_goc):
    tieu_de("3. THÍ NGHIỆM GIẢM CHIỀU BẰNG PCA (giữ 95% phương sai; PCA được fit trong từng fold)")
    X_sach = lam_sach(X)
    Z = tao_bo_tien_xu_ly().fit_transform(X_sach)
    tich_luy = np.cumsum(PCA(random_state=RANDOM_STATE).fit(Z).explained_variance_ratio_)
    n_95 = int(np.searchsorted(tich_luy, 0.95) + 1)
    print(f"Fit trên toàn bộ tập huấn luyện: {Z.shape[1]} đặc trưng -> {n_95} thành phần chính giữ "
          f"{tich_luy[n_95 - 1]:.1%} phương sai")
    luu_bang(pd.DataFrame({"phuong_sai_tich_luy": tich_luy},
                          index=pd.RangeIndex(1, len(tich_luy) + 1, name="so_thanh_phan")).round(5),
             "pca_phuong_sai_tich_luy.csv")

    dong = []
    for ten, mo_hinh in tao_5_mo_hinh().items():
        bat_dau = time.time()
        pipe = tao_pipeline(mo_hinh, giam_chieu=PCA(n_components=0.95, random_state=RANDOM_STATE))
        xac_suat, auc = danh_gia_cv(pipe, X, y)
        f1_pca = do_do(y, xac_suat, chon_nguong_f1(y, xac_suat))["f1"]
        dong.append({"mo_hinh": ten,
                     "roc_auc_khong_pca": bang_goc.loc[ten, "roc_auc"], "roc_auc_co_pca": auc.mean(),
                     "chenh_lech_auc": auc.mean() - bang_goc.loc[ten, "roc_auc"],
                     "f1_khong_pca": bang_goc.loc[ten, "f1"], "f1_co_pca": f1_pca,
                     "thoi_gian_khong_pca_s": bang_goc.loc[ten, "thoi_gian_s"],
                     "thoi_gian_co_pca_s": time.time() - bat_dau})
        print(f"  {ten:<22} ROC-AUC: không PCA {bang_goc.loc[ten, 'roc_auc']:.4f} -> có PCA {auc.mean():.4f}"
              f" ({auc.mean() - bang_goc.loc[ten, 'roc_auc']:+.4f})")
    bang = pd.DataFrame(dong).set_index("mo_hinh")
    luu_bang(bang.round(4), "so_sanh_co_khong_pca.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    ax1.plot(np.arange(1, len(tich_luy) + 1), tich_luy * 100, color=MAU_CHINH, linewidth=2)
    ax1.axhline(95, color=MAU_PHU, linewidth=1, linestyle="--")
    ax1.axvline(n_95, color=MAU_PHU, linewidth=1, linestyle="--")
    ax1.annotate(f"{n_95} thành phần giữ 95% phương sai", (n_95, 95), xytext=(8, -28),
                 textcoords="offset points", color=MAU_CHU_PHU)
    ax1.set(xlabel="Số thành phần chính", ylabel="Phương sai tích lũy (%)", ylim=(0, 102),
            title=f"a) Phương sai tích lũy của PCA ({Z.shape[1]} đặc trưng sau tiền xử lý)")
    vi_tri = np.arange(len(bang))
    for lech, cot, mau, nhan in ((-0.2, "roc_auc_khong_pca", MAU_CHINH, "Không PCA"),
                                 (0.2, "roc_auc_co_pca", MAU_THU_HAI, "Có PCA (95% phương sai)")):
        ax2.barh(vi_tri + lech, bang[cot] - 0.5, left=0.5, height=0.38, color=mau, label=nhan)
        for i, gia_tri in enumerate(bang[cot]):
            ax2.text(gia_tri + 0.003, i + lech, f"{gia_tri:.3f}", va="center", fontsize=8, color=MAU_CHU_PHU)
    ax2.set_yticks(vi_tri, labels=bang.index)
    ax2.invert_yaxis()
    truc_auc(ax2, pd.concat([bang["roc_auc_khong_pca"], bang["roc_auc_co_pca"]]) + 0.02)
    ax2.set_title("b) ROC-AUC (5-fold) khi không dùng và có dùng PCA")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    luu_hinh(fig, "09_thi_nghiem_pca.png")
    return n_95, bang


# ================================ 4. TINH CHỈNH ================================
def tinh_chinh(X, y, bang_goc, ket_qua_cv):
    top2 = list(bang_goc.index[:2])
    tieu_de(f"4. TINH CHỈNH 2 THUẬT TOÁN TỐT NHẤT BẰNG GRIDSEARCHCV: {' và '.join(top2)}")
    X_mau, _, y_mau, _ = train_test_split(X, y, train_size=TI_LE_MAU_TINH_CHINH, stratify=y,
                                          random_state=RANDOM_STATE)
    print(f"Để train.py chạy trong vài phút, GridSearchCV dùng mẫu phân tầng {TI_LE_MAU_TINH_CHINH:.0%} "
          f"tập huấn luyện ({len(X_mau):,} dòng), 3-fold, chấm điểm bằng ROC-AUC.\n"
          "Sau đó tham số tốt nhất được đánh giá lại bằng 5-fold trên TOÀN BỘ tập huấn luyện để so với ban đầu.")
    mo_hinh_goc = tao_5_mo_hinh()
    dong, ung_vien = [], {}
    for ten in top2:
        bat_dau = time.time()
        luoi = GridSearchCV(tao_pipeline(clone(mo_hinh_goc[ten])), LUOI_THAM_SO[ten], scoring="roc_auc",
                            cv=CV_TINH_CHINH, refit=False)
        luoi.fit(X_mau, y_mau)
        chi_tiet = pd.DataFrame(luoi.cv_results_)
        chi_tiet = chi_tiet[[c for c in chi_tiet if c.startswith("param_")]
                            + ["mean_test_score", "std_test_score", "rank_test_score"]]
        chi_tiet.columns = [c.replace("param_mo_hinh__", "") for c in chi_tiet.columns]
        luu_bang(chi_tiet.sort_values("rank_test_score").set_index("rank_test_score").round(4),
                 f"luoi_tham_so_{ten_tep(ten)}.csv")

        pipe = tao_pipeline(clone(mo_hinh_goc[ten])).set_params(**luoi.best_params_)
        xac_suat, auc = danh_gia_cv(pipe, X, y)
        tham_so = {k.replace("mo_hinh__", ""): v for k, v in luoi.best_params_.items()}
        if auc.mean() >= bang_goc.loc[ten, "roc_auc"]:
            ung_vien[ten] = (pipe, xac_suat, auc, tham_so)
            ghi_chu = "dùng tham số mới"
        else:   # tinh chỉnh trên mẫu 50% không cải thiện trên toàn bộ tập huấn luyện -> giữ ban đầu
            ung_vien[ten] = (tao_pipeline(clone(mo_hinh_goc[ten])), *ket_qua_cv[ten], {"tham_so": "ban đầu"})
            ghi_chu = "giữ tham số ban đầu"
        dong.append({"mo_hinh": ten, "tham_so_tot_nhat": str(tham_so),
                     "auc_luoi_mau_50%_3fold": luoi.best_score_,
                     "auc_ban_dau_5fold": bang_goc.loc[ten, "roc_auc"], "auc_sau_tinh_chinh_5fold": auc.mean(),
                     "auc_sau_tinh_chinh_std": auc.std(), "so_to_hop_thu": len(chi_tiet),
                     "ket_luan": ghi_chu, "thoi_gian_s": time.time() - bat_dau})
        print(f"  {ten:<22} tốt nhất {tham_so}: AUC 5-fold {bang_goc.loc[ten, 'roc_auc']:.4f} -> "
              f"{auc.mean():.4f} ({ghi_chu}; {len(chi_tiet)} tổ hợp; {time.time() - bat_dau:.0f} giây)")
    bang = pd.DataFrame(dong).set_index("mo_hinh")
    luu_bang(bang.round(4), "tham_so_tot_nhat.csv")
    return ung_vien


# ================================ 5. CHỌN MÔ HÌNH CUỐI VÀ NGƯỠNG ================================
def chon_mo_hinh_cuoi(ung_vien, y):
    tieu_de("5. CHỌN MÔ HÌNH CUỐI VÀ NGƯỠNG PHÂN LỚP (dự đoán out-of-fold trên tập huấn luyện)")
    ten = max(ung_vien, key=lambda t: ung_vien[t][2].mean())
    pipe, xac_suat, auc, tham_so = ung_vien[ten]
    nguong = chon_nguong_f1(y, xac_suat)
    do_do_cv = {"roc_auc": auc.mean(), "roc_auc_std": auc.std(), "nguong": nguong, **do_do(y, xac_suat, nguong)}
    print(f"Mô hình cuối: {ten} {tham_so} (ROC-AUC 5-fold cao nhất = {auc.mean():.4f})")
    print(f"Ngưỡng làm F1 lớn nhất trên dự đoán out-of-fold: {nguong:.4f} -> " + ", ".join(
        f"{k} = {v:.4f}" for k, v in do_do_cv.items() if k not in ("roc_auc", "roc_auc_std", "nguong")))
    f1_tam_thuong = 2 * y.mean() / (1 + y.mean())
    print(f"Đối chiếu: đoán tất cả 'rời bỏ' cho F1 = {f1_tam_thuong:.4f}")
    # Mốc "Nguy cơ cao - ưu tiên chăm sóc": phân vị 90% của xác suất OUT-OF-FOLD trên tập huấn luyện
    # (không dùng tập kiểm tra, không dùng dự đoán trên chính dữ liệu mô hình đã học)
    nguong_top_10 = float(np.quantile(xac_suat, 0.9))
    print(f"Mốc top 10% (phân vị 90% của xác suất out-of-fold) = {nguong_top_10:.4f} -> 3 mức nguy cơ: "
          f"'{MUC_NGUY_CO[0]}' < {nguong:.3f} <= '{MUC_NGUY_CO[1]}' < {nguong_top_10:.3f} <= '{MUC_NGUY_CO[2]}'")

    precision, recall, nguong_ds = precision_recall_curve(y, xac_suat)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    duong = pd.DataFrame({"nguong": nguong_ds, "precision": precision[:-1], "recall": recall[:-1], "f1": f1[:-1]})
    luu_bang(lay_mau_deu(duong).set_index("nguong").round(5), "duong_chon_nguong.csv")   # để app vẽ lại
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(nguong_ds, precision[:-1], color=MAU_CHINH, linewidth=2, label="Precision")
    ax.plot(nguong_ds, recall[:-1], color=MAU_THU_HAI, linewidth=2, label="Recall")
    ax.plot(nguong_ds, f1[:-1], color=MAU_CHU, linewidth=2.2, label="F1")
    ax.axhline(f1_tam_thuong, color=MAU_PHU, linewidth=1, linestyle="--",
               label=f"F1 khi đoán tất cả rời bỏ ({f1_tam_thuong:.3f})")
    ax.axvline(nguong, color=MAU_PHU, linewidth=1)
    ax.axvline(nguong_top_10, color=MAU_PHU, linewidth=1, linestyle=":",
               label=f"Mốc top 10% xác suất ({nguong_top_10:.3f})")
    ax.annotate(f"Ngưỡng chọn = {nguong:.3f}\nF1 = {do_do_cv['f1']:.3f}", (nguong, do_do_cv["f1"]),
                xytext=(0.04, 0.62), textcoords="axes fraction", color=MAU_CHU_PHU,
                arrowprops={"arrowstyle": "->", "color": MAU_CHU_PHU})
    ax.set(xlabel="Ngưỡng xác suất", ylabel="Giá trị", ylim=(0, 1.02),
           title=f"Chọn ngưỡng cho {ten} trên dự đoán out-of-fold của tập huấn luyện")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    luu_hinh(fig, "10_chon_nguong.png")
    return ten, pipe, xac_suat, nguong, nguong_top_10, do_do_cv, tham_so


# ================================ 6. ĐÁNH GIÁ TRÊN TẬP KIỂM TRA ================================
def danh_gia_tap_test(ten, pipe, nguong, nguong_top_10, X_test, y_test):
    tieu_de("6. ĐÁNH GIÁ MỘT LẦN DUY NHẤT TRÊN TẬP KIỂM TRA (mô hình đã huấn luyện lại trên toàn bộ tập huấn luyện)")
    xac_suat = pipe.predict_proba(X_test)[:, 1]
    du_doan = (xac_suat >= nguong).astype(int)
    ma_tran = confusion_matrix(y_test, du_doan)

    # Top-decile lift: tỉ lệ rời bỏ thực tế trong 10% khách có xác suất cao nhất / tỉ lệ trung bình
    thu_tu = np.argsort(-xac_suat)                       # xếp khách từ xác suất cao xuống thấp
    top_10 = thu_tu[: int(np.ceil(0.1 * len(xac_suat)))]
    ti_le_top_10 = y_test.iloc[top_10].mean()
    lift = ti_le_top_10 / y_test.mean()
    ket_qua = {"mo_hinh": ten, "nguong": nguong, "roc_auc": roc_auc_score(y_test, xac_suat),
               **do_do(y_test, xac_suat, nguong), "lift_top_10%": lift,
               "TN": ma_tran[0, 0], "FP": ma_tran[0, 1], "FN": ma_tran[1, 0], "TP": ma_tran[1, 1]}
    for k, v in ket_qua.items():
        print(f"  {k:<22}: {v:.4f}" if isinstance(v, float) else f"  {k:<22}: {v}")
    print(f"  -> Top-decile lift: trong 10% khách có xác suất cao nhất, tỉ lệ rời bỏ thực tế = {ti_le_top_10:.1%}"
          f", gấp {lift:.2f} lần tỉ lệ trung bình {y_test.mean():.1%}")
    luu_bang(pd.DataFrame([ket_qua]).set_index("mo_hinh").round(4), "ket_qua_tap_test.csv")
    luu_bang(pd.DataFrame([{"so_khach_top_10%": len(top_10), "ti_le_roi_bo_top_10%": ti_le_top_10,
                            "ti_le_roi_bo_trung_binh": y_test.mean(), "lift_top_decile": lift}],
                          index=pd.Index([ten], name="mo_hinh")).round(4), "lift_top_decile.csv")

    # Lift theo từng thập phân vị (decile 1 = 10% khách có xác suất cao nhất)
    dong = []
    for i, nhom in enumerate(np.array_split(thu_tu, 10), start=1):
        dong.append({"decile": i, "so_khach": len(nhom), "xac_suat_tb": xac_suat[nhom].mean(),
                     "ti_le_roi_bo_thuc_te": y_test.iloc[nhom].mean(),
                     "lift": y_test.iloc[nhom].mean() / y_test.mean()})
    bang_decile = pd.DataFrame(dong).set_index("decile")
    luu_bang(bang_decile.round(4), "lift_theo_decile.csv")

    # Kiểm chứng 3 mức nguy cơ (mốc lấy từ tập huấn luyện) trên dữ liệu chưa từng thấy
    muc = pd.Series(xep_muc_nguy_co(xac_suat, nguong, nguong_top_10), index=y_test.index)
    nhom_muc = y_test.groupby(muc)
    bang_muc = pd.DataFrame({"so_khach": nhom_muc.size(), "ti_le_khach_%": nhom_muc.size() / len(y_test) * 100,
                             "ti_le_roi_bo_thuc_te": nhom_muc.mean(),
                             "lift": nhom_muc.mean() / y_test.mean()}).reindex(MUC_NGUY_CO)
    bang_muc.index.name = "muc_nguy_co"
    print("\n  Ba mức nguy cơ trên tập kiểm tra (mốc tính từ tập huấn luyện):")
    print(bang_muc.round(3).to_string())
    luu_bang(bang_muc.round(4), "muc_nguy_co_tap_test.csv")
    # Dữ liệu để app vẽ lại: ma trận nhầm lẫn, đường ROC và Precision-Recall trên tập kiểm tra
    nhan = ["Ở lại (0)", "Rời bỏ (1)"]
    luu_bang(pd.DataFrame(ma_tran, index=pd.Index([f"Thực tế: {n}" for n in nhan], name="thuc_te"),
                          columns=[f"Dự đoán: {n}" for n in nhan]), "ma_tran_nham_lan.csv")
    luu_bang(roc_noi_suy(y_test, xac_suat).set_index("fpr").round(5), "duong_roc_tap_test.csv")
    precision, recall, _ = precision_recall_curve(y_test, xac_suat)
    luu_bang(lay_mau_deu(pd.DataFrame({"recall": recall, "precision": precision})).set_index("recall").round(5),
             "duong_pr_tap_test.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [0.9, 1, 1]})
    phan_tram = ma_tran / ma_tran.sum(axis=1, keepdims=True)
    ax1.imshow(phan_tram, cmap=CMAP_XANH, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, f"{ma_tran[i, j]:,}\n({phan_tram[i, j]:.1%} của hàng)", ha="center", va="center",
                     color="white" if phan_tram[i, j] > 0.55 else MAU_CHU)
    ax1.set_xticks([0, 1], labels=["Ở lại (0)", "Rời bỏ (1)"])
    ax1.set_yticks([0, 1], labels=["Ở lại (0)", "Rời bỏ (1)"])
    ax1.set(xlabel="Dự đoán", ylabel="Thực tế", title=f"a) Ma trận nhầm lẫn (ngưỡng {nguong:.3f})")
    ax1.grid(False)

    fpr, tpr, nguong_roc = roc_curve(y_test, xac_suat)
    i_roc = np.argmin(np.abs(nguong_roc - nguong))
    ax2.plot(fpr, tpr, color=MAU_MO_HINH.get(ten, MAU_CHINH), linewidth=2,
             label=f"{ten} (AUC {ket_qua['roc_auc']:.3f})")
    ax2.plot([0, 1], [0, 1], color=MAU_PHU, linewidth=1, linestyle="--", label="Đoán ngẫu nhiên")
    ax2.plot(fpr[i_roc], tpr[i_roc], "o", color=MAU_CHU, markersize=7, label="Ngưỡng đã chọn")
    ax2.set(xlabel="Tỉ lệ dương tính giả (FPR)", ylabel="Recall", title="b) Đường ROC trên tập kiểm tra")
    ax2.legend(loc="lower right")

    ax3.plot(recall, precision, color=MAU_MO_HINH.get(ten, MAU_CHINH), linewidth=2, label=ten)
    ax3.axhline(y_test.mean(), color=MAU_PHU, linewidth=1, linestyle="--",
                label=f"Đoán ngẫu nhiên (precision = {y_test.mean():.3f})")
    ax3.plot(ket_qua["recall"], ket_qua["precision"], "o", color=MAU_CHU, markersize=7, label="Ngưỡng đã chọn")
    ax3.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02), title="c) Đường Precision-Recall trên tập kiểm tra")
    ax3.legend(loc="upper right")
    fig.tight_layout()
    luu_hinh(fig, "11_danh_gia_tap_test.png")

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ti_le = bang_decile["ti_le_roi_bo_thuc_te"] * 100
    ax.bar(bang_decile.index, ti_le, width=0.6,
           color=[MAU_CHINH if i == 1 else "#86b6ef" for i in bang_decile.index])   # nhấn mạnh top 10%
    for i, gia_tri in zip(bang_decile.index, ti_le):
        ax.text(i, gia_tri + 0.8, f"{gia_tri:.1f}%", ha="center", va="bottom", fontsize=8.5, color=MAU_CHU_PHU)
    ax.axhline(y_test.mean() * 100, color=MAU_PHU, linewidth=1, linestyle="--",
               label=f"Tỉ lệ rời bỏ trung bình ({y_test.mean():.1%})")
    ax.set_xticks(bang_decile.index)
    ax.set(xlabel="Nhóm 10% khách hàng (1 = xác suất rời bỏ cao nhất)", ylabel="Tỉ lệ rời bỏ thực tế (%)",
           ylim=(0, ti_le.max() * 1.2),
           title=f"Lift theo thập phân vị trên tập kiểm tra: top 10% có tỉ lệ rời bỏ gấp {lift:.2f} lần trung bình")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    luu_hinh(fig, "15_lift_theo_decile.png")
    return ket_qua


# ================================ 7. ĐỘ QUAN TRỌNG ĐẶC TRƯNG ================================
def do_quan_trong(pipe):
    """Độ quan trọng từng đặc trưng sau tiền xử lý: feature_importances_ (mô hình cây) hoặc |hệ số|
    (Logistic Regression, các đặc trưng đã chuẩn hóa). Trả về None nếu mô hình không có."""
    mo_hinh = pipe.named_steps["mo_hinh"]
    ten = pipe.named_steps["tien_xu_ly"].get_feature_names_out()
    if hasattr(mo_hinh, "feature_importances_"):
        return pd.Series(mo_hinh.feature_importances_, index=ten)
    if hasattr(mo_hinh, "coef_"):
        return pd.Series(np.abs(mo_hinh.coef_[0]), index=ten)
    return None


def do_quan_trong_hoan_vi(pipe_mau, X, y, so_lan=3):
    """Độ quan trọng hoán vị trên từng cột GỐC: huấn luyện mô hình trên 80% tập huấn luyện, rồi đo
    ROC-AUC giảm bao nhiêu trên 20% còn lại khi xáo trộn ngẫu nhiên một cột (lặp so_lan lần).
    Không dùng tập kiểm tra. Cột trùng thông tin với cột khác sẽ có độ quan trọng thấp vì khi xáo
    trộn nó, mô hình vẫn lấy được thông tin từ cột còn lại."""
    X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    mo_hinh = clone(pipe_mau).fit(X_a, y_a)
    kq = permutation_importance(mo_hinh, X_b[COT_DAU_VAO], y_b, scoring="roc_auc", n_repeats=so_lan,
                                random_state=RANDOM_STATE)
    return pd.DataFrame({"giam_auc_tb": kq.importances_mean, "giam_auc_std": kq.importances_std},
                        index=pd.Index(COT_DAU_VAO, name="cot_goc")).sort_values("giam_auc_tb", ascending=False)


def phan_tich_do_quan_trong(ten_cuoi, pipe_cuoi, ung_vien, bang_goc, X, y):
    tieu_de("7. ĐỘ QUAN TRỌNG ĐẶC TRƯNG")
    # a) Mô hình cây tốt nhất: độ quan trọng có sẵn trong cây (MDI)
    auc_cay = {t: (ung_vien[t][2].mean() if t in ung_vien else bang_goc.loc[t, "roc_auc"])
               for t in ("Decision Tree", "Random Forest")}
    ten_cay = max(auc_cay, key=auc_cay.get)
    if ten_cay == ten_cuoi:
        pipe_cay = pipe_cuoi
    else:
        pipe_cay = clone(ung_vien[ten_cay][0] if ten_cay in ung_vien else tao_pipeline(tao_5_mo_hinh()[ten_cay]))
        pipe_cay.fit(X, y)
    print(f"a) Mô hình cây tốt nhất: {ten_cay} (ROC-AUC 5-fold = {auc_cay[ten_cay]:.4f}). Độ quan trọng = mức giảm "
          "Gini trung bình (MDI);\n   các cột one-hot của cùng một cột được cộng gộp. 15 đặc trưng đầu:")
    qt = do_quan_trong(pipe_cay)
    mdi = qt.groupby(qt.index.map(cot_sau_lam_sach)).sum().sort_values(ascending=False)
    print(mdi.head(15).round(4).to_string())
    luu_bang(pd.DataFrame({"do_quan_trong_mdi": mdi}).rename_axis("dac_trung").round(5),
             "do_quan_trong_dac_trung.csv")

    # b) Mô hình cuối: độ quan trọng hoán vị trên từng cột gốc -> chọn 10 ô nhập cho app
    bat_dau = time.time()
    hoan_vi = do_quan_trong_hoan_vi(pipe_cuoi, X, y)
    top_10 = list(hoan_vi.index[:10])
    print(f"\nb) Độ quan trọng hoán vị của {ten_cuoi} (ROC-AUC giảm khi xáo trộn từng cột gốc; "
          f"{time.time() - bat_dau:.0f} giây). 15 cột đầu:")
    print(hoan_vi.head(15).round(4).to_string())
    print(f"   -> 10 cột dùng làm ô nhập trong app: {top_10}")
    luu_bang(hoan_vi.round(5), "do_quan_trong_hoan_vi.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    top = mdi.head(20).iloc[::-1]
    ax1.barh(top.index, top.values, height=0.6, color=MAU_CHINH)
    for i, gia_tri in enumerate(top.values):
        ax1.text(gia_tri + top.max() * 0.01, i, f"{gia_tri:.3f}", va="center", fontsize=8, color=MAU_CHU_PHU)
    ax1.set_xlim(0, top.max() * 1.18)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("Mức giảm Gini trung bình (tổng = 1)")
    ax1.set_title(f"a) {ten_cay}: 20 đặc trưng quan trọng nhất (MDI)")
    top = hoan_vi.head(15).iloc[::-1]
    ax2.barh(top.index, top["giam_auc_tb"], xerr=top["giam_auc_std"], height=0.6, color=MAU_CHINH,
             error_kw={"ecolor": MAU_CHU_PHU, "elinewidth": 1, "capsize": 2})
    for i, (gia_tri, lech) in enumerate(zip(top["giam_auc_tb"], top["giam_auc_std"])):
        ax2.text(gia_tri + lech + top["giam_auc_tb"].max() * 0.01, i, f"{gia_tri:.4f}", va="center",
                 fontsize=8, color=MAU_CHU_PHU)
    ax2.set_xlim(0, (top["giam_auc_tb"] + top["giam_auc_std"]).max() * 1.2)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("ROC-AUC giảm khi xáo trộn cột (trung bình ± độ lệch chuẩn)")
    ax2.set_title(f"b) {ten_cuoi}: 15 cột gốc quan trọng nhất (hoán vị)")
    fig.tight_layout()
    luu_hinh(fig, "12_do_quan_trong_dac_trung.png")
    return top_10


# ================================ 8. K-MEANS KHÁCH NGUY CƠ CAO ================================
def chon_k_elbow(ks, sse):
    """Phương pháp Elbow: chuẩn hóa hai trục về [0, 1], chọn k có điểm nằm xa nhất phía dưới
    đường thẳng nối điểm đầu (k nhỏ nhất) và điểm cuối (k lớn nhất) của đường SSE."""
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (sse - sse[-1]) / (sse[0] - sse[-1])
    return int(ks[np.argmax((1 - x - y) / np.sqrt(2))])


def phan_cum_kmeans(X, y, xac_suat_oof, nguong):
    nguy_co_cao = xac_suat_oof >= nguong
    tieu_de(f"8. K-MEANS PHÂN NHÓM KHÁCH NGUY CƠ CAO (xác suất out-of-fold >= {nguong:.3f}: "
            f"{nguy_co_cao.sum():,} khách = {nguy_co_cao.mean():.1%} tập huấn luyện)")
    X_cao = lam_sach(X.loc[nguy_co_cao])[COT_PHAN_CUM]
    chuan_bi = Pipeline([("dien_thieu", SimpleImputer(strategy="median")),
                         ("cat_ngoai_lai", Winsorizer(duoi=0.01, tren=0.99)),
                         ("chuan_hoa", StandardScaler())])
    Z = chuan_bi.fit_transform(X_cao)
    ks = np.arange(1, 11)
    sse = np.array([KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z).inertia_ for k in ks])
    k = chon_k_elbow(ks, sse)
    print(f"Đặc trưng phân cụm ({len(COT_PHAN_CUM)}): {COT_PHAN_CUM}")
    print("SSE theo k: " + ", ".join(f"k={a}: {b:,.0f}" for a, b in zip(ks, sse)))
    print(f"-> Phương pháp Elbow chọn k = {k}")
    luu_bang(pd.DataFrame({"sse": sse.round(1), "duoc_chon": ks == k}, index=pd.Index(ks, name="k")),
             "kmeans_elbow.csv")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(ks, sse, "-o", color=MAU_CHINH, linewidth=2, markersize=6)
    ax.plot([ks[0], ks[-1]], [sse[0], sse[-1]], color=MAU_PHU, linewidth=1, linestyle="--",
            label="Đường nối điểm đầu và điểm cuối")
    ax.plot(k, sse[k - 1], "o", color=MAU_CHU, markersize=10, label=f"Điểm khuỷu: k = {k}")
    ax.set(xlabel="Số cụm k", ylabel="SSE (tổng bình phương khoảng cách tới tâm cụm)",
           title="Phương pháp Elbow chọn số cụm cho khách hàng nguy cơ cao")
    ax.set_xticks(ks)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K")
    ax.legend(loc="upper right")
    luu_hinh(fig, "13_kmeans_elbow.png")

    pipe_km = Pipeline(chuan_bi.steps + [("kmeans", KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE))])
    pipe_km.fit(X_cao)
    nhan_cum = pipe_km.named_steps["kmeans"].labels_
    gia_tri = pd.DataFrame(pipe_km[:2].transform(X_cao), columns=COT_PHAN_CUM)  # đơn vị gốc, đã điền thiếu + cắt
    ho_so = gia_tri.groupby(nhan_cum).mean()
    ho_so.insert(0, "so_khach", np.bincount(nhan_cum))
    ho_so.insert(1, "ti_le_%", ho_so["so_khach"] / len(nhan_cum) * 100)
    ho_so["xac_suat_roi_bo_tb"] = pd.Series(xac_suat_oof[nguy_co_cao]).groupby(nhan_cum).mean()
    ho_so["ti_le_roi_bo_thuc_te"] = pd.Series(y[nguy_co_cao].to_numpy()).groupby(nhan_cum).mean()
    ho_so.index.name = "cum"
    tam_z = pd.DataFrame(pipe_km.named_steps["kmeans"].cluster_centers_, columns=COT_PHAN_CUM)
    tam_z.index.name = "cum"

    print("\nĐặc điểm trung bình của từng cụm (đơn vị gốc; nhóm nguy cơ cao nói chung ở dòng 'chung'):")
    print(pd.concat([ho_so, gia_tri.mean().to_frame("chung").T]).round(2).to_string())
    print("\nĐặc điểm nổi bật của từng cụm (tâm cụm lệch so với trung bình nhóm nguy cơ cao, đơn vị độ lệch chuẩn):")
    for c, dong in tam_z.iterrows():
        noi_bat = dong.abs().sort_values(ascending=False).head(3).index
        print(f"  Cụm {c} ({ho_so.loc[c, 'ti_le_%']:.1f}%, tỉ lệ rời bỏ thực tế {ho_so.loc[c, 'ti_le_roi_bo_thuc_te']:.1%}): "
              + "; ".join(f"{d} {'cao' if dong[d] > 0 else 'thấp'} ({dong[d]:+.2f})" for d in noi_bat))
    luu_bang(pd.concat([ho_so, tam_z.add_prefix("z_")], axis=1).round(4), "kmeans_ho_so_cum.csv")

    fig, ax = plt.subplots(figsize=(12, 1.2 + 0.7 * k))
    gioi_han = 2.0   # màu bão hòa ở ±2 độ lệch chuẩn để các chênh lệch vừa phải vẫn nhìn rõ; số ghi trong ô
    ax.imshow(tam_z.values, cmap=CMAP_PHAN_KY, vmin=-gioi_han, vmax=gioi_han, aspect="auto")
    for i in range(k):
        for j in range(len(COT_PHAN_CUM)):
            ax.text(j, i, f"{tam_z.iat[i, j]:+.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(tam_z.iat[i, j]) > 0.6 * gioi_han else MAU_CHU)
    ax.set_xticks(range(len(COT_PHAN_CUM)), labels=COT_PHAN_CUM, rotation=30, ha="right")
    ax.set_yticks(range(k), labels=[f"Cụm {c}: {ho_so.loc[c, 'ti_le_%']:.0f}% khách, rời bỏ thực tế "
                                    f"{ho_so.loc[c, 'ti_le_roi_bo_thuc_te']:.0%}" for c in range(k)])
    ax.grid(False)
    ax.set_title("Tâm cụm so với trung bình nhóm nguy cơ cao (đơn vị độ lệch chuẩn; đỏ = cao hơn, "
                 "xanh = thấp hơn; màu đậm nhất từ ±2)")
    luu_hinh(fig, "14_kmeans_ho_so_cum.png")

    duong_dan = THU_MUC_MO_HINH / "kmeans_nguy_co_cao.joblib"
    joblib.dump({"pipeline": pipe_km, "cot": COT_PHAN_CUM, "k": k, "ho_so_cum": ho_so, "tam_cum_z": tam_z,
                 "nguong": nguong}, duong_dan, compress=3)
    print(f"  -> Đã lưu {duong_dan.parent.name}/{duong_dan.name}")
    return k


# ================================ 9. LƯU MÔ HÌNH ================================
def thong_tin_cot_dau_vao(X):
    """Thông tin từng cột gốc để app dựng form: cột số (trung vị làm giá trị mặc định, min, max)
    hoặc cột lựa chọn (giá trị phổ biến nhất làm mặc định, danh sách lựa chọn). Lấy từ tập huấn luyện."""
    thong_tin = {}
    for c in COT_DAU_VAO:
        cot = X[c]
        if pd.api.types.is_numeric_dtype(cot) and c not in COT_PHAN_LOAI:
            thong_tin[c] = {"kieu": "so", "mac_dinh": float(cot.median()), "nho_nhat": float(cot.min()),
                            "lon_nhat": float(cot.max()), "so_nguyen": bool((cot.dropna() % 1 == 0).all())}
        else:
            lua_chon = cot.dropna().astype(str).unique().tolist()
            thong_tin[c] = {"kieu": "lua_chon", "mac_dinh": str(cot.mode().iloc[0]),
                            "lua_chon": sorted(lua_chon, key=lambda v: (not v.isdigit(), int(v) if v.isdigit() else v))}
    return thong_tin


def luu_mo_hinh(ten, pipe, nguong, nguong_top_10, tham_so, do_do_cv, ket_qua_test, top_10, X):
    tieu_de("9. LƯU MÔ HÌNH CUỐI BẰNG JOBLIB (gồm cả các bước làm sạch và tiền xử lý)")
    # Thông tin cột cho form của app; các ô không có trên form được điền giá trị mặc định
    # (trung vị với cột số, giá trị phổ biến nhất với cột còn lại)
    thong_tin = thong_tin_cot_dau_vao(X)
    goi = {"pipeline": pipe, "ten_mo_hinh": ten, "tham_so": tham_so, "nguong": nguong,
           "nguong_top_10": nguong_top_10, "muc_nguy_co": MUC_NGUY_CO,
           "do_do_cv": do_do_cv, "do_do_test": ket_qua_test, "cot_quan_trong": top_10,
           "thong_tin_cot": thong_tin, "gia_tri_mac_dinh": {c: v["mac_dinh"] for c, v in thong_tin.items()},
           "cot_dau_vao": COT_DAU_VAO, "ngay_huan_luyen": time.strftime("%Y-%m-%d %H:%M"), "phien_ban": PHIEN_BAN}
    duong_dan = THU_MUC_MO_HINH / "mo_hinh_churn.joblib"
    joblib.dump(goi, duong_dan, compress=3)
    print(f"  -> Đã lưu {duong_dan.parent.name}/{duong_dan.name} ({duong_dan.stat().st_size / 1e6:.1f} MB)")
    print("Cách dùng: goi = joblib.load(...); p = goi['pipeline'].predict_proba(df_tho)[:, 1]; "
          "rời bỏ nếu p >= goi['nguong']")


# ============================ 10. LỊCH SỬ HỌC (để tab "Quá trình học" của app phát lại) ============================
# Random Forest: các mốc số cây được ghi lại (dày ở đầu vì AUC thay đổi nhanh khi rừng còn ít cây)
MOC_SO_CAY = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 140, 160, 180, 200]
DO_SAU_TOI_DA = 20                                       # Decision Tree: thử độ sâu 1..20
DO_SAU_VE_SO_DO = (1, 2, 3)                              # cây đủ nhỏ để vẽ sơ đồ
CAC_K_KNN = [1, 3, 5, 10, 15, 25, 50, 75, 100, 150, 200, 300]
SO_DIEM_TRAIN_KNN = 8000      # điểm "train" của KNN tính trên mẫu 8,000 khách của sub-train cho nhanh
# Màu nút trong sơ đồ cây: xanh = tỉ lệ rời bỏ thấp hơn mức chung, cam = cao hơn (cùng màu hai lớp ở eda.py)
CMAP_NUT_CAY = LinearSegmentedColormap.from_list("nut_cay", ["#86b6ef", "#f0efec", "#f3a17f"])


def lay_mo_hinh(ten, ung_vien):
    """Bước 'mo_hinh' (chưa huấn luyện) với tham số đã chọn ở mục 4 nếu thuật toán được tinh chỉnh,
    ngược lại là tham số ban đầu của mục 2."""
    pipe = ung_vien[ten][0] if ten in ung_vien else tao_pipeline(tao_5_mo_hinh()[ten])
    return clone(pipe.named_steps["mo_hinh"])


def lich_su_random_forest(rf, A_a, y_a, A_b, y_b):
    """Trồng thêm dần cây bằng warm_start: mỗi lần fit chỉ trồng THÊM cây mới, giữ nguyên các cây cũ.
    Xác suất của rừng = trung bình xác suất của các cây, nên chỉ cần cộng dồn xác suất của các cây mới."""
    so_cay_cuoi = rf.n_estimators
    moc = [m for m in MOC_SO_CAY if m < so_cay_cuoi] + [so_cay_cuoi]
    rf.set_params(warm_start=True)
    A_a32, A_b32 = A_a.astype(np.float32), A_b.astype(np.float32)   # cây trong rừng dự đoán trên float32
    tong_a, tong_b = np.zeros(len(A_a)), np.zeros(len(A_b))
    dong, da_co, bat_dau = [], 0, time.time()
    with warnings.catch_warnings():
        # scikit-learn cảnh báo dùng class_weight="balanced_subsample" với warm_start khi dữ liệu của các
        # lần fit khác nhau; ở đây mọi lần fit dùng CÙNG dữ liệu nên rừng giống hệt khi fit một lần
        warnings.filterwarnings("ignore", message=".*warm_start.*", category=UserWarning)
        for so_cay in moc:
            rf.set_params(n_estimators=so_cay).fit(A_a, y_a)
            for cay in rf.estimators_[da_co:]:
                tong_a += cay.predict_proba(A_a32, check_input=False)[:, 1]
                tong_b += cay.predict_proba(A_b32, check_input=False)[:, 1]
            da_co = so_cay
            dong.append({"so_cay": so_cay, "auc_train": roc_auc_score(y_a, tong_a),
                         "auc_validation": roc_auc_score(y_b, tong_b), "thoi_gian_s": time.time() - bat_dau})
    lech = np.abs(tong_b / da_co - rf.predict_proba(A_b)[:, 1]).max()
    print(f"  Kiểm tra: xác suất cộng dồn khớp predict_proba của rừng {da_co} cây (lệch lớn nhất {lech:.1e})")
    return pd.DataFrame(dong)


def ve_so_do_cay(cay, ten_dac_trung, chuan_hoa, A_a, y_a, ten_tep):
    """Sơ đồ cây nhỏ: điều kiện chia (đơn vị gốc), số khách và tỉ lệ rời bỏ THỰC TẾ ở mỗi nút."""
    t = cay.tree_
    duong_di = cay.decision_path(A_a)                              # khách i có đi qua nút j không
    so_khach = np.asarray(duong_di.sum(axis=0)).ravel()
    ti_le = np.asarray(duong_di[np.asarray(y_a) == 1].sum(axis=0)).ravel() / so_khach
    ti_le_chung = float(np.mean(y_a))
    # Vị trí: các lá xếp lần lượt từ trái sang phải, nút cha nằm giữa hai nút con
    vi_tri, so_la = {}, [0]

    def dat_vi_tri(nut, sau):
        if t.children_left[nut] == -1:
            x = so_la[0]
            so_la[0] += 1
        else:
            x = (dat_vi_tri(t.children_left[nut], sau + 1) + dat_vi_tri(t.children_right[nut], sau + 1)) / 2
        vi_tri[nut] = (x, -sau)
        return x

    dat_vi_tri(0, 0)
    chuan_mau = TwoSlopeNorm(vcenter=ti_le_chung, vmin=min(ti_le.min(), ti_le_chung - 0.01),
                             vmax=max(ti_le.max(), ti_le_chung + 0.01))
    fig, ax = plt.subplots(figsize=(max(7.0, 2.4 * so_la[0]), 1.0 + 1.5 * (cay.get_depth() + 1)))
    for nut, (x, y_nut) in vi_tri.items():
        for con, nhan in ((t.children_left[nut], "Đúng"), (t.children_right[nut], "Sai")):
            if con != -1:
                x_con, y_con = vi_tri[con]
                ax.plot([x, x_con], [y_nut, y_con], color=MAU_TRUC, linewidth=1.2, zorder=1)
                ax.text((x + x_con) / 2, (y_nut + y_con) / 2, nhan, ha="center", va="center", fontsize=8,
                        color=MAU_CHU_PHU, bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"}, zorder=2)
        la = t.children_left[nut] == -1
        # class_weight="balanced": lá dự đoán "rời bỏ" khi tỉ lệ rời bỏ của lá cao hơn tỉ lệ chung
        dong_dau = (f"Dự đoán: {'RỜI BỎ' if cay.classes_[t.value[nut, 0].argmax()] == 1 else 'ở lại'}" if la
                    else mo_ta_dieu_kien(ten_dac_trung[t.feature[nut]], t.threshold[nut], chuan_hoa))
        ax.text(x, y_nut, f"{dong_dau}\n{so_khach[nut]:,} khách\nrời bỏ thực tế {ti_le[nut]:.1%}", ha="center",
                va="center", fontsize=8.5, color=MAU_CHU, fontweight="semibold" if la else "normal", zorder=3,
                bbox={"boxstyle": "round,pad=0.5", "fc": CMAP_NUT_CAY(chuan_mau(ti_le[nut])), "ec": MAU_TRUC})
    ax.set_xlim(-0.6, so_la[0] - 0.4)
    ax.set_ylim(-cay.get_depth() - 0.5, 0.5)
    ax.set_axis_off()
    ax.set_title(f"Decision Tree độ sâu {cay.get_depth()} ({so_la[0]} lá), học trên sub-train\nMàu cam: tỉ lệ rời "
                 f"bỏ cao hơn mức chung {ti_le_chung:.1%}, xanh: thấp hơn. Nhánh trái = điều kiện Đúng")
    luu_hinh(fig, ten_tep)


def lich_su_decision_tree(cay_mau, A_a, y_a, A_b, y_b, ten_dac_trung, chuan_hoa):
    """Tăng dần độ sâu tối đa: điểm train tăng mãi, điểm validation đạt đỉnh rồi giảm (quá khớp)."""
    dong, bat_dau = [], time.time()
    for do_sau in range(1, DO_SAU_TOI_DA + 1):
        cay = clone(cay_mau).set_params(max_depth=do_sau).fit(A_a, y_a)
        dong.append({"do_sau_toi_da": do_sau, "do_sau_thuc_te": cay.get_depth(), "so_nut_la": cay.get_n_leaves(),
                     "auc_train": roc_auc_score(y_a, cay.predict_proba(A_a)[:, 1]),
                     "auc_validation": roc_auc_score(y_b, cay.predict_proba(A_b)[:, 1]),
                     "thoi_gian_s": time.time() - bat_dau})
        if do_sau in DO_SAU_VE_SO_DO:
            ve_so_do_cay(cay, ten_dac_trung, chuan_hoa, A_a, y_a, f"18_cay_quyet_dinh_do_sau_{do_sau}.png")
    return pd.DataFrame(dong)


def lich_su_knn(knn_mau, A_a, y_a, A_b, y_b):
    """KNN không có vòng lặp huấn luyện: 'học' chỉ là lưu dữ liệu. Ta tìm sẵn 300 láng giềng gần nhất
    của mỗi điểm một lần, rồi với mỗi k lấy tỉ lệ rời bỏ trong k láng giềng đầu tiên
    (đúng bằng predict_proba của KNeighborsClassifier(n_neighbors=k, weights="uniform"))."""
    y_a = np.asarray(y_a)
    knn = clone(knn_mau).set_params(n_neighbors=max(CAC_K_KNN), weights="uniform").fit(A_a, y_a)
    chon = np.random.default_rng(RANDOM_STATE).choice(len(A_a), min(SO_DIEM_TRAIN_KNN, len(A_a)), replace=False)
    with sklearn.config_context(working_memory=256):   # tính khoảng cách theo từng khối nhỏ để tiết kiệm RAM
        lang_gieng_b = knn.kneighbors(A_b, return_distance=False)          # sắp xếp từ gần đến xa
        lang_gieng_a = knn.kneighbors(A_a[chon], return_distance=False)    # mỗi điểm là láng giềng của chính nó
    dong = [{"k": k, "auc_train_mau": roc_auc_score(y_a[chon], y_a[lang_gieng_a[:, :k]].mean(axis=1)),
             "auc_validation": roc_auc_score(y_b, y_a[lang_gieng_b[:, :k]].mean(axis=1))} for k in CAC_K_KNN]
    return pd.DataFrame(dong)


def du_lieu_sub_train(X, y):
    """Chia tập huấn luyện thành 80% sub-train / 20% validation (phân tầng) và tiền xử lý CHỈ học từ sub-train.
    Dùng chung cho mục 10 và 11 nên hai mục chấm điểm trên cùng một bộ validation; tập kiểm tra không dùng."""
    X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    bo = tao_pipeline("passthrough").fit(X_a, y_a)          # làm sạch + tiền xử lý
    return X_a, X_b, y_a, y_b, bo, bo.transform(X_a), bo.transform(X_b)


def ghi_lich_su_hoc(X, y, ung_vien):
    tieu_de("10. LỊCH SỬ HỌC CỦA RANDOM FOREST, DECISION TREE VÀ KNN (để app phát lại)")
    X_a, X_b, y_a, y_b, bo, A_a, A_b = du_lieu_sub_train(X, y)
    ten_dac_trung = bo.named_steps["tien_xu_ly"].get_feature_names_out()
    chuan_hoa = tham_so_chuan_hoa(bo.named_steps["tien_xu_ly"])      # để ghi ngưỡng chia theo đơn vị gốc
    print(f"Sub-train {len(X_a):,} dòng / validation {len(X_b):,} dòng (tách từ tập huấn luyện; tập kiểm tra "
          "không dùng). Mô hình dùng tham số đã chọn ở mục 4 (hoặc tham số ban đầu nếu không tinh chỉnh).")

    rf, cay, knn = (lay_mo_hinh(t, ung_vien) for t in ("Random Forest", "Decision Tree", "KNN"))
    tham_so_rf = {k: rf.get_params()[k] for k in ("n_estimators", "max_features", "min_samples_leaf", "class_weight")}
    tham_so_cay = {k: cay.get_params()[k] for k in ("max_depth", "min_samples_leaf", "class_weight")}

    rf_ls = lich_su_random_forest(rf, A_a, y_a, A_b, y_b)
    print(f"a) Random Forest {tham_so_rf}: thêm dần cây bằng warm_start ({rf_ls['thoi_gian_s'].iloc[-1]:.0f} giây)")
    print(rf_ls.iloc[[0, 4, 7, 10, 14, 17, -1]].round(4).to_string(index=False))
    luu_bang(rf_ls.set_index("so_cay").round(5), "lich_su_rf_so_cay.csv")

    cay_ls = lich_su_decision_tree(cay, A_a, y_a, A_b, y_b, ten_dac_trung, chuan_hoa)
    dinh = cay_ls.loc[cay_ls["auc_validation"].idxmax()]
    print(f"b) Decision Tree {tham_so_cay}, tăng dần max_depth ({cay_ls['thoi_gian_s'].iloc[-1]:.0f} giây). "
          f"AUC validation cao nhất {dinh['auc_validation']:.4f} tại độ sâu {int(dinh['do_sau_toi_da'])}:")
    print(cay_ls.drop(columns="thoi_gian_s").round(4).to_string(index=False))
    luu_bang(cay_ls.set_index("do_sau_toi_da").round(5), "lich_su_dt_do_sau.csv")

    bat_dau = time.time()
    knn_ls = lich_su_knn(knn, A_a, y_a, A_b, y_b)
    print(f"c) KNN theo số láng giềng k ({time.time() - bat_dau:.0f} giây; dự án dùng k = {knn.n_neighbors}):")
    print(knn_ls.round(4).to_string(index=False))
    luu_bang(knn_ls.set_index("k").round(5), "lich_su_knn_theo_k.csv")

    # Hình tĩnh cho báo cáo: ba đường cong học trên cùng bộ sub-train / validation
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, bang, x, cot_train, ten_x, tieu_de_hinh, vi_tri_chu_giai in (
            (ax1, rf_ls, "so_cay", "auc_train", "Số cây trong rừng", "a) Random Forest: AUC theo số cây", "center right"),
            (ax2, cay_ls, "do_sau_toi_da", "auc_train", "Độ sâu tối đa của cây", "b) Decision Tree: AUC theo độ sâu",
             "upper left"),
            (ax3, knn_ls, "k", "auc_train_mau", "Số láng giềng k (thang log)", "c) KNN: AUC theo k", "upper right")):
        ax.plot(bang[x], bang[cot_train], color=MAU_THU_HAI, linewidth=2, label="Sub-train")
        ax.plot(bang[x], bang["auc_validation"], color=MAU_CHINH, linewidth=2, label="Validation")
        ax.set(xlabel=ten_x, ylabel="ROC-AUC", title=tieu_de_hinh)
        ax.legend(loc=vi_tri_chu_giai)
    ax2.set_xticks(range(2, DO_SAU_TOI_DA + 1, 2))
    ax2.axvline(tham_so_cay["max_depth"], color=MAU_PHU, linewidth=1, linestyle="--")
    ax2.annotate(f"độ sâu đã chọn = {tham_so_cay['max_depth']}", (tham_so_cay["max_depth"], ax2.get_ylim()[0]),
                 xytext=(4, 6), textcoords="offset points", color=MAU_CHU_PHU, fontsize=8.5)
    ax3.set_xscale("log")
    ax3.axvline(knn.n_neighbors, color=MAU_PHU, linewidth=1, linestyle="--")
    ax3.annotate(f"k dự án = {knn.n_neighbors}", (knn.n_neighbors, ax3.get_ylim()[0]), xytext=(4, 6),
                 textcoords="offset points", color=MAU_CHU_PHU, fontsize=8.5)
    fig.tight_layout()
    luu_hinh(fig, "17_qua_trinh_hoc.png")
    thong_tin = {"so_dong_sub_train": len(X_a), "so_dong_validation": len(X_b), "tham_so_rf": tham_so_rf,
                 "tham_so_cay": tham_so_cay, "k_knn": knn.n_neighbors,
                 "so_diem_train_knn": min(SO_DIEM_TRAIN_KNN, len(X_a))}
    return thong_tin, (rf_ls, cay_ls, knn_ls)      # bảng lịch sử dùng tiếp ở mục 11


# ============================ 11. GIẢI THÍCH CHÊNH LỆCH GIỮA CÁC THUẬT TOÁN ============================
# Các kiểm tra chỉ dùng tập huấn luyện: dự đoán out-of-fold của mục 2 và bộ sub-train / validation của mục 10.
SO_KHOANG_PHI_TUYEN = 10      # chia mỗi đặc trưng thành 10 khoảng phân vị
SO_DIEM_DO_KHOANG_CACH = 1000  # số khách validation dùng để đo độ "co cụm" của khoảng cách trong KNN
SO_DAC_TRUNG_KNN_GON = 10      # KNN rút gọn: 10 đặc trưng tương quan mạnh nhất với nhãn (tính trên sub-train)


def so_sanh_tung_fold(bang_goc, ket_qua_cv):
    """So từng cặp thuật toán liền kề trong bảng xếp hạng trên CÙNG 5 fold (mọi mô hình dùng chung cách chia CV).
    Khoảng chênh lặp lại ở cả 5 fold thì khó là do may rủi của một lần chia dữ liệu."""
    thu_tu = list(bang_goc.index)
    auc_fold = pd.DataFrame({ten: ket_qua_cv[ten][1] for ten in thu_tu},
                            index=pd.Index([f"fold_{i + 1}" for i in range(CV.get_n_splits())], name="fold")).T
    auc_fold.index.name = "mo_hinh"
    dong = []
    for tot, kem in zip(thu_tu[:-1], thu_tu[1:]):
        chenh = ket_qua_cv[tot][1] - ket_qua_cv[kem][1]
        dong.append({"mo_hinh_tot": tot, "mo_hinh_kem": kem, "chenh_auc_tb": chenh.mean(), "chenh_nho_nhat": chenh.min(),
                     "chenh_lon_nhat": chenh.max(), "so_fold_hon": int((chenh > 0).sum()), "so_fold": len(chenh)})
    return auc_fold, pd.DataFrame(dong)


def kiem_tra_phi_tuyen(X, y, cac_cot):
    """Với từng đặc trưng, xếp hạng khách theo 2 cách rồi tính ROC-AUC:
    (1) theo đúng giá trị đặc trưng, chỉ một chiều tăng hoặc giảm: đây là kiểu tác động duy nhất mà
        Logistic Regression cho một đặc trưng (log-odds tuyến tính theo x);
    (2) theo tỉ lệ rời bỏ của khoảng phân vị chứa khách, tỉ lệ này học từ phần huấn luyện của từng fold
        (cho phép tỉ lệ lên xuống, giống cách mô hình cây chia khoảng).
    Cách (2) cao hơn rõ nghĩa là quan hệ giữa đặc trưng và nhãn không đơn điệu (phi tuyến)."""
    X_s, y_arr = lam_sach(X), np.asarray(y)
    tong_hop, khoang_ds = [], []
    for c in cac_cot:
        x = X_s[c].fillna(X_s[c].median()).to_numpy(dtype=float)
        auc_1c = roc_auc_score(y_arr, x)
        khoang = pd.qcut(x, SO_KHOANG_PHI_TUYEN, labels=False, duplicates="drop")   # chia theo x, không dùng nhãn
        oof = np.empty(len(y_arr))
        for tr, va in CV.split(x.reshape(-1, 1), y_arr):
            ti_le = pd.Series(y_arr[tr]).groupby(khoang[tr]).mean()
            oof[va] = pd.Series(khoang[va]).map(ti_le).fillna(y_arr[tr].mean()).to_numpy()
        tong_hop.append({"dac_trung": c, "auc_mot_chieu": max(auc_1c, 1 - auc_1c),
                         "chieu": "càng lớn càng dễ rời bỏ" if auc_1c >= 0.5 else "càng nhỏ càng dễ rời bỏ",
                         "auc_theo_khoang": roc_auc_score(y_arr, oof), "so_khoang": int(khoang.max()) + 1})
        g = pd.DataFrame({"x": x, "y": y_arr, "k": khoang}).groupby("k")
        khoang_ds.append(pd.DataFrame({"dac_trung": c, "tu": g["x"].min(), "den": g["x"].max(), "trung_vi": g["x"].median(),
                                       "so_khach": g.size(), "ti_le_roi_bo": g["y"].mean()}).rename_axis("khoang").reset_index())
    bang = pd.DataFrame(tong_hop)
    bang["chenh_lech"] = bang["auc_theo_khoang"] - bang["auc_mot_chieu"]
    return bang.sort_values("chenh_lech", ascending=False), pd.concat(khoang_ds, ignore_index=True)


def kiem_tra_knn(knn_mau, A_a, y_a, A_b, y_b, ten_dac_trung):
    """KNN đo khoảng cách trên MỌI đặc trưng như nhau. So 2 cách: dùng cả 107 đặc trưng và chỉ dùng 10 đặc trưng
    tương quan mạnh nhất với nhãn (chọn trên sub-train, không nhìn validation). Đo thêm độ 'co cụm':
    khoảng cách tới láng giềng gần nhất chia cho khoảng cách trung bình tới mọi khách sub-train; tỉ số càng gần 1
    thì 'gần' và 'xa' càng khó phân biệt (lời nguyền số chiều)."""
    y_a, y_b = np.asarray(y_a), np.asarray(y_b)
    r = pd.DataFrame(A_a, columns=ten_dac_trung).corrwith(pd.Series(y_a), method="spearman").abs().fillna(0)
    gon = list(r.sort_values(ascending=False).index[:SO_DAC_TRUNG_KNN_GON])
    vi_tri_gon = [list(ten_dac_trung).index(c) for c in gon]
    hoi = np.random.default_rng(RANDOM_STATE).choice(len(A_b), min(SO_DIEM_DO_KHOANG_CACH, len(A_b)), replace=False)
    dong = []
    for cach, cot in ((f"Tất cả {A_a.shape[1]} đặc trưng", list(range(A_a.shape[1]))),
                      (f"{len(gon)} đặc trưng tương quan mạnh nhất", vi_tri_gon)):
        Aa, Ab = A_a[:, cot], A_b[:, cot]
        with sklearn.config_context(working_memory=256):        # tính khoảng cách theo từng khối nhỏ (tiết kiệm RAM)
            p = clone(knn_mau).fit(Aa, y_a).predict_proba(Ab)[:, 1]
            ti_so = []
            for i in range(0, len(hoi), 100):
                kc = pairwise_distances(Ab[hoi[i:i + 100]], Aa)
                ti_so.append(kc.min(axis=1) / kc.mean(axis=1))
        dong.append({"cach": cach, "so_chieu": len(cot), "auc_validation": roc_auc_score(y_b, p),
                     "ti_so_gan_nhat_tren_trung_binh": float(np.median(np.concatenate(ti_so)))})
    return pd.DataFrame(dong), gon


def kiem_tra_xac_suat(ket_qua_cv):
    """Tỉ lệ dự đoán out-of-fold bị đẩy sát 0 hoặc 1. Naive Bayes nhân xác suất của từng đặc trưng như thể chúng
    độc lập: khi nhiều đặc trưng cùng mang một thông tin, bằng chứng bị đếm nhiều lần nên xác suất cực đoan."""
    return pd.DataFrame([{"mo_hinh": ten, "ti_le_duoi_1%": float(np.mean(p < 0.01)), "ti_le_tren_99%": float(np.mean(p > 0.99)),
                          "ti_le_cuc_doan": float(np.mean((p < 0.01) | (p > 0.99)))} for ten, (p, _) in ket_qua_cv.items()])


def dac_diem_du_lieu(bo, A_a):
    """Các đặc điểm dữ liệu liên quan tới giả định của Naive Bayes, tính trên sub-train sau tiền xử lý."""
    vi_tri = bo.named_steps["tien_xu_ly"].output_indices_
    so = pd.DataFrame(A_a[:, vi_tri["so"]])
    r = so.corr(method="spearman").abs().to_numpy()
    cap_cao = int((np.triu(r, k=1) >= 0.8).sum())
    return {"so_dac_trung": int(A_a.shape[1]), "so_cot_so": int(so.shape[1]),
            "so_cot_0_1": int(A_a.shape[1] - so.shape[1]),
            "so_cot_so_lech_manh": int((so.skew().abs() > 1).sum()),       # |độ lệch| > 1: phân phối lệch, không chuẩn
            "so_cap_tuong_quan_cao": cap_cao}


def ve_giai_thich(auc_fold, phi_tuyen, khoang, xac_suat):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 9))
    cac_fold = np.arange(1, auc_fold.shape[1] + 1)
    for ten in MAU_MO_HINH:
        if ten in auc_fold.index:
            ax1.plot(cac_fold, auc_fold.loc[ten], "-o", color=MAU_MO_HINH[ten], linewidth=2, markersize=6, label=ten)
    ax1.set_xticks(cac_fold, labels=[f"Fold {i}" for i in cac_fold])
    ax1.set(ylabel="ROC-AUC", title="a) ROC-AUC của 5 thuật toán trên từng fold (cùng một cách chia)")
    ax1.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    for ax, (_, dong), ky_hieu in zip((ax2, ax3), phi_tuyen.head(2).iterrows(), ("b", "c")):
        k = khoang[khoang["dac_trung"] == dong["dac_trung"]]
        ax.plot(k["trung_vi"], k["ti_le_roi_bo"] * 100, "-o", color=MAU_CHINH, linewidth=2, markersize=6)
        tb = (k["ti_le_roi_bo"] * k["so_khach"]).sum() / k["so_khach"].sum() * 100
        ax.axhline(tb, color=MAU_PHU, linewidth=1, linestyle="--", label=f"Trung bình {tb:.1f}%")
        ax.set(xlabel=f"{dong['dac_trung']} (trung vị của mỗi khoảng phân vị)", ylabel="Tỉ lệ rời bỏ (%)",
               title=f"{ky_hieu}) {dong['dac_trung']}: AUC một chiều {dong['auc_mot_chieu']:.3f}, "
                     f"theo khoảng {dong['auc_theo_khoang']:.3f}")
        ax.legend(loc="upper right")
    xs = xac_suat.set_index("mo_hinh").reindex([t for t in MAU_MO_HINH if t in set(xac_suat["mo_hinh"])])
    ax4.barh(xs.index[::-1], xs["ti_le_cuc_doan"][::-1] * 100, height=0.55, color=[MAU_MO_HINH[t] for t in xs.index[::-1]])
    for i, v in enumerate(xs["ti_le_cuc_doan"][::-1] * 100):
        ax4.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8.5, color=MAU_CHU_PHU)
    ax4.set_xlim(0, max(5, xs["ti_le_cuc_doan"].max() * 100 * 1.15))
    ax4.grid(axis="y", visible=False)
    ax4.set(xlabel="% khách có xác suất out-of-fold < 1% hoặc > 99%", title="d) Xác suất bị đẩy sát 0 hoặc 1")
    fig.tight_layout()
    luu_hinh(fig, "19_giai_thich_chenh_lech.png")


def giai_thich_chenh_lech(X, y, bang_goc, ket_qua_cv, bang_pca, ung_vien, top_10, bang_lich_su):
    tieu_de("11. GIẢI THÍCH CHÊNH LỆCH GIỮA CÁC THUẬT TOÁN (chỉ dùng tập huấn luyện)")
    bat_dau = time.time()

    # a) Khoảng chênh có lặp lại trên từng fold không
    auc_fold, cap = so_sanh_tung_fold(bang_goc, ket_qua_cv)
    print("a) So từng cặp liền kề trong bảng xếp hạng trên CÙNG 5 fold:")
    for _, d in cap.iterrows():
        print(f"   {d['mo_hinh_tot']} hơn {d['mo_hinh_kem']}: trung bình {d['chenh_auc_tb']:+.4f} AUC, hơn ở "
              f"{d['so_fold_hon']}/{d['so_fold']} fold (chênh từ {d['chenh_nho_nhat']:+.4f} đến {d['chenh_lon_nhat']:+.4f})")
    luu_bang(auc_fold.round(5), "auc_tung_fold.csv")
    luu_bang(cap.set_index("mo_hinh_tot").round(5), "giai_thich_cap_thuat_toan.csv")

    # b) Quan hệ phi tuyến: vì sao mô hình cây hơn Logistic Regression
    cot_so = [c for c in top_10 if c in COT_SO]
    phi_tuyen, khoang = kiem_tra_phi_tuyen(X, y, cot_so)
    print(f"\nb) Quan hệ phi tuyến ({len(cot_so)} cột số trong 10 cột quan trọng nhất). ROC-AUC khi xếp khách theo đúng một "
          "đặc trưng: một chiều (như Logistic Regression) và theo tỉ lệ rời bỏ của 10 khoảng phân vị (như mô hình cây):")
    print(phi_tuyen.round(4).to_string(index=False))
    luu_bang(phi_tuyen.set_index("dac_trung").round(5), "giai_thich_phi_tuyen.csv")
    luu_bang(khoang.set_index("dac_trung").round(5), "giai_thich_ti_le_theo_khoang.csv")

    # c) KNN và số chiều
    X_a, X_b, y_a, y_b, bo, A_a, A_b = du_lieu_sub_train(X, y)
    ten = bo.named_steps["tien_xu_ly"].get_feature_names_out()
    knn, gon = kiem_tra_knn(lay_mo_hinh("KNN", ung_vien), A_a, y_a, A_b, y_b, ten)
    print("\nc) KNN (k như mục 2) trên bộ sub-train / validation của mục 10:")
    print(knn.round(4).to_string(index=False))
    print(f"   10 đặc trưng tương quan mạnh nhất với nhãn (tính trên sub-train): {gon}")
    luu_bang(knn.set_index("cach").round(5), "giai_thich_knn.csv")

    # d) Naive Bayes: giả định độc lập và phân phối chuẩn
    xac_suat = kiem_tra_xac_suat(ket_qua_cv)
    dac_diem = dac_diem_du_lieu(bo, A_a)
    print("\nd) Tỉ lệ dự đoán out-of-fold bị đẩy sát 0 hoặc 1:")
    print(xac_suat.round(4).to_string(index=False))
    print(f"   Dữ liệu sau tiền xử lý: {dac_diem['so_dac_trung']} đặc trưng, trong đó {dac_diem['so_cot_0_1']} cột chỉ "
          f"nhận 0/1 (Gaussian NB vẫn coi là phân phối chuẩn); {dac_diem['so_cot_so_lech_manh']}/{dac_diem['so_cot_so']} cột "
          f"số lệch mạnh (|độ lệch| > 1); {dac_diem['so_cap_tuong_quan_cao']} cặp cột số có |Spearman r| ≥ 0.8.")
    luu_bang(xac_suat.set_index("mo_hinh").round(5), "giai_thich_xac_suat.csv")
    ve_giai_thich(auc_fold, phi_tuyen, khoang, xac_suat)

    # Nhận xét tổng hợp (in ra để đưa vào báo cáo); mọi con số lấy từ các bảng vừa tính
    print("\nNhận xét:")
    rf_ls, cay_ls, knn_ls = bang_lich_su
    dinh_cay = cay_ls.loc[cay_ls["auc_validation"].idxmax()]
    print(f"  - Random Forest so với Decision Tree: rừng 1 cây chỉ đạt AUC validation {rf_ls['auc_validation'].iloc[0]:.4f}, "
          f"{int(rf_ls['so_cay'].iloc[-1])} cây đạt {rf_ls['auc_validation'].iloc[-1]:.4f}; một cây đơn tốt nhất đạt "
          f"{dinh_cay['auc_validation']:.4f} (độ sâu {int(dinh_cay['do_sau_toi_da'])}) và quá khớp khi sâu hơn (độ sâu "
          f"{int(cay_ls['do_sau_toi_da'].iloc[-1])}: train {cay_ls['auc_train'].iloc[-1]:.4f}, validation "
          f"{cay_ls['auc_validation'].iloc[-1]:.4f}) -> lấy trung bình nhiều cây khác nhau làm giảm phương sai.")
    phi = phi_tuyen[phi_tuyen["chenh_lech"] > 0.01]
    for _, d in phi.iterrows():
        k = khoang[khoang["dac_trung"] == d["dac_trung"]]
        dinh = k.loc[k["ti_le_roi_bo"].idxmax()]
        print(f"  - Cây so với Logistic Regression: với {d['dac_trung']}, xếp theo một chiều chỉ đạt AUC "
              f"{d['auc_mot_chieu']:.4f}, theo khoảng đạt {d['auc_theo_khoang']:.4f}; tỉ lệ rời bỏ cao nhất "
              f"{dinh['ti_le_roi_bo']:.1%} ở khoảng {dinh['tu']:g}-{dinh['den']:g} -> quan hệ lên xuống, mô hình tuyến tính "
              "không biểu diễn được nếu không tự tạo thêm đặc trưng.")
    if phi.empty:
        print("  - Không đặc trưng nào cho thấy quan hệ phi tuyến rõ (chênh lệch AUC ≤ 0.01).")
    day, gon_ = knn.iloc[0], knn.iloc[1]
    if gon_["auc_validation"] > day["auc_validation"] + 0.005:
        print(f"  - KNN: bớt còn {gon_['so_chieu']} đặc trưng thì AUC tăng {day['auc_validation']:.4f} -> "
              f"{gon_['auc_validation']:.4f}: nhiều chiều không liên quan làm khoảng cách mất ý nghĩa.")
    else:
        print(f"  - KNN: bớt còn {gon_['so_chieu']} đặc trưng làm khoảng cách phân biệt rõ hơn (tỉ số gần nhất / trung bình "
              f"{day['ti_so_gan_nhat_tren_trung_binh']:.3f} -> {gon_['ti_so_gan_nhat_tren_trung_binh']:.3f}) nhưng AUC không "
              f"tăng ({day['auc_validation']:.4f} -> {gon_['auc_validation']:.4f}): số chiều không phải nguyên nhân chính. "
              f"Với k = {int(knn_ls['k'].iloc[0])} AUC validation chỉ {knn_ls['auc_validation'].iloc[0]:.4f}, phải gộp tới "
              f"k = {int(knn_ls.loc[knn_ls['auc_validation'].idxmax(), 'k'])} mới đạt "
              f"{knn_ls['auc_validation'].max():.4f}: tín hiệu yếu so với nhiễu, KNN chỉ lấy trung bình nhãn của các khách "
              "'giống nhau' và không học được đặc trưng nào quan trọng hơn.")
    xs = xac_suat.set_index("mo_hinh")["ti_le_cuc_doan"]
    if "Gaussian Naive Bayes" in xs.index and "Gaussian Naive Bayes" in bang_pca.index:
        print(f"  - Naive Bayes: {xs['Gaussian Naive Bayes']:.1%} dự đoán sát 0 hoặc 1 (các mô hình khác tối đa "
              f"{xs.drop('Gaussian Naive Bayes').max():.1%}); PCA khử tương quan làm AUC của NB thay đổi "
              f"{bang_pca.loc['Gaussian Naive Bayes', 'chenh_lech_auc']:+.4f} trong khi các mô hình khác giảm; "
              f"{dac_diem['so_cot_0_1']}/{dac_diem['so_dac_trung']} đặc trưng chỉ nhận 0/1 -> giả định độc lập và phân phối "
              "chuẩn bị vi phạm, bằng chứng bị đếm trùng.")
    print(f"  ({time.time() - bat_dau:.0f} giây)")
    return {**dac_diem, "dac_trung_knn_gon": gon}


def main():
    bat_dau = time.time()
    tao_thu_muc()
    X_train, X_test, y_train, y_test = doc_va_chia()
    print(f"Tập huấn luyện: {len(X_train):,} dòng (rời bỏ {y_train.mean():.2%}) | "
          f"tập kiểm tra: {len(X_test):,} dòng (rời bỏ {y_test.mean():.2%})")

    in_ly_do_chon()                                                            # 1
    bang_goc, ket_qua_cv = so_sanh_5_thuat_toan(X_train, y_train)              # 2
    n_pca, bang_pca = thi_nghiem_pca(X_train, y_train, bang_goc)              # 3
    ung_vien = tinh_chinh(X_train, y_train, bang_goc, ket_qua_cv)              # 4
    ten, pipe, xac_suat_oof, nguong, nguong_top_10, do_do_cv, tham_so = chon_mo_hinh_cuoi(ung_vien, y_train)  # 5
    pipe.fit(X_train, y_train)                    # huấn luyện lại trên TOÀN BỘ tập huấn luyện
    ket_qua_test = danh_gia_tap_test(ten, pipe, nguong, nguong_top_10, X_test, y_test)  # 6
    top_10 = phan_tich_do_quan_trong(ten, pipe, ung_vien, bang_goc, X_train, y_train)  # 7
    k = phan_cum_kmeans(X_train, y_train, xac_suat_oof, nguong)                # 8
    luu_mo_hinh(ten, pipe, nguong, nguong_top_10, tham_so, do_do_cv, ket_qua_test, top_10, X_train)  # 9
    lich_su_hoc, bang_lich_su = ghi_lich_su_hoc(X_train, y_train, ung_vien)    # 10
    giai_thich = giai_thich_chenh_lech(X_train, y_train, bang_goc, ket_qua_cv, bang_pca, ung_vien, top_10,
                                       bang_lich_su)                           # 11

    # Tóm tắt các con số chính cho app (đọc bằng json.load) và cho báo cáo
    tom_tat = {"so_dong_huan_luyen": len(X_train), "so_dong_kiem_tra": len(X_test),
               "ti_le_roi_bo_huan_luyen": y_train.mean(), "ti_le_roi_bo_kiem_tra": y_test.mean(),
               "so_fold_cv": CV.get_n_splits(), "ti_le_mau_tinh_chinh": TI_LE_MAU_TINH_CHINH,
               "mo_hinh_cuoi": ten, "tham_so": tham_so, "nguong": nguong, "nguong_top_10": nguong_top_10,
               "muc_nguy_co": MUC_NGUY_CO, "do_do_cv": do_do_cv,
               "do_do_test": ket_qua_test, "so_thanh_phan_pca_95": n_pca, "so_cum_kmeans": k,
               "cot_quan_trong": top_10, "lich_su_hoc": lich_su_hoc, "giai_thich_chenh_lech": giai_thich,
               "thoi_gian_chay_phut": (time.time() - bat_dau) / 60,
               "phien_ban": PHIEN_BAN}
    with open(THU_MUC_KET_QUA / "tom_tat_huan_luyen.json", "w", encoding="utf-8") as tep:
        json.dump(tom_tat, tep, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))   # đổi số kiểu numpy
    print("  -> Đã lưu results/tom_tat_huan_luyen.json")
    print(f"\nHoàn tất sau {(time.time() - bat_dau) / 60:.1f} phút.")


if __name__ == "__main__":
    main()
