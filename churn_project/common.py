# -*- coding: utf-8 -*-
"""
common.py - THÀNH PHẦN DÙNG CHUNG cho eda.py, train.py, app.py, scratch_logreg.py

1. Đường dẫn: mọi tệp sinh ra (hình, bảng kết quả, mô hình, cache) đều nằm trong project (ổ D).
2. Mô tả và phân nhóm các cột.
3. Đọc dữ liệu, tách X/y, chia train/test có phân tầng (mọi tệp dùng CÙNG một tập kiểm tra).
4. lam_sach(): làm sạch THEO QUY TẮC trên từng dòng, không học gì từ dữ liệu -> không rò rỉ.
5. tao_bo_tien_xu_ly(): điền thiếu, cắt ngoại lai, chuẩn hóa, one-hot -> CÓ học thống kê
   (trung vị, phân vị, trung bình...) nên chỉ được fit trên tập huấn luyện.
6. tao_pipeline(): ghép làm sạch + tiền xử lý + (giảm chiều) + mô hình thành MỘT Pipeline.
7. xep_muc_nguy_co(): xếp 3 mức nguy cơ từ xác suất rời bỏ (dùng chung cho train.py và app.py).
8. mo_ta_dieu_kien(): viết điều kiện chia của một nút cây theo đơn vị gốc (sơ đồ cây trong train.py,
   đường đi của khách trong cây ở app.py).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

# ===================================== 1. ĐƯỜNG DẪN =====================================
THU_MUC_GOC = Path(__file__).resolve().parent          # thư mục churn_project
THU_MUC_DATA = THU_MUC_GOC / "data"
THU_MUC_HINH = THU_MUC_GOC / "figures"                  # biểu đồ cho báo cáo
THU_MUC_KET_QUA = THU_MUC_GOC / "results"               # bảng kết quả dạng CSV
THU_MUC_MO_HINH = THU_MUC_GOC / "models"                # mô hình đã huấn luyện (joblib)
THU_MUC_CACHE = THU_MUC_GOC / ".cache"                  # cache của các thư viện
TEP_TRAIN = THU_MUC_DATA / "cell2celltrain.csv"         # có nhãn -> huấn luyện + kiểm tra
TEP_HOLDOUT = THU_MUC_DATA / "cell2cellholdout.csv"     # nhãn trống -> chỉ dùng demo trong app

# Ổ C gần đầy: chuyển cache của matplotlib và thư mục tạm của joblib (dùng khi chạy song song
# với n_jobs) vào project. Biến môi trường phải có TRƯỚC khi import matplotlib, vì vậy các tệp
# khác luôn import common trước matplotlib.
os.environ.setdefault("MPLCONFIGDIR", str(THU_MUC_CACHE / "matplotlib"))
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(THU_MUC_CACHE / "joblib"))
for _thu_muc in (THU_MUC_CACHE / "matplotlib", THU_MUC_CACHE / "joblib"):
    _thu_muc.mkdir(parents=True, exist_ok=True)

# In tiếng Việt ra console Windows không bị lỗi mã hóa
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

RANDOM_STATE = 42      # cố định để chạy lại cho cùng kết quả
TI_LE_TEST = 0.20      # 80% huấn luyện, 20% kiểm tra
COT_NHAN = "Churn"
COT_MA_KH = "CustomerID"


def tao_thu_muc():
    """Tạo các thư mục kết quả nếu chưa có."""
    for thu_muc in (THU_MUC_HINH, THU_MUC_KET_QUA, THU_MUC_MO_HINH):
        thu_muc.mkdir(exist_ok=True)


# ============================ 2. MÔ TẢ VÀ PHÂN NHÓM CÁC CỘT ============================
# Mô tả dịch theo tên cột (cần đối chiếu với tài liệu gốc của bộ dữ liệu).
MO_TA_COT = {
    "CustomerID": "Mã khách hàng",
    "Churn": "NHÃN: khách hàng có rời bỏ nhà mạng không (Yes/No)",
    "MonthlyRevenue": "Doanh thu trung bình mỗi tháng",
    "MonthlyMinutes": "Số phút gọi trung bình mỗi tháng",
    "TotalRecurringCharge": "Tổng phí định kỳ (cước thuê bao cố định)",
    "DirectorAssistedCalls": "Số cuộc gọi qua tổng đài viên hỗ trợ (director-assisted)",
    "OverageMinutes": "Số phút gọi vượt gói",
    "RoamingCalls": "Số cuộc gọi chuyển vùng (roaming)",
    "PercChangeMinutes": "% thay đổi số phút gọi so với giai đoạn trước",
    "PercChangeRevenues": "% thay đổi doanh thu so với giai đoạn trước",
    "DroppedCalls": "Số cuộc gọi bị rớt",
    "BlockedCalls": "Số cuộc gọi bị chặn (không kết nối được)",
    "UnansweredCalls": "Số cuộc gọi không được trả lời",
    "CustomerCareCalls": "Số cuộc gọi tới bộ phận chăm sóc khách hàng",
    "ThreewayCalls": "Số cuộc gọi ba bên",
    "ReceivedCalls": "Cuộc gọi nhận",
    "OutboundCalls": "Số cuộc gọi đi",
    "InboundCalls": "Số cuộc gọi đến",
    "PeakCallsInOut": "Số cuộc gọi đi và đến giờ cao điểm",
    "OffPeakCallsInOut": "Số cuộc gọi đi và đến ngoài giờ cao điểm",
    "DroppedBlockedCalls": "Số cuộc gọi bị rớt hoặc bị chặn",
    "CallForwardingCalls": "Số cuộc gọi chuyển tiếp",
    "CallWaitingCalls": "Số cuộc gọi chờ",
    "MonthsInService": "Số tháng đã sử dụng dịch vụ",
    "UniqueSubs": "Số thuê bao khác nhau thuộc tài khoản",
    "ActiveSubs": "Số thuê bao đang hoạt động",
    "ServiceArea": "Mã khu vực dịch vụ (9 ký tự)",
    "Handsets": "Số máy điện thoại đã sử dụng",
    "HandsetModels": "Số mẫu máy điện thoại đã sử dụng",
    "CurrentEquipmentDays": "Số ngày đã dùng thiết bị hiện tại",
    "AgeHH1": "Tuổi người thứ nhất trong hộ (0 = không rõ)",
    "AgeHH2": "Tuổi người thứ hai trong hộ",
    "ChildrenInHH": "Hộ có trẻ em",
    "HandsetRefurbished": "Máy là hàng tân trang",
    "HandsetWebCapable": "Máy truy cập web được",
    "TruckOwner": "Có xe tải",
    "RVOwner": "Có xe nhà di động (RV)",
    "Homeownership": "Thông tin sở hữu nhà (Known = có thông tin, Unknown = không có)",
    "BuysViaMailOrder": "Mua hàng qua thư đặt hàng",
    "RespondsToMailOffers": "Có phản hồi ưu đãi gửi qua thư",
    "OptOutMailings": "Đã từ chối nhận thư quảng cáo",
    "NonUSTravel": "Từng đi ra ngoài nước Mỹ",
    "OwnsComputer": "Có máy tính",
    "HasCreditCard": "Có thẻ tín dụng",
    "RetentionCalls": "Số cuộc gọi tới bộ phận giữ chân khách hàng",
    "RetentionOffersAccepted": "Số ưu đãi giữ chân đã nhận",
    "NewCellphoneUser": "Được biết là người mới dùng di động",
    "NotNewCellphoneUser": "Được biết KHÔNG phải người mới dùng di động",
    "ReferralsMadeBySubscriber": "Số lần giới thiệu khách hàng mới",
    "IncomeGroup": "Nhóm thu nhập 1-9 (0 = thiếu thông tin thu nhập)",
    "OwnsMotorcycle": "Có xe máy",
    "AdjustmentsToCreditRating": "Số lần điều chỉnh xếp hạng tín dụng",
    "HandsetPrice": "Giá máy điện thoại (Unknown = không rõ)",
    "MadeCallToRetentionTeam": "Đã từng gọi tới bộ phận giữ chân khách hàng",
    "CreditRating": "Xếp hạng tín dụng (1-Highest ... 7-Lowest)",
    "PrizmCode": "Phân khúc dân cư PRIZM (Suburban, Town, Rural, Other)",
    "Occupation": "Nghề nghiệp",
    "MaritalStatus": "Đã kết hôn (Yes/No/Unknown)",
}

# 15 cột Yes/No -> đổi thành 1/0
COT_YES_NO = [
    "ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable", "TruckOwner", "RVOwner",
    "BuysViaMailOrder", "RespondsToMailOffers", "OptOutMailings", "NonUSTravel",
    "OwnsComputer", "HasCreditCard", "NewCellphoneUser", "NotNewCellphoneUser",
    "OwnsMotorcycle", "MadeCallToRetentionTeam",
]
# Hai khối cột hay bị thiếu cùng lúc (phát hiện ở bước khảo sát)
COT_SU_DUNG = ["MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge",
               "DirectorAssistedCalls", "OverageMinutes", "RoamingCalls"]
COT_PERC_CHANGE = ["PercChangeMinutes", "PercChangeRevenues"]

# Cột bị loại bỏ (kèm lý do) -> lam_sach() không đưa cột này vào đầu ra
COT_LOAI_BO = {"CallForwardingCalls": "99.5% giá trị bằng 0, thành hằng số sau khi cắt ngoại lai"}

# ---- Ba nhóm cột SAU khi làm sạch = đầu vào của bộ tiền xử lý ----
# (a) 34 cột số: điền trung vị -> cắt ngoại lai -> chuẩn hóa
COT_SO = COT_SU_DUNG + COT_PERC_CHANGE + [
    "DroppedCalls", "BlockedCalls", "UnansweredCalls", "CustomerCareCalls", "ThreewayCalls",
    "ReceivedCalls", "OutboundCalls", "InboundCalls", "PeakCallsInOut", "OffPeakCallsInOut",
    "DroppedBlockedCalls", "CallWaitingCalls", "MonthsInService",
    "UniqueSubs", "ActiveSubs", "Handsets", "HandsetModels", "CurrentEquipmentDays",
    "AgeHH1", "AgeHH2", "RetentionCalls", "RetentionOffersAccepted",
    "ReferralsMadeBySubscriber", "AdjustmentsToCreditRating", "HandsetPrice", "CreditRating",
]
# (b) 19 cột nhị phân 0/1: điền giá trị phổ biến nhất, giữ nguyên 0/1
COT_CO_MOI = ["HandsetPriceUnknown", "UsageMissing", "PercChangeMissing"]   # cờ tạo mới
COT_NHI_PHAN = COT_YES_NO + ["Homeownership"] + COT_CO_MOI
# (c) 5 cột phân loại: điền giá trị phổ biến nhất -> one-hot
COT_PHAN_LOAI = ["ServiceRegion", "PrizmCode", "Occupation", "MaritalStatus", "IncomeGroup"]

COT_DAC_TRUNG = COT_SO + COT_NHI_PHAN + COT_PHAN_LOAI
# Các cột GỐC (như trong tệp CSV) cần có để dự báo -> dùng kiểm tra tệp tải lên trong app
COT_DAU_VAO = [c for c in COT_DAC_TRUNG if c not in COT_CO_MOI + ["ServiceRegion"]] + ["ServiceArea"]


# ============================ 3. ĐỌC, TÁCH VÀ CHIA DỮ LIỆU ============================
def doc_du_lieu(tep=TEP_TRAIN):
    """Đọc tệp CSV gốc (chưa làm sạch)."""
    return pd.read_csv(tep)


def tach_X_y(df):
    """X: các cột thô trừ mã khách hàng và nhãn; y: 1 = rời bỏ (Yes), 0 = ở lại (No)."""
    X = df.drop(columns=[COT_MA_KH, COT_NHAN], errors="ignore")
    y = df[COT_NHAN].map({"Yes": 1, "No": 0}).astype(int)
    return X, y


def chia_train_test(X, y):
    """Chia 80/20 có phân tầng (stratify=y) -> tỉ lệ churn ở hai tập như nhau.
    Mọi tệp gọi hàm này với cùng random_state nên dùng CÙNG một tập kiểm tra."""
    return train_test_split(X, y, test_size=TI_LE_TEST, stratify=y, random_state=RANDOM_STATE)


def doc_va_chia():
    """Đọc tệp train -> tách X/y -> chia: trả về X_train, X_test, y_train, y_test."""
    X, y = tach_X_y(doc_du_lieu())
    return chia_train_test(X, y)


# ============================ 4. LÀM SẠCH THEO QUY TẮC ============================
def lam_sach(df):
    """Làm sạch theo QUY TẮC cố định trên từng dòng; không dùng thống kê của các dòng khác
    nên làm trước hay sau khi chia dữ liệu đều không gây rò rỉ.
    Đầu vào: DataFrame thô đúng định dạng tệp CSV (có hay không có CustomerID/Churn đều được).
    Đầu ra : DataFrame gồm đúng các cột COT_DAC_TRUNG (các cột trong COT_LOAI_BO bị bỏ)."""
    d = df.copy()

    # Yes/No -> 1/0; giá trị lạ -> NaN (sẽ được điền ở bước tiền xử lý)
    for c in COT_YES_NO:
        d[c] = d[c].map({"Yes": 1.0, "No": 0.0})
    d["Homeownership"] = d["Homeownership"].map({"Known": 1.0, "Unknown": 0.0})

    # HandsetPrice: chữ 'Unknown' -> NaN, kèm cờ đánh dấu vì giá Unknown có tỉ lệ churn khác
    gia = pd.to_numeric(d["HandsetPrice"], errors="coerce")
    d["HandsetPriceUnknown"] = gia.isna().astype(float)
    d["HandsetPrice"] = gia

    # CreditRating '1-Highest' ... '7-Lowest' có thứ tự -> lấy chữ số đầu: 1..7
    d["CreditRating"] = pd.to_numeric(d["CreditRating"].astype(str).str[0], errors="coerce")

    # ServiceArea có 747 mã, nhiều mã hiếm -> lấy 3 ký tự đầu làm vùng (57 giá trị)
    d["ServiceRegion"] = d["ServiceArea"].map(lambda ma: str(ma)[:3], na_action="ignore")

    # Chuẩn hóa ô số trước khi kiểm tra thiếu, tuổi và số ngày dùng máy.
    # CSV tải lên có thể chứa chữ lẫn trong cột số, hoặc giá trị vô hạn.
    so = d[COT_SO].apply(pd.to_numeric, errors="coerce").astype(float)
    so = so.where(np.isfinite(so))

    # Cờ thiếu theo khối: khách bị thiếu các cột này rời bỏ nhiều hơn hẳn (bước khảo sát)
    d["UsageMissing"] = so[COT_SU_DUNG].isna().any(axis=1).astype(float)
    d["PercChangeMissing"] = so[COT_PERC_CHANGE].isna().any(axis=1).astype(float)

    # Giá trị vô lý
    so["CurrentEquipmentDays"] = so["CurrentEquipmentDays"].clip(lower=0)
    so["AgeHH1"] = so["AgeHH1"].mask(so["AgeHH1"] == 0)
    d[COT_SO] = so

    # IncomeGroup là cột phân loại: 0 = thiếu thông tin thu nhập (theo tài liệu gốc), nên
    # không để dạng số (mô hình tuyến tính sẽ hiểu nhầm 0 là thu nhập thấp nhất)
    thu_nhap = pd.to_numeric(d["IncomeGroup"], errors="coerce")
    d["IncomeGroup"] = thu_nhap.map(lambda v: f"{v:.0f}", na_action="ignore")

    return d[COT_DAC_TRUNG]


# ============== 4b. ĐẶC TRƯNG NGHIỆP VỤ (chỉ dùng cho mô hình nâng cao Gradient Boosting) ==============
# Tính TỪNG DÒNG từ các cột đã làm sạch, không học gì từ dữ liệu -> không rò rỉ.
COT_MOI = ["RevPerMin", "ChargeShare", "OverageShare", "EquipShareOfTenure", "HandsetsPerYear",
           "DropBlockRate", "CareRate", "MinPerCall", "InactiveSubs", "RetentionAny", "RevChangeGap"]


def _chia(a, b):
    r = a / b
    return r.where(np.isfinite(r))


def lam_sach_nang_cao(df):
    """lam_sach() + 11 đặc trưng tỉ lệ (doanh thu/phút, thời gian dùng máy/thâm niên, tỉ lệ rớt cuộc gọi...)."""
    d = lam_sach(df)
    cuoc_goi = d["PeakCallsInOut"] + d["OffPeakCallsInOut"]
    d["RevPerMin"] = _chia(d["MonthlyRevenue"], d["MonthlyMinutes"] + 1)
    d["ChargeShare"] = _chia(d["TotalRecurringCharge"], d["MonthlyRevenue"] + 1)
    d["OverageShare"] = _chia(d["OverageMinutes"], d["MonthlyMinutes"] + 1)
    d["EquipShareOfTenure"] = _chia(d["CurrentEquipmentDays"], d["MonthsInService"] * 30.4 + 1)
    d["HandsetsPerYear"] = _chia(d["Handsets"], d["MonthsInService"] / 12 + 0.5)
    d["DropBlockRate"] = _chia(d["DroppedBlockedCalls"], cuoc_goi + 1)
    d["CareRate"] = _chia(d["CustomerCareCalls"], cuoc_goi + 1)
    d["MinPerCall"] = _chia(d["MonthlyMinutes"], cuoc_goi + 1)
    d["InactiveSubs"] = d["UniqueSubs"] - d["ActiveSubs"]
    d["RetentionAny"] = (d["RetentionCalls"] > 0).astype(float)
    d["RevChangeGap"] = d["PercChangeRevenues"] - d["PercChangeMinutes"]
    return d


# ============================ 5. TIỀN XỬ LÝ CÓ HỌC TỪ DỮ LIỆU ============================
class Winsorizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Cắt ngoại lai (winsorize): giá trị dưới phân vị `duoi` được nâng lên bằng phân vị đó,
    giá trị trên phân vị `tren` được hạ xuống bằng phân vị đó.
    Ngưỡng được HỌC trong fit (chỉ trên tập huấn luyện) rồi áp dụng nguyên cho dữ liệu mới."""

    def __init__(self, duoi=0.01, tren=0.99):
        self.duoi = duoi
        self.tren = tren

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.nguong_duoi_ = np.nanquantile(X, self.duoi, axis=0)
        self.nguong_tren_ = np.nanquantile(X, self.tren, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "nguong_duoi_")
        return np.clip(np.asarray(X, dtype=float), self.nguong_duoi_, self.nguong_tren_)


def tao_bo_tien_xu_ly(nang_cao=False):
    """ColumnTransformer xử lý riêng từng nhóm cột. Các bước đều học thống kê từ dữ liệu
    nên chỉ được fit trên tập huấn luyện (luôn đặt trong Pipeline)."""
    xu_ly_so = Pipeline([
        ("dien_thieu", SimpleImputer(strategy="median")),         # trung vị: ít bị ngoại lai kéo lệch
        ("cat_ngoai_lai", Winsorizer(duoi=0.01, tren=0.99)),
        ("chuan_hoa", StandardScaler()),                          # trung bình 0, độ lệch chuẩn 1
    ])
    xu_ly_nhi_phan = SimpleImputer(strategy="most_frequent")      # giữ nguyên 0/1
    xu_ly_phan_loai = Pipeline([
        ("dien_thieu", SimpleImputer(strategy="most_frequent")),
        # Nhóm chiếm dưới 1% số dòng huấn luyện được gộp thành một nhóm "hiếm" (infrequent);
        # nhóm chưa từng gặp khi dự báo được xếp vào nhóm "hiếm" thay vì gây lỗi
        ("one_hot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                  sparse_output=False)),
    ])
    return ColumnTransformer(
        [("so", xu_ly_so, COT_SO + (COT_MOI if nang_cao else [])),
         ("nhi_phan", xu_ly_nhi_phan, COT_NHI_PHAN),
         ("phan_loai", xu_ly_phan_loai, COT_PHAN_LOAI)],
        verbose_feature_names_out=False,
    )


def tao_pipeline(mo_hinh, giam_chieu=None, nang_cao=False):
    """Pipeline đầy đủ: dữ liệu thô -> làm sạch -> tiền xử lý -> (giảm chiều, vd PCA) -> mô hình.
    Gói chung một đối tượng nên khi cross-validation, mỗi fold chỉ học tiền xử lý từ phần
    huấn luyện của fold đó; khi lưu bằng joblib thì lưu luôn cả các bước tiền xử lý."""
    buoc = [("lam_sach", FunctionTransformer(lam_sach_nang_cao if nang_cao else lam_sach)),
            ("tien_xu_ly", tao_bo_tien_xu_ly(nang_cao))]
    if giam_chieu is not None:
        buoc.append(("giam_chieu", giam_chieu))
    buoc.append(("mo_hinh", mo_hinh))
    return Pipeline(buoc)


# ============================ 7. MỨC NGUY CƠ ============================
MUC_NGUY_CO = ["Thấp", "Cần theo dõi", "Nguy cơ cao - ưu tiên chăm sóc"]


def xep_muc_nguy_co(xac_suat, nguong, nguong_top_10):
    """Xếp mức nguy cơ theo xác suất rời bỏ:
    - 'Nguy cơ cao - ưu tiên chăm sóc': xác suất >= mốc top 10% (tính từ dự đoán out-of-fold
      của tập huấn luyện trong train.py)
    - 'Cần theo dõi': xác suất >= ngưỡng phân lớp nhưng chưa tới mốc top 10%
    - 'Thấp': xác suất < ngưỡng phân lớp"""
    xac_suat = np.asarray(xac_suat, dtype=float)
    return np.select([xac_suat >= max(nguong_top_10, nguong), xac_suat >= nguong],
                     [MUC_NGUY_CO[2], MUC_NGUY_CO[1]], default=MUC_NGUY_CO[0])


# ============================ 8. ĐIỀU KIỆN CHIA CỦA CÂY ============================
def tham_so_chuan_hoa(bo_tien_xu_ly):
    """{cột số: (trung bình, độ lệch chuẩn)} mà StandardScaler đã học từ tập huấn luyện.
    bo_tien_xu_ly: ColumnTransformer của tao_bo_tien_xu_ly() đã fit."""
    chuan_hoa = bo_tien_xu_ly.named_transformers_["so"].named_steps["chuan_hoa"]
    return dict(zip(COT_SO, zip(chuan_hoa.mean_, chuan_hoa.scale_)))


def mo_ta_dieu_kien(ten, nguong, chuan_hoa):
    """Điều kiện tại một nút của cây (khách đi nhánh trái khi điều kiện Đúng), viết theo đơn vị gốc.
    Cây học trên đặc trưng đã chuẩn hóa z, nên ngưỡng được đổi về đơn vị gốc: x = z·độ lệch chuẩn + trung bình."""
    if ten in chuan_hoa:                       # cột số đã chuẩn hóa
        trung_binh, do_lech = chuan_hoa[ten]
        return f"{ten} ≤ {round(nguong * do_lech + trung_binh, 2):,.10g}"   # làm tròn 2 chữ số thập phân
    for cot in COT_PHAN_LOAI:                  # cột one-hot 0/1 (ngưỡng 0.5)
        if ten.startswith(cot + "_"):
            gia_tri = ten[len(cot) + 1:]
            return f"{cot} ≠ {'(nhóm hiếm)' if gia_tri == 'infrequent_sklearn' else gia_tri}"
    return f"{ten} = 0"                        # cột nhị phân 0/1 (ngưỡng 0.5)
