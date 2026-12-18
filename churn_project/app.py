# -*- coding: utf-8 -*-
"""
app.py - BƯỚC 4: ỨNG DỤNG WEB HIỂN THỊ KẾT QUẢ ĐỒ ÁN VÀ DỰ BÁO KHÁCH HÀNG RỜI BỎ (STREAMLIT)

Cách chạy (trong thư mục churn_project, sau khi đã chạy eda.py và train.py):
    streamlit run app.py
Trình duyệt tự mở http://localhost:8501 (ứng dụng chạy trên máy, không đưa lên internet).

Mô hình dự báo được ĐỌC từ models/ (do train.py lưu) - app không huấn luyện lại mô hình này.
Điều hướng bằng menu ngang trên cùng (st.navigation); giao diện đặt trong .streamlit/config.toml.
  Trang 1. Tổng quan dữ liệu      : nguồn gốc dữ liệu, nguồn của từng kết quả; biểu đồ và bảng của eda.py
  Trang 2. So sánh mô hình        : bảng và biểu đồ của train.py, nang_cap_hgb.py, svm.py, scratch_logreg.py;
                                  mỗi mục ghi Mục đích / Cách làm / Nguồn kết quả, công thức các chỉ số và
                                  khung Kết quả và ý nghĩa (số liệu đọc từ results/, không gõ tay)
  Trang 3. Dự báo một khách hàng  : nhập 10 đặc trưng quan trọng nhất -> xác suất, mức nguy cơ, gợi ý;
                                  nút "Xem quá trình dự báo" hiện từng bước mô hình đi từ dữ liệu thô tới kết quả
  Trang 4. Dự báo hàng loạt       : tải tệp CSV -> dự báo, thống kê theo nhóm, tải kết quả
  Trang 5. Phân nhóm khách hàng   : K-means trên khách nguy cơ, đặc điểm và gợi ý giữ chân từng cụm
  Trang 6. Quá trình học          : chạy trực tiếp Logistic Regression (tự cài đặt), Naive Bayes, K-means
                                  trên mẫu 5,000 khách; phát lại lịch sử học thật của Random Forest và
                                  Decision Tree (train.py mục 10); điểm của KNN theo k. Các mô hình ở trang
                                  này chỉ để minh họa, không ghi đè tệp nào.
"""
import csv
import json
import time

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# joblib cần hàm lam_sach và lớp Winsorizer trong common để nạp lại Pipeline đã lưu
from common import (COT_DAU_VAO, COT_NHI_PHAN, COT_PHAN_LOAI, COT_SO, COT_YES_NO, MO_TA_COT, MUC_NGUY_CO,
                    RANDOM_STATE, TEP_HOLDOUT, THU_MUC_GOC, THU_MUC_HINH, THU_MUC_KET_QUA, THU_MUC_MO_HINH,
                    Winsorizer, doc_va_chia, lam_sach, mo_ta_dieu_kien, tao_bo_tien_xu_ly, tham_so_chuan_hoa,
                    xep_muc_nguy_co)
from du_bao import doc_csv_tai_len, du_bao_hang_loat
# Logistic Regression tự cài đặt của nhóm (bước 5): trang Quá trình học dùng lại đúng các hàm này
from scratch_logreg import gradient, h_theta, ham_mat_mat, trong_so_lop

MAU_DU_BAO, MAU_THUC_TE = "#2a78d6", "#eb6834"     # cùng bảng màu với biểu đồ của eda.py và train.py

# ======================== GỢI Ý GIỮ CHÂN THEO ĐẶC ĐIỂM NỔI BẬT ========================
# Tên ngắn của 10 đặc trưng dùng để phân cụm (xem COT_PHAN_CUM trong train.py)
TEN_NGAN = {
    "MonthsInService": "Thâm niên (tháng)", "CurrentEquipmentDays": "Số ngày dùng máy hiện tại",
    "MonthlyMinutes": "Phút gọi mỗi tháng", "PercChangeMinutes": "% thay đổi phút gọi",
    "MonthlyRevenue": "Doanh thu mỗi tháng", "OverageMinutes": "Phút gọi vượt gói",
    "DroppedBlockedCalls": "Cuộc gọi bị rớt/chặn", "CustomerCareCalls": "Cuộc gọi tới CSKH",
    "RetentionCalls": "Cuộc gọi tới bộ phận giữ chân", "HandsetWebCapable": "Máy truy cập web (1 = có)",
}
# (đặc trưng, hướng lệch so với trung bình nhóm nguy cơ: +1 cao hơn, -1 thấp hơn) -> gợi ý.
# Đây là gợi ý nghiệp vụ dựa trên đặc điểm nổi bật, không phải quan hệ nhân quả đã được chứng minh.
GOI_Y = {
    ("CurrentEquipmentDays", 1): "Máy đã dùng lâu: ưu đãi đổi máy mới hoặc trợ giá thiết bị.",
    ("HandsetWebCapable", -1): "Máy không truy cập web: ưu đãi nâng cấp điện thoại thông minh kèm gói dữ liệu.",
    ("MonthsInService", 1): "Khách hàng lâu năm: chương trình tri ân thâm niên (giảm cước, quà tặng).",
    ("MonthsInService", -1): "Khách hàng mới: chăm sóc giai đoạn đầu (gọi hỏi thăm, hướng dẫn, ưu đãi gia hạn).",
    ("RetentionCalls", 1): "Đã từng gọi bộ phận giữ chân: chuyển ngay chuyên viên giữ chân, đưa ưu đãi cá nhân hóa.",
    ("PercChangeMinutes", -1): "Mức sử dụng đang giảm: liên hệ tìm hiểu nguyên nhân, đề xuất gói cước hợp nhu cầu.",
    ("MonthlyMinutes", 1): "Dùng nhiều phút gọi: đề xuất gói cước lớn hoặc không giới hạn.",
    ("MonthlyMinutes", -1): "Ít sử dụng: đề xuất gói cước tiết kiệm phù hợp.",
    ("OverageMinutes", 1): "Thường xuyên vượt gói: tư vấn chuyển gói để giảm cước vượt gói.",
    ("MonthlyRevenue", 1): "Khách hàng giá trị cao: ưu tiên chăm sóc VIP, ưu đãi giữ chân mạnh.",
    ("DroppedBlockedCalls", 1): "Nhiều cuộc gọi bị rớt/chặn: kiểm tra chất lượng sóng khu vực, bồi hoàn cuộc gọi lỗi.",
    ("CustomerCareCalls", 1): "Liên hệ CSKH nhiều: rà soát khiếu nại, xử lý dứt điểm, gọi lại kiểm tra mức hài lòng.",
}
NGUONG_NOI_BAT = 0.5   # lệch ít nhất 0.5 độ lệch chuẩn so với nhóm nguy cơ mới coi là đặc điểm nổi bật

# ======================== KHOẢNG CHIA CHO THỐNG KÊ HÀNG LOẠT ========================
KHOANG_THAM_NIEN = ([-np.inf, 12, 24, 36, np.inf],
                    ["≤ 12 tháng", "13-24 tháng", "25-36 tháng", "> 36 tháng"])
KHOANG_THOI_GIAN_MAY = ([-np.inf, 180, 365, 730, np.inf],
                        ["≤ 6 tháng (≤ 180 ngày)", "6-12 tháng (181-365 ngày)",
                         "1-2 năm (366-730 ngày)", "> 2 năm (> 730 ngày)"])


# ================================ ĐỌC TỆP KẾT QUẢ ================================
@st.cache_resource
def nap_mo_hinh():
    return joblib.load(THU_MUC_MO_HINH / "mo_hinh_churn.joblib")


@st.cache_resource
def nap_kmeans():
    return joblib.load(THU_MUC_MO_HINH / "kmeans_nguy_co_cao.joblib")


@st.cache_data
def doc_csv(ten_tep):
    return pd.read_csv(THU_MUC_KET_QUA / ten_tep, encoding="utf-8-sig")


@st.cache_data
def doc_tom_tat():
    with open(THU_MUC_KET_QUA / "tom_tat_huan_luyen.json", encoding="utf-8") as tep:
        return json.load(tep)


def hien_hinh(ten_tep, chu_thich=None):
    duong_dan = THU_MUC_HINH / ten_tep
    if duong_dan.exists():
        st.image(str(duong_dan), caption=chu_thich, width="stretch")
    else:
        st.warning(f"Chưa có figures/{ten_tep}: hãy chạy lại eda.py và train.py.")


def hien_bang(ten_tep, doi_ten=None, **tuy_chon):
    """Hiển thị một bảng CSV trong results/, đổi tên cột sang tiếng Việt nếu cần."""
    bang = doc_csv(ten_tep)
    st.dataframe(bang.rename(columns=doi_ten or {}), hide_index=True, **tuy_chon)


def kiem_tra_tep_can_co():
    can_co = ["models/mo_hinh_churn.joblib", "models/kmeans_nguy_co_cao.joblib",
              "results/tom_tat_huan_luyen.json", "results/mo_ta_cot.csv", "results/so_sanh_5_thuat_toan.csv",
              "results/muc_nguy_co_tap_test.csv"]
    thieu = [t for t in can_co if not (THU_MUC_GOC / t).exists()]
    if thieu:
        st.error("Chưa có các tệp kết quả: " + ", ".join(thieu) + ". Hãy chạy eda.py rồi train.py trước khi mở app.")
        st.stop()


# ================================ HÀM VẼ BIỂU ĐỒ DÙNG CHUNG ================================
# Màu (giao diện sáng, giao diện tối) theo bảng màu của đồ án: xanh dương = chuỗi chính / lớp ở lại,
# xanh ngọc = chuỗi thứ hai, cam = lớp rời bỏ. Bảng màu nhiều chuỗi đã kiểm tra khả năng phân biệt
# với người mù màu; 4 màu cụm K-means đi kèm 4 hình dạng điểm để không phải phân biệt bằng màu.
BANG_MAU = {"chinh": ("#2a78d6", "#3987e5"), "phu": ("#1baf7a", "#199e70"), "roi_bo": ("#eb6834", "#d95926"),
            "xam": ("#898781", "#898781"), "chu": ("#0b0b0b", "#f0efec"), "chu_phu": ("#52514e", "#c3c2b7"),
            "nen": ("#ffffff", "#0e1117")}
MAU_HE_SO = (["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"],
             ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"])
MAU_CUM = (["#2a78d6", "#e34948", "#1baf7a", "#eda100"], ["#3987e5", "#e66767", "#199e70", "#eda100"])
HINH_CUM = ["circle", "square", "triangle-up", "diamond"]


def giao_dien_toi():
    """Trình duyệt đang dùng giao diện tối? (để chọn bậc màu hợp với nền tối)"""
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def mau(ten):
    return BANG_MAU[ten][giao_dien_toi()]


def dang_dai(bang, x, cac_cot):
    """Bảng rộng -> dạng dài (x, Chuỗi, Giá trị) để vẽ nhiều đường. cac_cot = {tên cột: tên chuỗi}."""
    return bang[[x, *cac_cot]].rename(columns=cac_cot).melt(id_vars=x, var_name="Chuỗi", value_name="Giá trị")


def bieu_do_duong(du_lieu, x, ten_x, ten_y, mau_chuoi, mien_x=None, mien_y=None, log_x=False, ngang=(), doc=(),
                  diem=False, cao=280, dinh_dang=".3f", nhan_ngang_ben_phai=False):
    """Biểu đồ đường dùng chung (trang Dự báo một khách, trang Quá trình học): nét 2px, chú giải phía trên khi có từ 2 chuỗi, nhãn
    ghi ngay cuối đường khi có 2-4 chuỗi, rê chuột để xem giá trị.
    du_lieu: dạng dài (cột x, 'Chuỗi', 'Giá trị'); mau_chuoi = {tên chuỗi: màu};
    ngang / doc: danh sách (giá trị, nhãn) của các đường mốc nét đứt nằm ngang / thẳng đứng;
    nhan_ngang_ben_phai: ghi nhãn đường mốc ngang ở mép phải (khi đầu trái của đường dữ liệu dao động mạnh)."""
    ten = list(mau_chuoi)
    chu_phu, xam = mau("chu_phu"), mau("xam")

    def thang(mien, **them):
        return alt.Scale(**({"domain": list(mien), "nice": False} if mien else {}), **them)

    truc_x = alt.X(f"{x}:Q", title=ten_x, scale=thang(mien_x, type="log" if log_x else "linear"))
    truc_y = alt.Y("Giá trị:Q", title=ten_y, scale=thang(mien_y, zero=False))
    mau_enc = alt.Color("Chuỗi:N", scale=alt.Scale(domain=ten, range=[mau_chuoi[t] for t in ten]),
                        legend=alt.Legend(orient="top", title=None) if len(ten) > 1 else None)
    co_so = alt.Chart(du_lieu).encode(x=truc_x, y=truc_y, color=mau_enc)
    chon = alt.selection_point(nearest=True, on="pointerover", fields=[x], empty=False, clear="pointerout")
    lop = [co_so.mark_line(strokeWidth=2, clip=True,
                           point=alt.OverlayMarkDef(size=50, filled=True) if diem else False),
           co_so.mark_point(size=150, opacity=0).encode(tooltip=[
               alt.Tooltip(f"{x}:Q", title=ten_x), alt.Tooltip("Chuỗi:N", title="Chuỗi"),
               alt.Tooltip("Giá trị:Q", title=ten_y, format=dinh_dang)]).add_params(chon),
           alt.Chart(du_lieu).mark_rule(color=xam, strokeWidth=1).encode(x=truc_x).transform_filter(chon),
           co_so.mark_point(size=80, filled=True, opacity=1).transform_filter(chon)]
    for gia_tri, nhan in ngang:
        moc = alt.Chart(pd.DataFrame({"Giá trị": [gia_tri], "nhan": [nhan]}))
        lop.append(moc.mark_rule(color=xam, strokeDash=[5, 4], strokeWidth=1.5).encode(y=truc_y))
        if nhan and nhan_ngang_ben_phai and mien_x:
            moc_phai = alt.Chart(pd.DataFrame({x: [mien_x[1]], "Giá trị": [gia_tri], "nhan": [nhan]}))
            lop.append(moc_phai.mark_text(align="right", baseline="bottom", dx=-4, dy=-2, color=chu_phu, fontSize=11)
                       .encode(x=truc_x, y=truc_y, text="nhan:N"))
        elif nhan:
            lop.append(moc.mark_text(align="left", baseline="bottom", dx=4, dy=-2, color=chu_phu, fontSize=11)
                       .encode(x=alt.value(0), y=truc_y, text="nhan:N"))
    for gia_tri, nhan in doc:
        moc = alt.Chart(pd.DataFrame({x: [gia_tri], "nhan": [nhan]}))
        lop.append(moc.mark_rule(color=xam, strokeDash=[5, 4], strokeWidth=1.5).encode(x=truc_x))
        lop.append(moc.mark_text(align="left", baseline="top", dx=4, dy=2, color=chu_phu, fontSize=11)
                   .encode(x=truc_x, y=alt.value(0), text="nhan:N"))
    if 1 < len(ten) <= 4 and len(du_lieu):
        # Nhãn trực tiếp ở điểm cuối mỗi đường: chuỗi cao nhất ghi phía trên, các chuỗi còn lại ghi phía dưới
        cuoi = du_lieu.sort_values(x).groupby("Chuỗi", sort=False).tail(1).sort_values("Giá trị")
        for i, dong in enumerate(cuoi.to_dict("records")):
            tren = i == len(cuoi) - 1
            lop.append(alt.Chart(pd.DataFrame([dong])).mark_text(
                align="right", baseline="bottom" if tren else "top", dy=-6 if tren else 6, color=chu_phu,
                fontSize=11).encode(x=truc_x, y=truc_y, text="Chuỗi:N"))
    return alt.layer(*lop).properties(height=cao)


# ================================ GỢI Ý GIỮ CHÂN ================================
def goi_y_tu_do_lech(do_lech, so_luong=3):
    """do_lech: độ lệch (đơn vị độ lệch chuẩn) của từng đặc trưng so với trung bình nhóm nguy cơ.
    Trả về các cặp (đặc điểm nổi bật, gợi ý), ưu tiên đặc trưng lệch nhiều nhất."""
    ket_qua = []
    for dac_trung in do_lech.abs().sort_values(ascending=False).index:
        z = do_lech[dac_trung]
        if abs(z) < NGUONG_NOI_BAT:
            break
        goi_y = GOI_Y.get((dac_trung, int(np.sign(z))))
        if goi_y:
            ket_qua.append((f"{TEN_NGAN[dac_trung]} {'cao' if z > 0 else 'thấp'} hơn nhóm nguy cơ "
                            f"({z:+.2f} độ lệch chuẩn)", goi_y))
        if len(ket_qua) == so_luong:
            break
    return ket_qua


def mo_ta_cum(tam_z_cum, so_dac_diem=2):
    """Mô tả ngắn một cụm bằng các đặc trưng lệch nhiều nhất so với trung bình nhóm nguy cơ."""
    noi_bat = tam_z_cum.abs().sort_values(ascending=False).head(so_dac_diem).index
    return ", ".join(f"{TEN_NGAN[d].lower()} {'cao' if tam_z_cum[d] > 0 else 'thấp'}" for d in noi_bat)


def trung_binh_nhom_nguy_co(km):
    """Trung bình của nhóm nguy cơ (đơn vị gốc) = trung bình các cụm có trọng số theo số khách."""
    ho_so = km["ho_so_cum"]
    return (ho_so[km["cot"]].mul(ho_so["so_khach"], axis=0)).sum() / ho_so["so_khach"].sum()


# ================================ TRÌNH BÀY: MỤC ĐÍCH - CÁCH LÀM - KẾT QUẢ ================================
# Mỗi mục của trang 1 và 2 có: Mục đích (làm để làm gì), Cách làm (tính thế nào), Nguồn kết quả (tệp và script tạo ra
# số liệu), rồi khung "Kết quả và ý nghĩa". Mọi con số trong khung đều đọc từ results/ nên chạy lại vẫn đúng.
URL_KAGGLE = "https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom"

NGUON_KET_QUA = pd.DataFrame([
    ("Tổng quan dữ liệu", "eda.py", "figures/01-07; results/mo_ta_cot.csv, gia_tri_thieu.csv, nguong_cat_ngoai_lai.csv, "
     "cap_tuong_quan_cao.csv, tuong_quan_voi_nhan.csv", "Tập huấn luyện (80%)"),
    ("So sánh mô hình: mục 2-6 (5 thuật toán, PCA, giải thích chênh lệch, tinh chỉnh)", "train.py mục 1-4, 11",
     "results/ly_do_chon_thuat_toan.csv, so_sanh_5_thuat_toan.csv, auc_tung_fold.csv, so_sanh_co_khong_pca.csv, "
     "tham_so_tot_nhat.csv, luoi_tham_so_*.csv, giai_thich_*.csv; figures/08, 09, 19",
     "Tập huấn luyện, cross-validation 5-fold"),
    ("So sánh mô hình: mục 7, 10-12 (HGB, ngưỡng, tập kiểm tra, độ quan trọng) và K-means",
     "nang_cap_hgb.py (dùng lại các hàm của train.py)",
     "results/nang_cap_dong_gop.csv, duong_chon_nguong.csv, ket_qua_tap_test.csv, ma_tran_nham_lan.csv, lift_*.csv, "
     "muc_nguy_co_tap_test.csv, do_quan_trong_*.csv, kmeans_*.csv; figures/10-15; models/mo_hinh_churn.joblib",
     "Chọn: tập huấn luyện (CV). Đánh giá: tập kiểm tra (20%), dùng một lần"),
    ("So sánh mô hình: mục 8 (SVM)", "svm.py", "results/svm_kernel_C.csv, svm_theo_so_mau.csv, svm_cv_5fold.csv; "
     "figures/20_svm.png", "Sub-train / validation và CV 5-fold trên tập huấn luyện"),
    ("So sánh mô hình: mục 9 (Logistic Regression tự cài đặt)", "scratch_logreg.py",
     "results/scratch_logreg_so_sanh.csv, scratch_logreg_he_so.csv; figures/16_scratch_logreg.png",
     "Sub-train / validation của tập huấn luyện"),
    ("Quá trình học (phát lại Random Forest, Decision Tree, KNN)", "train.py mục 10",
     "results/lich_su_*.csv; figures/17, 18", "Sub-train / validation của tập huấn luyện"),
    ("Dự báo một khách, dự báo hàng loạt, phân nhóm", "app.py, du_bao.py (đọc models/*.joblib)",
     "Tính ngay trên app", "Dữ liệu người dùng nhập hoặc tải lên; tệp mẫu cell2cellholdout.csv"),
], columns=["Phần trong app", "Script tạo ra", "Tệp kết quả", "Dữ liệu dùng"])

# 11 đặc trưng tỉ lệ của mô hình HGB (xem lam_sach_nang_cao trong common.py). "+ 1" ở mẫu số để tránh chia cho 0.
MO_TA_DAC_TRUNG_MOI = pd.DataFrame([
    ("RevPerMin", "MonthlyRevenue / (MonthlyMinutes + 1)", "Doanh thu trên mỗi phút gọi (giá thực tế khách trả)"),
    ("ChargeShare", "TotalRecurringCharge / (MonthlyRevenue + 1)", "Tỉ trọng cước thuê bao cố định trong doanh thu tháng"),
    ("OverageShare", "OverageMinutes / (MonthlyMinutes + 1)", "Tỉ lệ phút gọi vượt gói"),
    ("EquipShareOfTenure", "CurrentEquipmentDays / (MonthsInService · 30.4 + 1)",
     "Thời gian dùng máy hiện tại so với toàn bộ thâm niên"),
    ("HandsetsPerYear", "Handsets / (MonthsInService / 12 + 0.5)", "Số điện thoại đã dùng mỗi năm (tần suất đổi máy)"),
    ("DropBlockRate", "DroppedBlockedCalls / (PeakCallsInOut + OffPeakCallsInOut + 1)",
     "Tỉ lệ cuộc gọi bị rớt hoặc bị chặn (chất lượng mạng khách gặp)"),
    ("CareRate", "CustomerCareCalls / (PeakCallsInOut + OffPeakCallsInOut + 1)", "Tần suất gọi CSKH so với tổng cuộc gọi"),
    ("MinPerCall", "MonthlyMinutes / (PeakCallsInOut + OffPeakCallsInOut + 1)", "Độ dài trung bình một cuộc gọi"),
    ("InactiveSubs", "UniqueSubs − ActiveSubs", "Số thuê bao trong hợp đồng không còn hoạt động"),
    ("RetentionAny", "1 nếu RetentionCalls > 0, ngược lại 0", "Đã từng gọi bộ phận giữ chân"),
    ("RevChangeGap", "PercChangeRevenues − PercChangeMinutes", "Doanh thu thay đổi nhanh hay chậm hơn mức sử dụng"),
], columns=["Đặc trưng mới", "Công thức", "Ý nghĩa"])


def gioi_thieu_muc(muc_dich, cach_lam, nguon):
    """Đặt ngay dưới tiêu đề mỗi mục: làm để làm gì, làm thế nào, số liệu do tệp nào tạo ra."""
    st.markdown(f"**Mục đích:** {muc_dich}  \n**Cách làm:** {cach_lam}  \n**Nguồn kết quả:** {nguon}")


def ket_luan_muc(*cau):
    """Khung kết quả và ý nghĩa của một mục."""
    st.success("**Kết quả và ý nghĩa:** " + " ".join(cau), icon=":material/lightbulb:")


def co_du_tep(*ten_tep):
    return all((THU_MUC_KET_QUA / t).exists() for t in ten_tep)


@st.cache_data
def dem_so_dong(tep):
    """Số khách hàng của một tệp CSV (số dòng trừ dòng tiêu đề)."""
    with open(tep, encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f) - 1


@st.cache_data(show_spinner=False)
def thong_ke_eda():
    """Vài con số cho phần nhận xét của trang Tổng quan, tính lại trên tập huấn luyện như eda.py."""
    X_train, _, y_train, _ = doc_va_chia()
    sach = lam_sach(X_train)
    ti_le = {c: y_train.groupby(sach[c]).mean().to_dict()
             for c in ["MadeCallToRetentionTeam", "HandsetWebCapable", "PercChangeMissing"]}
    trung_vi = sach["CurrentEquipmentDays"].groupby(y_train).median().to_dict()
    return ti_le, trung_vi


# ================================ TRANG 1: TỔNG QUAN DỮ LIỆU ================================
def tab_tong_quan():
    tom_tat, mo_ta = doc_tom_tat(), doc_csv("mo_ta_cot.csv")
    n_train, n_test = tom_tat["so_dong_huan_luyen"], tom_tat["so_dong_kiem_tra"]
    ti_le_train, ti_le_test = tom_tat["ti_le_roi_bo_huan_luyen"], tom_tat["ti_le_roi_bo_kiem_tra"]
    n_co_nhan = n_train + n_test
    so_roi_bo = round(ti_le_train * n_train + ti_le_test * n_test)
    ti_le = so_roi_bo / n_co_nhan
    n_holdout = dem_so_dong(TEP_HOLDOUT) if TEP_HOLDOUT.exists() else 0
    cot = st.columns(4)
    cot[0].metric("Số khách hàng có nhãn", f"{n_co_nhan:,}")
    cot[1].metric("Tỉ lệ rời bỏ", f"{ti_le:.2%}")
    cot[2].metric("Số cột trong tệp", len(mo_ta))
    cot[3].metric("Huấn luyện / kiểm tra", f"{n_train:,} / {n_test:,}")

    st.subheader("Nguồn gốc dữ liệu và mục tiêu bài toán")
    st.markdown(
        "- **Bộ dữ liệu:** Cell2Cell, dữ liệu khách hàng thật của một nhà mạng di động ở Mỹ, do Trung tâm Teradata về "
        "Quản trị quan hệ khách hàng (Teradata Center for CRM, Đại học Duke) công bố cho cuộc thi dự báo khách hàng "
        "rời bỏ năm 2003.\n"
        f"- **Nơi tải:** Kaggle, bộ [jpacse/datasets-for-churn-telecom]({URL_KAGGLE}). Nhóm dùng nguyên hai tệp gốc, "
        "không thêm hay sửa dòng nào.\n"
        f"- **`data/cell2celltrain.csv`:** {n_co_nhan:,} khách × {len(mo_ta)} cột, có nhãn `Churn` ({so_roi_bo:,} khách "
        f"rời bỏ = {ti_le:.1%}; {n_co_nhan - so_roi_bo:,} khách ở lại). Đây là tệp duy nhất dùng để huấn luyện và "
        "đánh giá.\n"
        f"- **`data/cell2cellholdout.csv`:** {n_holdout:,} khách, cột `Churn` để trống nên không dùng để đánh giá; chỉ "
        "làm tệp mẫu ở trang Dự báo hàng loạt.\n"
        "- **Mỗi dòng là một khách hàng** (`CustomerID`). Các cột mô tả mức sử dụng (phút gọi, doanh thu, cuộc gọi bị "
        "rớt, cuộc gọi tới CSKH…), điện thoại (số ngày dùng máy hiện tại, giá máy…), thâm niên và nhân khẩu học. Nhãn "
        "`Churn` = Yes nếu khách đã rời bỏ nhà mạng, No nếu vẫn ở lại.\n"
        "- **Mục tiêu:** ước lượng xác suất rời bỏ của từng khách để nhà mạng ưu tiên chăm sóc, giữ chân đúng người "
        "trước khi họ rời đi.\n"
        f"- **Chia dữ liệu:** 80% huấn luyện ({n_train:,} khách), 20% kiểm tra ({n_test:,} khách), chia ngẫu nhiên có "
        f"phân tầng (`random_state = {RANDOM_STATE}`) nên tỉ lệ rời bỏ của hai tập như nhau ({ti_le_train:.2%} và "
        f"{ti_le_test:.2%}). Khảo sát dữ liệu, chọn mô hình, chọn ngưỡng đều chỉ dùng tập huấn luyện; tập kiểm tra "
        "chỉ dùng một lần ở bước đánh giá cuối.")
    trai, phai = st.columns(2)
    with trai, st.expander("Mô tả các cột và cách xử lý"):
        hien_bang("mo_ta_cot.csv", {"cot": "Cột", "mo_ta": "Mô tả", "kieu_goc": "Kiểu gốc", "so_thieu": "Số ô thiếu",
                                    "so_gia_tri": "Số giá trị khác nhau", "xu_ly": "Cách xử lý"})
    with phai, st.expander("Nguồn gốc của từng kết quả trong app (script nào, tệp nào)"):
        st.dataframe(NGUON_KET_QUA, hide_index=True)

    ti_le_nhom, trung_vi = thong_ke_eda()

    st.subheader("1. Phân bố nhãn")
    gioi_thieu_muc("Biết hai lớp (ở lại / rời bỏ) có cân bằng không, vì điều này quyết định chọn chỉ số đánh giá và "
                   "cách huấn luyện.",
                   "Đếm số khách theo nhãn `Churn` trên tập huấn luyện.", "eda.py → figures/01_phan_bo_nhan.png")
    hien_hinh("01_phan_bo_nhan.png")
    ket_luan_muc(
        f"Tỉ lệ rời bỏ là {ti_le_train:.1%}, cứ khoảng {1 / ti_le_train:.1f} khách có 1 khách rời bỏ: dữ liệu lệch lớp "
        f"vừa phải. Một mô hình đoán mọi khách đều ở lại vẫn đạt accuracy {1 - ti_le_train:.1%} mà không tìm ra khách "
        "rời bỏ nào, nên accuracy không dùng làm thước đo chính. Đồ án dùng ROC-AUC, recall, precision, F1 và lift "
        "(định nghĩa ở trang So sánh mô hình, mục 1), huấn luyện với `class_weight=\"balanced\"` (lỗi trên khách rời bỏ "
        "bị phạt nặng hơn) và chọn lại ngưỡng phân lớp thay vì dùng 0.5.")

    st.subheader("2. Phân bố các đặc trưng chính theo nhãn")
    gioi_thieu_muc("Xem từng đặc trưng có khác nhau giữa khách rời bỏ và khách ở lại không, tức đặc trưng nào mang "
                   "tín hiệu dự báo.",
                   "Cột số: vẽ mật độ của 8 cột có tương quan với nhãn mạnh nhất, mỗi lớp chuẩn hóa riêng để so hình "
                   "dạng; đường nét đứt là trung vị của lớp. Cột phân loại và cột 0/1: vẽ tỉ lệ rời bỏ của từng nhóm, "
                   "kèm khoảng tin cậy 95%, so với đường trung bình chung.",
                   "eda.py → figures/02_dac_trung_so_theo_nhan.png, 03_dac_trung_phan_loai_theo_nhan.png")
    hien_hinh("02_dac_trung_so_theo_nhan.png")
    hien_hinh("03_dac_trung_phan_loai_theo_nhan.png")
    goi, web, thieu = (ti_le_nhom["MadeCallToRetentionTeam"], ti_le_nhom["HandsetWebCapable"],
                       ti_le_nhom["PercChangeMissing"])
    ket_luan_muc(
        "Ở các cột số, phân bố của hai lớp chồng lên nhau gần hết. Khác biệt rõ nhất là số ngày dùng máy hiện tại: "
        f"trung vị {trung_vi.get(1, float('nan')):.0f} ngày ở khách rời bỏ so với {trung_vi.get(0, float('nan')):.0f} "
        "ngày ở khách ở lại.",
        f"Một số nhóm có tỉ lệ rời bỏ cao hẳn: khách đã gọi bộ phận giữ chân {goi.get(1.0, float('nan')):.1%} (chưa gọi: "
        f"{goi.get(0.0, float('nan')):.1%}), máy không truy cập web {web.get(0.0, float('nan')):.1%} (có web: "
        f"{web.get(1.0, float('nan')):.1%}), khách bị thiếu số liệu % thay đổi {thieu.get(1.0, float('nan')):.1%} "
        f"(không thiếu: {thieu.get(0.0, float('nan')):.1%}).",
        "Thông điệp: tín hiệu nằm rải rác ở nhiều đặc trưng và đặc trưng nào cũng yếu, nên cần mô hình kết hợp nhiều "
        "đặc trưng. Việc bị thiếu dữ liệu cũng mang thông tin, nên nhóm giữ lại thành cờ thiếu (mục 3).")

    st.subheader("3. Giá trị thiếu")
    gioi_thieu_muc("Tìm cột nào thiếu dữ liệu và thiếu bao nhiêu, để chọn cách điền không làm sai lệch mô hình.",
                   "Đếm hai loại thiếu: ô trống (NaN) và **thiếu ẩn**, tức mã đặc biệt thay cho thiếu: HandsetPrice = "
                   "'Unknown', AgeHH1 = 0 (tuổi chủ hộ không thể bằng 0), IncomeGroup = 0 (theo tài liệu gốc là không "
                   "có thông tin thu nhập).", "eda.py → figures/04_gia_tri_thieu.png, results/gia_tri_thieu.csv")
    hien_hinh("04_gia_tri_thieu.png")
    with st.expander("Bảng giá trị thiếu"):
        hien_bang("gia_tri_thieu.csv", {"Unnamed: 0": "Cột"})
    gtt = doc_csv("gia_tri_thieu.csv").rename(columns={"Unnamed: 0": "cot"}).sort_values("tong_%", ascending=False)
    gtt = gtt[gtt["tong"] > 0]
    ba_cot = "; ".join(f"{d['cot']} {d['tong_%']:.1f}%" for _, d in gtt.head(3).iterrows())
    ket_luan_muc(
        f"{len(gtt)} cột có dữ liệu thiếu. Thiếu nhiều nhất: {ba_cot}, phần lớn là thiếu ẩn; các cột còn lại thiếu dưới "
        f"{gtt['tong_%'].iloc[3:].max() if len(gtt) > 3 else 0:.1f}%.",
        "Cách xử lý: cột số điền bằng **trung vị** của tập huấn luyện (ít bị ngoại lai kéo lệch hơn trung bình); cột "
        "phân loại và cột 0/1 điền **giá trị phổ biến nhất**; IncomeGroup giữ '0' thành một nhóm riêng; thêm cờ "
        "HandsetPriceUnknown, UsageMissing, PercChangeMissing vì khách bị thiếu có tỉ lệ rời bỏ khác (mục 2). Không "
        "xóa dòng nào. Giá trị điền được học bên trong Pipeline, chỉ từ phần dữ liệu huấn luyện, nên không rò rỉ "
        "thông tin của tập kiểm tra.")

    st.subheader("4. Ngoại lai: cắt tại phân vị 1% và 99%")
    gioi_thieu_muc("Giảm ảnh hưởng của các giá trị cực lớn, cực nhỏ lên những mô hình nhạy với thang đo (Logistic "
                   "Regression, KNN, Naive Bayes, SVM).",
                   "Winsorize từng cột số: giá trị dưới phân vị 1% được nâng lên bằng phân vị 1%, giá trị trên phân vị "
                   "99% được hạ xuống bằng phân vị 99%. Hai phân vị học từ tập huấn luyện rồi áp dụng nguyên cho dữ liệu "
                   "mới (lớp `Winsorizer` trong common.py).",
                   "eda.py → figures/05_ngoai_lai_truoc_sau.png, results/nguong_cat_ngoai_lai.csv")
    hien_hinh("05_ngoai_lai_truoc_sau.png")
    with st.expander("Ngưỡng cắt ngoại lai của từng cột (học từ tập huấn luyện)"):
        hien_bang("nguong_cat_ngoai_lai.csv")
    nl = doc_csv("nguong_cat_ngoai_lai.csv")
    vd = nl[nl["cot"] == "MonthlyRevenue"]
    vd = vd.iloc[0] if len(vd) else nl.iloc[0]
    ket_luan_muc(
        f"{len(nl)} cột số được cắt; trung bình mỗi cột chỉ {nl['%_gia_tri_bi_cat'].mean():.1f}% giá trị bị thay "
        f"(nhiều nhất {nl['%_gia_tri_bi_cat'].max():.1f}%), nên gần như toàn bộ thông tin được giữ và không mất dòng "
        f"nào. Ví dụ {vd['cot']}: giá trị gốc trải từ {vd['min_truoc']:g} tới {vd['max_truoc']:g}, sau khi cắt chỉ "
        f"còn {vd['nguong_duoi_p1']:g} tới {vd['nguong_tren_p99']:g}. Nếu không cắt, vài khách cực đoan sẽ kéo giãn "
        "thang chuẩn hóa và chi phối khoảng cách của KNN, hệ số của Logistic Regression. Mô hình cây không bị ảnh "
        "hưởng vì chỉ dùng thứ tự giá trị.")

    st.subheader("5. Tương quan")
    gioi_thieu_muc("Tìm (a) đặc trưng nào liên quan tới nhãn và (b) cặp đặc trưng nào trùng thông tin (đa cộng tuyến).",
                   "Hệ số tương quan **Spearman** r, từ −1 đến 1: xếp hạng giá trị của hai biến rồi tính hệ số Pearson "
                   "trên thứ hạng, nên đo được quan hệ đơn điệu (không cần tuyến tính) và ít bị ngoại lai ảnh hưởng. "
                   "Tính cho mọi cặp đặc trưng và giữa từng đặc trưng với nhãn (rời bỏ = 1, ở lại = 0).",
                   "eda.py → figures/06-07; results/cap_tuong_quan_cao.csv, tuong_quan_voi_nhan.csv")
    hien_hinh("06_heatmap_tuong_quan.png")
    hien_hinh("07_tuong_quan_voi_nhan.png")
    trai, phai = st.columns(2)
    with trai, st.expander("Các cặp đặc trưng tương quan mạnh (|r| ≥ 0.8)"):
        hien_bang("cap_tuong_quan_cao.csv")
    with phai, st.expander("Tương quan của từng đặc trưng với nhãn"):
        hien_bang("tuong_quan_voi_nhan.csv")
    tq = doc_csv("tuong_quan_voi_nhan.csv").sort_values("abs_r", ascending=False)
    cap = doc_csv("cap_tuong_quan_cao.csv")
    dau = tq.iloc[0]
    ket_luan_muc(
        f"Với nhãn: tương quan mạnh nhất chỉ là {dau['dac_trung']} (r = {dau['spearman_r']:+.3f}); "
        f"{(tq['abs_r'] >= 0.05).sum()}/{len(tq)} đặc trưng có |r| ≥ 0.05. Mối liên hệ của từng đặc trưng với việc "
        "rời bỏ đều rất yếu, nên bài toán khó và ROC-AUC kỳ vọng không cao.",
        f"Giữa các đặc trưng: {len(cap)} cặp có |r| ≥ 0.8, mạnh nhất {cap.iloc[0]['dac_trung_1']} – "
        f"{cap.iloc[0]['dac_trung_2']} (r = {cap.iloc[0]['spearman_r']:.2f}). Các cặp này chứa cùng một thông tin: "
        "Naive Bayes (giả định độc lập) sẽ đếm trùng thông tin đó, hệ số của Logistic Regression kém ổn định. Đây là "
        "lý do nhóm dùng điều chuẩn L2 và thử giảm chiều bằng PCA (trang So sánh mô hình, mục 4).")


# ================================ TRANG 2: SO SÁNH MÔ HÌNH ================================
def phan_cach_tinh_chi_so(test):
    """Mục 1: định nghĩa và công thức của các chỉ số, ví dụ bằng số liệu của mô hình cuối trên tập kiểm tra."""
    st.subheader("1. Các chỉ số đánh giá được tính như thế nào")
    TP, FP, FN, TN = (int(test[k]) for k in ("TP", "FP", "FN", "TN"))
    n = TP + FP + FN + TN
    p, r = TP / (TP + FP), TP / (TP + FN)
    f1 = 2 * p * r / (p + r)
    st.markdown(
        "Mô hình cho mỗi khách một **xác suất rời bỏ** p. Chọn một **ngưỡng** t: nếu p ≥ t thì dự đoán *rời bỏ* (1), "
        "ngược lại dự đoán *ở lại* (0). So dự đoán với nhãn thật được 4 ô của **ma trận nhầm lẫn** (số trong ngoặc là "
        f"của mô hình cuối trên {n:,} khách của tập kiểm tra):\n"
        f"- **TP**: dự đoán rời bỏ, rời bỏ thật ({TP:,}). Bắt đúng khách sắp đi.\n"
        f"- **FP**: dự đoán rời bỏ, thật ra ở lại ({FP:,}). Chăm sóc thừa, tốn chi phí.\n"
        f"- **FN**: dự đoán ở lại, thật ra rời bỏ ({FN:,}). Bỏ sót, mất khách.\n"
        f"- **TN**: dự đoán ở lại, ở lại thật ({TN:,}).")
    dong = [
        ("Accuracy", "(TP + TN) / tổng số khách",
         f"Tỉ lệ dự đoán đúng. Dễ gây hiểu nhầm khi lệch lớp: đoán tất cả ở lại đã đúng {(TN + FP) / n:.0%}.",
         f"({TP:,} + {TN:,}) / {n:,} = {(TP + TN) / n:.3f}"),
        ("Precision", "TP / (TP + FP)",
         "Trong các khách bị báo rời bỏ, bao nhiêu phần rời bỏ thật: đo hiệu quả của chi phí chăm sóc.",
         f"{TP:,} / ({TP:,} + {FP:,}) = {p:.3f}"),
        ("Recall", "TP / (TP + FN)", "Trong các khách thật sự rời bỏ, mô hình bắt được bao nhiêu phần.",
         f"{TP:,} / ({TP:,} + {FN:,}) = {r:.3f}"),
        ("F1", "2 · Precision · Recall / (Precision + Recall)",
         "Trung bình điều hòa của precision và recall, chỉ cao khi cả hai cùng cao. Dùng để chọn ngưỡng (mục 10).",
         f"2 · {p:.3f} · {r:.3f} / ({p:.3f} + {r:.3f}) = {f1:.3f}"),
        ("ROC-AUC", "Diện tích dưới đường ROC: quét ngưỡng t từ 1 về 0, vẽ recall = TP / (TP + FN) theo tỉ lệ báo "
                    "nhầm FP / (FP + TN)",
         "Bằng xác suất một khách rời bỏ chọn ngẫu nhiên được cho điểm cao hơn một khách ở lại chọn ngẫu nhiên. "
         "0.5 = đoán bừa, 1 = xếp hạng hoàn hảo. Không phụ thuộc ngưỡng nên dùng để xếp hạng thuật toán.",
         f"{test['roc_auc']:.3f}: {test['roc_auc']:.0%} số cặp (khách rời bỏ, khách ở lại) được xếp đúng thứ tự"),
    ]
    if co_du_tep("lift_top_decile.csv"):
        lift = doc_csv("lift_top_decile.csv").iloc[0]
        dong.append(("Top-decile lift", "Tỉ lệ rời bỏ trong 10% khách có p cao nhất / tỉ lệ rời bỏ của toàn bộ",
                     "Chăm sóc 10% khách có điểm cao nhất thì gặp khách rời bỏ nhiều gấp bao nhiêu lần so với chọn "
                     "ngẫu nhiên. Đây là chỉ số gần với cách nhà mạng dùng mô hình nhất.",
                     f"{lift['ti_le_roi_bo_top_10%']:.3f} / {lift['ti_le_roi_bo_trung_binh']:.3f} = "
                     f"{lift['lift_top_decile']:.2f}"))
    st.table(pd.DataFrame(dong, columns=["Chỉ số", "Công thức", "Ý nghĩa với bài toán",
                                         "Ví dụ: mô hình cuối, tập kiểm tra"]).set_index("Chỉ số"))
    st.markdown(
        "**Cross-validation 5-fold phân tầng:** chia tập huấn luyện thành 5 phần có cùng tỉ lệ rời bỏ; lần lượt học "
        "trên 4 phần và chấm trên phần còn lại, được 5 giá trị ROC-AUC, báo cáo **trung bình ± độ lệch chuẩn**. Mỗi "
        "khách được chấm đúng một lần bởi một mô hình chưa thấy khách đó: tập điểm này gọi là **dự đoán out-of-fold**, "
        "dùng để chọn ngưỡng mà không cần tới tập kiểm tra.  \n"
        "**Mốc đối chiếu:** đoán tất cả ở lại hoặc đoán tất cả rời bỏ đều có ROC-AUC = 0.5; mô hình phải vượt mốc này "
        "mới có ích.")


def phan_hgb(tom_tat, test):
    """Mục 7: mô hình thứ 6, Gradient Boosting, và vì sao nó thành mô hình cuối."""
    st.subheader("7. Mô hình thứ 6: Gradient Boosting (HGB) và vì sao là mô hình cuối")
    ts = tom_tat.get("tham_so", {})
    gioi_thieu_muc(
        "Thử vượt Random Forest bằng một thuật toán mạnh hơn với dữ liệu dạng bảng và bằng các đặc trưng nghiệp vụ mới.",
        f"`HistGradientBoostingClassifier` trồng lần lượt {ts.get('max_iter', '?')} cây nhỏ (tối đa "
        f"{ts.get('max_leaf_nodes', '?')} lá, mỗi lá ít nhất {ts.get('min_samples_leaf', '?')} khách). Mỗi cây mới học "
        "phần sai số mà các cây trước còn để lại (gradient của hàm mất mát log-loss), rồi được cộng vào mô hình với hệ "
        f"số học {ts.get('learning_rate', '?')}; điều chuẩn L2 = {ts.get('l2_regularization', '?')}. Khác với Random "
        "Forest, nơi các cây được trồng độc lập rồi lấy trung bình. Thêm 11 đặc trưng tỉ lệ (bảng bên dưới). Mỗi thay "
        "đổi được chấm riêng bằng CV 5-fold trên cùng các fold với mục 3, để biết phần cải thiện đến từ đâu.",
        "nang_cap_hgb.py → results/nang_cap_dong_gop.csv, models/mo_hinh_churn.joblib (bản Random Forest cũ: "
        "models/mo_hinh_churn_rf.joblib)")
    if not co_ban_ghi("nang_cap_dong_gop.csv", script="nang_cap_hgb.py"):
        return
    dg = doc_csv("nang_cap_dong_gop.csv")
    hien_bang("nang_cap_dong_gop.csv", {"buoc": "Bước (CV 5-fold, cùng fold)", "roc_auc_cv": "ROC-AUC",
                                        "roc_auc_std": "Độ lệch chuẩn"})
    with st.expander("11 đặc trưng mới và công thức (tính trên từng dòng, không học gì từ dữ liệu nên không rò rỉ)"):
        st.table(MO_TA_DAC_TRUNG_MOI.set_index("Đặc trưng mới"))
    cau = []
    if len(dg) == 4:
        a, b, c, d = dg["roc_auc_cv"]
        cau.append(f"Đổi Random Forest sang HGB: {a:.4f} → {b:.4f} ({b - a:+.4f}); thêm 11 đặc trưng: → {c:.4f} "
                   f"({c - b:+.4f}); tinh chỉnh tham số: → {d:.4f} ({d - c:+.4f}). Phần tăng lớn nhất đến từ việc đổi "
                   "thuật toán. Bước tinh chỉnh nhỏ hơn độ lệch chuẩn giữa các fold "
                   f"({dg['roc_auc_std'].iloc[-1]:.3f}) nên có thể chỉ là nhiễu.")
    rf = tom_tat.get("mo_hinh_rf_goc", {}).get("do_do_test")
    if rf:
        cau.append(f"Trên tập kiểm tra, HGB đạt ROC-AUC {test['roc_auc']:.4f} so với {rf['roc_auc']:.4f} của Random "
                   f"Forest, lift top 10% {test['lift_top_10%']:.2f} so với {rf['lift_top_10%']:.2f}: dữ liệu mới giữ "
                   "đúng thứ tự của cross-validation.")
    cau.append("Boosting sửa dần lỗi của các cây trước nên khai thác được tín hiệu yếu và phân tán tốt hơn cách lấy "
               "trung bình các cây độc lập. Vì vậy HGB là mô hình cuối mà các trang dự báo dùng.")
    ket_luan_muc(*cau)


def phan_svm(ts5):
    """Mục 8: SVM theo bài giảng tuần 2 (svm.py)."""
    st.subheader("8. SVM (Support Vector Machine) theo bài giảng tuần 2")
    gioi_thieu_muc(
        "Thử SVM và xem nó đứng ở đâu so với 5 thuật toán.",
        "`SVC` với `class_weight=\"balanced\"` trên dữ liệu đã chuẩn hóa, theo ba bước. (1) Trên mẫu 8,000 khách: so "
        "kernel linear và rbf với C = 0.1 / 1 / 10. C lớn thì biên hẹp, phạt nặng điểm sai phía; C nhỏ thì biên rộng. "
        "(2) Tăng số khách dùng để học từ 2,000 tới toàn bộ sub-train. (3) CV 5-fold trên đúng các fold của mục 3. SVC "
        "không cho xác suất nên dùng `decision_function`, tức khoảng cách có dấu tới siêu phẳng; ROC-AUC chỉ cần thứ tự "
        "xếp hạng nên vẫn tính được.",
        "svm.py → results/svm_kernel_C.csv, svm_theo_so_mau.csv, svm_cv_5fold.csv, figures/20_svm.png")
    if not co_ban_ghi("svm_kernel_C.csv", "svm_theo_so_mau.csv", "svm_cv_5fold.csv", script="svm.py"):
        return
    k, sm, cv = doc_csv("svm_kernel_C.csv"), doc_csv("svm_theo_so_mau.csv"), doc_csv("svm_cv_5fold.csv").iloc[0]
    hien_hinh("20_svm.png")
    with st.expander("Bảng số liệu SVM"):
        st.markdown("**Kernel và C (mẫu 8,000 khách, chấm trên validation)**")
        hien_bang("svm_kernel_C.csv")
        st.markdown("**Theo số khách dùng để học**")
        hien_bang("svm_theo_so_mau.csv")
    tot = k.loc[k["roc_auc_validation"].idxmax()]
    lin, rbf = (k.loc[k["kernel"] == ten, "roc_auc_validation"] for ten in ("linear", "rbf"))
    dau, cuoi = sm.iloc[0], sm.iloc[-1]
    hon = [m for m, a in zip(ts5["mo_hinh"], ts5["roc_auc"]) if a > cv["roc_auc"]]
    kem = [m for m, a in zip(ts5["mo_hinh"], ts5["roc_auc"]) if a <= cv["roc_auc"]]
    ket_luan_muc(
        f"Kernel linear: AUC {lin.min():.3f}–{lin.max():.3f}, gần như không đổi theo C; kernel rbf: "
        f"{rbf.min():.3f}–{rbf.max():.3f}. Tốt nhất là {tot['kernel']} với C = {tot['C']:g} "
        f"(AUC {tot['roc_auc_validation']:.3f}).",
        f"Học trên nhiều khách hơn ({int(dau['so_khach_hoc']):,} → {int(cuoi['so_khach_hoc']):,}) làm AUC tăng từ "
        f"{dau['roc_auc_validation']:.3f} lên {cuoi['roc_auc_validation']:.3f}, nhưng thời gian học tăng từ "
        f"{dau['thoi_gian_hoc_s']:.2f} lên {cuoi['thoi_gian_hoc_s']:.0f} giây "
        f"(gấp {cuoi['thoi_gian_hoc_s'] / dau['thoi_gian_hoc_s']:.0f} lần khi dữ liệu chỉ gấp "
        f"{cuoi['so_khach_hoc'] / dau['so_khach_hoc']:.0f} lần). Vẫn có {cuoi['ti_le_vecto_ho_tro']:.0%} khách là vectơ "
        "hỗ trợ, tức nằm trong biên hoặc sai phía siêu phẳng: hai lớp chồng lấn mạnh, cùng thông điệp tín hiệu yếu.",
        f"CV 5-fold: ROC-AUC {cv['roc_auc']:.4f} ± {cv['roc_auc_std']:.4f}, mất {cv['thoi_gian_s'] / 60:.0f} phút cho 5 "
        f"fold; xếp sau {', '.join(hon) or 'không thuật toán nào'} và trên {', '.join(kem) or 'không thuật toán nào'}. "
        "SVM không được chọn vì kém các mô hình cây tổ hợp mà chậm hơn nhiều.")


def phan_scratch_logreg():
    """Mục 9: Logistic Regression tự cài đặt bằng NumPy so với scikit-learn (scratch_logreg.py)."""
    st.subheader("9. Kiểm chứng: Logistic Regression tự cài đặt so với scikit-learn")
    gioi_thieu_muc(
        "Chứng minh nhóm hiểu và cài đặt đúng thuật toán: tự viết Logistic Regression bằng NumPy rồi so với thư viện.",
        "Mô hình h_θ(x) = sigmoid(θᵀx) = 1 / (1 + e^(−θᵀx)). Hàm mất mát J(θ) = trung bình có trọng số của "
        "−[y·log h + (1 − y)·log(1 − h)] (trọng số lớp 'balanced': s_i = n / (2·số khách cùng lớp)) cộng điều chuẩn "
        "L2 (λ/2)·‖θ‖² ứng với C = 1. Gradient descent: θ := θ − α·∇J(θ) với α = 1/L, L là chặn trên độ cong của J. "
        "Gradient được kiểm tra bằng sai phân hữu hạn. Cùng dữ liệu sub-train / validation và cùng bộ tiền xử lý với "
        "`LogisticRegression` (lbfgs) của scikit-learn.",
        "scratch_logreg.py → results/scratch_logreg_so_sanh.csv, scratch_logreg_he_so.csv, figures/16_scratch_logreg.png")
    if not co_ban_ghi("scratch_logreg_so_sanh.csv", script="scratch_logreg.py"):
        return
    s = doc_csv("scratch_logreg_so_sanh.csv").set_index("chi_so")
    hien_bang("scratch_logreg_so_sanh.csv", {"chi_so": "Chỉ số"})
    with st.expander("Biểu đồ: J(θ) qua các vòng lặp và hệ số của hai cách"):
        hien_hinh("16_scratch_logreg.png")
    try:
        tu, sk = s.columns[0], s.columns[1]
        J, auc = s.loc["J(θ) trên sub-train"], s.loc["ROC-AUC (validation)"]
        ket_luan_muc(
            f"Hàm mất mát trên sub-train: {J[tu]:.5f} (tự cài đặt) so với {J[sk]:.5f} (scikit-learn); ROC-AUC validation "
            f"{auc[tu]:.4f} so với {auc[sk]:.4f}; tương quan giữa hai bộ xác suất dự đoán "
            f"{s.loc['Tương quan xác suất dự đoán (validation)', tu]:.4f}. Hai cách cho gần như cùng một mô hình, nên "
            "phần tự cài đặt (công thức sigmoid, J(θ), gradient) là đúng.",
            f"Khác biệt là tốc độ: gradient descent cần {s.loc['Số vòng lặp', tu]:,.0f} vòng "
            f"({s.loc['Thời gian (giây)', tu]:.0f} giây), lbfgs chỉ cần {s.loc['Số vòng lặp', sk]:,.0f} vòng "
            f"({s.loc['Thời gian (giây)', sk]:.1f} giây) vì dùng thêm thông tin độ cong. Trang Quá trình học cho chạy lại "
            "thuật toán này trực tiếp.")
    except KeyError:
        pass


def phan_ket_luan(tom_tat, ts5):
    """Mục 13: kết luận và thông điệp của toàn bộ đồ án."""
    st.subheader("13. Kết luận và thông điệp")
    test, cv = tom_tat["do_do_test"], tom_tat["do_do_cv"]
    n_test = tom_tat["so_dong_kiem_tra"]
    tq = doc_csv("tuong_quan_voi_nhan.csv")["abs_r"].max()
    y = []
    y.append(f"**Dữ liệu có tín hiệu yếu.** Không đặc trưng nào tương quan với nhãn quá |r| = {tq:.2f}, và mô hình tốt "
             f"nhất chỉ đạt ROC-AUC {test['roc_auc']:.3f} trên tập kiểm tra. Mô hình **không đoán chắc chắn** từng khách "
             "có rời bỏ hay không, nhưng **xếp hạng** khách theo nguy cơ tốt hơn hẳn chọn ngẫu nhiên.")
    y.append(f"**Thuật toán** (ROC-AUC cross-validation): {tom_tat['mo_hinh_cuoi']} {cv['roc_auc']:.3f} > "
             + " > ".join(f"{m} {a:.3f}" for m, a in zip(ts5["mo_hinh"], ts5["roc_auc"]))
             + ". Lý do có số liệu ở mục 5: quan hệ giữa đặc trưng và việc rời bỏ không đi một chiều (phi tuyến), nhiều đặc trưng trùng "
             "thông tin, và tín hiệu phân tán ở nhiều cột.")
    y.append(f"**Giá trị sử dụng:** nếu nhà mạng chỉ chăm sóc 10% khách có điểm cao nhất, tỉ lệ gặp đúng khách sắp rời "
             f"bỏ gấp {test['lift_top_10%']:.2f} lần so với chọn ngẫu nhiên. Ba mức nguy cơ tách khách thành các nhóm "
             "có tỉ lệ rời bỏ thực tế khác hẳn nhau (mục 11), nên dùng được để phân bổ ngân sách giữ chân.")
    y.append(f"**Đánh đổi khi chọn ngưỡng:** ở ngưỡng {test['nguong']:.3f}, mô hình bắt được {test['recall']:.0%} khách "
             f"rời bỏ nhưng chỉ {test['precision']:.0%} khách bị báo là rời bỏ thật ({int(test['FP']):,} trên "
             f"{n_test:,} khách bị báo nhầm). Ngưỡng nên được chọn lại theo chi phí của một lần chăm sóc so với giá trị "
             "của một khách giữ lại được.")
    y.append("**Đánh giá đáng tin:** mọi lựa chọn (thuật toán, tham số, ngưỡng) chỉ dựa trên tập huấn luyện; tập kiểm "
             f"tra dùng một lần cho ROC-AUC {test['roc_auc']:.3f}, sát với {cv['roc_auc']:.3f} của cross-validation, nên "
             "mô hình không quá khớp.")
    y.append("**Hạn chế:** dữ liệu chụp tại một thời điểm, không có chi phí chăm sóc và giá trị từng khách nên chưa tối "
             "ưu được lợi nhuận. Độ quan trọng đặc trưng chỉ cho biết mô hình dựa vào đâu, không chứng minh quan hệ "
             "nhân quả.")
    st.markdown("\n".join(f"- {c}" for c in y))


def tab_so_sanh():
    tom_tat = doc_tom_tat()
    test, do_do_cv = tom_tat["do_do_test"], tom_tat["do_do_cv"]
    cot = st.columns(5)
    ten = tom_tat["mo_hinh_cuoi"]
    cot[0].metric("Mô hình cuối", ten[ten.find("(") + 1:ten.find(")")] if "(" in ten else ten, help=ten)
    cot[1].metric("ROC-AUC 5-fold (huấn luyện)", f"{do_do_cv['roc_auc']:.3f}")
    cot[2].metric("ROC-AUC (tập kiểm tra)", f"{test['roc_auc']:.3f}")
    cot[3].metric("F1 / Recall (tập kiểm tra)", f"{test['f1']:.3f} / {test['recall']:.3f}")
    cot[4].metric("Top-decile lift (tập kiểm tra)", f"{test['lift_top_10%']:.2f} lần")
    st.markdown("Trang này trả lời ba câu hỏi: **thuật toán nào dự báo khách rời bỏ tốt nhất**, **tốt đến mức nào với "
                "khách hàng mới**, và **vì sao**. Thứ tự: định nghĩa chỉ số → so sánh 5 thuật toán bằng cross-validation "
                "→ thử giảm chiều → giải thích chênh lệch → tinh chỉnh → thử Gradient Boosting và SVM → kiểm chứng "
                "Logistic Regression tự cài đặt → chọn ngưỡng → đánh giá một lần trên tập kiểm tra → xem mô hình dựa "
                "vào đặc trưng nào → kết luận.")

    phan_cach_tinh_chi_so(test)

    st.subheader("2. Năm thuật toán và lý do chọn")
    gioi_thieu_muc("Chọn các thuật toán đại diện cho những cách học khác nhau, để so sánh xem cách nào hợp với dữ liệu "
                   "này.",
                   "Mỗi nhóm một đại diện: tuyến tính (Logistic Regression), xác suất (Gaussian Naive Bayes), dựa trên "
                   "khoảng cách (KNN), luật nếu–thì (Decision Tree), tổ hợp nhiều cây (Random Forest).",
                   "train.py mục 1 → results/ly_do_chon_thuat_toan.csv")
    hien_bang("ly_do_chon_thuat_toan.csv", {"thuat_toan": "Thuật toán", "ly_do_chon": "Lý do chọn",
                                            "uu_diem": "Ưu điểm", "nhuoc_diem_voi_du_lieu_nay": "Nhược điểm với dữ liệu này"})

    st.subheader("3. So sánh bằng cross-validation 5-fold trên tập huấn luyện")
    gioi_thieu_muc("So sánh 5 thuật toán trong cùng điều kiện để chọn thuật toán tốt nhất, không đụng tới tập kiểm tra.",
                   "Mỗi thuật toán nằm trong cùng một Pipeline (làm sạch → điền thiếu → cắt ngoại lai → chuẩn hóa → "
                   "one-hot → mô hình) và chạy CV 5-fold phân tầng trên cùng 5 fold. Xếp hạng theo ROC-AUC vì chỉ số "
                   "này không phụ thuộc ngưỡng. Accuracy, precision, recall, F1 tính tại ngưỡng làm F1 lớn nhất của "
                   "**từng** mô hình, chọn trên dự đoán out-of-fold. Hai dòng 'Mốc' là các cách đoán tầm thường để đối "
                   "chiếu.",
                   "train.py mục 2 → results/so_sanh_5_thuat_toan.csv, auc_tung_fold.csv, figures/08")
    bang = doc_csv("so_sanh_5_thuat_toan.csv")
    st.dataframe(bang[["mo_hinh", "roc_auc", "roc_auc_std", "nguong_toi_uu_f1", "accuracy", "precision", "recall",
                       "f1", "ti_le_du_doan_roi_bo", "thoi_gian_s"]].rename(columns={
        "mo_hinh": "Mô hình", "roc_auc": "ROC-AUC", "roc_auc_std": "Độ lệch chuẩn AUC", "nguong_toi_uu_f1": "Ngưỡng tối ưu F1",
        "ti_le_du_doan_roi_bo": "Tỉ lệ đoán rời bỏ", "thoi_gian_s": "Thời gian (giây)"}), hide_index=True)
    hien_hinh("08_so_sanh_5_thuat_toan.png")
    with st.expander("Đối chiếu: các chỉ số tại ngưỡng mặc định 0.5"):
        st.dataframe(bang[["mo_hinh"] + [c for c in bang.columns if c.endswith("_nguong_0.5")]].dropna(), hide_index=True)
    ts5 = bang[~bang["mo_hinh"].str.startswith("Mốc")].sort_values("roc_auc", ascending=False).reset_index(drop=True)
    moc = bang.loc[bang["mo_hinh"] == "Mốc: đoán tất cả ở lại", "accuracy"]
    dau, nhi = ts5.iloc[0], ts5.iloc[1]
    cau = [f"Xếp hạng ROC-AUC: {' > '.join(f'{m} {a:.3f}' for m, a in zip(ts5['mo_hinh'], ts5['roc_auc']))}. Cả 5 "
           "đều vượt mốc 0.5 nên đều học được tín hiệu, nhưng còn xa 1: dữ liệu có tín hiệu yếu.",
           f"{dau['mo_hinh']} đứng đầu, hơn hạng 2 ({nhi['mo_hinh']}) {dau['roc_auc'] - nhi['roc_auc']:.3f}, lớn hơn "
           f"nhiều so với độ lệch chuẩn giữa 5 fold ({dau['roc_auc_std']:.3f}), nên khoảng cách này không phải ngẫu "
           f"nhiên. Đổi lại, nó mất {dau['thoi_gian_s']:.0f} giây cho 5 fold"
           + (", chậm nhất trong 5 thuật toán." if dau["thoi_gian_s"] >= ts5["thoi_gian_s"].max() else ".")]
    if len(moc):
        cau.append(f"Accuracy của các mô hình ({ts5['accuracy'].min():.3f}–{ts5['accuracy'].max():.3f}) đều thấp hơn mốc "
                   f"đoán tất cả ở lại ({moc.iloc[0]:.3f}). Đây không phải lỗi: ngưỡng được chọn để F1 lớn nhất, tức chấp "
                   f"nhận báo nhầm nhiều khách ở lại để bắt được {dau['recall']:.0%} khách rời bỏ. Ở ngưỡng mặc định 0.5, "
                   f"{dau['mo_hinh']} chỉ bắt được {dau['recall_nguong_0.5']:.0%}.")
    ket_luan_muc(*cau)

    st.subheader("4. Thí nghiệm giảm chiều bằng PCA (giữ 95% phương sai)")
    so_dt = tom_tat.get("giai_thich_chenh_lech", {}).get("so_dac_trung", "hơn 100")
    so_tp = tom_tat.get("so_thanh_phan_pca_95", "?")
    gioi_thieu_muc(f"Kiểm tra giảm chiều có làm mô hình tốt hơn hay nhanh hơn không, vì sau one-hot dữ liệu có {so_dt} "
                   "đặc trưng và nhiều cặp tương quan mạnh.",
                   "PCA (phân tích thành phần chính) xoay dữ liệu đã chuẩn hóa sang các trục mới không tương quan với "
                   "nhau, sắp theo phương sai giảm dần, rồi giữ số trục ít nhất đủ giải thích 95% tổng phương sai. Bước "
                   "PCA được thêm vào Pipeline ngay sau chuẩn hóa; chạy lại CV 5-fold trên cùng các fold và so ROC-AUC, "
                   "F1, thời gian.",
                   "train.py mục 3 → results/so_sanh_co_khong_pca.csv, pca_phuong_sai_tich_luy.csv, figures/09")
    hien_bang("so_sanh_co_khong_pca.csv", {"mo_hinh": "Mô hình"})
    hien_hinh("09_thi_nghiem_pca.png")
    pca = doc_csv("so_sanh_co_khong_pca.csv")
    giam, tang = pca[pca["chenh_lech_auc"] < 0], pca[pca["chenh_lech_auc"] > 0]
    te = pca.loc[pca["chenh_lech_auc"].idxmin()]
    ket_luan_muc(
        f"Cần {so_tp} thành phần chính để giữ 95% phương sai của {so_dt} đặc trưng: thông tin trải đều, không nén gọn "
        f"được. PCA làm ROC-AUC giảm ở {len(giam)}/{len(pca)} mô hình, mạnh nhất ở {te['mo_hinh']} "
        f"({te['chenh_lech_auc']:+.4f})."
        + (" Mô hình cây mất nhiều nhất vì PCA trộn các cột gốc thành tổ hợp tuyến tính, cây không còn chia theo ngưỡng "
           "có ý nghĩa của từng cột." if te["mo_hinh"] in ("Decision Tree", "Random Forest") else "")
        + (f" Chỉ {', '.join(f'{m} ({c:+.4f})' for m, c in zip(tang['mo_hinh'], tang['chenh_lech_auc']))} tăng, vì PCA "
           "khử tương quan giữa các đặc trưng, gần với giả định độc lập của Naive Bayes hơn." if len(tang) else ""),
        "Kết luận: mô hình cuối không dùng PCA.")

    st.subheader("5. Vì sao các thuật toán chênh lệch nhau")
    gioi_thieu_muc("Giải thích bằng số liệu vì sao thuật toán này hơn thuật toán kia, thay vì chỉ nêu thứ hạng.",
                   "Bốn kiểm tra trên tập huấn luyện. (a) So từng cặp thuật toán liền kề trên từng fold. (b) Xếp khách "
                   "theo một đặc trưng theo một chiều so với theo 10 khoảng phân vị, để phát hiện quan hệ phi tuyến. (c) "
                   "KNN với tất cả đặc trưng so với 10 đặc trưng. (d) Tỉ lệ xác suất dự đoán bị đẩy sát 0 hoặc 1.",
                   "train.py mục 11 → results/giai_thich_*.csv, figures/19")
    phan_giai_thich_chenh_lech()

    st.subheader("6. Tinh chỉnh 2 thuật toán tốt nhất bằng GridSearchCV")
    gioi_thieu_muc("Tìm tham số tốt hơn cho 2 thuật toán đứng đầu để tăng ROC-AUC và hạn chế quá khớp.",
                   "GridSearchCV thử mọi tổ hợp trong lưới tham số (Random Forest: max_features × min_samples_leaf; "
                   "Decision Tree: max_depth × min_samples_leaf), chấm bằng ROC-AUC 3-fold trên mẫu phân tầng 50% tập "
                   "huấn luyện cho nhanh. Tổ hợp tốt nhất được chấm lại bằng CV 5-fold đầy đủ, rồi so với cấu hình ban "
                   "đầu.",
                   "train.py mục 4 → results/tham_so_tot_nhat.csv, luoi_tham_so_*.csv")
    hien_bang("tham_so_tot_nhat.csv", {"mo_hinh": "Mô hình"})
    for tep in sorted(THU_MUC_KET_QUA.glob("luoi_tham_so_*.csv")):
        with st.expander(f"Toàn bộ các tổ hợp tham số đã thử: {tep.stem.replace('luoi_tham_so_', '')}"):
            hien_bang(tep.name, {"rank_test_score": "Hạng", "mean_test_score": "AUC trung bình",
                                 "std_test_score": "Độ lệch chuẩn"})
    tsn = doc_csv("tham_so_tot_nhat.csv")
    ket_luan_muc(
        " ".join(f"{d['mo_hinh']}: thử {int(d['so_to_hop_thu'])} tổ hợp, tốt nhất {d['tham_so_tot_nhat']}, ROC-AUC 5-fold "
                 f"{d['auc_ban_dau_5fold']:.4f} → {d['auc_sau_tinh_chinh_5fold']:.4f} "
                 f"({d['auc_sau_tinh_chinh_5fold'] - d['auc_ban_dau_5fold']:+.4f})." for _, d in tsn.iterrows()),
        "Mức tăng nhỏ, cỡ độ lệch chuẩn giữa các fold: cấu hình ban đầu đã gần tốt nhất. Muốn cải thiện rõ hơn phải "
        "đổi thuật toán hoặc thêm đặc trưng (mục 7).")

    phan_hgb(tom_tat, test)
    phan_svm(ts5)
    phan_scratch_logreg()

    st.subheader("10. Chọn ngưỡng và ba mức nguy cơ")
    gioi_thieu_muc("Biến xác suất rời bỏ thành quyết định có chăm sóc hay không, và chia khách thành 3 mức ưu tiên.",
                   "Quét mọi ngưỡng trên dự đoán out-of-fold của tập huấn luyện, tính precision, recall, F1 tại từng "
                   "ngưỡng (ba đường trong hình) và chọn ngưỡng làm F1 lớn nhất. Mốc 'nguy cơ cao' là phân vị 90% của "
                   "xác suất out-of-fold, tức 10% khách có điểm cao nhất.",
                   "train.py mục 5, chạy lại cho HGB trong nang_cap_hgb.py → results/duong_chon_nguong.csv, figures/10")
    st.markdown(f"- **{MUC_NGUY_CO[0]}**: xác suất rời bỏ < {tom_tat['nguong']:.3f} (ngưỡng làm F1 lớn nhất)\n"
                f"- **{MUC_NGUY_CO[1]}**: xác suất ≥ {tom_tat['nguong']:.3f} nhưng < {tom_tat['nguong_top_10']:.3f}\n"
                f"- **{MUC_NGUY_CO[2]}**: xác suất ≥ {tom_tat['nguong_top_10']:.3f} (mốc top 10%)\n\n"
                "Cả hai mốc đều tính từ dự đoán out-of-fold trên tập huấn luyện, không dùng tập kiểm tra.")
    hien_hinh("10_chon_nguong.png")
    ket_luan_muc(
        f"Ngưỡng {tom_tat['nguong']:.3f} thấp hơn nhiều so với 0.5 vì F1 ưu tiên bắt khách rời bỏ khi lớp này chỉ chiếm "
        f"{tom_tat['ti_le_roi_bo_huan_luyen']:.0%}. Tại ngưỡng này, trên dự đoán out-of-fold: recall "
        f"{do_do_cv['recall']:.1%}, precision {do_do_cv['precision']:.1%}, F1 {do_do_cv['f1']:.3f}. Nâng ngưỡng sẽ giảm "
        "số khách bị báo nhầm nhưng bỏ sót thêm khách rời bỏ. Nhà mạng nên chọn theo chi phí của một lần chăm sóc so "
        "với giá trị của một khách giữ lại được.")

    st.subheader("11. Đánh giá một lần trên tập kiểm tra")
    gioi_thieu_muc("Ước lượng hiệu quả thật khi gặp khách hàng mới, bằng dữ liệu chưa từng dùng để chọn mô hình, tham "
                   "số hay ngưỡng.",
                   f"Huấn luyện mô hình cuối trên toàn bộ tập huấn luyện, rồi chấm **một lần duy nhất** trên "
                   f"{tom_tat['so_dong_kiem_tra']:,} khách của tập kiểm tra với ngưỡng và mốc đã chọn ở mục 10.",
                   "nang_cap_hgb.py (hàm danh_gia_tap_test của train.py) → results/ket_qua_tap_test.csv, "
                   "ma_tran_nham_lan.csv, lift_*.csv, muc_nguy_co_tap_test.csv, figures/11, 15")
    hien_bang("ket_qua_tap_test.csv", {"mo_hinh": "Mô hình"})
    trai, phai = st.columns([1, 1.6])
    with trai:
        st.markdown("**Ma trận nhầm lẫn**")
        hien_bang("ma_tran_nham_lan.csv", {"thuc_te": ""})
        st.markdown("**Top-decile lift**")
        hien_bang("lift_top_decile.csv", {"mo_hinh": "Mô hình", "so_khach_top_10%": "Số khách top 10%",
                                          "ti_le_roi_bo_top_10%": "Tỉ lệ rời bỏ top 10%",
                                          "ti_le_roi_bo_trung_binh": "Tỉ lệ trung bình", "lift_top_decile": "Lift"})
        st.markdown("**Ba mức nguy cơ trên tập kiểm tra**")
        hien_bang("muc_nguy_co_tap_test.csv", {"muc_nguy_co": "Mức nguy cơ", "so_khach": "Số khách",
                                               "ti_le_khach_%": "Tỉ lệ khách (%)",
                                               "ti_le_roi_bo_thuc_te": "Tỉ lệ rời bỏ thực tế", "lift": "Lift"})
    with phai:
        hien_hinh("15_lift_theo_decile.png")
    hien_hinh("11_danh_gia_tap_test.png")
    TP, FP, FN = int(test["TP"]), int(test["FP"]), int(test["FN"])
    muc = doc_csv("muc_nguy_co_tap_test.csv")
    ket_luan_muc(
        f"ROC-AUC trên tập kiểm tra {test['roc_auc']:.3f}, sát với {do_do_cv['roc_auc']:.3f} của cross-validation: mô hình "
        "không quá khớp và ước lượng từ tập huấn luyện đáng tin.",
        f"Ma trận nhầm lẫn: bắt được {TP:,}/{TP + FN:,} khách rời bỏ (recall {test['recall']:.1%}), bỏ sót {FN:,}; đổi "
        f"lại {FP:,} khách ở lại bị báo nhầm, nên cứ 10 khách được báo rời bỏ thì khoảng {test['precision'] * 10:.0f} "
        "khách rời bỏ thật.",
        f"10% khách có điểm cao nhất có tỉ lệ rời bỏ gấp {test['lift_top_10%']:.2f} lần trung bình. Tỉ lệ rời bỏ thực tế "
        "theo mức nguy cơ: " + "; ".join(f"{d['muc_nguy_co']} {d['ti_le_roi_bo_thuc_te']:.1%}" for _, d in muc.iterrows())
        + ". Các mức tách khách đúng theo nguy cơ, dùng được để ưu tiên chăm sóc.")

    st.subheader("12. Độ quan trọng đặc trưng")
    gioi_thieu_muc("Biết mô hình dựa vào đặc trưng nào, để giải thích kết quả và gợi ý hành động giữ chân.",
                   "Hai cách. (1) **MDI** (Mean Decrease in Impurity) của Random Forest: mỗi lần một đặc trưng được dùng "
                   "để chia nút, cộng mức giảm độ hỗn tạp Gini, có trọng số theo số khách ở nút; lấy trung bình trên "
                   "các cây rồi chuẩn hóa để tổng bằng 1. (2) **Độ quan trọng hoán vị** của mô hình cuối: xáo trộn "
                   "ngẫu nhiên một cột gốc trên dữ liệu validation, đo ROC-AUC giảm bao nhiêu (lặp nhiều lần, lấy "
                   "trung bình). Giảm càng nhiều thì mô hình càng cần cột đó. Cách (2) dùng được cho mọi mô hình và "
                   "tính trên dữ liệu mô hình chưa học, nên ít thiên lệch hơn.",
                   "nang_cap_hgb.py (hàm phan_tich_do_quan_trong của train.py) → results/do_quan_trong_dac_trung.csv, "
                   "do_quan_trong_hoan_vi.csv, figures/12")
    hien_hinh("12_do_quan_trong_dac_trung.png")
    trai, phai = st.columns(2)
    with trai, st.expander("Bảng MDI (mô hình cây tốt nhất)"):
        hien_bang("do_quan_trong_dac_trung.csv")
    with phai, st.expander("Bảng độ quan trọng hoán vị (mô hình cuối)"):
        hien_bang("do_quan_trong_hoan_vi.csv")
    hv = doc_csv("do_quan_trong_hoan_vi.csv").sort_values("giam_auc_tb", ascending=False)
    mdi = doc_csv("do_quan_trong_dac_trung.csv").sort_values("do_quan_trong_mdi", ascending=False)
    chung = [c for c in hv["cot_goc"].head(5) if c in set(mdi["dac_trung"].head(5))]
    ket_luan_muc(
        "Xáo trộn từng cột làm ROC-AUC của mô hình cuối giảm nhiều nhất ở: "
        + ", ".join(f"{d['cot_goc']} (−{d['giam_auc_tb']:.3f})" for _, d in hv.head(4).iterrows()) + "."
        + (f" Cả hai cách cùng xếp {', '.join(chung)} vào top 5, nên kết luận không phụ thuộc cách đo." if chung else ""),
        "Thông điệp: thời gian dùng máy hiện tại, mức sử dụng và xu hướng thay đổi mức sử dụng, cùng thâm niên, là các "
        "yếu tố mô hình dựa vào nhiều nhất. Đây là cơ sở cho gợi ý giữ chân ở trang Phân nhóm khách (ưu đãi đổi máy, "
        "theo dõi khách có mức dùng giảm). Lưu ý: độ quan trọng cho biết mô hình dựa vào đâu, không chứng minh quan hệ "
        "nhân quả.")

    phan_ket_luan(tom_tat, ts5)


def phan_giai_thich_chenh_lech():
    """Giải thích bằng số liệu vì sao các thuật toán chênh lệch nhau (bảng do train.py mục 11 tính)."""
    can = ["giai_thich_cap_thuat_toan.csv", "giai_thich_phi_tuyen.csv", "giai_thich_ti_le_theo_khoang.csv",
           "giai_thich_knn.csv", "giai_thich_xac_suat.csv"]
    if not co_ban_ghi(*can, muc="mục 11 giải thích chênh lệch"):
        return
    cap, phi = doc_csv("giai_thich_cap_thuat_toan.csv"), doc_csv("giai_thich_phi_tuyen.csv")
    khoang, knn = doc_csv("giai_thich_ti_le_theo_khoang.csv"), doc_csv("giai_thich_knn.csv")
    xs = doc_csv("giai_thich_xac_suat.csv").set_index("mo_hinh")["ti_le_cuc_doan"]
    dac_diem = doc_tom_tat().get("giai_thich_chenh_lech", {})
    st.caption("Các kiểm tra chỉ dùng tập huấn luyện: dự đoán out-of-fold của mục 2 và bộ sub-train / validation của trang "
               "Quá trình học; tập kiểm tra không dùng. Mọi con số dưới đây do train.py (mục 11) tính.")

    # a) Khoảng chênh có lặp lại ở từng fold không
    st.dataframe(pd.DataFrame({
        "Cặp (tốt hơn > kém hơn)": cap["mo_hinh_tot"] + " > " + cap["mo_hinh_kem"],
        "Chênh ROC-AUC trung bình": cap["chenh_auc_tb"].map(lambda v: f"{v:+.4f}"),
        "Số fold tốt hơn": cap["so_fold_hon"].astype(int).astype(str) + "/" + cap["so_fold"].astype(int).astype(str),
        "Chênh nhỏ nhất ... lớn nhất": [f"{a:+.4f} ... {b:+.4f}" for a, b in zip(cap["chenh_nho_nhat"], cap["chenh_lon_nhat"])],
    }), hide_index=True)
    on_dinh = bool((cap["so_fold_hon"] == cap["so_fold"]).all())
    st.markdown("Mỗi cặp liền kề trong bảng xếp hạng được so trên **cùng 5 fold**. "
                + (f"Cả {len(cap)} khoảng chênh đều lặp lại ở mọi fold, nên thứ hạng không phải do may rủi của một lần "
                   "chia dữ liệu."
                   if on_dinh else "Có cặp không hơn ở mọi fold: khoảng chênh của cặp đó có thể chỉ do ngẫu nhiên."))
    hien_hinh("19_giai_thich_chenh_lech.png")

    # Mỗi nhận xét chỉ hiện khi thứ hạng thật đúng như nhận xét nói (phòng khi chạy lại cho kết quả khác)
    auc = doc_csv("so_sanh_5_thuat_toan.csv").set_index("mo_hinh")["roc_auc"]
    auc = auc[~auc.index.str.startswith("Mốc")]          # bỏ 2 dòng đoán tầm thường, chỉ giữ 5 thuật toán

    def hon(a, b):
        return a in auc.index and b in auc.index and auc[a] > auc[b]

    y_kien = []
    # Random Forest so với Decision Tree: dùng lịch sử học (mục 10)
    if (hon("Random Forest", "Decision Tree") and (THU_MUC_KET_QUA / "lich_su_rf_so_cay.csv").exists()
            and (THU_MUC_KET_QUA / "lich_su_dt_do_sau.csv").exists()):
        rf, dt = doc_csv("lich_su_rf_so_cay.csv"), doc_csv("lich_su_dt_do_sau.csv")
        dinh = dt.loc[dt["auc_validation"].idxmax()]
        y_kien.append(
            f"**Random Forest hơn Decision Tree** vì lấy trung bình nhiều cây: rừng 1 cây chỉ đạt AUC validation "
            f"{rf['auc_validation'].iloc[0]:.3f}, {int(rf['so_cay'].iloc[-1])} cây đạt {rf['auc_validation'].iloc[-1]:.3f}. "
            f"Một cây đơn tốt nhất chỉ đạt {dinh['auc_validation']:.3f} (độ sâu {int(dinh['do_sau_toi_da'])}) và quá khớp khi "
            f"sâu hơn (độ sâu {int(dt['do_sau_toi_da'].iloc[-1])}: train {dt['auc_train'].iloc[-1]:.3f}, validation "
            f"{dt['auc_validation'].iloc[-1]:.3f}); mỗi cây trong rừng học trên mẫu bootstrap và tập đặc trưng ngẫu nhiên "
            "khác nhau nên sai số của chúng bù trừ cho nhau.")
    # Mô hình cây so với Logistic Regression: quan hệ phi tuyến
    ro = phi[phi["chenh_lech"] > 0.01]
    if not ro.empty and hon("Decision Tree", "Logistic Regression") and hon("Random Forest", "Logistic Regression"):
        cau = []
        for _, d in ro.iterrows():
            k = khoang[khoang["dac_trung"] == d["dac_trung"]]
            dinh = k.loc[k["ti_le_roi_bo"].idxmax()]
            cau.append(f"{d['dac_trung']} (xếp theo một chiều: AUC {d['auc_mot_chieu']:.3f}; theo khoảng: "
                       f"{d['auc_theo_khoang']:.3f}; tỉ lệ rời bỏ cao nhất {dinh['ti_le_roi_bo']:.1%} ở khoảng "
                       f"{dinh['tu']:g}–{dinh['den']:g})")
        y_kien.append(
            "**Mô hình cây hơn Logistic Regression** vì một số quan hệ lên xuống chứ không đi một chiều: "
            + "; ".join(cau) + ". Logistic Regression chỉ cho mỗi đặc trưng một tác động một chiều (càng lớn càng dễ, hoặc "
            "càng khó rời bỏ), còn cây chia khoảng nên bắt được đỉnh nhọn này. Với các đặc trưng còn lại, hai cách xếp "
            f"gần như bằng nhau (chênh ≤ 0.01), nên khoảng chênh chủ yếu đến từ {', '.join(ro['dac_trung'])}.")
    # Logistic Regression so với KNN
    day, gon = knn.iloc[0], knn.iloc[1]
    cau_knn = (f"**KNN {'kém' if hon('Logistic Regression', 'KNN') else 'so với'} Logistic Regression.** Bớt còn {int(gon['so_chieu'])} đặc trưng tương quan mạnh nhất làm khoảng "
               f"cách phân biệt rõ hơn hẳn (khoảng cách tới láng giềng gần nhất / khoảng cách trung bình: "
               f"{day['ti_so_gan_nhat_tren_trung_binh']:.2f} → {gon['ti_so_gan_nhat_tren_trung_binh']:.2f}) nhưng AUC "
               f"{'tăng' if gon['auc_validation'] > day['auc_validation'] else 'không tăng'} "
               f"({day['auc_validation']:.3f} → {gon['auc_validation']:.3f})")
    if gon["auc_validation"] <= day["auc_validation"] + 0.005:
        cau_knn += ", nên số chiều không phải nguyên nhân chính."
        if (THU_MUC_KET_QUA / "lich_su_knn_theo_k.csv").exists():
            kk = doc_csv("lich_su_knn_theo_k.csv")
            tot = kk.loc[kk["auc_validation"].idxmax()]
            cau_knn += (f" Nguyên nhân chính là tín hiệu yếu so với nhiễu: với k = {int(kk['k'].iloc[0])} AUC chỉ "
                        f"{kk['auc_validation'].iloc[0]:.3f}, phải gộp tới k = {int(tot['k'])} láng giềng mới đạt "
                        f"{tot['auc_validation']:.3f}; KNN chỉ lấy trung bình nhãn của các khách “giống nhau” và không học "
                        "được đặc trưng nào quan trọng hơn, trong khi Logistic Regression học trọng số riêng cho từng đặc trưng.")
    else:
        cau_knn += ": nhiều chiều không liên quan làm khoảng cách mất ý nghĩa."
    y_kien.append(cau_knn)
    # Naive Bayes
    if "Gaussian Naive Bayes" in xs.index and "Gaussian Naive Bayes" in auc.index:
        pca = doc_csv("so_sanh_co_khong_pca.csv").set_index("mo_hinh")
        kem_nhat = auc.idxmin() == "Gaussian Naive Bayes"
        cau_nb = (f"**Gaussian Naive Bayes {'kém nhất' if kem_nhat else 'kém'}** vì giả định của nó không đúng với dữ liệu này: "
                  f"{xs['Gaussian Naive Bayes']:.1%} dự đoán bị đẩy sát 0 hoặc 1 (các mô hình khác tối đa "
                  f"{xs.drop('Gaussian Naive Bayes').max():.1%})")
        if dac_diem:
            cau_nb += (f"; {dac_diem['so_cap_tuong_quan_cao']} cặp cột số tương quan mạnh (|r| ≥ 0.8) nên cùng một thông tin "
                       f"bị đếm nhiều lần khi giả định độc lập; {dac_diem['so_cot_0_1']}/{dac_diem['so_dac_trung']} đặc trưng chỉ "
                       f"nhận 0/1 và {dac_diem['so_cot_so_lech_manh']}/{dac_diem['so_cot_so']} cột số lệch mạnh, không theo "
                       "phân phối chuẩn")
        if "Gaussian Naive Bayes" in pca.index:
            khac_giam = bool((pca.drop(index="Gaussian Naive Bayes")["chenh_lech_auc"] < 0).all())
            cau_nb += (f". Bằng chứng thêm: PCA khử tương quan giữa các đặc trưng làm AUC của Naive Bayes thay đổi "
                       f"{pca.loc['Gaussian Naive Bayes', 'chenh_lech_auc']:+.4f}"
                       + (", trong khi mọi mô hình khác đều giảm" if khac_giam else ""))
        y_kien.append(cau_nb + ".")
    st.markdown("\n".join(f"- {c}" for c in y_kien))
    with st.expander("Bảng số liệu của các kiểm tra"):
        st.markdown("**Xếp khách theo một đặc trưng: một chiều và theo 10 khoảng phân vị**")
        st.dataframe(phi.rename(columns={"dac_trung": "Đặc trưng", "auc_mot_chieu": "AUC một chiều", "chieu": "Chiều",
                                         "auc_theo_khoang": "AUC theo khoảng", "so_khoang": "Số khoảng",
                                         "chenh_lech": "Chênh lệch"}).round(4), hide_index=True)
        st.markdown("**KNN: tất cả đặc trưng và 10 đặc trưng tương quan mạnh nhất**")
        st.dataframe(knn.rename(columns={"cach": "Cách", "so_chieu": "Số chiều", "auc_validation": "AUC validation",
                                         "ti_so_gan_nhat_tren_trung_binh": "Gần nhất / trung bình"}).round(4), hide_index=True)
        st.markdown("**Tỉ lệ dự đoán sát 0 hoặc 1**")
        st.dataframe(doc_csv("giai_thich_xac_suat.csv").rename(columns={
            "mo_hinh": "Mô hình", "ti_le_duoi_1%": "< 1%", "ti_le_tren_99%": "> 99%", "ti_le_cuc_doan": "Tổng"}).round(4),
            hide_index=True)


# ================================ TRANG 3: DỰ BÁO MỘT KHÁCH HÀNG ================================
def o_nhap(cot, thong_tin):
    """Tạo ô nhập phù hợp kiểu dữ liệu của cột (thông tin lấy từ tập huấn luyện trong train.py)."""
    nhan = f"{MO_TA_COT.get(cot, cot)} ({cot})"
    if thong_tin["kieu"] == "lua_chon":
        lua_chon = thong_tin["lua_chon"]
        return st.selectbox(nhan, lua_chon, index=lua_chon.index(thong_tin["mac_dinh"]), key=f"nhap_{cot}")
    if thong_tin["so_nguyen"]:
        return st.number_input(nhan, min_value=int(thong_tin["nho_nhat"]), max_value=int(thong_tin["lon_nhat"]),
                               value=int(round(thong_tin["mac_dinh"])), step=1, key=f"nhap_{cot}")
    return st.number_input(nhan, min_value=float(thong_tin["nho_nhat"]), max_value=float(thong_tin["lon_nhat"]),
                           value=float(thong_tin["mac_dinh"]), step=1.0, format="%.2f", key=f"nhap_{cot}")


def tab_mot_khach():
    goi = nap_mo_hinh()
    st.markdown(f"Nhập **{len(goi['cot_quan_trong'])} đặc trưng quan trọng nhất** (theo độ quan trọng hoán vị của "
                f"{goi['ten_mo_hinh']}). Các cột còn lại tự điền giá trị trung vị (cột số) hoặc giá trị phổ biến nhất "
                "(cột chữ) của tập huấn luyện.")
    with st.form("form_mot_khach"):
        cot_form = st.columns(2)
        gia_tri_nhap = {}
        for i, cot in enumerate(goi["cot_quan_trong"]):
            with cot_form[i % 2]:
                gia_tri_nhap[cot] = o_nhap(cot, goi["thong_tin_cot"][cot])
        if st.form_submit_button("Dự báo", type="primary", key="nut_du_bao"):
            dong = pd.DataFrame([{**goi["gia_tri_mac_dinh"], **gia_tri_nhap}])[COT_DAU_VAO]
            st.session_state["mot_khach"] = dong
    if "mot_khach" in st.session_state:
        hien_ket_qua_mot_khach(st.session_state["mot_khach"], goi)
        qua_trinh_du_bao(st.session_state["mot_khach"], goi)


def hien_ket_qua_mot_khach(dong, goi):
    xac_suat = float(goi["pipeline"].predict_proba(dong)[:, 1][0])
    muc = str(xep_muc_nguy_co([xac_suat], goi["nguong"], goi["nguong_top_10"])[0])
    trai, phai = st.columns([1, 2])
    trai.metric("Xác suất rời bỏ", f"{xac_suat:.1%}")
    with phai:
        st.progress(xac_suat, text=f"Mốc: {MUC_NGUY_CO[0]} < {goi['nguong']:.1%} ≤ {MUC_NGUY_CO[1]} < "
                                   f"{goi['nguong_top_10']:.1%} ≤ {MUC_NGUY_CO[2]}")
    # Cách đọc con số: tỉ lệ rời bỏ THỰC TẾ của khách cùng mức nguy cơ trên tập kiểm tra (results/ của train.py)
    muc_test = doc_csv("muc_nguy_co_tap_test.csv").set_index("muc_nguy_co")
    st.info(f"Trên tập kiểm tra, khách ở mức **{muc}** có tỉ lệ rời bỏ thực tế "
            f"**{muc_test.loc[muc, 'ti_le_roi_bo_thuc_te']:.1%}** ({int(muc_test.loc[muc, 'so_khach']):,} khách). "
            "Con số % ở trên là điểm nguy cơ do mô hình tính, nên đọc kèm tỉ lệ rời bỏ thực tế của mức nguy cơ này.")
    if muc == MUC_NGUY_CO[0]:
        st.success(f"Mức nguy cơ: **{muc}**. Duy trì chăm sóc định kỳ, chưa cần ưu đãi giữ chân riêng.")
        return
    if muc == MUC_NGUY_CO[1]:
        st.warning(f"Mức nguy cơ: **{muc}**. Theo dõi thêm và áp dụng gợi ý bên dưới khi có dấu hiệu bất thường.")
    else:
        st.error(f"Mức nguy cơ: **{muc}**. Điểm đạt mốc ưu tiên xác định trên tập huấn luyện. "
                 "Nên liên hệ chăm sóc sớm.")

    # Xếp khách vào cụm K-means và so sánh với trung bình nhóm nguy cơ
    km = nap_kmeans()
    x_cum = lam_sach(dong)[km["cot"]]
    cum = int(km["pipeline"].predict(x_cum)[0])
    do_lech = pd.Series(km["pipeline"][:-1].transform(x_cum)[0], index=km["cot"])
    st.markdown(f"**Thuộc cụm {cum}** của nhóm nguy cơ: {mo_ta_cum(km['tam_cum_z'].loc[cum])} "
                f"(tỉ lệ rời bỏ thực tế của cụm trong tập huấn luyện: {km['ho_so_cum'].loc[cum, 'ti_le_roi_bo_thuc_te']:.1%}).")
    goi_y = goi_y_tu_do_lech(do_lech) or goi_y_tu_do_lech(km["tam_cum_z"].loc[cum])
    st.markdown("**Gợi ý giữ chân** (tham khảo, dựa trên đặc điểm nổi bật của khách hàng và của cụm):")
    if goi_y:
        st.markdown("\n".join(f"- {goi} *(vì {dac_diem})*" for dac_diem, goi in goi_y))
    else:
        st.markdown("- Không có đặc điểm nào lệch rõ so với nhóm nguy cơ: liên hệ khảo sát mức hài lòng và nhu cầu.")
    so_sanh = pd.DataFrame({"Đặc trưng": [TEN_NGAN[c] for c in km["cot"]],
                            "Khách hàng này": km["pipeline"][:2].transform(x_cum)[0],
                            "Trung bình nhóm nguy cơ": trung_binh_nhom_nguy_co(km).to_numpy(),
                            "Độ lệch (độ lệch chuẩn)": do_lech.to_numpy()}).round(2)
    with st.expander("So sánh khách hàng với trung bình nhóm nguy cơ (10 đặc trưng dùng để phân cụm)"):
        st.dataframe(so_sanh, hide_index=True)
    with st.expander("Toàn bộ giá trị đầu vào đã dùng để dự báo"):
        st.dataframe(dong.T.rename(columns={0: "Giá trị"}).astype(str))


# ---------------------------- Quá trình dự báo: từng bước từ dữ liệu thô tới kết quả ----------------------------
SO_BUOC_DU_BAO = 6
QUY_TAC_LAM_SACH = {
    **{c: "Yes/No → 1/0" for c in COT_YES_NO},
    "Homeownership": "Known/Unknown → 1/0",
    "HandsetPrice": "chữ 'Unknown' → thiếu (NaN)",
    "HandsetPriceUnknown": "cột mới: 1 nếu giá máy là 'Unknown'",
    "CreditRating": "lấy chữ số đầu (1 = cao nhất ... 7 = thấp nhất)",
    "ServiceRegion": "cột mới: 3 ký tự đầu của ServiceArea",
    "UsageMissing": "cột mới: 1 nếu thiếu số liệu sử dụng",
    "PercChangeMissing": "cột mới: 1 nếu thiếu % thay đổi",
    "AgeHH1": "tuổi = 0 → thiếu (NaN)",
    "CurrentEquipmentDays": "số ngày âm → 0",
    "IncomeGroup": "số → nhóm phân loại (0 = thiếu thông tin)",
}


def so_dep(v):
    """Hiển thị gọn một giá trị: số nguyên không kèm phần thập phân, NaN ghi là 'thiếu'."""
    if isinstance(v, str):
        return v
    if v is None or pd.isna(v):
        return "thiếu (NaN)"
    v = float(v)
    return f"{v:,.0f}" if v.is_integer() else f"{v:,.2f}"


def giong_nhau(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return bool((pd.isna(a) and pd.isna(b)) or a == b)


def bang_lam_sach(dong, sach):
    """Các cột bị đổi hoặc được tạo mới khi làm sạch (hàm lam_sach trong common.py)."""
    hang = []
    for c in sach.columns:
        moi = sach[c].iloc[0]
        tho = dong["ServiceArea"].iloc[0] if c == "ServiceRegion" else (dong[c].iloc[0] if c in dong else None)
        if c not in dong or not giong_nhau(tho, moi):
            hang.append({"Cột": c, "Giá trị thô": "—" if tho is None else so_dep(tho), "Sau làm sạch": so_dep(moi),
                         "Quy tắc": QUY_TAC_LAM_SACH.get(c, "ép về kiểu số")})
    return pd.DataFrame(hang)


def bang_tien_xu_ly(sach, A, goi):
    """10 cột quan trọng đi qua từng bước tiền xử lý, dùng đúng các con số Pipeline đã học từ tập huấn luyện."""
    ct = goi["pipeline"].named_steps["tien_xu_ly"]
    so = ct.named_transformers_["so"]
    trung_vi = dict(zip(COT_SO, so.named_steps["dien_thieu"].statistics_))
    cat = so.named_steps["cat_ngoai_lai"]
    duoi, tren = dict(zip(COT_SO, cat.nguong_duoi_)), dict(zip(COT_SO, cat.nguong_tren_))
    pho_bien = dict(zip(COT_NHI_PHAN, ct.named_transformers_["nhi_phan"].statistics_))
    chuan_hoa, ten = tham_so_chuan_hoa(ct), list(ct.get_feature_names_out())
    hang = []
    for c in goi["cot_quan_trong"]:
        x = sach[c].iloc[0]
        if c in chuan_hoa:                                       # cột số: điền thiếu -> cắt ngoại lai -> chuẩn hóa
            x_dien = trung_vi[c] if pd.isna(x) else float(x)
            x_cat = min(max(x_dien, duoi[c]), tren[c])
            trung_binh, do_lech = chuan_hoa[c]
            tru_tb = f"− {trung_binh:,.2f}" if trung_binh >= 0 else f"+ {-trung_binh:,.2f}"   # tránh "− -11.22"
            hang.append({"Cột": c, "Sau làm sạch": so_dep(x),
                         "Điền thiếu (trung vị)": so_dep(x_dien) + (" (đã điền)" if pd.isna(x) else ""),
                         "Cắt ngoại lai về [p1; p99]": f"{so_dep(x_cat)}{' (đã cắt)' if x_cat != x_dien else ''} "
                                                       f"trong [{so_dep(duoi[c])}; {so_dep(tren[c])}]",
                         "Chuẩn hóa z = (x − TB) / ĐLC": f"({so_dep(x_cat)} {tru_tb}) / {do_lech:,.2f} "
                                                         f"= {A[0, ten.index(c)]:+.3f}"})
        elif c in COT_NHI_PHAN:                                  # cột 0/1: chỉ điền thiếu
            hang.append({"Cột": c, "Sau làm sạch": so_dep(x),
                         "Điền thiếu (trung vị)": f"{so_dep(pho_bien[c])} (giá trị phổ biến nhất)" if pd.isna(x) else so_dep(x),
                         "Cắt ngoại lai về [p1; p99]": "không áp dụng (cột 0/1)",
                         "Chuẩn hóa z = (x − TB) / ĐLC": f"giữ nguyên 0/1 = {A[0, ten.index(c)]:.0f}"})
        else:                                                    # cột phân loại: one-hot
            cot_oh = [t for t in ten if t.startswith(c + "_")]
            bat = [t for t in cot_oh if A[0, ten.index(t)] == 1]
            hang.append({"Cột": c, "Sau làm sạch": so_dep(x), "Điền thiếu (trung vị)": "giá trị phổ biến nhất nếu thiếu",
                         "Cắt ngoại lai về [p1; p99]": "không áp dụng",
                         "Chuẩn hóa z = (x − TB) / ĐLC": f"one-hot: {bat[0] if bat else '(không có)'} = 1, "
                                                         f"{len(cot_oh) - 1} cột {c}_* khác = 0"})
    so_cot = {k: v.stop - v.start for k, v in ct.output_indices_.items()}
    return pd.DataFrame(hang), so_cot


def gia_tri_cua_khach(ten, z, chuan_hoa, sach):
    """Giá trị của khách tại đặc trưng mà nút cây hỏi, đổi về đơn vị gốc (sau điền thiếu và cắt ngoại lai)."""
    if ten in chuan_hoa:
        trung_binh, do_lech = chuan_hoa[ten]
        return so_dep(round(float(z) * do_lech + trung_binh, 2))
    for cot in COT_PHAN_LOAI:
        if ten.startswith(cot + "_"):
            v = sach[cot].iloc[0]
            return f"{cot} = {v}" if not pd.isna(v) else f"{cot} thiếu (điền giá trị phổ biến nhất)"
    return so_dep(z)


def duong_di_trong_cay(cay, A, ten, chuan_hoa, sach):
    """Lần theo các nút mà khách đi qua trong một cây: ở mỗi nút so giá trị của khách với ngưỡng chia."""
    t, x = cay.tree_, A.astype(np.float32)[0]      # cây trong rừng so sánh trên số float32
    nut, hang = 0, []
    while t.children_left[nut] != -1:              # -1 = nút lá
        f = t.feature[nut]
        dung = x[f] <= t.threshold[nut]
        hang.append({"Tầng": len(hang) + 1, "Câu hỏi tại nút": mo_ta_dieu_kien(ten[f], t.threshold[nut], chuan_hoa),
                     "Giá trị của khách": gia_tri_cua_khach(ten[f], x[f], chuan_hoa, sach),
                     "Trả lời": "Đúng → nhánh trái" if dung else "Sai → nhánh phải"})
        nut = t.children_left[nut] if dung else t.children_right[nut]
    return pd.DataFrame(hang), nut


def ve_bo_phieu_cay(diem, so_cay, p, o_tb, o_pb, y_max):
    """Trái: điểm trung bình cộng dồn của các cây đã cho điểm; phải: phân bố điểm của từng cây."""
    phan = diem[:so_cay]
    tb = pd.DataFrame({"so_cay": np.arange(1, so_cay + 1), "diem": np.cumsum(phan) / np.arange(1, so_cay + 1)})
    o_tb.altair_chart(bieu_do_duong(
        dang_dai(tb, "so_cay", {"diem": "Điểm trung bình"}), "so_cay", "Số cây đã cho điểm", "Trung bình cộng dồn",
        {"Điểm trung bình": mau("chinh")}, mien_x=(1, len(diem)), mien_y=(0, 1),
        ngang=[(p, f"kết quả của rừng = {p:.3f}")], nhan_ngang_ben_phai=True), width="stretch")
    canh = np.linspace(0, 1, 21)
    pb = pd.DataFrame({"tu": canh[:-1], "den": canh[1:], "so_cay": np.histogram(phan, bins=canh)[0]})
    pb["tu_ve"], pb["den_ve"] = pb["tu"] + 0.002, pb["den"] - 0.002       # khe hở nhỏ giữa các cột
    pb = pb[pb["so_cay"] > 0]                                              # khoảng không có cây nào: không vẽ
    truc_x = alt.X("tu_ve:Q", title="Điểm rời bỏ mà một cây cho khách", scale=alt.Scale(domain=[0, 1], nice=False))
    cot = alt.Chart(pb).mark_bar(color=mau("chinh"), cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=truc_x, x2="den_ve:Q", y=alt.Y("so_cay:Q", title="Số cây", scale=alt.Scale(domain=[0, y_max])),
        tooltip=[alt.Tooltip("tu:Q", title="Từ", format=".2f"), alt.Tooltip("den:Q", title="Đến", format=".2f"),
                 alt.Tooltip("so_cay:Q", title="Số cây")])
    moc = alt.Chart(pd.DataFrame({"tu_ve": [phan.mean()], "nhan": [f"trung bình {so_cay} cây = {phan.mean():.3f}"]}))
    vach = moc.mark_rule(color=mau("chu"), strokeDash=[5, 4], strokeWidth=1.5).encode(x=truc_x)
    chu = moc.mark_text(align="left", baseline="top", dx=4, dy=2, fontSize=11, color=mau("chu_phu")).encode(
        x=truc_x, y=alt.value(0), text="nhan:N")
    o_pb.altair_chart(alt.layer(cot, vach, chu).properties(height=280), width="stretch")


def bieu_do_nguong(p, nguong, nguong_top_10):
    """Trục xác suất 0-1 chia 3 vùng mức nguy cơ (đậm dần), hai mốc và vị trí của khách."""
    cao = 140

    def truc(truong):
        return alt.X(f"{truong}:Q", scale=alt.Scale(domain=[0, 1], nice=False), title="Xác suất rời bỏ (điểm của mô hình)")
    vung = pd.DataFrame({"tu": [0, nguong, nguong_top_10], "den": [nguong, nguong_top_10, 1.0], "muc": MUC_NGUY_CO,
                         "dam": [0.05, 0.13, 0.24]})
    vung["giua"] = (vung["tu"] + vung["den"]) / 2
    moc = pd.DataFrame({"x": [nguong, nguong_top_10],
                        "nhan": [f"ngưỡng F1 = {nguong:.3f}", f"mốc top 10% = {nguong_top_10:.3f}"]})
    khach = pd.DataFrame({"x": [p], "nhan": [f"Khách này: {p:.3f}"]})
    return alt.layer(
        alt.Chart(vung).mark_rect(color=mau("chu_phu")).encode(truc("tu"), x2="den:Q",
                                                                opacity=alt.Opacity("dam:Q", scale=None, legend=None),
                                                                tooltip=[alt.Tooltip("muc:N", title="Mức")]),
        alt.Chart(vung).mark_text(baseline="top", dy=6, fontSize=11, color=mau("chu")).encode(
            truc("giua"), y=alt.value(0), text="muc:N"),
        alt.Chart(moc).mark_rule(color=mau("xam"), strokeDash=[5, 4], strokeWidth=1.5).encode(truc("x")),
        alt.Chart(moc).mark_text(align="left", baseline="bottom", dx=4, dy=-4, fontSize=11, color=mau("chu_phu")).encode(
            truc("x"), y=alt.value(cao), text="nhan:N"),
        alt.Chart(khach).mark_point(filled=True, size=320, opacity=1, color=mau("roi_bo"), stroke=mau("nen"),
                                    strokeWidth=2).encode(truc("x"), y=alt.value(cao / 2)),
        alt.Chart(khach).mark_text(dy=-20, fontSize=12, fontWeight="bold", color=mau("chu")).encode(
            truc("x"), y=alt.value(cao / 2), text="nhan:N"),
    ).properties(height=cao)


def bieu_do_khoang_cach_cum(khoang_cach, cum, km):
    ten = [f"Cụm {c}: {mo_ta_cum(km['tam_cum_z'].loc[c])}" + (" (gần nhất)" if c == cum else "")
           for c in range(len(khoang_cach))]
    bang = pd.DataFrame({"Cụm": ten, "Khoảng cách": khoang_cach, "loai": ["gần nhất" if c == cum else "khác"
                                                                        for c in range(len(khoang_cach))]})
    cot = alt.Chart(bang).mark_bar(cornerRadiusEnd=4, height=22).encode(
        y=alt.Y("Cụm:N", sort=None, title=None, axis=alt.Axis(labelLimit=420)),
        x=alt.X("Khoảng cách:Q", title="Khoảng cách tới tâm cụm (đơn vị độ lệch chuẩn)"),
        color=alt.Color("loai:N", scale=alt.Scale(domain=["gần nhất", "khác"], range=[mau("chinh"), mau("xam")]),
                        legend=None),
        tooltip=["Cụm:N", alt.Tooltip("Khoảng cách:Q", format=".2f")])
    chu = cot.mark_text(align="left", dx=4, color=mau("chu_phu")).encode(
        text=alt.Text("Khoảng cách:Q", format=".2f"), color=alt.value(mau("chu_phu")))
    return alt.layer(cot, chu).properties(height=40 * len(bang) + 30)


def hien_qua_trinh_du_bao(dong, goi, cho):
    """6 bước từ dòng dữ liệu thô tới kết quả. cho=True: hiện lần lượt có thời gian dừng (khi vừa bấm nút);
    cho=False: hiện ngay toàn bộ (các lần chạy lại sau đó)."""
    nghi = time.sleep if cho else (lambda _giay: None)
    pipe, mo_hinh = goi["pipeline"], goi["pipeline"].named_steps["mo_hinh"]
    sach = pipe.named_steps["lam_sach"].transform(dong)          # bước làm sạch của Pipeline
    A = pipe[:-1].transform(dong)                                 # làm sạch + tiền xử lý -> 107 đặc trưng
    p = float(pipe.predict_proba(dong)[:, 1][0])
    muc = str(xep_muc_nguy_co([p], goi["nguong"], goi["nguong_top_10"])[0])
    tien_trinh = st.progress(0.0)

    def buoc(i, tieu_de):
        tien_trinh.progress(i / SO_BUOC_DU_BAO, text=f"Bước {i}/{SO_BUOC_DU_BAO}: {tieu_de}")
        st.markdown(f"##### Bước {i}. {tieu_de}")

    with st.container(border=True):
        buoc(1, "Ghép đủ dữ liệu đầu vào")
        k = len(goi["cot_quan_trong"])
        st.dataframe(pd.DataFrame({"Cột": goi["cot_quan_trong"],
                                   "Mô tả": [MO_TA_COT.get(c, c) for c in goi["cot_quan_trong"]],
                                   "Giá trị nhập": [so_dep(dong[c].iloc[0]) for c in goi["cot_quan_trong"]]}),
                     hide_index=True)
        st.caption(f"Mô hình cần đủ {len(COT_DAU_VAO)} cột như một dòng của tệp gốc: {k} cột lấy từ form, "
                   f"{len(COT_DAU_VAO) - k} cột còn lại điền trung vị (cột số) hoặc giá trị phổ biến nhất (cột chữ) "
                   "của tập huấn luyện.")
    nghi(0.6)
    with st.container(border=True):
        buoc(2, "Làm sạch theo quy tắc (hàm lam_sach trong common.py)")
        st.dataframe(bang_lam_sach(dong, sach), hide_index=True)
        st.caption("Các quy tắc áp dụng riêng trên từng dòng, không dùng thống kê của khách khác, nên khách mới được "
                   "làm sạch y hệt dữ liệu lúc huấn luyện. Bảng chỉ liệt kê các cột bị đổi hoặc được tạo mới; "
                   "ServiceArea không đưa thẳng vào mô hình mà được rút gọn thành ServiceRegion.")
    nghi(0.6)
    with st.container(border=True):
        buoc(3, "Tiền xử lý bằng các con số đã học từ tập huấn luyện")
        bang, so_cot = bang_tien_xu_ly(sach, A, goi)
        st.dataframe(bang, hide_index=True)
        st.caption(f"Trung vị, phân vị 1%/99%, trung bình (TB) và độ lệch chuẩn (ĐLC) đều được học từ tập huấn luyện và "
                   "lưu trong Pipeline; khách mới chỉ được áp dụng các con số này, không học lại (chống rò rỉ dữ liệu). "
                   f"Bảng hiện {k} cột quan trọng; sau bước này khách được mô tả bằng {A.shape[1]} đặc trưng: "
                   f"{so_cot.get('so', 0)} cột số, {so_cot.get('nhi_phan', 0)} cột 0/1 và "
                   f"{so_cot.get('phan_loai', 0)} cột one-hot.")
    nghi(0.6)

    with st.container(border=True):
        if not hasattr(mo_hinh, "estimators_"):       # phòng khi mô hình cuối không phải Random Forest
            buoc(4, f"{goi['ten_mo_hinh']} tính xác suất")
            st.info(f"{goi['ten_mo_hinh']} cho xác suất rời bỏ {p:.3f}.")
        else:
            so_cay = len(mo_hinh.estimators_)
            buoc(4, f"Random Forest: {so_cay} cây lần lượt cho điểm rồi lấy trung bình")
            lop_1 = list(mo_hinh.classes_).index(1)
            A32 = A.astype(np.float32)
            diem = np.array([cay.predict_proba(A32)[0, lop_1] for cay in mo_hinh.estimators_])
            trai, phai = st.columns(2)
            with trai:
                st.markdown("**Điểm trung bình cộng dồn**")
                o_tb = st.empty()
            with phai:
                st.markdown("**Phân bố điểm của từng cây**")
                o_pb = st.empty()
            y_max = int(np.histogram(diem, bins=np.linspace(0, 1, 21))[0].max()) + 2
            for n in (range(4, so_cay, 4) if cho else []):        # cập nhật sau mỗi 4 cây
                ve_bo_phieu_cay(diem, n, p, o_tb, o_pb, y_max)
                tien_trinh.progress(3 / SO_BUOC_DU_BAO + n / so_cay / SO_BUOC_DU_BAO,
                                    text=f"Bước 4/{SO_BUOC_DU_BAO}: {n}/{so_cay} cây đã cho điểm, "
                                         f"trung bình {diem[:n].mean():.3f}")
                nghi(0.03)
            ve_bo_phieu_cay(diem, so_cay, p, o_tb, o_pb, y_max)
            st.caption(f"Mỗi cây cho một điểm = tỉ lệ rời bỏ (có trọng số lớp) của nhóm khách ở lá mà khách này rơi vào. "
                       f"Các cây cho điểm rất khác nhau (từ {diem.min():.3f} đến {diem.max():.3f}) vì mỗi cây học trên một "
                       "mẫu bootstrap khác nhau và mỗi lần chia chỉ xét ngẫu nhiên một phần đặc trưng "
                       f"(max_features = {mo_hinh.max_features}). Trung bình {so_cay} cây = {diem.mean():.3f}, đúng bằng "
                       f"xác suất của mô hình ({p:.3f}); đường trung bình dao động khi còn ít cây rồi ổn định dần.")

            st.markdown("**Đường đi của khách trong một cây**")
            i_cay = int(st.number_input("Xem cây số", min_value=1, max_value=so_cay, value=1, key="qtdb_cay")) - 1
            ten = list(pipe.named_steps["tien_xu_ly"].get_feature_names_out())
            chuan_hoa = tham_so_chuan_hoa(pipe.named_steps["tien_xu_ly"])
            duong, la = duong_di_trong_cay(mo_hinh.estimators_[i_cay], A, ten, chuan_hoa, sach)
            o_duong = st.empty()
            for n in (range(1, len(duong)) if cho else []):          # hiện dần từng tầng
                o_duong.dataframe(duong.iloc[:n], hide_index=True)
                nghi(min(0.15, 3 / len(duong)))
            o_duong.dataframe(duong, hide_index=True)
            t = mo_hinh.estimators_[i_cay].tree_
            st.markdown(f"Sau {len(duong)} câu hỏi, khách rơi vào một lá có {int(t.n_node_samples[la]):,} khách trong mẫu "
                        f"bootstrap của cây này; tỉ lệ rời bỏ có trọng số ở lá là **{t.value[la, 0, lop_1]:.3f}**, "
                        f"đó là điểm cây số {i_cay + 1} cho khách.")
            st.caption("Điều kiện chia và giá trị của khách được đổi về đơn vị gốc (sau điền thiếu và cắt ngoại lai) "
                       "cho dễ đọc; cây thật so sánh trên giá trị đã chuẩn hóa nên kết quả Đúng/Sai không đổi.")
    nghi(0.6)

    with st.container(border=True):
        buoc(5, "So với hai mốc để xếp mức nguy cơ")
        st.altair_chart(bieu_do_nguong(p, goi["nguong"], goi["nguong_top_10"]), width="stretch")
        st.markdown(f"Xác suất {p:.3f} → mức **{muc}**.")
        st.caption("Ngưỡng làm F1 lớn nhất và mốc top 10% đều được chọn trên dự đoán out-of-fold của tập huấn luyện "
                   "(train.py), không dùng tập kiểm tra.")
    nghi(0.6)

    with st.container(border=True):
        buoc(6, "K-means: xếp khách vào cụm gần nhất")
        if muc == MUC_NGUY_CO[0]:
            st.markdown(f"Khách ở mức **{MUC_NGUY_CO[0]}** nên không xếp cụm: K-means chỉ phân nhóm khách từ mức "
                        f"**{MUC_NGUY_CO[1]}** trở lên để đưa gợi ý giữ chân.")
        else:
            km = nap_kmeans()
            z = km["pipeline"][:-1].transform(lam_sach(dong)[km["cot"]])[0]
            tam = km["pipeline"].named_steps["kmeans"].cluster_centers_
            khoang_cach = np.sqrt(((tam - z) ** 2).sum(axis=1))
            cum = int(khoang_cach.argmin())
            st.altair_chart(bieu_do_khoang_cach_cum(khoang_cach, cum, km), width="stretch")
            st.caption(f"{len(km['cot'])} đặc trưng phân cụm của khách được điền thiếu, cắt ngoại lai, chuẩn hóa (bằng "
                       "thông số học từ nhóm nguy cơ của tập huấn luyện), rồi đo khoảng cách Euclid tới tâm từng cụm. "
                       f"Khách thuộc cụm gần nhất (cụm {cum}); gợi ý giữ chân ở phần kết quả phía trên dựa trên cụm này "
                       "và các đặc trưng lệch nhiều nhất của khách.")
    tien_trinh.progress(1.0, text=f"Hoàn tất: xác suất {p:.3f} → {muc}")


@st.fragment
def qua_trinh_du_bao(dong, goi):
    st.divider()
    st.subheader("Quá trình dự báo: mô hình tính ra kết quả trên như thế nào?")
    khoa = dong.to_json()
    bam = st.button("▶ Xem quá trình dự báo", key="nut_qua_trinh_du_bao", type="primary")
    if bam:
        st.session_state["qtdb_khach"] = khoa
    if st.session_state.get("qtdb_khach") != khoa:
        st.caption("Bấm nút để xem lần lượt 6 bước: ghép dữ liệu, làm sạch, tiền xử lý, mô hình cho điểm, so với "
                   "ngưỡng, xếp cụm K-means (khoảng 10 giây).")
        return
    hien_qua_trinh_du_bao(dong, goi, cho=bam)


# ================================ TRANG 4: DỰ BÁO HÀNG LOẠT ================================
@st.cache_data(show_spinner="Đang dự báo...", max_entries=4)
def du_bao_csv(noi_dung):
    """Trả về dự báo, danh sách cột còn thiếu và định dạng CSV đã nhận dạng."""
    df, dinh_dang = doc_csv_tai_len(noi_dung)
    thieu = [c for c in COT_DAU_VAO if c not in df.columns]
    if thieu:
        return None, thieu, dinh_dang
    return du_bao_hang_loat(df, nap_mo_hinh(), nap_kmeans()), [], dinh_dang


def chia_khoang(cot, moc, nhan):
    khoang = pd.cut(pd.to_numeric(cot, errors="coerce"), bins=moc, labels=nhan, include_lowest=True)
    return khoang.cat.add_categories(["Không rõ"]).fillna("Không rõ")


TIEU_CHI_THONG_KE = {
    "Mức nguy cơ": lambda kq: pd.Categorical(kq["muc_nguy_co"], categories=MUC_NGUY_CO, ordered=True),
    "Cụm K-means (khách từ mức Cần theo dõi trở lên)": lambda kq: kq["cum_kmeans"],
    "CreditRating (xếp hạng tín dụng)": lambda kq: kq["CreditRating"].astype(str),
    "MonthsInService (thâm niên, chia khoảng)": lambda kq: chia_khoang(kq["MonthsInService"], *KHOANG_THAM_NIEN),
    "CurrentEquipmentDays (thời gian dùng máy, chia khoảng)":
        lambda kq: chia_khoang(kq["CurrentEquipmentDays"], *KHOANG_THOI_GIAN_MAY),
}


def thong_ke_theo_nhom(kq, nhom, nguong, y_thuc_te):
    g = kq.groupby(nhom, observed=True)
    bang = pd.DataFrame({
        "Số khách": g.size(),
        "Tỉ lệ khách (%)": g.size() / len(kq) * 100,
        "Xác suất rời bỏ TB (%)": g["xac_suat_roi_bo"].mean() * 100,
        "Tỉ lệ dự báo rời bỏ (%)": g["xac_suat_roi_bo"].apply(lambda s: (s >= nguong).mean()) * 100,
        f"Tỉ lệ '{MUC_NGUY_CO[2]}' (%)": g["muc_nguy_co"].apply(lambda s: (s == MUC_NGUY_CO[2]).mean()) * 100,
    })
    if y_thuc_te is not None:
        bang["Tỉ lệ rời bỏ thực tế (%)"] = y_thuc_te.groupby(nhom, observed=True).mean() * 100
    bang.index = bang.index.astype(str)
    bang.index.name = "Nhóm"
    return bang.round(1)


def ve_bieu_do_nhom(bang):
    chi_so = [c for c in ["Tỉ lệ dự báo rời bỏ (%)", "Tỉ lệ rời bỏ thực tế (%)"] if c in bang.columns]
    du_lieu = bang[chi_so].reset_index().melt(id_vars="Nhóm", var_name="Chỉ số", value_name="Giá trị (%)")
    bieu_do = alt.Chart(du_lieu).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Nhóm:N", sort=list(bang.index), title=None, axis=alt.Axis(labelAngle=0, labelLimit=220)),
        xOffset=alt.XOffset("Chỉ số:N", sort=chi_so),
        y=alt.Y("Giá trị (%):Q", title="Tỉ lệ (%)"),
        color=alt.Color("Chỉ số:N", sort=chi_so, legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=chi_so, range=[MAU_DU_BAO, MAU_THUC_TE][:len(chi_so)])),
        tooltip=["Nhóm:N", "Chỉ số:N", alt.Tooltip("Giá trị (%):Q", format=".1f")],
    ).properties(height=320)
    st.altair_chart(bieu_do, width="stretch")


def tab_hang_loat():
    goi = nap_mo_hinh()
    st.markdown("Tải lên tệp CSV cùng định dạng với `data/cell2cellholdout.csv` (có đủ các cột gốc; cột `CustomerID` "
                "và `Churn` không bắt buộc), hoặc dùng tệp mẫu.")
    tep = st.file_uploader("Chọn tệp CSV", type=["csv"], key="tep_tai_len")
    st.button("Dùng tệp mẫu: data/cell2cellholdout.csv (20,000 khách, không có nhãn)", key="nut_tep_mau",
              on_click=lambda: st.session_state.update(dung_tep_mau=True))
    if tep is not None:
        noi_dung, ten_nguon = tep.getvalue(), tep.name
    elif st.session_state.get("dung_tep_mau"):
        try:
            noi_dung, ten_nguon = TEP_HOLDOUT.read_bytes(), TEP_HOLDOUT.name
        except OSError:
            st.error("Không đọc được tệp mẫu data/cell2cellholdout.csv. Bạn có thể tải một tệp CSV lên.")
            return
    else:
        st.info("Chưa có dữ liệu: hãy tải tệp lên hoặc bấm nút dùng tệp mẫu.")
        return

    try:
        kq, thieu, dinh_dang = du_bao_csv(noi_dung)
    except (pd.errors.ParserError, csv.Error, UnicodeError):
        st.error(f"Không đọc được tệp {ten_nguon}. Hãy lưu lại dưới dạng CSV và kiểm tra dấu ngăn cột.")
        return
    except ValueError as loi:
        st.error(f"Không thể dự báo từ tệp {ten_nguon}. {loi}")
        return
    if thieu:
        st.error(f"Tệp {ten_nguon} (đọc theo {dinh_dang}) thiếu {len(thieu)} cột cần thiết: {', '.join(thieu)}")
        return
    st.success(f"Đã dự báo {len(kq):,} khách hàng từ tệp {ten_nguon} (đọc theo {dinh_dang}).")
    co_nhan = "Churn" in kq.columns and kq["Churn"].isin(["Yes", "No"]).any()
    y_thuc_te = kq["Churn"].map({"Yes": 1, "No": 0}) if co_nhan else None
    if co_nhan:
        st.caption("Tệp có cột Churn: bảng có thêm tỉ lệ rời bỏ thực tế. Nếu tệp gồm khách hàng đã dùng để huấn luyện "
                   "(vd cell2celltrain.csv), xác suất dự báo cho họ sẽ lạc quan hơn so với khách hàng mới.")
    else:
        st.warning("Tệp không có nhãn Churn (vd tệp holdout): mọi số liệu dưới đây là tỉ lệ DỰ BÁO nguy cơ của mô hình, "
                   "KHÔNG phải tỉ lệ rời bỏ thực tế.")

    cot = st.columns(3)
    for i, muc in enumerate(MUC_NGUY_CO):
        so = int((kq["muc_nguy_co"] == muc).sum())
        cot[i].metric(muc, f"{so:,} khách", f"{so / len(kq):.1%}", delta_color="off", delta_arrow="off")

    tieu_chi = st.selectbox("Thống kê theo nhóm khách hàng", list(TIEU_CHI_THONG_KE), key="tieu_chi")
    bang = thong_ke_theo_nhom(kq, TIEU_CHI_THONG_KE[tieu_chi](kq), goi["nguong"], y_thuc_te)
    st.dataframe(bang)
    ve_bieu_do_nhom(bang)

    st.markdown("**20 khách hàng có xác suất rời bỏ cao nhất**")
    cot_hien = [c for c in ["CustomerID", "xac_suat_roi_bo", "muc_nguy_co", "cum_kmeans", "CurrentEquipmentDays",
                            "MonthsInService", "MonthlyMinutes", "PercChangeMinutes", "MonthlyRevenue"] if c in kq.columns]
    st.dataframe(kq.nlargest(20, "xac_suat_roi_bo")[cot_hien].round(3), hide_index=True)
    st.download_button("Tải toàn bộ kết quả dự báo (CSV)", data=kq.to_csv(index=False).encode("utf-8-sig"),
                       file_name="ket_qua_du_bao_churn.csv", mime="text/csv", key="nut_tai_ket_qua")


# ================================ TRANG 5: PHÂN NHÓM KHÁCH HÀNG ================================
def tab_phan_cum():
    goi, km = nap_mo_hinh(), nap_kmeans()
    ho_so, tam_z = km["ho_so_cum"], km["tam_cum_z"]
    st.markdown(f"K-means phân nhóm **{int(ho_so['so_khach'].sum()):,} khách nguy cơ** của tập huấn luyện (xác suất "
                f"rời bỏ out-of-fold ≥ {goi['nguong']:.3f}) theo {len(km['cot'])} đặc trưng dễ diễn giải. Số cụm "
                f"k = {km['k']} được chọn bằng phương pháp Elbow.")
    trai, phai = st.columns([1, 1.5])
    with trai:
        hien_hinh("13_kmeans_elbow.png")
    with phai:
        hien_hinh("14_kmeans_ho_so_cum.png")

    st.subheader("Đặc điểm trung bình và gợi ý giữ chân của từng cụm")
    cot = st.columns(len(ho_so))
    for o, (c, dong) in zip(cot, ho_so.iterrows()):
        with o.container(border=True):
            st.markdown(f"**Cụm {c}**: {mo_ta_cum(tam_z.loc[c])}")
            st.metric("Tỉ lệ trong nhóm nguy cơ", f"{dong['ti_le_%']:.1f}%")
            st.metric("Tỉ lệ rời bỏ thực tế", f"{dong['ti_le_roi_bo_thuc_te']:.1%}")
            goi_y = goi_y_tu_do_lech(tam_z.loc[c])
            st.markdown("\n".join(f"- {g}" for _, g in goi_y) if goi_y
                        else "- Đặc điểm gần với trung bình nhóm nguy cơ: chăm sóc định kỳ, khảo sát mức hài lòng.")
    bang = ho_so.rename(columns={**TEN_NGAN, "so_khach": "Số khách", "ti_le_%": "Tỉ lệ (%)",
                                 "xac_suat_roi_bo_tb": "Xác suất rời bỏ TB", "ti_le_roi_bo_thuc_te": "Tỉ lệ rời bỏ thực tế"})
    st.dataframe(bang.round(2).rename(index=lambda c: f"Cụm {c}"))
    st.caption("Gợi ý giữ chân là gợi ý nghiệp vụ dựa trên đặc điểm nổi bật của cụm (lệch ít nhất "
               f"{NGUONG_NOI_BAT} độ lệch chuẩn so với nhóm nguy cơ), không phải quan hệ nhân quả đã được chứng minh.")


# ================================ TRANG 6: QUÁ TRÌNH HỌC ================================
SO_DONG_HOC, SO_DONG_KIEM_DINH = 5000, 2000   # mẫu nhỏ lấy từ tập huấn luyện để chạy trực tiếp trong vài giây
SO_KHUNG_LR = 60              # số lần vẽ lại biểu đồ trong một lần chạy Logistic Regression
KICH_THUOC_LO_NB = 100        # Naive Bayes học từng lô 100 khách
DAC_TRUNG_NB = "CurrentEquipmentDays"         # đặc trưng dùng để minh họa tham số μ mà Naive Bayes học
SO_VONG_TOI_DA_KMEANS = 50
SO_DIEM_HIEN_KMEANS = 2000    # vẽ 2,000 điểm cho nhẹ (thuật toán vẫn chạy trên đủ 5,000 khách)
DO_TRE = {"lr": 0.06, "nb": 0.08, "kmeans": 0.3}   # giây nghỉ giữa hai lần vẽ để người xem kịp theo dõi
TOC_DO_PHAT = {"0.5×": 1.0, "1×": 0.5, "2×": 0.25, "4×": 0.1}   # số giây cho mỗi khung khi phát lại
HE_SO_ALPHA = {0.1: "0.1/L (nhỏ)", 1.0: "1/L (như scratch_logreg.py)", 8.0: "8/L (quá lớn)"}

def co_ban_ghi(*ten_tep, muc="mục 10 ghi lịch sử học", script=None):
    """Kiểm tra các bảng trong results/ (mặc định: lịch sử học của train.py mục 10; script = tên script khác tạo ra)."""
    thieu = [t for t in ten_tep if not (THU_MUC_KET_QUA / t).exists()]
    if thieu:
        chay = f"hãy chạy {script}" if script else f"hãy chạy lại train.py ({muc})"
        st.warning(f"Chưa có bản ghi {', '.join('results/' + t for t in thieu)}: {chay}.")
    return not thieu


# ---------------------------- Dữ liệu mẫu cho phần chạy trực tiếp ----------------------------
@st.cache_data(show_spinner="Đang chuẩn bị mẫu 5,000 khách hàng...")
def du_lieu_qua_trinh_hoc():
    """Mẫu phân tầng từ TẬP HUẤN LUYỆN: 5,000 khách để học + 2,000 khách khác để chấm điểm (validation).
    Tập kiểm tra không dùng. Bộ tiền xử lý của common.py chỉ học từ 5,000 khách dùng để học."""
    X_train, _, y_train, _ = doc_va_chia()
    X_hoc, X_con, y_hoc, y_con = train_test_split(X_train, y_train, train_size=SO_DONG_HOC, stratify=y_train,
                                                  random_state=RANDOM_STATE)
    X_kd, _, y_kd, _ = train_test_split(X_con, y_con, train_size=SO_DONG_KIEM_DINH, stratify=y_con,
                                        random_state=RANDOM_STATE)
    bo = tao_bo_tien_xu_ly().fit(lam_sach(X_hoc))
    return {"A_hoc": bo.transform(lam_sach(X_hoc)), "A_kd": bo.transform(lam_sach(X_kd)),
            "y_hoc": y_hoc.to_numpy(dtype=float), "y_kd": y_kd.to_numpy(dtype=float),
            "ten": list(bo.get_feature_names_out()), "X_hoc_sach": lam_sach(X_hoc),
            "chuan_hoa": tham_so_chuan_hoa(bo)}


def nhan_chay_truc_tiep():
    st.caption(f"Chạy trực tiếp trên app: mô hình được huấn luyện ngay lúc bấm nút, trên {SO_DONG_HOC:,} khách lấy "
               f"ngẫu nhiên (phân tầng) từ tập huấn luyện; điểm validation tính trên {SO_DONG_KIEM_DINH:,} khách khác "
               "của tập huấn luyện. Tập kiểm tra không dùng; mô hình dự báo trong models/ không bị thay đổi.")


# ---------------------------- 1. Logistic Regression tự cài đặt ----------------------------
def he_so_theo_doi(ten, so_luong=6):
    """6 đặc trưng quan trọng nhất của mô hình cuối (độ quan trọng hoán vị) có hệ số riêng sau tiền xử lý."""
    return [(c, ten.index(c)) for c in nap_mo_hinh()["cot_quan_trong"] if c in ten][:so_luong]


def ve_logistic(kq, o):
    ls, toi = kq["lich_su"], giao_dien_toi()
    cuoi = ls.iloc[-1]
    o["tien_trinh"].progress(float(cuoi["vong"]) / kq["so_vong"],
                             text=f"Vòng {int(cuoi['vong']):,}/{kq['so_vong']:,} · J(θ) = {cuoi['J']:.4f} · "
                                  f"AUC validation = {cuoi['AUC']:.3f}")
    mien_x, ten_x = (1, kq["so_vong"]), "Vòng lặp (thang log)"
    o["mat_mat"].altair_chart(bieu_do_duong(
        dang_dai(ls, "vong", {"J": "J(θ)"}), "vong", ten_x, "J(θ)", {"J(θ)": mau("chinh")}, mien_x=mien_x,
        log_x=True, ngang=[(kq["J_sk"], "nghiệm của scikit-learn")], dinh_dang=".4f"), width="stretch")
    o["auc"].altair_chart(bieu_do_duong(
        dang_dai(ls, "vong", {"AUC": "AUC validation"}), "vong", ten_x, "ROC-AUC (validation)",
        {"AUC validation": mau("chinh")}, mien_x=mien_x, log_x=True,
        ngang=[(kq["auc_sk"], "scikit-learn")]), width="stretch")
    ten_he_so = [t for t, _ in kq["theo_doi"]]
    o["he_so"].altair_chart(bieu_do_duong(
        dang_dai(ls, "vong", {t: t for t in ten_he_so}), "vong", ten_x, "Hệ số θ_j",
        dict(zip(ten_he_so, MAU_HE_SO[toi])), mien_x=mien_x, log_x=True, ngang=[(0.0, "")], cao=320,
        dinh_dang=".4f"), width="stretch")


def huan_luyen_logistic(d, so_vong, he_so_alpha, o):
    """Gradient descent của scratch_logreg.py, vẽ lại biểu đồ tại khoảng 60 mốc cách đều trên thang log."""
    X = np.c_[np.ones(len(d["y_hoc"])), d["A_hoc"]]          # thêm cột x_0 = 1 cho θ_0
    X_kd = np.c_[np.ones(len(d["y_kd"])), d["A_kd"]]
    y, y_kd, n = d["y_hoc"], d["y_kd"], len(d["y_hoc"])
    s = trong_so_lop(y)                                      # class_weight="balanced"
    lam = 1 / n                                              # λ = 1/(C·n) với C = 1 như train.py
    L = 0.25 * s.max() * np.linalg.norm(X, 2) ** 2 / n + lam  # chặn trên độ cong của J(θ)
    # Mốc so sánh: nghiệm của scikit-learn (lbfgs) trên cùng dữ liệu và cùng hàm mục tiêu
    sk = LogisticRegression(C=1, class_weight="balanced", max_iter=5000).fit(d["A_hoc"], y)
    theta_sk = np.r_[sk.intercept_, sk.coef_[0]]
    kq = {"so_vong": so_vong, "he_so_alpha": he_so_alpha, "alpha": he_so_alpha / L,
          "J_0": ham_mat_mat(np.zeros(X.shape[1]), X, y, s, lam), "J_sk": ham_mat_mat(theta_sk, X, y, s, lam),
          "auc_sk": roc_auc_score(y_kd, h_theta(X_kd, theta_sk)), "theo_doi": he_so_theo_doi(d["ten"])}
    moc_ve = set(np.unique(np.geomspace(1, so_vong, SO_KHUNG_LR).round().astype(int)))
    theta, dong = np.zeros(X.shape[1]), []
    for vong in range(1, so_vong + 1):
        theta = theta - kq["alpha"] * gradient(theta, X, y, s, lam)      # θ := θ - α·∇J(θ)
        if vong in moc_ve:
            dong.append({"vong": vong, "J": ham_mat_mat(theta, X, y, s, lam),
                         "AUC": roc_auc_score(y_kd, h_theta(X_kd, theta)),
                         **{t: theta[j + 1] for t, j in kq["theo_doi"]}})     # +1 vì θ_0 đứng đầu
            kq["lich_su"] = pd.DataFrame(dong)
            ve_logistic(kq, o)
            time.sleep(DO_TRE["lr"])
    return kq


def nhan_xet_logistic(kq):
    ls = kq["lich_su"]
    cuoi, dinh = ls.iloc[-1], ls.loc[ls["AUC"].idxmax()]
    cau = [f"**Lần chạy gần nhất** ({kq['so_vong']:,} vòng, α = {HE_SO_ALPHA[kq['he_so_alpha']]} = "
           f"{kq['alpha']:.3f}):"]
    if cuoi["J"] > kq["J_0"]:
        cau.append(f"J(θ) **tăng** từ {kq['J_0']:.4f} (lúc θ = 0) lên {cuoi['J']:.4f}: α quá lớn nên mỗi bước nhảy "
                   "vượt qua đáy của J(θ), thuật toán không hội tụ.")
    else:
        cau.append(f"J(θ) giảm từ {kq['J_0']:.4f} (lúc θ = 0) xuống {cuoi['J']:.4f}; nghiệm của scikit-learn "
                   f"có J(θ) = {kq['J_sk']:.4f}.")
    cau.append(f"AUC validation cao nhất {dinh['AUC']:.3f} ở vòng {int(dinh['vong']):,}, cuối cùng {cuoi['AUC']:.3f} "
               f"(scikit-learn: {kq['auc_sk']:.3f}).")
    if dinh["AUC"] - cuoi["AUC"] > 0.005 and cuoi["J"] <= kq["J_0"]:
        cau.append("AUC đạt đỉnh sớm rồi giảm nhẹ trong khi J(θ) trên dữ liệu học vẫn giảm: về sau mô hình khớp cả "
                   f"nhiễu của {SO_DONG_HOC:,} khách dùng để học (quá khớp nhẹ). Dừng sớm (early stopping) là một "
                   "cách chống quá khớp.")
    return " ".join(cau)


@st.fragment
def phan_logistic():
    d = du_lieu_qua_trinh_hoc()
    st.markdown("**Logistic Regression tự cài đặt bằng NumPy**, dùng lại đúng các hàm `gradient`, `ham_mat_mat`, "
                "`h_theta` của scratch_logreg.py: bắt đầu từ θ = 0, mỗi vòng cập nhật θ := θ − α·∇J(θ).")
    nhan_chay_truc_tiep()
    trai, phai = st.columns(2)
    so_vong = trai.select_slider("Số vòng lặp", options=[100, 200, 500, 1000, 2000], value=500, key="lr_so_vong")
    he_so_alpha = phai.select_slider(
        "Tốc độ học α", options=list(HE_SO_ALPHA), value=1.0, format_func=HE_SO_ALPHA.get, key="lr_alpha",
        help="L = ¼·max(s)·σ_max(X)²/n + λ là chặn trên độ cong của J(θ) (xem scratch_logreg.py): với α = 1/L, "
             "J(θ) chắc chắn giảm sau mỗi vòng.")
    chay = st.button("▶ Bắt đầu huấn luyện", type="primary", key="lr_chay")
    o = {"tien_trinh": st.empty()}
    trai, phai = st.columns(2)
    with trai:
        st.markdown(f"**Hàm mất mát J(θ) trên {SO_DONG_HOC:,} khách dùng để học**")
        o["mat_mat"] = st.empty()
        st.caption("J(θ) = BCE có trọng số lớp + điều chuẩn L2. Mỗi vòng θ đi một bước ngược hướng gradient nên J(θ) "
                   "giảm dần về giá trị nhỏ nhất mà scikit-learn tìm được (đường nét đứt).")
    with phai:
        st.markdown(f"**ROC-AUC trên {SO_DONG_KIEM_DINH:,} khách validation**")
        o["auc"] = st.empty()
        st.caption("AUC đo mức mô hình xếp khách rời bỏ trên khách ở lại, tính trên khách mô hình chưa học "
                   "(0.5 = đoán ngẫu nhiên). Đây là điểm cho biết mô hình có tổng quát hóa hay không.")
    st.markdown("**Hệ số θ_j của 6 đặc trưng quan trọng nhất** (đặc trưng đã chuẩn hóa nên so sánh được với nhau)")
    o["he_so"] = st.empty()
    st.caption("θ_j > 0: đặc trưng càng lớn thì xác suất rời bỏ càng cao; θ_j < 0: ngược lại. Các hệ số bắt đầu từ 0 "
               "và tách dần ra; một hệ số có thể đổi hướng khi các hệ số khác đã giải thích bớt phần thông tin trùng lặp "
               "giữa các đặc trưng.")
    o["nhan_xet"] = st.empty()
    if chay:
        st.session_state["qth_lr"] = huan_luyen_logistic(d, so_vong, he_so_alpha, o)
    kq = st.session_state.get("qth_lr")
    if kq is None:
        o["tien_trinh"].info("Bấm **Bắt đầu huấn luyện** để xem các biểu đồ cập nhật trong lúc mô hình học.")
        return
    ve_logistic(kq, o)
    o["nhan_xet"].markdown(nhan_xet_logistic(kq))
    with st.expander("Bảng giá trị hệ số θ_j tại các mốc đã vẽ"):
        st.dataframe(kq["lich_su"].rename(columns={"vong": "Vòng", "AUC": "AUC validation"}).round(4),
                     hide_index=True)


# ---------------------------- 2. Gaussian Naive Bayes học từng lô ----------------------------
def ve_naive_bayes(kq, o):
    ls, cuoi = kq["lich_su"], kq["lich_su"].iloc[-1]
    o["tien_trinh"].progress(float(cuoi["so_dong"]) / kq["n"],
                             text=f"Đã học {int(cuoi['so_dong']):,}/{kq['n']:,} khách · AUC validation = "
                                  f"{cuoi['AUC']:.3f}")
    mien_x = (0, kq["n"])
    o["auc"].altair_chart(bieu_do_duong(
        dang_dai(ls, "so_dong", {"AUC": "AUC validation"}), "so_dong", "Số khách đã học", "ROC-AUC (validation)",
        {"AUC validation": mau("chinh")}, mien_x=mien_x, mien_y=kq["mien_auc"],
        ngang=[(kq["auc_mot_lan"], f"học một lần trên cả {kq['n']:,} khách"), (0.5, "đoán ngẫu nhiên")]),
        width="stretch")
    o["mu"].altair_chart(bieu_do_duong(
        dang_dai(ls, "so_dong", {"mu_o_lai": "Ở lại", "mu_roi_bo": "Rời bỏ"}), "so_dong", "Số khách đã học",
        f"μ của {DAC_TRUNG_NB} (ngày)", {"Ở lại": mau("chinh"), "Rời bỏ": mau("roi_bo")}, mien_x=mien_x,
        mien_y=kq["mien_mu"], dinh_dang=".1f"), width="stretch")


def huan_luyen_naive_bayes(d, o):
    A, y, n = d["A_hoc"], d["y_hoc"], len(d["y_hoc"])
    j = d["ten"].index(DAC_TRUNG_NB)
    trung_binh, do_lech = d["chuan_hoa"][DAC_TRUNG_NB]      # đổi μ từ đơn vị chuẩn hóa về số ngày
    mot_lan = GaussianNB().fit(A, y)                          # mốc so sánh: học một lần trên cả mẫu
    kq = {"n": n, "auc_mot_lan": roc_auc_score(d["y_kd"], mot_lan.predict_proba(d["A_kd"])[:, 1])}
    thu_tu = np.random.default_rng(RANDOM_STATE).permutation(n)
    # Cố định trục tung để biểu đồ không nhảy: μ của mỗi lớp chính là trung bình cộng dồn theo thứ tự học
    x_tt, y_tt = A[thu_tu, j] * do_lech + trung_binh, y[thu_tu]
    cuoi_lo = np.minimum(np.arange(KICH_THUOC_LO_NB, n + KICH_THUOC_LO_NB, KICH_THUOC_LO_NB), n) - 1
    kq["mien_mu"] = mien_truc(*[np.cumsum(x_tt * (y_tt == c))[cuoi_lo] / np.maximum(np.cumsum(y_tt == c)[cuoi_lo], 1)
                                for c in (0, 1)])
    kq["mien_auc"] = (0.4, max(0.65, kq["auc_mot_lan"] + 0.05))
    nb, dong = GaussianNB(), []
    for bat_dau in range(0, n, KICH_THUOC_LO_NB):
        lo = thu_tu[bat_dau:bat_dau + KICH_THUOC_LO_NB]
        nb.partial_fit(A[lo], y[lo], classes=[0.0, 1.0])     # cộng dồn μ, σ² của từng lớp với lô mới
        dong.append({"so_dong": bat_dau + len(lo), "AUC": roc_auc_score(d["y_kd"], nb.predict_proba(d["A_kd"])[:, 1]),
                     "mu_o_lai": nb.theta_[0, j] * do_lech + trung_binh,
                     "mu_roi_bo": nb.theta_[1, j] * do_lech + trung_binh})
        kq["lich_su"] = pd.DataFrame(dong)
        ve_naive_bayes(kq, o)
        time.sleep(DO_TRE["nb"])
    kq["lech_mu"] = float(np.abs(nb.theta_ - mot_lan.theta_).max())
    return kq


@st.fragment
def phan_naive_bayes():
    d = du_lieu_qua_trinh_hoc()
    st.markdown(f"**Gaussian Naive Bayes học từng lô bằng `partial_fit`**: mô hình chỉ lưu trung bình μ và phương "
                f"sai σ² của từng đặc trưng trong mỗi lớp; mỗi lô {KICH_THUOC_LO_NB} khách mới được cộng dồn vào các "
                "ước lượng này, không cần học lại từ đầu.")
    nhan_chay_truc_tiep()
    chay = st.button("▶ Bắt đầu huấn luyện", type="primary", key="nb_chay")
    o = {"tien_trinh": st.empty()}
    trai, phai = st.columns(2)
    with trai:
        st.markdown("**ROC-AUC theo lượng dữ liệu đã học**")
        o["auc"] = st.empty()
        st.caption("Mỗi điểm là AUC trên khách validation sau khi học thêm một lô. Ở những lô đầu, μ và σ² ước lượng "
                   "từ quá ít khách nên AUC thấp và dao động mạnh.")
    with phai:
        st.markdown(f"**Tham số μ mà mô hình học được: trung bình {DAC_TRUNG_NB} của từng lớp**")
        o["mu"] = st.empty()
        st.caption("Hai ước lượng dao động ở các lô đầu rồi ổn định dần. Khoảng cách giữa hai đường là thông tin "
                   "mô hình dùng để phân biệt khách rời bỏ với khách ở lại (giá trị sau khi cắt ngoại lai).")
    o["nhan_xet"] = st.empty()
    if chay:
        st.session_state["qth_nb"] = huan_luyen_naive_bayes(d, o)
    kq = st.session_state.get("qth_nb")
    if kq is None:
        o["tien_trinh"].info("Bấm **Bắt đầu huấn luyện** để xem mô hình học từng lô.")
        return
    ve_naive_bayes(kq, o)
    ls, cuoi = kq["lich_su"], kq["lich_su"].iloc[-1]
    sau = ls.loc[ls["so_dong"] >= 1000, "AUC"]
    bang = doc_csv("so_sanh_5_thuat_toan.csv").set_index("mo_hinh")
    o["nhan_xet"].markdown(
        f"Sau {kq['n']:,} khách, AUC validation = {cuoi['AUC']:.3f}, bằng mô hình học một lần trên cả {kq['n']:,} "
        f"khách ({kq['auc_mot_lan']:.3f}): partial_fit cộng dồn trung bình và phương sai nên học từng lô cho cùng "
        f"tham số (μ lệch lớn nhất {kq['lech_mu']:.1e}). Từ 1,000 khách trở đi AUC chỉ dao động trong khoảng "
        f"{sau.min():.3f}–{sau.max():.3f}; cross-validation trên {doc_tom_tat()['so_dong_huan_luyen']:,} khách của "
        f"train.py cũng chỉ đạt {bang.loc['Gaussian Naive Bayes', 'roc_auc']:.3f}. Thêm dữ liệu không giúp nhiều vì "
        "giới hạn chủ yếu nằm ở giả định các đặc trưng độc lập và có phân phối chuẩn.")


# ---------------------------- 3. K-means từng vòng lặp ----------------------------
@st.cache_data(show_spinner=False)
def du_lieu_phan_cum(cot):
    """10 đặc trưng phân cụm của mẫu 5,000 khách: điền thiếu, cắt ngoại lai, chuẩn hóa (học từ chính mẫu này),
    rồi PCA 2 chiều chỉ để VẼ (thuật toán chạy trên đủ 10 chiều)."""
    Z = Pipeline([("dien_thieu", SimpleImputer(strategy="median")), ("cat_ngoai_lai", Winsorizer()),
                  ("chuan_hoa", StandardScaler())]).fit_transform(du_lieu_qua_trinh_hoc()["X_hoc_sach"][list(cot)])
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
    hien = np.random.default_rng(RANDOM_STATE).choice(len(Z), SO_DIEM_HIEN_KMEANS, replace=False)
    P = pca.transform(Z[hien])

    def mien(v):   # bỏ 0.5% điểm ở mỗi đầu để đám đông điểm không bị thu nhỏ vì vài điểm xa
        thap, cao = np.percentile(v, [0.5, 99.5])
        return (thap - 0.05 * (cao - thap), cao + 0.05 * (cao - thap))
    return {"Z": Z, "pca": pca, "hien": hien, "P_hien": P, "mien_x": mien(P[:, 0]), "mien_y": mien(P[:, 1]),
            "ti_le_phuong_sai": float(pca.explained_variance_ratio_.sum())}


def khoi_tao_tam(Z, k, cach, rng):
    if cach == "Ngẫu nhiên":                       # chọn k khách bất kỳ làm tâm ban đầu
        return Z[rng.choice(len(Z), k, replace=False)]
    # k-means++ (mặc định của scikit-learn): tâm đầu chọn ngẫu nhiên, mỗi tâm tiếp theo được chọn với xác suất
    # tỉ lệ với bình phương khoảng cách tới tâm gần nhất đã có -> các tâm ban đầu nằm xa nhau
    tam = [Z[rng.integers(len(Z))]]
    for _ in range(1, k):
        d2 = ((Z[:, None, :] - np.array(tam)[None]) ** 2).sum(axis=2).min(axis=1)
        tam.append(Z[rng.choice(len(Z), p=d2 / d2.sum())])
    return np.array(tam)


def bieu_do_kmeans(kq, pc):
    k, toi = kq["k"], giao_dien_toi()
    ten_cum = [f"Cụm {c}" for c in range(k)]
    mau_enc = alt.Color("Cụm:N", scale=alt.Scale(domain=ten_cum, range=MAU_CUM[toi][:k]),
                        legend=alt.Legend(orient="top", title=None))
    hinh_enc = alt.Shape("Cụm:N", scale=alt.Scale(domain=ten_cum, range=HINH_CUM[:k]),
                         legend=alt.Legend(orient="top", title=None))
    truc_x = alt.X("PC1:Q", title="Thành phần chính 1", scale=alt.Scale(domain=list(pc["mien_x"]), nice=False))
    truc_y = alt.Y("PC2:Q", title="Thành phần chính 2", scale=alt.Scale(domain=list(pc["mien_y"]), nice=False))
    diem = pd.DataFrame({"PC1": pc["P_hien"][:, 0], "PC2": pc["P_hien"][:, 1],
                         "Cụm": np.array(ten_cum)[kq["nhan"][pc["hien"]]]})
    qd = np.array(kq["quy_dao"])                    # (số lần cập nhật + 1) × k × 2: vị trí tâm qua các vòng
    quy_dao = pd.DataFrame([{"PC1": qd[v, c, 0], "PC2": qd[v, c, 1], "Cụm": ten_cum[c], "Vòng": v}
                            for v in range(len(qd)) for c in range(k)])
    tam = quy_dao[quy_dao["Vòng"] == len(qd) - 1]
    return alt.layer(
        alt.Chart(diem).mark_point(filled=True, size=24, opacity=0.45, clip=True).encode(
            truc_x, truc_y, color=mau_enc, shape=hinh_enc),
        alt.Chart(quy_dao).mark_line(strokeWidth=2, color=mau("chu"), clip=True,
                                     point=alt.OverlayMarkDef(size=30, filled=True, color=mau("chu"))).encode(
            truc_x, truc_y, detail="Cụm:N", order="Vòng:Q"),
        alt.Chart(tam).mark_point(filled=True, size=340, opacity=1, stroke=mau("nen"), strokeWidth=2).encode(
            truc_x, truc_y, color=mau_enc, shape=hinh_enc,
            tooltip=["Cụm:N", alt.Tooltip("PC1:Q", format=".2f"), alt.Tooltip("PC2:Q", format=".2f")]),
        alt.Chart(tam).mark_text(dy=-20, fontSize=12, fontWeight="bold", color=mau("chu")).encode(
            truc_x, truc_y, text="Cụm:N"),
    ).properties(height=440)


def ve_kmeans(kq, pc, o):
    vong = len(kq["sse"])
    van_ban = f"Vòng {vong}: SSE = {kq['sse'][-1]:,.0f}"
    if "dich_chuyen" in kq:
        van_ban += f" · tâm dịch chuyển xa nhất ở vòng trước: {kq['dich_chuyen']:.4f}"
    if kq.get("hoi_tu"):
        van_ban = f"Hội tụ sau {vong} vòng · SSE = {kq['sse'][-1]:,.0f}"
    o["tien_trinh"].progress(1.0 if kq.get("xong") else vong / SO_VONG_TOI_DA_KMEANS, text=van_ban)
    o["phan_tan"].altair_chart(bieu_do_kmeans(kq, pc), width="stretch")
    sse = pd.DataFrame({"vong": np.arange(1, vong + 1), "SSE": kq["sse"]})
    o["sse"].altair_chart(bieu_do_duong(dang_dai(sse, "vong", {"SSE": "SSE"}), "vong", "Vòng lặp", "SSE",
                                        {"SSE": mau("chinh")}, diem=True, cao=440, dinh_dang=",.0f"), width="stretch")


def chay_kmeans(pc, k, cach, hat_giong, o):
    """Thuật toán Lloyd: lặp 2 bước cho tới khi các tâm không còn di chuyển."""
    Z = pc["Z"]
    tam = khoi_tao_tam(Z, k, cach, np.random.default_rng(hat_giong))
    kq = {"k": k, "cach": cach, "hat_giong": hat_giong, "quy_dao": [pc["pca"].transform(tam)], "sse": []}
    for _ in range(SO_VONG_TOI_DA_KMEANS):
        kc = ((Z[:, None, :] - tam[None, :, :]) ** 2).sum(axis=2)       # bình phương khoảng cách tới từng tâm
        kq["nhan"] = kc.argmin(axis=1)                                   # Bước 1: gán khách vào tâm gần nhất
        kq["sse"].append(float(kc[np.arange(len(Z)), kq["nhan"]].sum()))
        ve_kmeans(kq, pc, o)
        tam_moi = np.array([Z[kq["nhan"] == c].mean(axis=0) if np.any(kq["nhan"] == c) else tam[c]
                            for c in range(k)])                         # Bước 2: tâm = trung bình của cụm
        kq["dich_chuyen"] = float(np.sqrt(((tam_moi - tam) ** 2).sum(axis=1)).max())
        tam = tam_moi
        kq["quy_dao"].append(pc["pca"].transform(tam))
        if kq["dich_chuyen"] < 1e-6:
            kq["hoi_tu"] = True
            break
        # 15 vòng đầu tâm di chuyển nhiều nên chiếu chậm; các vòng sau chỉ nhích ít nên chiếu nhanh hơn
        time.sleep(DO_TRE["kmeans"] if len(kq["sse"]) <= 15 else DO_TRE["kmeans"] / 3)
    kq["xong"] = True
    return kq


@st.fragment
def phan_kmeans():
    km = nap_kmeans()
    pc = du_lieu_phan_cum(tuple(km["cot"]))
    st.markdown(f"**K-means (thuật toán Lloyd, tự cài đặt bằng NumPy)** trên {SO_DONG_HOC:,} khách của mẫu với "
                f"{len(km['cot'])} đặc trưng phân cụm như trang Phân nhóm khách hàng (trang đó chỉ phân cụm khách nguy cơ; "
                "ở đây dùng cả mẫu để minh họa thuật toán). Mỗi vòng gồm 2 bước: (1) gán mỗi khách vào tâm gần nhất, "
                "(2) dời mỗi tâm về trung bình các khách của cụm.")
    nhan_chay_truc_tiep()
    c1, c2, c3 = st.columns(3)
    k = c1.select_slider("Số cụm k", options=[2, 3, 4], value=min(km["k"], 4), key="km_k",
                         help=f"train.py chọn k = {km['k']} bằng phương pháp Elbow. Tối đa 4 cụm để màu các cụm "
                              "vẫn phân biệt được.")
    cach = c2.radio("Khởi tạo tâm", ["k-means++", "Ngẫu nhiên"], horizontal=True, key="km_khoi_tao")
    hat_giong = int(c3.number_input("Hạt giống ngẫu nhiên (seed)", min_value=0, max_value=999, value=0,
                                    key="km_hat_giong"))
    chay = st.button("▶ Bắt đầu huấn luyện", type="primary", key="km_chay")
    o = {"tien_trinh": st.empty()}
    trai, phai = st.columns([1.7, 1])
    with trai:
        st.markdown("**Vị trí tâm cụm qua từng vòng** (chiếu 10 chiều xuống mặt phẳng bằng PCA)")
        o["phan_tan"] = st.empty()
        st.caption(f"Màu và hình dạng điểm cho biết khách đang thuộc cụm nào; đường màu đậm là đường đi của mỗi tâm. "
                   f"Hai thành phần chính chỉ giữ {pc['ti_le_phuong_sai']:.0%} phương sai của 10 đặc trưng nên trên "
                   "hình các cụm có thể trông chồng lên nhau.")
    with phai:
        st.markdown("**SSE theo vòng lặp**")
        o["sse"] = st.empty()
        st.caption("SSE = tổng bình phương khoảng cách từ mỗi khách tới tâm cụm của mình. Cả hai bước đều không làm "
                   "SSE tăng, nên SSE giảm dần và thuật toán dừng khi các tâm không còn di chuyển.")
    o["nhan_xet"] = st.empty()
    if chay:
        st.session_state["qth_kmeans"] = chay_kmeans(pc, k, cach, hat_giong, o)
    kq = st.session_state.get("qth_kmeans")
    if kq is None:
        o["tien_trinh"].info("Bấm **Bắt đầu huấn luyện** để xem các tâm cụm di chuyển qua từng vòng.")
        return
    ve_kmeans(kq, pc, o)
    so_khach = np.bincount(kq["nhan"], minlength=kq["k"])
    o["nhan_xet"].markdown(
        f"**Lần chạy gần nhất** (k = {kq['k']}, khởi tạo {kq['cach']}, seed {kq['hat_giong']}): "
        + (f"hội tụ sau {len(kq['sse'])} vòng" if kq.get("hoi_tu") else f"chưa hội tụ sau {SO_VONG_TOI_DA_KMEANS} vòng")
        + f", SSE giảm từ {kq['sse'][0]:,.0f} xuống {kq['sse'][-1]:,.0f}; số khách mỗi cụm: "
        + ", ".join(f"cụm {c}: {s:,}" for c, s in enumerate(so_khach))
        + ". Đổi seed hoặc cách khởi tạo để thấy K-means có thể dừng ở nghiệm khác (SSE khác, là các cực tiểu địa "
          "phương); vì vậy train.py dùng KMeans của scikit-learn với n_init=10: chạy 10 lần với 10 cách khởi tạo và "
          "giữ lần có SSE nhỏ nhất.")


# ---------------------------- 4-5. Phát lại Random Forest và Decision Tree ----------------------------
@st.fragment
def phat_lai(ma, so_khung, tao_bo_ve):
    """Nút Chạy / Tạm dừng / Về đầu và thanh tốc độ. Khung đang xem lưu trong session_state: bấm Tạm dừng
    làm Streamlit dừng vòng lặp đang chạy và chạy lại phần này, khung hiện tại được giữ nguyên."""
    ss = st.session_state
    k_khung, k_chay = f"{ma}_khung", f"{ma}_dang_chay"
    if k_khung not in ss:
        ss[k_khung], ss[k_chay] = 0, False
    cot = st.columns([1, 1, 1, 3], vertical_alignment="bottom")
    if cot[0].button("▶ Chạy", key=f"{ma}_nut_chay", type="primary"):
        if ss[k_khung] >= so_khung - 1:          # đang ở khung cuối -> phát lại từ đầu
            ss[k_khung] = 0
        ss[k_chay] = True
    if cot[1].button("⏸ Tạm dừng", key=f"{ma}_nut_dung"):
        ss[k_chay] = False
    if cot[2].button("⏮ Về đầu", key=f"{ma}_nut_dau"):
        ss[k_khung], ss[k_chay] = 0, False
    giay = TOC_DO_PHAT[cot[3].select_slider("Tốc độ phát", options=list(TOC_DO_PHAT), value="1×",
                                            key=f"{ma}_toc_do")]
    ve = tao_bo_ve()
    ve(ss[k_khung])
    while ss[k_chay] and ss[k_khung] < so_khung - 1:
        time.sleep(giay)
        ss[k_khung] += 1
        ve(ss[k_khung])
    ss[k_chay] = False


def nhan_phat_lai(mo_ta):
    goi = nap_mo_hinh()
    st.info(f"⏯ **Phát lại từ lần huấn luyện thật** (train.py mục 10, chạy lúc {goi['ngay_huan_luyen']}): {mo_ta} "
            "App chỉ đọc lại bản ghi trong results/, không huấn luyện lại.")


def mien_truc(*cot):
    gia_tri = np.concatenate([np.asarray(c, dtype=float) for c in cot])
    le = 0.06 * (gia_tri.max() - gia_tri.min())
    return (gia_tri.min() - le, gia_tri.max() + le)


def phan_random_forest():
    if not co_ban_ghi("lich_su_rf_so_cay.csv"):
        return
    bang, ls = doc_csv("lich_su_rf_so_cay.csv"), doc_tom_tat().get("lich_su_hoc", {})
    st.markdown("**Random Forest: ROC-AUC theo số cây trong rừng**")
    nhan_phat_lai(f"Random Forest với tham số đã chọn {ls.get('tham_so_rf', '')} được trồng thêm dần cây bằng "
                  f"warm_start trên {ls.get('so_dong_sub_train', 0):,} khách sub-train, chấm điểm trên "
                  f"{ls.get('so_dong_validation', 0):,} khách validation (đều tách từ tập huấn luyện).")
    mien_y = mien_truc(bang["auc_train"], bang["auc_validation"])

    def tao_bo_ve():
        o_tt, o_bd = st.empty(), st.empty()
        st.caption("Mỗi khung là một mốc trong lần chạy thật: warm_start giữ nguyên các cây đã có và chỉ trồng thêm cây "
                   "mới; xác suất của rừng là trung bình xác suất của các cây. Khoảng cách giữa hai đường cho biết rừng "
                   "khớp dữ liệu đã học tốt hơn nhiều so với khách mới.")

        def ve(i):
            phan, dong = bang.iloc[:i + 1], bang.iloc[i]
            o_tt.progress((i + 1) / len(bang), text=f"{int(dong['so_cay'])} cây · AUC sub-train "
                                                    f"{dong['auc_train']:.3f} · AUC validation {dong['auc_validation']:.3f}")
            o_bd.altair_chart(bieu_do_duong(
                dang_dai(phan, "so_cay", {"auc_train": "Sub-train", "auc_validation": "Validation"}), "so_cay",
                "Số cây trong rừng", "ROC-AUC", {"Sub-train": mau("phu"), "Validation": mau("chinh")},
                mien_x=(0, bang["so_cay"].max() + 2), mien_y=mien_y, diem=True, cao=340), width="stretch")
        return ve

    phat_lai("rf", len(bang), tao_bo_ve)
    dau, cuoi = bang.iloc[0], bang.iloc[-1]
    muc_95 = dau["auc_validation"] + 0.95 * (cuoi["auc_validation"] - dau["auc_validation"])
    so_cay_95 = int(bang.loc[bang["auc_validation"] >= muc_95, "so_cay"].iloc[0])
    giam = float((bang["auc_validation"].cummax() - bang["auc_validation"]).max())   # mức giảm lớn nhất so với đỉnh trước
    st.markdown(f"AUC validation tăng từ {dau['auc_validation']:.3f} (1 cây) lên {cuoi['auc_validation']:.3f} "
                f"({int(cuoi['so_cay'])} cây) và đã đạt 95% mức tăng này khi có {so_cay_95} cây: lấy trung bình nhiều cây "
                "làm giảm phương sai của dự đoán, nhưng sau vài chục cây thì thêm cây gần như không cải thiện, chỉ tốn "
                "thêm thời gian."
                + (f" Thêm cây cũng không làm AUC validation giảm đáng kể (giảm tối đa {giam:.5f} so với mức cao nhất "
                   "trước đó): rừng không quá khớp hơn khi có nhiều cây." if giam < 0.002 else ""))


def phan_decision_tree():
    if not co_ban_ghi("lich_su_dt_do_sau.csv"):
        return
    bang, ls = doc_csv("lich_su_dt_do_sau.csv"), doc_tom_tat().get("lich_su_hoc", {})
    tham_so = ls.get("tham_so_cay", {})
    do_sau_chon = tham_so.get("max_depth")
    st.markdown("**Decision Tree: ROC-AUC trên sub-train và validation theo độ sâu tối đa của cây**")
    nhan_phat_lai(f"mỗi khung là một cây Decision Tree (min_samples_leaf = {tham_so.get('min_samples_leaf', '?')}, "
                  f"class_weight = {tham_so.get('class_weight', '?')}) với độ sâu tối đa tăng dần, học trên "
                  f"{ls.get('so_dong_sub_train', 0):,} khách sub-train, chấm điểm trên {ls.get('so_dong_validation', 0):,} "
                  "khách validation.")
    mien_y = mien_truc(bang["auc_train"], bang["auc_validation"])
    doc = [(do_sau_chon, f"độ sâu đã chọn bằng GridSearchCV = {do_sau_chon}")] if do_sau_chon else []

    def tao_bo_ve():
        o_tt, o_bd = st.empty(), st.empty()
        st.caption("Cây càng sâu càng chia khách thành nhiều nhóm nhỏ (lá) nên AUC sub-train tăng mãi, còn AUC "
                   "validation chỉ tăng tới một độ sâu rồi đi ngang và giảm: các nhánh sâu học cả nhiễu của sub-train "
                   "(quá khớp).")
        o_chu, o_cay = st.empty(), st.empty()
        da_ve = {"hinh": None}

        def ve(i):
            phan, dong = bang.iloc[:i + 1], bang.iloc[i]
            do_sau = int(dong["do_sau_toi_da"])
            o_tt.progress((i + 1) / len(bang), text=f"Độ sâu tối đa {do_sau} · {int(dong['so_nut_la'])} lá · AUC "
                                                    f"sub-train {dong['auc_train']:.3f} · AUC validation "
                                                    f"{dong['auc_validation']:.3f}")
            o_bd.altair_chart(bieu_do_duong(
                dang_dai(phan, "do_sau_toi_da", {"auc_train": "Sub-train", "auc_validation": "Validation"}),
                "do_sau_toi_da", "Độ sâu tối đa của cây", "ROC-AUC",
                {"Sub-train": mau("phu"), "Validation": mau("chinh")}, mien_x=(0.5, bang["do_sau_toi_da"].max() + 0.5),
                mien_y=mien_y, doc=doc, diem=True, cao=340), width="stretch")
            hinh = min(do_sau, 3)
            if do_sau <= 3:
                o_chu.markdown(f"**Sơ đồ cây độ sâu {do_sau}** (điều kiện chia ghi theo đơn vị gốc; mỗi nút ghi số "
                               "khách và tỉ lệ rời bỏ thực tế trong sub-train):")
            else:
                o_chu.markdown(f"Ở độ sâu {do_sau}, cây có {int(dong['so_nut_la'])} lá, quá lớn để vẽ. Sơ đồ bên dưới là "
                               "cây độ sâu 3.")
            if hinh != da_ve["hinh"]:          # chỉ vẽ lại hình khi đổi sơ đồ, tránh nhấp nháy
                duong_dan = THU_MUC_HINH / f"18_cay_quyet_dinh_do_sau_{hinh}.png"
                if duong_dan.exists():
                    o_cay.image(str(duong_dan), width={1: 560, 2: 900}.get(hinh, "stretch"))
                else:
                    o_cay.warning(f"Chưa có figures/{duong_dan.name}: hãy chạy lại train.py.")
                da_ve["hinh"] = hinh
        return ve

    phat_lai("dt", len(bang), tao_bo_ve)
    dinh = bang.loc[bang["auc_validation"].idxmax()]
    cau = (f"AUC validation cao nhất {dinh['auc_validation']:.3f} ở độ sâu {int(dinh['do_sau_toi_da'])}; ở độ sâu "
           f"{int(bang['do_sau_toi_da'].max())}, AUC sub-train lên {bang['auc_train'].iloc[-1]:.3f} nhưng validation chỉ "
           f"còn {bang['auc_validation'].iloc[-1]:.3f}.")
    if do_sau_chon in set(bang["do_sau_toi_da"]):
        auc_chon = float(bang.loc[bang["do_sau_toi_da"] == do_sau_chon, "auc_validation"].iloc[0])
        cau += (f" Độ sâu {do_sau_chon} do GridSearchCV chọn (trên mẫu 50%, 3-fold) cho {auc_chon:.3f} trên lần chia "
                f"này, kém đỉnh {dinh['auc_validation'] - auc_chon:.3f}")
        tinh_chinh = doc_csv("tham_so_tot_nhat.csv").set_index("mo_hinh")
        if "Decision Tree" in tinh_chinh.index:
            do_lech = float(tinh_chinh.loc["Decision Tree", "auc_sau_tinh_chinh_std"])
            cau += (f", nhỏ hơn độ lệch chuẩn AUC giữa các fold ({do_lech:.3f}) nên khác biệt này nằm trong dao động "
                    "ngẫu nhiên." if dinh["auc_validation"] - auc_chon < do_lech
                    else f" (độ lệch chuẩn AUC giữa các fold: {do_lech:.3f}).")
        else:
            cau += "."
    if (bang["do_sau_thuc_te"] < bang["do_sau_toi_da"]).any():
        dung = bang.loc[bang["do_sau_thuc_te"] < bang["do_sau_toi_da"]].iloc[0]
        cau += (f" Với độ sâu tối đa {int(dung['do_sau_toi_da'])}, cây chỉ mọc tới độ sâu {int(dung['do_sau_thuc_te'])} "
                f"vì mỗi lá phải có ít nhất {tham_so.get('min_samples_leaf', '?')} khách.")
    st.markdown(cau)


# ---------------------------- 6. KNN ----------------------------
def phan_knn():
    if not co_ban_ghi("lich_su_knn_theo_k.csv"):
        return
    bang, ls = doc_csv("lich_su_knn_theo_k.csv"), doc_tom_tat().get("lich_su_hoc", {})
    k_du_an = ls.get("k_knn")
    st.markdown("**KNN: ROC-AUC theo số láng giềng k**")
    st.info("KNN không có quá trình huấn luyện lặp: “học” chỉ là lưu lại toàn bộ dữ liệu, mọi tính toán (tìm k láng "
            "giềng gần nhất) diễn ra lúc dự đoán. Vì vậy thay cho đường cong theo vòng lặp, biểu đồ cho thấy điểm thay "
            "đổi theo k (số liệu ghi từ train.py mục 10).")
    st.altair_chart(bieu_do_duong(
        dang_dai(bang, "k", {"auc_train_mau": "Sub-train", "auc_validation": "Validation"}), "k",
        "Số láng giềng k (thang log)", "ROC-AUC", {"Sub-train": mau("phu"), "Validation": mau("chinh")},
        log_x=True, mien_x=(bang["k"].min() * 0.9, bang["k"].max() * 1.1), diem=True, cao=340,
        doc=[(k_du_an, f"k dùng trong dự án = {k_du_an}")] if k_du_an else []), width="stretch")
    dau, dinh = bang.iloc[0], bang.loc[bang["auc_validation"].idxmax()]
    cau = (f"Với k = {int(dau['k'])}, AUC sub-train = {dau['auc_train_mau']:.3f} vì mỗi khách là láng giềng gần nhất "
           f"của chính mình, nhưng validation chỉ {dau['auc_validation']:.3f}: mô hình thuộc lòng dữ liệu (quá khớp). "
           f"k càng lớn thì dự đoán càng mượt, hai đường càng gần nhau; AUC validation cao nhất {dinh['auc_validation']:.3f} "
           f"tại k = {int(dinh['k'])}")
    if k_du_an in set(bang["k"]):
        cau += f", còn k = {k_du_an} của dự án đạt {float(bang.loc[bang['k'] == k_du_an, 'auc_validation'].iloc[0]):.3f}"
    so_diem = ls.get("so_diem_train_knn")
    st.markdown(cau + "." + (f" Điểm sub-train tính trên mẫu {so_diem:,} khách của sub-train cho nhanh." if so_diem
                             else ""))


CAC_PHAN_QUA_TRINH_HOC = {
    "Logistic Regression (tự cài đặt) · chạy trực tiếp": phan_logistic,
    "Gaussian Naive Bayes · chạy trực tiếp": phan_naive_bayes,
    "K-means · chạy trực tiếp": phan_kmeans,
    "Random Forest · phát lại": phan_random_forest,
    "Decision Tree · phát lại": phan_decision_tree,
    "KNN": phan_knn,
}


def tab_qua_trinh_hoc():
    st.markdown("Trang này cho thấy **các thuật toán học như thế nào**. Ba phần *chạy trực tiếp* huấn luyện ngay trên app "
                f"với mẫu {SO_DONG_HOC:,} khách của tập huấn luyện, biểu đồ cập nhật sau mỗi vòng lặp hoặc mỗi lô; hai "
                "phần *phát lại* đọc bản ghi của lần chạy train.py thật trên toàn bộ tập huấn luyện; KNN không học lặp "
                "nên chỉ xem điểm theo k. Các mô hình trong trang này chỉ để minh họa, không thay mô hình dự báo.")
    phan = st.radio("Chọn thuật toán", list(CAC_PHAN_QUA_TRINH_HOC), horizontal=True, key="qth_phan")
    st.divider()
    CAC_PHAN_QUA_TRINH_HOC[phan]()


# ================================ GIAO DIỆN CHÍNH ================================
# Màu và font chung nằm trong .streamlit/config.toml; CSS dưới đây chỉ thêm phần đầu trang và kiểu thẻ số liệu.
CSS = """
.dau-trang {display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem 2rem; flex-wrap: wrap;
  padding: 1.1rem 1.5rem; margin-bottom: 1.25rem; border-radius: 14px; color: #ffffff;
  background: linear-gradient(115deg, #134e4a 0%, #0f766e 55%, #0d9488 100%);}
.dau-trang .nhan {font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85;}
.dau-trang .ten {font-size: 1.8rem; font-weight: 700; line-height: 1.25; margin-top: 0.15rem;}
.dau-trang .chip {display: flex; flex-wrap: wrap; gap: 0.4rem; justify-content: flex-end;}
.dau-trang .chip span {background: rgba(255, 255, 255, 0.14); border: 1px solid rgba(255, 255, 255, 0.3);
  border-radius: 999px; padding: 0.2rem 0.75rem; font-size: 0.82rem; white-space: nowrap;}
.dau-trang .chip b {font-weight: 600; opacity: 0.8; margin-right: 0.3rem;}
[data-testid="stMetric"] {background: #f0fdfa; border: 1px solid #ccfbf1; border-left: 4px solid #0f766e;
  border-radius: 12px; padding: 0.75rem 1rem;}
[data-testid="stMetricValue"] {color: #134e4a; font-size: 1.75rem;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *, [data-testid="stMetricLabel"] * {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.25;}
[data-testid="stMainBlockContainer"] {padding-top: 4.25rem;}
[data-testid="stMainBlockContainer"] h3 {color: #134e4a; border-bottom: 2px solid #ccfbf1; padding-bottom: 0.3rem;}
"""

TRANG = [("Tổng quan dữ liệu", ":material/dataset:", "tong-quan", tab_tong_quan),
         ("So sánh mô hình", ":material/leaderboard:", "so-sanh", tab_so_sanh),
         ("Dự báo một khách", ":material/person_search:", "mot-khach", tab_mot_khach),
         ("Dự báo hàng loạt", ":material/table_view:", "hang-loat", tab_hang_loat),
         ("Phân nhóm khách", ":material/hub:", "phan-nhom", tab_phan_cum),
         ("Quá trình học", ":material/model_training:", "qua-trinh-hoc", tab_qua_trinh_hoc)]


def dau_trang(tieu_de, goi):
    """Dải đầu trang: tên trang và thông tin mô hình đang dùng (thay cho thanh bên cũ)."""
    test = doc_tom_tat()["do_do_test"]
    chi_tiet = f"Tham số: {goi['tham_so']} - huấn luyện lúc {goi['ngay_huan_luyen']}"
    chip = [("Mô hình", goi["ten_mo_hinh"]), ("Ngưỡng", f"{goi['nguong']:.3f}"),
            ("Mốc top 10%", f"{goi['nguong_top_10']:.3f}"), ("ROC-AUC kiểm tra", f"{test['roc_auc']:.3f}")]
    the_chip = "".join(f'<span title="{chi_tiet}"><b>{k}</b>{v}</span>' for k, v in chip)
    st.html(f'<div class="dau-trang"><div><div class="nhan">Đồ án Học máy · Dự báo khách hàng rời bỏ · Cell2Cell</div>'
            f'<div class="ten">{tieu_de}</div></div><div class="chip">{the_chip}</div></div>')
    if goi["phien_ban"]["scikit-learn"] != sklearn.__version__:
        st.warning(f"Mô hình lưu bằng scikit-learn {goi['phien_ban']['scikit-learn']}, máy đang dùng "
                   f"{sklearn.__version__}: nên chạy lại train.py.")


def main():
    st.set_page_config(page_title="Dự báo khách hàng rời bỏ", page_icon=str(THU_MUC_GOC / "static" / "logo.svg"),
                       layout="wide")
    st.logo(str(THU_MUC_GOC / "static" / "logo.svg"), size="large")
    st.html(f"<style>{CSS}</style>")
    kiem_tra_tep_can_co()
    goi = nap_mo_hinh()
    if not {"nguong_top_10", "thong_tin_cot"} <= goi.keys():
        st.error("Tệp models/mo_hinh_churn.joblib được lưu bằng phiên bản train.py cũ: hãy chạy lại train.py.")
        st.stop()
    trang = st.navigation([st.Page(ham, title=ten, icon=bieu_tuong, url_path=duong_dan, default=(i == 0))
                           for i, (ten, bieu_tuong, duong_dan, ham) in enumerate(TRANG)], position="top")
    dau_trang(trang.title, goi)
    trang.run()


if __name__ == "__main__":
    main()
