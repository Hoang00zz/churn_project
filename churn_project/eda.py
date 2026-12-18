# -*- coding: utf-8 -*-
"""
eda.py - BƯỚC 2: KHÁM PHÁ, TRỰC QUAN HÓA, TIỀN XỬ LÝ VÀ ĐÁNH GIÁ TƯƠNG QUAN

Ứng với 2 tiêu chí trong rubric đồ án:
  (1) Thu thập, trực quan hóa dữ liệu: nguồn và mô tả các cột, phân bố nhãn,
      phân bố các đặc trưng chính theo nhãn.                         -> mục 1-4
  (2) Tiền xử lý, đánh giá tương quan: giá trị thiếu, ngoại lai, mã hóa, chuẩn hóa,
      heatmap tương quan, tương quan của từng đặc trưng với nhãn.     -> mục 5-7
Kết quả: biểu đồ trong figures/, bảng CSV trong results/.

Chống rò rỉ dữ liệu: trừ biểu đồ phân bố nhãn, mọi phân tích chỉ dùng TẬP HUẤN LUYỆN (80%).
Tập kiểm tra (20%) được để dành cho lần đánh giá cuối cùng trong train.py.
"""
# Import common TRƯỚC matplotlib: common chuyển thư mục cache của matplotlib sang ổ D
from common import (COT_LOAI_BO, COT_NHI_PHAN, COT_PERC_CHANGE, COT_PHAN_LOAI, COT_SO,
                    COT_SU_DUNG, MO_TA_COT, TEP_HOLDOUT, THU_MUC_HINH, THU_MUC_KET_QUA,
                    chia_train_test, doc_du_lieu, lam_sach, tach_X_y, tao_bo_tien_xu_ly,
                    tao_thu_muc)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.switch_backend("Agg")  # chỉ lưu hình ra tệp, không mở cửa sổ

# ================================ CẤU HÌNH BIỂU ĐỒ ================================
# Hai lớp: xanh = ở lại, cam = rời bỏ (cặp màu vẫn phân biệt được với người mù màu).
# Tương quan: thang phân kỳ xanh (âm) - xám (bằng 0) - đỏ (dương).
MAU_LOP = {0: "#2a78d6", 1: "#eb6834"}
TEN_LOP = {0: "Ở lại (No)", 1: "Rời bỏ (Yes)"}
MAU_CHINH = "#2a78d6"          # biểu đồ chỉ có một chuỗi số liệu
MAU_THU_HAI = "#1baf7a"        # chuỗi thứ hai không liên quan tới nhãn (tránh trùng màu cam = rời bỏ)
MAU_PHU = "#898781"            # màu trung tính cho phần làm nền để so sánh
MAU_AM, MAU_DUONG = "#2a78d6", "#e34948"
MAU_CHU, MAU_CHU_PHU, MAU_LUOI, MAU_TRUC = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
CMAP_TUONG_QUAN = LinearSegmentedColormap.from_list(
    "xanh_xam_do", ["#104281", MAU_AM, "#f0efec", MAU_DUONG, "#8f1f1f"])
CHU_GIAI_LOP = [Patch(color=MAU_LOP[0], label=TEN_LOP[0]), Patch(color=MAU_LOP[1], label=TEN_LOP[1])]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],   # cả hai phông đều có đủ dấu tiếng Việt
    "font.size": 9.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
    "axes.edgecolor": MAU_TRUC, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": MAU_LUOI, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.labelcolor": MAU_CHU_PHU, "xtick.color": MAU_CHU_PHU, "ytick.color": MAU_CHU_PHU,
    "text.color": MAU_CHU, "legend.frameon": False,
})
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_rows", 200)


def tieu_de(noi_dung):
    print("\n" + "=" * 100 + f"\n{noi_dung}\n" + "=" * 100)


def luu_hinh(fig, ten_tep):
    fig.savefig(THU_MUC_HINH / ten_tep, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Đã lưu figures/{ten_tep}")


def luu_bang(bang, ten_tep):
    bang.to_csv(THU_MUC_KET_QUA / ten_tep, encoding="utf-8-sig")  # utf-8-sig: Excel mở đúng tiếng Việt
    print(f"  -> Đã lưu results/{ten_tep}")


# ================================ TIÊU CHÍ 1 ================================
def mo_ta_nguon_va_cot(df, holdout):
    tieu_de("1. NGUỒN DỮ LIỆU VÀ MÔ TẢ CÁC CỘT")
    print("Bộ dữ liệu Cell2Cell: dữ liệu khách hàng thật của một nhà mạng di động, do Trung tâm Teradata\n"
          "về Quản trị quan hệ khách hàng (Đại học Duke) công bố cho cuộc thi dự báo churn năm 2003.\n"
          "Bản dùng trong đồ án tải từ Kaggle: jpacse/datasets-for-churn-telecom.")
    print(f"  - cell2celltrain.csv  : {len(df):,} khách hàng x {df.shape[1]} cột, có nhãn Churn")
    print(f"  - cell2cellholdout.csv: {len(holdout):,} khách hàng, cột Churn trống "
          f"{holdout['Churn'].isna().mean():.0%} -> chỉ dùng demo dự báo trong ứng dụng\n")

    def cach_xu_ly(c):
        if c in COT_SO:
            return "số"
        if c in COT_NHI_PHAN:
            return "nhị phân 0/1"
        if c in COT_PHAN_LOAI:
            return "phân loại -> one-hot"
        if c in COT_LOAI_BO:
            return f"bỏ ({COT_LOAI_BO[c]})"
        return {"CustomerID": "bỏ (mã định danh)", "Churn": "nhãn y (Yes=1, No=0)",
                "ServiceArea": "3 ký tự đầu -> ServiceRegion (one-hot)"}[c]

    bang = pd.DataFrame({
        "mo_ta": [MO_TA_COT[c] for c in df.columns],
        "kieu_goc": df.dtypes.astype(str).values,
        "so_thieu": df.isna().sum().values,
        "so_gia_tri": df.nunique().values,
        "xu_ly": [cach_xu_ly(c) for c in df.columns],
    }, index=pd.Index(df.columns, name="cot"))
    print(bang.to_string())
    luu_bang(bang, "mo_ta_cot.csv")


def ve_phan_bo_nhan(y, y_train, y_test):
    tieu_de("2. PHÂN BỐ NHÃN")
    dem = y.value_counts().sort_index()
    for lop, so in dem.items():
        print(f"  {TEN_LOP[lop]:<13}: {so:>6,} khách hàng ({so / len(y):.2%})")
    print(f"  -> Đoán tất cả là 'Ở lại' đã đạt accuracy {dem[0] / len(y):.2%} nhưng không phát hiện được"
          " khách rời bỏ nào (Recall = 0)\n     => dùng Recall, F1, ROC-AUC làm thước đo chính.")
    tap = {"Toàn bộ": y, "Huấn luyện (80%)": y_train, "Kiểm tra (20%)": y_test}
    for ten, s in tap.items():
        print(f"  Tỉ lệ rời bỏ - {ten:<16}: {s.mean():.2%} ({len(s):,} dòng)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    # (a) Số khách hàng mỗi lớp
    cot = ax1.bar([TEN_LOP[0], TEN_LOP[1]], dem.values, width=0.45, color=[MAU_LOP[0], MAU_LOP[1]])
    for thanh, so in zip(cot, dem.values):
        ax1.annotate(f"{so:,} ({so / len(y):.1%})", (thanh.get_x() + thanh.get_width() / 2, so),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
    ax1.set_ylim(0, dem.max() * 1.15)
    ax1.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0")
    ax1.set_ylabel("Số khách hàng")
    ax1.grid(axis="x", visible=False)
    ax1.set_title("a) Số khách hàng theo nhãn (tệp train)")
    # (b) Tỉ lệ hai lớp ở từng tập: chia có phân tầng giữ nguyên tỉ lệ
    ten_tap = list(tap)[::-1]
    roi_bo = np.array([tap[t].mean() * 100 for t in ten_tap])
    ax2.barh(ten_tap, 100 - roi_bo, height=0.5, color=MAU_LOP[0], edgecolor="white", linewidth=2)
    ax2.barh(ten_tap, roi_bo, left=100 - roi_bo, height=0.5, color=MAU_LOP[1], edgecolor="white", linewidth=2)
    for i, r in enumerate(roi_bo):
        ax2.text((100 - r) / 2, i, f"{100 - r:.2f}%", ha="center", va="center", color="white")
        ax2.text(100 - r / 2, i, f"{r:.2f}%", ha="center", va="center", color=MAU_CHU)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Tỉ lệ (%)")
    ax2.grid(axis="y", visible=False)
    ax2.set_title("b) Tỉ lệ hai lớp sau khi chia có phân tầng")
    fig.legend(handles=CHU_GIAI_LOP, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    luu_hinh(fig, "01_phan_bo_nhan.png")


def chon_dac_trung_chinh(X_sach, y, so_luong=8, nguong_trung=0.8):
    """Chọn các cột số liên tục (> 15 giá trị khác nhau) có |Spearman r| với nhãn lớn nhất,
    bỏ qua cột gần như trùng thông tin (|r| >= 0.8) với một cột đã chọn."""
    lien_tuc = [c for c in COT_SO if X_sach[c].nunique() > 15]
    r_nhan = X_sach[lien_tuc].corrwith(y, method="spearman")
    r_cheo = X_sach[lien_tuc].corr(method="spearman")
    chon, bo_qua = [], {}
    for c in r_nhan.abs().sort_values(ascending=False).index:
        trung = [d for d in chon if abs(r_cheo.loc[c, d]) >= nguong_trung]
        if trung:
            bo_qua[c] = (trung[0], r_cheo.loc[c, trung[0]])
        else:
            chon.append(c)
        if len(chon) == so_luong:
            break
    return chon, r_nhan, bo_qua


def ve_dac_trung_so_theo_nhan(X_sach, y):
    tieu_de("3. PHÂN BỐ CÁC ĐẶC TRƯNG SỐ CHÍNH THEO NHÃN (tập huấn luyện)")
    chon, r, bo_qua = chon_dac_trung_chinh(X_sach, y)
    print("Đặc trưng chính = cột số liên tục có |Spearman r| với nhãn lớn nhất (không trùng thông tin):")
    for c in chon:
        print(f"  {c:<22} r = {r[c]:+.3f} | trung vị ở lại = {X_sach.loc[y == 0, c].median():>8.2f}"
              f" | trung vị rời bỏ = {X_sach.loc[y == 1, c].median():>8.2f}")
    for c, (d, r_cd) in bo_qua.items():
        print(f"  (bỏ qua {c}: trùng thông tin với {d}, r = {r_cd:.2f})")

    du_lieu = X_sach[chon].assign(nhan=y.values)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
    for ax, c in zip(axes.flat, chon):
        lo, hi = du_lieu[c].quantile([0.01, 0.99])
        sns.histplot(data=du_lieu, x=c, hue="nhan", hue_order=[0, 1], palette=MAU_LOP, stat="density",
                     common_norm=False, element="step", fill=True, alpha=0.12, linewidth=1.6,
                     bins=40, binrange=(lo, hi), legend=False, ax=ax)
        for lop in (0, 1):   # đường nét đứt: trung vị của từng lớp
            ax.axvline(du_lieu.loc[du_lieu["nhan"] == lop, c].median(), color=MAU_LOP[lop],
                       linewidth=1.2, linestyle="--")
        ax.set_title(f"{c}  (r = {r[c]:+.2f})")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mật độ")
    fig.legend(handles=CHU_GIAI_LOP + [Line2D([], [], color=MAU_CHU_PHU, linewidth=1.2, linestyle="--",
                                              label="Trung vị của lớp")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Phân bố các đặc trưng số chính theo nhãn "
                 "(mỗi lớp chuẩn hóa riêng; hiển thị trong khoảng phân vị 1%-99%)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    luu_hinh(fig, "02_dac_trung_so_theo_nhan.png")


def ti_le_roi_bo_theo_nhom(gia_tri, y):
    """Tỉ lệ rời bỏ, số dòng và nửa độ rộng khoảng tin cậy 95% cho từng nhóm."""
    nhom = pd.DataFrame({"nhom": gia_tri.values, "y": y.values}).groupby("nhom")["y"]
    bang = pd.DataFrame({"n": nhom.size(), "ti_le": nhom.mean()})
    bang["sai_so"] = 1.96 * np.sqrt(bang["ti_le"] * (1 - bang["ti_le"]) / bang["n"])
    return bang


def ve_dac_trung_phan_loai_theo_nhan(X_sach, y):
    tieu_de("4. TỈ LỆ RỜI BỎ THEO ĐẶC TRƯNG PHÂN LOẠI VÀ NHỊ PHÂN (tập huấn luyện)")
    trung_binh = y.mean() * 100
    r_nhi_phan = X_sach[COT_NHI_PHAN].corrwith(y, method="spearman")
    top_nhi_phan = list(r_nhi_phan.abs().sort_values(ascending=False).head(3).index)
    cot_ve = ["CreditRating", "IncomeGroup", "PrizmCode", "Occupation", "MaritalStatus",
              "ServiceRegion"] + top_nhi_phan
    ten_tin_dung = {1: "1-Highest", 2: "2-High", 3: "3-Good", 4: "4-Medium", 5: "5-Low",
                    6: "6-VeryLow", 7: "7-Lowest"}

    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5))
    for ax, c in zip(axes.flat, cot_ve):
        gia_tri = X_sach[c]
        if c in COT_NHI_PHAN:
            gia_tri = gia_tri.map({0.0: "Không (0)", 1.0: "Có (1)"})
        bang = ti_le_roi_bo_theo_nhom(gia_tri, y)
        if c == "CreditRating":                       # có thứ tự: giữ thứ tự 1..7
            bang.index = [ten_tin_dung[int(v)] for v in bang.index]
        elif c == "IncomeGroup":                      # có thứ tự: 0..9 (0 = thiếu thông tin)
            bang = bang.sort_index(key=lambda s: s.astype(int))
        elif c == "ServiceRegion":                    # chỉ vẽ 12 vùng đông khách nhất
            bang = bang.nlargest(12, "n").sort_values("ti_le", ascending=False)
        elif c in COT_NHI_PHAN:
            bang = bang.reindex(["Không (0)", "Có (1)"])
        else:
            bang = bang.sort_values("ti_le", ascending=False)

        ax.bar(bang.index.astype(str), bang["ti_le"] * 100, yerr=bang["sai_so"] * 100, width=0.6,
               color=MAU_CHINH, error_kw={"ecolor": MAU_CHU_PHU, "elinewidth": 1, "capsize": 2})
        ax.axhline(trung_binh, color=MAU_CHU_PHU, linewidth=1, linestyle="--")
        ax.set_title(f"{c}  (r = {r_nhi_phan[c]:+.2f})" if c in COT_NHI_PHAN
                     else ("IncomeGroup (0 = thiếu thông tin)" if c == "IncomeGroup" else c))
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(45, (bang["ti_le"] + bang["sai_so"]).max() * 100 + 3))
        if len(bang) > 5:
            ax.tick_params(axis="x", labelrotation=35)
            plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
        cao, thap = bang["ti_le"].idxmax(), bang["ti_le"].idxmin()
        print(f"  {c:<24} cao nhất: {cao} = {bang.loc[cao, 'ti_le']:.1%} (n={bang.loc[cao, 'n']:,})"
              f" | thấp nhất: {thap} = {bang.loc[thap, 'ti_le']:.1%} (n={bang.loc[thap, 'n']:,})")
    for ax in axes[:, 0]:
        ax.set_ylabel("Tỉ lệ rời bỏ (%)")
    fig.legend(handles=[Patch(color=MAU_CHINH, label="Tỉ lệ rời bỏ của nhóm"),
                        Line2D([], [], color=MAU_CHU_PHU, linewidth=1, label="Khoảng tin cậy 95%"),
                        Line2D([], [], color=MAU_CHU_PHU, linewidth=1, linestyle="--",
                               label=f"Trung bình tập huấn luyện ({trung_binh:.1f}%)")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    luu_hinh(fig, "03_dac_trung_phan_loai_theo_nhan.png")


# ================================ TIÊU CHÍ 2 ================================
def ve_gia_tri_thieu(X_tho, y):
    tieu_de("5. GIÁ TRỊ THIẾU (tập huấn luyện, dữ liệu thô)")
    bang = pd.DataFrame({
        "so_o_trong_NaN": X_tho.isna().sum(),                   # ô trống (NaN) trong tệp
        "so_thieu_an": pd.Series({                              # thiếu "ẩn" dưới dạng mã đặc biệt
            "HandsetPrice": X_tho["HandsetPrice"].eq("Unknown").sum(),
            "AgeHH1": X_tho["AgeHH1"].eq(0).sum(),
            "IncomeGroup": X_tho["IncomeGroup"].eq(0).sum(),
        }),
    }).fillna(0).astype(int)
    bang["tong"] = bang.sum(axis=1)
    bang = bang[bang["tong"] > 0]
    for c in ["so_o_trong_NaN", "so_thieu_an", "tong"]:
        bang[f"{c}_%"] = bang[c] / len(X_tho) * 100
    bang = bang.sort_values("tong")
    print(bang.iloc[::-1].round(2).to_string())
    luu_bang(bang.iloc[::-1].round(3), "gia_tri_thieu.csv")

    nhom_thieu = {
        "Thiếu 6 cột sử dụng (MonthlyRevenue...)": X_tho[COT_SU_DUNG].isna().any(axis=1),
        "Thiếu PercChangeMinutes/Revenues": X_tho[COT_PERC_CHANGE].isna().any(axis=1),
        "Thiếu AgeHH1/AgeHH2 (ô trống)": X_tho[["AgeHH1", "AgeHH2"]].isna().any(axis=1),
        "Thiếu ServiceArea": X_tho["ServiceArea"].isna(),
        "HandsetPrice = 'Unknown'": X_tho["HandsetPrice"].eq("Unknown"),
        "AgeHH1 = 0": X_tho["AgeHH1"].eq(0),
        "IncomeGroup = 0": X_tho["IncomeGroup"].eq(0),
    }
    bang_churn = pd.DataFrame({ten: {"so_dong": int(m.sum()),
                                     "ti_le_roi_bo_khi_thieu_%": y[m].mean() * 100,
                                     "khi_khong_thieu_%": y[~m].mean() * 100}
                               for ten, m in nhom_thieu.items()}).T
    print("\nTỉ lệ rời bỏ theo tình trạng thiếu:")
    print(bang_churn.round(1).to_string())

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.barh(bang.index, bang["so_o_trong_NaN_%"], height=0.6, color=MAU_CHINH, edgecolor="white",
            linewidth=1.5, label="Ô trống (NaN) trong tệp")
    ax.barh(bang.index, bang["so_thieu_an_%"], left=bang["so_o_trong_NaN_%"], height=0.6, color=MAU_THU_HAI,
            edgecolor="white", linewidth=1.5, label="Thiếu ẩn dưới dạng mã: 'Unknown' hoặc 0")
    for i, (phan_tram, so) in enumerate(zip(bang["tong_%"], bang["tong"])):
        ax.text(phan_tram + 0.6, i, f"{phan_tram:.2f}% ({so:,} dòng)", va="center", color=MAU_CHU_PHU,
                fontsize=8.5)
    ax.set_xlim(0, bang["tong_%"].max() * 1.3)
    ax.set_xlabel("Tỉ lệ dòng bị thiếu (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Giá trị thiếu theo cột (tập huấn luyện)")
    ax.legend(loc="lower right")
    luu_hinh(fig, "04_gia_tri_thieu.png")


def tien_xu_ly_va_bao_cao(X_tho, X_sach):
    tieu_de("6. TIỀN XỬ LÝ: ĐIỀN THIẾU, CẮT NGOẠI LAI, CHUẨN HÓA, ONE-HOT (fit trên tập huấn luyện)")
    bo = tao_bo_tien_xu_ly().fit(X_sach)
    X_xl = pd.DataFrame(bo.transform(X_sach), columns=bo.get_feature_names_out(), index=X_sach.index)
    print(f"Số cột: thô {X_tho.shape[1]} -> sau làm sạch {X_sach.shape[1]} ({len(COT_SO)} số, "
          f"{len(COT_NHI_PHAN)} nhị phân, {len(COT_PHAN_LOAI)} phân loại) -> sau tiền xử lý {X_xl.shape[1]} đặc trưng")
    print(f"Số ô thiếu: sau làm sạch {int(X_sach.isna().sum().sum()):,} -> sau tiền xử lý {int(X_xl.isna().sum().sum())}")
    for c, ly_do in COT_LOAI_BO.items():
        print(f"Đã bỏ cột {c}: {ly_do}")

    # a) Điền thiếu
    xu_ly_so = bo.named_transformers_["so"]
    trung_vi = pd.Series(xu_ly_so.named_steps["dien_thieu"].statistics_, index=COT_SO)
    so_thieu = X_sach[COT_SO].isna().sum()
    print("\na) Điền thiếu cột số bằng trung vị học từ tập huấn luyện (cột nhị phân/phân loại: giá trị phổ biến nhất):")
    for c in so_thieu[so_thieu > 0].index:
        print(f"   {c:<24} {so_thieu[c]:>6,} ô -> {trung_vi[c]:g}")

    # b) Cắt ngoại lai
    w = xu_ly_so.named_steps["cat_ngoai_lai"]
    X_dien = pd.DataFrame(xu_ly_so.named_steps["dien_thieu"].transform(X_sach[COT_SO]),
                          columns=COT_SO, index=X_sach.index)
    bang_cat = pd.DataFrame({
        "nguong_duoi_p1": w.nguong_duoi_, "nguong_tren_p99": w.nguong_tren_,
        "min_truoc": X_dien.min().values, "max_truoc": X_dien.max().values,
        "%_gia_tri_bi_cat": ((X_dien < w.nguong_duoi_) | (X_dien > w.nguong_tren_)).mean().values * 100,
    }, index=pd.Index(COT_SO, name="cot"))
    hang_so = bang_cat.index[bang_cat["nguong_duoi_p1"] == bang_cat["nguong_tren_p99"]].tolist()
    print("\nb) Cắt ngoại lai tại phân vị 1% và 99% (học từ tập huấn luyện). Bảng đầy đủ: results/nguong_cat_ngoai_lai.csv")
    print(bang_cat.sort_values("max_truoc", ascending=False).head(10).round(2).to_string())
    print(f"   Tỉ lệ giá trị bị cắt mỗi cột: {bang_cat['%_gia_tri_bi_cat'].min():.2f}% - "
          f"{bang_cat['%_gia_tri_bi_cat'].max():.2f}%; không xóa dòng nào.")
    print(f"   Cột thành hằng số sau khi cắt: {', '.join(hang_so) if hang_so else 'không có'}")
    luu_bang(bang_cat.round(3), "nguong_cat_ngoai_lai.csv")
    ve_ngoai_lai_truoc_sau(X_dien, w)

    # c) One-hot
    ohe = bo.named_transformers_["phan_loai"].named_steps["one_hot"]
    print("\nc) One-hot (nhóm chiếm < 1% số dòng huấn luyện được gộp thành cột '..._infrequent_sklearn'):")
    for c, nhom, hiem in zip(COT_PHAN_LOAI, ohe.categories_, ohe.infrequent_categories_):
        so_hiem = 0 if hiem is None else len(hiem)
        ghi_chu = f", gộp {so_hiem} nhóm hiếm: {', '.join(map(str, hiem))}" if so_hiem else ""
        print(f"   {c:<14} {len(nhom):>2} nhóm -> {len(nhom) - so_hiem + (so_hiem > 0):>2} cột{ghi_chu}")

    # d) Chuẩn hóa
    cot_chuan_hoa = X_xl[COT_SO].drop(columns=hang_so)
    print(f"\nd) Chuẩn hóa (StandardScaler) {cot_chuan_hoa.shape[1]} cột số: trung bình trong khoảng "
          f"[{cot_chuan_hoa.mean().min():.1e}, {cot_chuan_hoa.mean().max():.1e}], độ lệch chuẩn trong khoảng "
          f"[{cot_chuan_hoa.std(ddof=0).min():.3f}, {cot_chuan_hoa.std(ddof=0).max():.3f}]."
          " Cột nhị phân và one-hot giữ nguyên 0/1.")
    return X_xl


def ve_ngoai_lai_truoc_sau(X_dien, w):
    # 6 cột có ngoại lai rõ nhất ở bước khảo sát
    cot_ve = ["MonthlyRevenue", "MonthlyMinutes", "PercChangeMinutes", "RoamingCalls",
              "CustomerCareCalls", "UniqueSubs"]
    kieu_hop = {"orientation": "horizontal", "widths": 0.5, "patch_artist": True,
                "flierprops": {"marker": "o", "markersize": 2.5, "markerfacecolor": MAU_PHU,
                               "markeredgecolor": "none", "alpha": 0.35},
                "medianprops": {"color": MAU_CHU, "linewidth": 1.2},
                "whiskerprops": {"color": MAU_CHU_PHU}, "capprops": {"color": MAU_CHU_PHU}}
    fig, axes = plt.subplots(2, 3, figsize=(14, 5))
    for ax, c in zip(axes.flat, cot_ve):
        i = COT_SO.index(c)
        truoc = X_dien[c].to_numpy()
        sau = np.clip(truoc, w.nguong_duoi_[i], w.nguong_tren_[i])
        # Trước: râu tại phân vị 1% và 99% (= ngưỡng cắt) -> điểm ngoài râu là giá trị sẽ bị cắt.
        # Sau: râu tại min và max, sau khi cắt chính là hai ngưỡng.
        hop_truoc = ax.boxplot([truoc], positions=[2], whis=(1, 99), **kieu_hop)
        hop_sau = ax.boxplot([sau], positions=[1], whis=(0, 100), **kieu_hop)
        for hop, mau in ((hop_truoc, MAU_PHU), (hop_sau, MAU_CHINH)):
            hop["boxes"][0].set(facecolor=mau, alpha=0.35, edgecolor=mau)
        ax.set_yticks([1, 2], labels=["Sau", "Trước"])
        ax.set_title(f"{c}: giữ trong [{w.nguong_duoi_[i]:g}, {w.nguong_tren_[i]:g}]")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Cắt ngoại lai tại phân vị 1% và 99% học từ tập huấn luyện "
                 "(râu hộp = ngưỡng cắt; điểm ngoài râu = giá trị bị cắt)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    luu_hinh(fig, "05_ngoai_lai_truoc_sau.png")


def danh_gia_tuong_quan(X_xl, y, so_hien_thi=25):
    tieu_de("7. ĐÁNH GIÁ TƯƠNG QUAN (hệ số Spearman trên dữ liệu đã tiền xử lý của tập huấn luyện)")
    # Spearman dựa trên thứ hạng nên ít bị ảnh hưởng bởi phân phối lệch và ngoại lai;
    # với cột 0/1 nó trùng với hệ số Pearson (phi). Bỏ cột hằng số vì không tính được tương quan.
    X_xl = X_xl.loc[:, X_xl.std() > 0]

    # a) Tương quan giữa các đặc trưng số -> heatmap
    cot_so = [c for c in COT_SO if c in X_xl.columns]
    ma_tran = X_xl[cot_so].corr(method="spearman")
    ve = ma_tran.iloc[1:, :-1]          # bỏ hàng đầu và cột cuối (chỉ toàn ô bị che)
    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    sns.heatmap(ve, mask=np.triu(np.ones(ve.shape, dtype=bool), k=1), cmap=CMAP_TUONG_QUAN,
                vmin=-1, vmax=1, center=0, square=True, linewidths=0.4, linecolor="white",
                cbar_kws={"shrink": 0.6, "label": "Hệ số tương quan Spearman"}, ax=ax)
    ax.tick_params(labelsize=8)
    ax.grid(False)
    ax.set_title(f"Tương quan Spearman giữa {len(cot_so)} đặc trưng số (tập huấn luyện)")
    luu_hinh(fig, "06_heatmap_tuong_quan.png")

    tam_giac_tren = ma_tran.where(np.triu(np.ones(ma_tran.shape, dtype=bool), k=1)).stack()
    cap_cao = tam_giac_tren[tam_giac_tren.abs() >= 0.8].sort_values(key=abs, ascending=False)
    cap_cao = cap_cao.rename("spearman_r").rename_axis(["dac_trung_1", "dac_trung_2"])
    print(f"a) Có {len(cap_cao)} cặp đặc trưng số tương quan mạnh (|r| >= 0.8):")
    print(cap_cao.round(3).to_string())
    luu_bang(cap_cao.round(4).to_frame(), "cap_tuong_quan_cao.csv")

    # b) Tương quan của từng đặc trưng với nhãn
    r = X_xl.corrwith(y, method="spearman")
    bang = pd.DataFrame({"spearman_r": r, "abs_r": r.abs()}).sort_values("abs_r", ascending=False)
    bang.index.name = "dac_trung"
    luu_bang(bang.round(4), "tuong_quan_voi_nhan.csv")
    print(f"\nb) Tương quan với nhãn của {len(bang)} đặc trưng - 15 đặc trưng mạnh nhất:")
    print(bang.head(15).round(3).to_string())
    print(f"   |r| lớn nhất = {bang['abs_r'].max():.3f}; số đặc trưng có |r| < 0.01: {(bang['abs_r'] < 0.01).sum()}")

    top = bang.head(so_hien_thi).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 8))
    mau = np.where(top["spearman_r"] > 0, MAU_DUONG, MAU_AM)
    ax.barh(top.index, top["spearman_r"], height=0.6, color=mau)
    for i, gia_tri in enumerate(top["spearman_r"]):
        ax.text(gia_tri + (0.003 if gia_tri > 0 else -0.003), i, f"{gia_tri:+.3f}", va="center",
                ha="left" if gia_tri > 0 else "right", fontsize=8, color=MAU_CHU_PHU)
    gioi_han = top["spearman_r"].abs().max() * 1.3
    ax.set_xlim(-gioi_han, gioi_han)
    ax.axvline(0, color=MAU_TRUC, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Hệ số tương quan Spearman với nhãn (1 = rời bỏ)")
    ax.set_title(f"{so_hien_thi} đặc trưng có tương quan với nhãn mạnh nhất (tập huấn luyện)")
    ax.legend(handles=[Patch(color=MAU_DUONG, label="Dương: giá trị càng lớn càng dễ rời bỏ"),
                       Patch(color=MAU_AM, label="Âm: giá trị càng lớn càng ít rời bỏ")],
              loc="lower right")
    luu_hinh(fig, "07_tuong_quan_voi_nhan.png")


def main():
    tao_thu_muc()
    df = doc_du_lieu()
    holdout = doc_du_lieu(TEP_HOLDOUT)
    X, y = tach_X_y(df)
    X_train, _, y_train, y_test = chia_train_test(X, y)   # X_test không dùng trong EDA
    X_train_sach = lam_sach(X_train)

    # Tiêu chí 1: thu thập, trực quan hóa dữ liệu
    mo_ta_nguon_va_cot(df, holdout)
    ve_phan_bo_nhan(y, y_train, y_test)
    ve_dac_trung_so_theo_nhan(X_train_sach, y_train)
    ve_dac_trung_phan_loai_theo_nhan(X_train_sach, y_train)
    # Tiêu chí 2: tiền xử lý, đánh giá tương quan
    ve_gia_tri_thieu(X_train, y_train)
    X_xl = tien_xu_ly_va_bao_cao(X_train, X_train_sach)
    danh_gia_tuong_quan(X_xl, y_train)
    print("\nHoàn tất: biểu đồ trong figures/, bảng trong results/.")


if __name__ == "__main__":
    main()
