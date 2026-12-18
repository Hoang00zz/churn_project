# -*- coding: utf-8 -*-
"""
svm.py - BƯỚC 6: SUPPORT VECTOR MACHINE (SVM), THEO BÀI GIẢNG TUẦN 2 (KNN - SVM)

Chạy SAU train.py:  python svm.py
Bài giảng dùng SVC(kernel='rbf', C=1, gamma='scale') sau khi chuẩn hóa bằng StandardScaler. Ở đây nhóm:
  1. So sánh kernel linear và rbf, thử C = 0.1 / 1 / 10 trên mẫu 8,000 khách.
  2. Tăng dần số khách dùng để học, xem ROC-AUC và thời gian huấn luyện thay đổi thế nào.
  3. Đưa SVM rbf vào cross-validation 5-fold, dùng ĐÚNG các fold của 5 thuật toán trong train.py.
Dữ liệu: dùng cùng bộ sub-train / validation với train.py mục 10-11; tập kiểm tra không dùng.
SVC không cho xác suất nếu không bật probability=True (chậm hơn nhiều), nên nhóm dùng decision_function:
khoảng cách có dấu tới siêu phẳng. ROC-AUC chỉ cần thứ tự xếp hạng nên vẫn tính được.
Kết quả: results/svm_kernel_C.csv, results/svm_theo_so_mau.csv, results/svm_cv_5fold.csv,
         figures/20_svm.png
"""
import time

from common import RANDOM_STATE, THU_MUC_KET_QUA, doc_va_chia, tao_pipeline, tao_thu_muc
import train as T

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

MAU_SVM = "#7b5cd6"
SO_MAU_THU = 8000
CAC_C = [0.1, 1, 10]
CAC_SO_MAU = [2000, 5000, 10000, 20000, None]          # None = toàn bộ sub-train


def tao_svm(kernel="rbf", C=1.0):
    return SVC(kernel=kernel, C=C, gamma="scale", class_weight="balanced")


def lay_mau(y, n):
    """Chỉ số của n khách lấy ngẫu nhiên có phân tầng (giữ tỉ lệ rời bỏ)."""
    if n is None or n >= len(y):
        return np.arange(len(y))
    chi_so, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=RANDOM_STATE)
    return chi_so


def hoc_va_cham(svm, A_a, y_a, A_b, y_b):
    bat_dau = time.time()
    svm.fit(A_a, y_a)
    thoi_gian = time.time() - bat_dau
    auc = roc_auc_score(y_b, svm.decision_function(A_b))
    return auc, thoi_gian, int(svm.n_support_.sum())


def thu_kernel_va_C(A_a, y_a, A_b, y_b):
    T.tieu_de("1. KERNEL VÀ THAM SỐ C (mẫu 8,000 khách, chấm trên validation)")
    chi_so = lay_mau(y_a, SO_MAU_THU)
    dong = []
    for kernel in ["linear", "rbf"]:
        for C in CAC_C:
            auc, giay, so_sv = hoc_va_cham(tao_svm(kernel, C), A_a[chi_so], y_a[chi_so], A_b, y_b)
            dong.append({"kernel": kernel, "C": C, "roc_auc_validation": auc, "thoi_gian_hoc_s": giay,
                         "so_vecto_ho_tro": so_sv, "ti_le_vecto_ho_tro": so_sv / len(chi_so)})
            print(f"  kernel={kernel:<6} C={C:<4} AUC={auc:.4f}  {giay:.1f}s  vectơ hỗ trợ={so_sv}")
    bang = pd.DataFrame(dong)
    T.luu_bang(bang.round(4).set_index(["kernel", "C"]), "svm_kernel_C.csv")
    return bang


def thu_so_mau(A_a, y_a, A_b, y_b):
    T.tieu_de("2. SỐ KHÁCH DÙNG ĐỂ HỌC (kernel rbf, C = 1)")
    dong = []
    for n in CAC_SO_MAU:
        chi_so = lay_mau(y_a, n)
        auc, giay, so_sv = hoc_va_cham(tao_svm(), A_a[chi_so], y_a[chi_so], A_b, y_b)
        dong.append({"so_khach_hoc": len(chi_so), "roc_auc_validation": auc, "thoi_gian_hoc_s": giay,
                     "ti_le_vecto_ho_tro": so_sv / len(chi_so)})
        print(f"  {len(chi_so):>6} khách: AUC={auc:.4f}  {giay:.1f}s  vectơ hỗ trợ={so_sv / len(chi_so):.1%}")
    bang = pd.DataFrame(dong)
    T.luu_bang(bang.round(4).set_index("so_khach_hoc"), "svm_theo_so_mau.csv")
    return bang


def cv_5_fold(X, y):
    """Cùng 5 fold (T.CV) và cùng pipeline tiền xử lý với 5 thuật toán trong train.py."""
    T.tieu_de("3. CROSS-VALIDATION 5-FOLD (kernel rbf, C = 1, toàn bộ mỗi fold)")
    diem = np.zeros(len(y))
    auc_tung_fold = []
    bat_dau = time.time()
    for i, (hoc, cham) in enumerate(T.CV.split(X, y), 1):
        pipe = tao_pipeline(tao_svm()).fit(X.iloc[hoc], y.iloc[hoc])
        diem[cham] = pipe.decision_function(X.iloc[cham])
        auc_tung_fold.append(roc_auc_score(y.iloc[cham], diem[cham]))
        print(f"  fold {i}: AUC={auc_tung_fold[-1]:.4f}  ({time.time() - bat_dau:.0f}s)", flush=True)
    auc_tung_fold = np.array(auc_tung_fold)
    nguong = T.chon_nguong_f1(y, diem)                # ngưỡng trên thang decision_function, không phải xác suất
    bang = pd.DataFrame([{"mo_hinh": "SVM (rbf)", "roc_auc": auc_tung_fold.mean(),
                          "roc_auc_std": auc_tung_fold.std(), "nguong_toi_uu_f1": nguong,
                          **T.do_do(y, diem, nguong), "thoi_gian_s": time.time() - bat_dau,
                          **{f"auc_fold_{i}": a for i, a in enumerate(auc_tung_fold, 1)}}]).set_index("mo_hinh")
    T.luu_bang(bang.round(4), "svm_cv_5fold.csv")
    print(bang.round(4).T.to_string())
    return bang


def ve_hinh(bang_kc, bang_n, bang_cv):
    fig, truc = plt.subplots(2, 2, figsize=(9.5, 7))
    (ax1, ax2), (ax3, ax4) = truc

    vi_tri = np.arange(len(CAC_C))
    for j, (kernel, mau) in enumerate([("linear", T.MAU_PHU), ("rbf", MAU_SVM)]):
        dl = bang_kc[bang_kc["kernel"] == kernel]
        ax1.bar(vi_tri + (j - 0.5) * 0.36, dl["roc_auc_validation"] - 0.5, bottom=0.5, width=0.34,
                color=mau, label=f"kernel = {kernel}")
        for x, a in zip(vi_tri + (j - 0.5) * 0.36, dl["roc_auc_validation"]):
            ax1.text(x, a + 0.002, f"{a:.3f}", ha="center", fontsize=8, color=T.MAU_CHU_PHU)
    ax1.set(xticks=vi_tri, xticklabels=[f"C = {c:g}" for c in CAC_C], ylim=(0.5, 0.66),
            ylabel="ROC-AUC validation", title=f"a) Kernel và C (học trên {SO_MAU_THU:,} khách)")
    ax1.legend(loc="upper left")

    ax2.plot(bang_n["so_khach_hoc"], bang_n["roc_auc_validation"], marker="o", color=MAU_SVM, linewidth=2)
    for x, a in zip(bang_n["so_khach_hoc"], bang_n["roc_auc_validation"]):
        ax2.annotate(f"{a:.3f}", (x, a), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax2.set(xlabel="Số khách dùng để học", ylabel="ROC-AUC validation",
            title="b) Học trên nhiều khách hơn thì xếp hạng tốt hơn")
    ax2.margins(y=0.15)

    ax3.plot(bang_n["so_khach_hoc"], bang_n["thoi_gian_hoc_s"], marker="o", color=T.MAU_PHU, linewidth=2)
    for x, s in zip(bang_n["so_khach_hoc"], bang_n["thoi_gian_hoc_s"]):
        ax3.annotate(f"{s:.1f}s" if s < 10 else f"{s:.0f}s", (x, s), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax3.set(xlabel="Số khách dùng để học", ylabel="Thời gian huấn luyện (giây)",
            title="c) ... nhưng thời gian tăng nhanh hơn số khách")
    ax3.margins(y=0.12)

    bang_5 = pd.read_csv(THU_MUC_KET_QUA / "so_sanh_5_thuat_toan.csv", index_col=0, encoding="utf-8-sig")
    bang_5 = bang_5.loc[list(T.MAU_MO_HINH), ["roc_auc", "roc_auc_std"]]
    bang_6 = pd.concat([bang_5, bang_cv[["roc_auc", "roc_auc_std"]]]).sort_values("roc_auc")
    mau = [T.MAU_MO_HINH.get(t, MAU_SVM) for t in bang_6.index]
    ax4.barh(bang_6.index, bang_6["roc_auc"] - 0.5, left=0.5, height=0.55, color=mau,
             xerr=bang_6["roc_auc_std"], error_kw={"ecolor": T.MAU_CHU_PHU, "elinewidth": 1, "capsize": 3})
    for i, (a, s) in enumerate(zip(bang_6["roc_auc"], bang_6["roc_auc_std"])):
        ax4.text(a + s + 0.003, i, f"{a:.3f}", va="center", fontsize=8.5, color=T.MAU_CHU_PHU)
    T.truc_auc(ax4, bang_6["roc_auc"] + bang_6["roc_auc_std"] + 0.02)
    ax4.set_title("d) ROC-AUC 5-fold, cùng các fold, cấu hình ban đầu")
    fig.tight_layout()
    T.luu_hinh(fig, "20_svm.png")


def main():
    bat_dau = time.time()
    tao_thu_muc()
    X, _, y, _ = doc_va_chia()                          # chỉ dùng tập huấn luyện
    _, _, y_a, y_b, _, A_a, A_b = T.du_lieu_sub_train(X, y)
    y_a, y_b = np.asarray(y_a), np.asarray(y_b)
    bang_kc = thu_kernel_va_C(A_a, y_a, A_b, y_b)
    bang_n = thu_so_mau(A_a, y_a, A_b, y_b)
    bang_cv = cv_5_fold(X, y)
    ve_hinh(bang_kc, bang_n, bang_cv)
    print(f"\nHoàn tất sau {(time.time() - bat_dau) / 60:.1f} phút.")


if __name__ == "__main__":
    main()
