# -*- coding: utf-8 -*-
"""
scratch_logreg.py - BƯỚC 5: LOGISTIC REGRESSION CÀI ĐẶT TỪ ĐẦU BẰNG NUMPY, SO SÁNH VỚI SCIKIT-LEARN

Theo cách làm của giảng viên: hiểu ý tưởng -> đọc, chạy code from scratch -> code dùng thư viện ->
áp dụng cho dữ liệu của nhóm. Cấu hình giống Logistic Regression trong train.py: C = 1,
class_weight="balanced", điều chuẩn L2.

Ký hiệu (theo slide bài 02):
  x_i     : vectơ đặc trưng của khách hàng i, thêm x_i0 = 1 để nhân với hệ số tự do θ_0 (intercept)
  y_i     : nhãn, 1 = rời bỏ, 0 = ở lại
  θ       : vectơ tham số; θ_0 là intercept, θ_1..θ_d là hệ số của d đặc trưng
  h_θ(x)  : xác suất dự đoán rời bỏ, h_θ(x) = g(θᵀx) với g là hàm sigmoid
  J(θ)    : hàm mất mát (BCE có trọng số lớp + điều chuẩn L2)
  α       : tốc độ học (learning rate);   λ: hệ số điều chuẩn L2
  n       : số mẫu huấn luyện;   s_i: trọng số lớp của mẫu i, s_i = n / (2·n_{y_i}) ("balanced")

Dữ liệu (chống rò rỉ):
  - Tập huấn luyện 80% của train.py được chia tiếp: 80% sub-train / 20% validation (phân tầng).
  - Bộ tiền xử lý trong common.py CHỈ fit trên sub-train, rồi mới áp dụng cho validation.
  - Tập kiểm tra KHÔNG được dùng (đã dùng một lần duy nhất trong train.py).
Kết quả: results/scratch_logreg_so_sanh.csv, results/scratch_logreg_he_so.csv,
         figures/16_scratch_logreg.png
"""
import time

# Import common TRƯỚC matplotlib: common chuyển thư mục cache của matplotlib sang ổ D
from common import (COT_PHAN_LOAI, RANDOM_STATE, THU_MUC_HINH, THU_MUC_KET_QUA, doc_va_chia, lam_sach,
                    tao_bo_tien_xu_ly, tao_thu_muc)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

plt.switch_backend("Agg")  # chỉ lưu hình ra tệp, không mở cửa sổ

C = 1.0                 # tham số C của scikit-learn (giống Logistic Regression trong train.py)
SO_VONG = 10000         # số vòng lặp gradient descent
MAU_NUMPY, MAU_SKLEARN, MAU_PHU = "#2a78d6", "#eb6834", "#898781"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
    "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e", "legend.frameon": False,
})


def tieu_de(noi_dung):
    print("\n" + "=" * 100 + f"\n{noi_dung}\n" + "=" * 100, flush=True)


# ============================ 1. CÁC HÀM CỦA LOGISTIC REGRESSION ============================
def sigmoid(z):
    """Hàm sigmoid:  g(z) = 1 / (1 + e^(-z)),  luôn nằm trong khoảng (0, 1)."""
    z = np.clip(z, -30, 30)          # tránh tràn số e^(-z) khi |z| rất lớn (g(±30) đã ≈ 1 hoặc 0)
    return 1.0 / (1.0 + np.exp(-z))


def h_theta(X, theta):
    """Giả thuyết:  h_θ(x) = g(θᵀx) = g(θ_0·1 + θ_1·x_1 + ... + θ_d·x_d)   (X đã có cột x_0 = 1)."""
    return sigmoid(X @ theta)


def ham_mat_mat(theta, X, y, s, lam):
    """Hàm mất mát BCE có trọng số lớp + điều chuẩn L2 (KHÔNG phạt θ_0):
        J(θ) = (1/n) Σ_i s_i [ -y_i·log h_θ(x_i) - (1 - y_i)·log(1 - h_θ(x_i)) ]  +  (λ/2) Σ_{j=1..d} θ_j²"""
    h = np.clip(h_theta(X, theta), 1e-12, 1 - 1e-12)          # tránh log(0)
    bce = np.mean(s * (-y * np.log(h) - (1 - y) * np.log(1 - h)))
    return bce + lam / 2 * np.sum(theta[1:] ** 2)


def gradient(theta, X, y, s, lam):
    """Gradient của J(θ):
        ∂J/∂θ_0 = (1/n) Σ_i s_i (h_θ(x_i) - y_i)
        ∂J/∂θ_j = (1/n) Σ_i s_i (h_θ(x_i) - y_i)·x_ij  +  λ·θ_j          (j = 1..d)
    Dạng ma trận:  ∇J(θ) = (1/n) Xᵀ [ s ⊙ (h_θ(X) - y) ]  +  λ·θ̃,   θ̃ = θ nhưng θ̃_0 = 0."""
    grad = X.T @ (s * (h_theta(X, theta) - y)) / len(y)
    grad[1:] += lam * theta[1:]
    return grad


def gradient_descent(X, y, s, lam, alpha, so_vong, ghi_moi=10, luu_tai=()):
    """Gradient descent, bắt đầu từ θ = 0 và lặp:   θ := θ - α·∇J(θ)
    Trả về θ cuối cùng, lịch sử J(θ) (ghi lại sau mỗi ghi_moi vòng) và các θ lưu tại những vòng trong luu_tai."""
    theta = np.zeros(X.shape[1])
    lich_su, cac_theta = [(0, ham_mat_mat(theta, X, y, s, lam))], {}
    for vong in range(1, so_vong + 1):
        theta = theta - alpha * gradient(theta, X, y, s, lam)        # bước cập nhật tham số
        if vong % ghi_moi == 0:
            lich_su.append((vong, ham_mat_mat(theta, X, y, s, lam)))
        if vong in luu_tai:
            cac_theta[vong] = theta.copy()
    return theta, np.array(lich_su), cac_theta


def kiem_tra_gradient(X, y, s, lam, so_tham_so=5, eps=1e-6):
    """So gradient giải tích với gradient số (sai phân trung tâm) tại một θ ngẫu nhiên:
        ∂J/∂θ_j ≈ [ J(θ + ε·e_j) - J(θ - ε·e_j) ] / (2ε)
    Sai số tương đối rất nhỏ (cỡ 1e-7 trở xuống) nghĩa là hàm gradient() cài đặt đúng công thức."""
    rng = np.random.default_rng(RANDOM_STATE)
    theta = rng.normal(0, 0.1, X.shape[1])
    grad = gradient(theta, X, y, s, lam)
    sai_so = []
    for j in rng.choice(X.shape[1], so_tham_so, replace=False):
        e = np.zeros_like(theta)
        e[j] = eps
        grad_so = (ham_mat_mat(theta + e, X, y, s, lam) - ham_mat_mat(theta - e, X, y, s, lam)) / (2 * eps)
        sai_so.append(abs(grad[j] - grad_so) / max(abs(grad[j]) + abs(grad_so), 1e-12))
    return max(sai_so)


# ============================ 2. DỮ LIỆU ============================
def chuan_bi_du_lieu():
    """Chia tập huấn luyện thành sub-train / validation; fit bộ tiền xử lý CHỈ trên sub-train."""
    X_train, _, y_train, _ = doc_va_chia()           # "_" = tập kiểm tra, không dùng trong tệp này
    X_a, X_b, y_a, y_b = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train,
                                          random_state=RANDOM_STATE)
    bo = tao_bo_tien_xu_ly().fit(lam_sach(X_a))
    ten = bo.get_feature_names_out()
    A_a, A_b = bo.transform(lam_sach(X_a)), bo.transform(lam_sach(X_b))
    return A_a, A_b, y_a.to_numpy(dtype=float), y_b.to_numpy(dtype=float), ten


def trong_so_lop(y):
    """class_weight="balanced":  s_i = n / (2·n_{y_i}),  n_{y_i} là số mẫu cùng lớp với mẫu i."""
    n, n_1 = len(y), y.sum()
    return np.where(y == 1, n / (2 * n_1), n / (2 * (n - n_1)))


def chuan_hoa_nhom_one_hot(theta, ten):
    """Trong mỗi nhóm one-hot, tổng các cột luôn bằng 1 = cột x_0 ("bẫy biến giả"): cộng hằng số c vào
    θ_0 và trừ c khỏi mọi hệ số của nhóm thì h_θ(x) không đổi. Đưa về dạng tổng hệ số mỗi nhóm = 0
    (đúng dạng nghiệm của L2 khi không phạt θ_0) để so sánh hệ số của hai cách cài đặt công bằng."""
    theta = theta.copy()
    for cot in COT_PHAN_LOAI:
        vi_tri = [j + 1 for j, t in enumerate(ten) if t.startswith(cot + "_")]   # +1 vì θ_0 đứng đầu
        trung_binh = theta[vi_tri].mean()
        theta[vi_tri] -= trung_binh
        theta[0] += trung_binh
    return theta


def do_do(y, xac_suat, s):
    """Các chỉ số trên tập validation: ROC-AUC, BCE có trọng số, Precision/Recall/F1 tại ngưỡng 0.5."""
    du_doan = (xac_suat >= 0.5).astype(int)
    p = np.clip(xac_suat, 1e-12, 1 - 1e-12)
    return {"ROC-AUC (validation)": roc_auc_score(y, xac_suat),
            "BCE có trọng số (validation)": np.mean(s * (-y * np.log(p) - (1 - y) * np.log(1 - p))),
            "Precision tại 0.5": precision_score(y, du_doan), "Recall tại 0.5": recall_score(y, du_doan),
            "F1 tại 0.5": f1_score(y, du_doan)}


# ============================ 3. CHƯƠNG TRÌNH CHÍNH ============================
def main():
    tao_thu_muc()
    tieu_de("1. DỮ LIỆU: sub-train / validation tách từ tập huấn luyện (tập kiểm tra không dùng)")
    A_tr, A_val, y_tr, y_val, ten = chuan_bi_du_lieu()
    X_tr = np.c_[np.ones(len(A_tr)), A_tr]            # thêm cột x_0 = 1 cho θ_0
    X_val = np.c_[np.ones(len(A_val)), A_val]
    n = len(y_tr)
    s_tr, s_val = trong_so_lop(y_tr), trong_so_lop(y_val)
    # Quy đổi hàm mục tiêu: scikit-learn tối thiểu  (1/2)||θ_{1..d}||² + C·Σ_i s_i·BCE_i  (không phạt θ_0).
    # Chia cả biểu thức cho C·n được  (1/n)·Σ_i s_i·BCE_i + (λ/2)||θ_{1..d}||²  = J(θ)  với  λ = 1/(C·n).
    # (Nếu slide viết số hạng điều chuẩn dạng (λ'/2n)·Σθ_j² thì λ' = λ·n = 1/C.)
    lam = 1 / (C * n)
    print(f"sub-train: {n:,} mẫu | validation: {len(y_val):,} mẫu | d = {A_tr.shape[1]} đặc trưng (+ x_0 = 1)")
    print(f"Trọng số lớp: s = {s_tr[y_tr == 0][0]:.4f} (ở lại), {s_tr[y_tr == 1][0]:.4f} (rời bỏ)")
    print(f"λ = 1/(C·n) = 1/({C:g}·{n:,}) = {lam:.3e}")

    tieu_de("2. KIỂM TRA GRADIENT (so với gradient số trên 2,000 mẫu)")
    chon = np.random.default_rng(RANDOM_STATE).choice(n, 2000, replace=False)
    sai_so = kiem_tra_gradient(X_tr[chon], y_tr[chon], s_tr[chon], lam)
    print(f"Sai số tương đối lớn nhất giữa gradient giải tích và gradient số: {sai_so:.2e} "
          f"-> {'ĐÚNG' if sai_so < 1e-5 else 'CẦN KIỂM TRA LẠI'}")

    tieu_de("3. GRADIENT DESCENT BẰNG NUMPY")
    # Chọn α: độ cong của J(θ) bị chặn trên bởi L = (1/4)·max(s)·σ_max(X)²/n + λ (vì h(1-h) ≤ 1/4).
    # Với α = 1/L, J(θ) chắc chắn giảm sau mỗi bước; thêm α nhỏ hơn 10 lần để so sánh tốc độ hội tụ.
    L = 0.25 * s_tr.max() * np.linalg.norm(X_tr, 2) ** 2 / n + lam
    alpha = 1 / L
    print(f"L = {L:.3f} -> α = 1/L = {alpha:.4f}")
    bat_dau = time.time()
    theta_np, lich_su, cac_theta = gradient_descent(X_tr, y_tr, s_tr, lam, alpha, SO_VONG,
                                                    luu_tai=(1000, 2000, 5000, SO_VONG))
    thoi_gian_np = time.time() - bat_dau
    _, lich_su_cham, _ = gradient_descent(X_tr, y_tr, s_tr, lam, alpha / 10, SO_VONG // 5)
    print(f"{SO_VONG:,} vòng lặp trong {thoi_gian_np:.1f} giây: J(θ) = {lich_su[0, 1]:.6f} -> {lich_su[-1, 1]:.6f}, "
          f"||∇J(θ)|| = {np.linalg.norm(gradient(theta_np, X_tr, y_tr, s_tr, lam)):.2e}")

    tieu_de("4. SCIKIT-LEARN: LogisticRegression(C=1, class_weight='balanced'), cùng hàm mục tiêu")
    bat_dau = time.time()
    sk = LogisticRegression(C=C, class_weight="balanced", max_iter=10000, tol=1e-10).fit(A_tr, y_tr)
    thoi_gian_sk = time.time() - bat_dau
    theta_sk = np.r_[sk.intercept_, sk.coef_[0]]
    J_sk = ham_mat_mat(theta_sk, X_tr, y_tr, s_tr, lam)
    print(f"lbfgs hội tụ sau {sk.n_iter_[0]} vòng, {thoi_gian_sk:.1f} giây: J(θ) = {J_sk:.6f}, "
          f"||∇J(θ)|| = {np.linalg.norm(gradient(theta_sk, X_tr, y_tr, s_tr, lam)):.2e}")

    tieu_de("5. SO SÁNH HAI CÁCH CÀI ĐẶT")
    p_np, p_sk = h_theta(X_val, theta_np), sk.predict_proba(A_val)[:, 1]
    lech_tho = np.abs(theta_np - theta_sk)
    lech_chuan = np.abs(chuan_hoa_nhom_one_hot(theta_np, ten) - chuan_hoa_nhom_one_hot(theta_sk, ten))
    ten_theta = np.array(["θ_0 (intercept)", *ten])
    bang = pd.DataFrame({
        "NumPy (gradient descent)": {"J(θ) trên sub-train": lich_su[-1, 1], "Số vòng lặp": SO_VONG,
                                     "Thời gian (giây)": thoi_gian_np, **do_do(y_val, p_np, s_val)},
        "scikit-learn (lbfgs)": {"J(θ) trên sub-train": J_sk, "Số vòng lặp": int(sk.n_iter_[0]),
                                 "Thời gian (giây)": thoi_gian_sk, **do_do(y_val, p_sk, s_val)}})
    print(bang.round(6).to_string())
    tuong_quan = np.corrcoef(p_np, p_sk)[0, 1]
    print(f"\nTương quan giữa xác suất dự đoán của hai cách trên validation: {tuong_quan:.6f}; "
          f"lệch xác suất lớn nhất = {np.abs(p_np - p_sk).max():.4f}, trung bình = {np.abs(p_np - p_sk).mean():.5f}")
    print(f"Độ lệch hệ số lớn nhất |θ_NumPy - θ_sklearn|: {lech_tho.max():.4f} (tại {ten_theta[lech_tho.argmax()]})")
    print(f"Sau khi quy chuẩn tổng hệ số mỗi nhóm one-hot = 0: {lech_chuan.max():.4f} "
          f"(tại {ten_theta[lech_chuan.argmax()]})")

    # ---------------- Giải thích độ lệch hệ số bằng số liệu ----------------
    # (1) Độ lệch giảm dần khi chạy thêm vòng lặp -> gradient descent đang tiến về nghiệm của scikit-learn
    print("\nĐộ lệch hệ số (đã quy chuẩn nhóm one-hot) giảm dần khi chạy thêm vòng lặp:")
    for vong, th in cac_theta.items():
        lech = np.abs(chuan_hoa_nhom_one_hot(th, ten) - chuan_hoa_nhom_one_hot(theta_sk, ten))
        print(f"  sau {vong:>6,} vòng: lệch lớn nhất {lech.max():.4f} (tại {ten_theta[lech.argmax()]}), "
              f"tương quan xác suất trên validation {np.corrcoef(h_theta(X_val, th), p_sk)[0, 1]:.6f}")

    # (2) Độ cong của J(θ) = ma trận Hessian:  H = (1/n) Σ_i s_i·h_θ(x_i)·(1 - h_θ(x_i))·x_i·x_iᵀ + λ (trừ θ_0)
    #     Theo một hướng có độ cong μ, gradient descent chỉ giảm sai lệch e ≈ 2.7 lần sau mỗi 1/(α·μ) vòng.
    h_sk = h_theta(X_tr, theta_sk)
    trong_so_cong = s_tr * h_sk * (1 - h_sk)
    do_cong = trong_so_cong @ (X_tr ** 2) / n + lam            # đường chéo của H:  ∂²J/∂θ_j²
    tuong_quan_dt = np.nan_to_num(np.corrcoef(A_tr, rowvar=False))
    np.fill_diagonal(tuong_quan_dt, 0)
    print(f"\n5 hệ số lệch nhiều nhất sau {SO_VONG:,} vòng (độ cong trung vị của mọi hệ số: {np.median(do_cong):.1e}):")
    for j in np.argsort(-lech_chuan)[:5]:
        mo_ta = f"  {ten_theta[j]:<24} lệch {lech_chuan[j]:.4f} | độ cong ∂²J/∂θ_j² = {do_cong[j]:.1e}"
        if j > 0:
            k = np.abs(tuong_quan_dt[j - 1]).argmax()
            mo_ta += (f" | dòng có x_j ≠ 0: {(A_tr[:, j - 1] != 0).mean():.1%} | tương quan mạnh nhất: "
                      f"{ten[k]} (r = {tuong_quan_dt[j - 1, k]:+.2f})")
        print(mo_ta)

    # (3) Cặp cột lệch nhiều nhất và cột tương quan mạnh nhất với nó: độ cong theo hướng chậm nhất của cặp
    j = next(i for i in np.argsort(-lech_chuan) if i > 0)
    k = np.abs(tuong_quan_dt[j - 1]).argmax() + 1
    cap = [j, k]
    H_cap = (X_tr[:, cap] * trong_so_cong[:, None]).T @ X_tr[:, cap] / n + lam * np.eye(2)
    mu_min = np.linalg.eigvalsh(H_cap)[0]
    mo_ta_cap = f"\nCặp {ten_theta[j]} và {ten_theta[k]}: "
    if set(np.unique(X_tr[:, cap])) <= {0.0, 1.0}:                 # cả hai đều là cột 0/1
        co_j = X_tr[:, j] == 1
        mo_ta_cap += f"{X_tr[co_j, k].mean():.0%} dòng có {ten_theta[j]} = 1 cũng có {ten_theta[k]} = 1; "
    print(mo_ta_cap + f"độ cong theo hướng chậm nhất của cặp chỉ {mu_min:.1e} (xét riêng {ten_theta[j]}: "
          f"{do_cong[j]:.1e})\n  -> sai lệch giảm e lần sau khoảng {1 / (alpha * mu_min):,.0f} vòng; sau {SO_VONG:,} "
          f"vòng vẫn còn khoảng {np.exp(-SO_VONG * alpha * mu_min):.0%} sai lệch ban đầu theo hướng đó.")

    print("\nGiải thích:")
    if lech_tho.max() > 2 * lech_chuan.max():
        print("  - Bẫy biến giả: mỗi nhóm one-hot có tổng các cột = 1 = cột x_0, nên nhiều bộ θ cho cùng h_θ(x).\n"
              "    L2 chọn bộ có tổng hệ số mỗi nhóm = 0, nhưng gradient descent tới đó rất chậm; quy chuẩn nhóm\n"
              "    one-hot đã loại bỏ phần lệch này.")
    print("  - Cột 0/1 rất hiếm (ít dòng có x_j = 1) có độ cong nhỏ: thay đổi θ_j gần như không làm J(θ) thay đổi,\n"
          "    nên gradient theo θ_j rất nhỏ và gradient descent hội tụ chậm theo hướng đó.\n"
          "  - Nếu hai cột như vậy lại chồng lên nhau / tương quan với nhau, có thể chuyển trọng số qua lại giữa\n"
          "    chúng mà J(θ) gần như không đổi ('thung lũng' dài và nông): độ cong theo hướng này còn nhỏ hơn,\n"
          "    nên đây là hướng gradient descent đi chậm nhất. Nhờ L2, nghiệm vẫn duy nhất.\n"
          "  - lbfgs của scikit-learn dùng thông tin độ cong (xấp xỉ ma trận Hessian) nên hội tụ sau ít vòng.\n"
          f"  => Hệ số lệch nhẹ ở vài cột hiếm nhưng xác suất dự đoán gần như trùng nhau (tương quan {tuong_quan:.5f},\n"
          f"     ROC-AUC {roc_auc_score(y_val, p_np):.4f} so với {roc_auc_score(y_val, p_sk):.4f}): hai cách cài đặt "
          "cho cùng một mô hình.")

    # Lưu bảng kết quả
    bang.loc["Tương quan xác suất dự đoán (validation)"] = [tuong_quan, tuong_quan]
    bang.loc["Độ lệch hệ số lớn nhất (thô)"] = [lech_tho.max(), lech_tho.max()]
    bang.loc["Độ lệch hệ số lớn nhất (đã quy chuẩn one-hot)"] = [lech_chuan.max(), lech_chuan.max()]
    bang.index.name = "chi_so"
    bang.round(6).to_csv(THU_MUC_KET_QUA / "scratch_logreg_so_sanh.csv", encoding="utf-8-sig")
    pd.DataFrame({"theta_numpy": theta_np, "theta_sklearn": theta_sk, "lech": theta_np - theta_sk,
                  "theta_numpy_quy_chuan": chuan_hoa_nhom_one_hot(theta_np, ten),
                  "theta_sklearn_quy_chuan": chuan_hoa_nhom_one_hot(theta_sk, ten)},
                 index=pd.Index(ten_theta, name="tham_so")).round(6).to_csv(
        THU_MUC_KET_QUA / "scratch_logreg_he_so.csv", encoding="utf-8-sig")
    print("\n  -> Đã lưu results/scratch_logreg_so_sanh.csv và results/scratch_logreg_he_so.csv")

    # Biểu đồ: (a) hội tụ của J(θ), (b) hệ số, (c) xác suất dự đoán
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))
    for ls, mau, nhan in ((lich_su, MAU_NUMPY, f"α = 1/L = {alpha:.3f}"),
                          (lich_su_cham, MAU_PHU, f"α = 1/(10L) = {alpha / 10:.4f}")):
        ax1.plot(ls[:, 0], np.maximum(ls[:, 1] - J_sk, 1e-12), color=mau, linewidth=2, label=nhan)
    ax1.set_yscale("log")
    ax1.set(xlabel="Số vòng lặp", ylabel="J(θ) - J(θ_sklearn)  (thang log)",
            title="a) Gradient descent: J(θ) giảm dần về giá trị của scikit-learn")
    ax1.legend(loc="upper right")
    gioi_han = np.abs(np.r_[theta_np, theta_sk]).max() * 1.05
    ax2.plot([-gioi_han, gioi_han], [-gioi_han, gioi_han], color=MAU_PHU, linewidth=1, linestyle="--")
    ax2.scatter(theta_sk, theta_np, s=14, color=MAU_PHU, alpha=0.6, label="Hệ số thô")
    ax2.scatter(chuan_hoa_nhom_one_hot(theta_sk, ten), chuan_hoa_nhom_one_hot(theta_np, ten), s=14,
                color=MAU_NUMPY, label="Sau khi quy chuẩn nhóm one-hot")
    ax2.set(xlabel="θ của scikit-learn", ylabel="θ của NumPy",
            title=f"b) Hệ số: lệch lớn nhất {lech_tho.max():.3f} (thô), {lech_chuan.max():.3f} (quy chuẩn)")
    ax2.legend(loc="upper left")
    ax3.plot([0, 1], [0, 1], color=MAU_PHU, linewidth=1, linestyle="--")
    ax3.scatter(p_sk, p_np, s=4, color=MAU_NUMPY, alpha=0.25)
    ax3.set(xlabel="h_θ(x) của scikit-learn", ylabel="h_θ(x) của NumPy", xlim=(0, 1), ylim=(0, 1),
            title=f"c) Xác suất dự đoán trên validation: tương quan {tuong_quan:.4f}")
    fig.tight_layout()
    fig.savefig(THU_MUC_HINH / "16_scratch_logreg.png", bbox_inches="tight")
    plt.close(fig)
    print("  -> Đã lưu figures/16_scratch_logreg.png")


if __name__ == "__main__":
    main()
