"""Nâng cấp: thêm mô hình thứ 6 - Gradient Boosting (HistGradientBoostingClassifier) + đặc trưng nghiệp vụ.

Chạy SAU train.py:  python nang_cap_hgb.py
- Giữ nguyên kết quả của 5 thuật toán gốc (không huấn luyện lại).
- Chọn cấu hình bằng CV 5-fold trên tập huấn luyện (cùng các fold với train.py).
- Tập kiểm tra chỉ được dùng MỘT lần, ở bước đánh giá cuối.
- Ghi đè mô hình cuối (models/mo_hinh_churn.joblib) bằng HGB; bản RF cũ được lưu ở models/mo_hinh_churn_rf.joblib.
"""
import json, shutil, time
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import train as T
from common import (RANDOM_STATE, THU_MUC_KET_QUA, THU_MUC_MO_HINH, doc_va_chia, tao_pipeline, tao_thu_muc)

TEN = "Gradient Boosting (HGB)"
THAM_SO = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=25, min_samples_leaf=100,
               l2_regularization=10.0, max_features=0.4)      # chọn bằng CV (xem README, mục nâng cấp)


def hgb(**kw):
    return HistGradientBoostingClassifier(early_stopping=False, random_state=RANDOM_STATE, **{**THAM_SO, **kw})


def main():
    t0 = time.time(); tao_thu_muc()
    X_tr, X_te, y_tr, y_te = doc_va_chia()
    rf_cu = THU_MUC_MO_HINH / "mo_hinh_churn_rf.joblib"
    if not rf_cu.exists():                       # lưu bản RF của train.py một lần duy nhất
        shutil.copy(THU_MUC_MO_HINH / "mo_hinh_churn.joblib", rf_cu)
    goi_rf = joblib.load(rf_cu)
    bang_goc = pd.read_csv(THU_MUC_KET_QUA / "so_sanh_5_thuat_toan.csv", index_col=0, encoding="utf-8-sig")

    # --- bảng "đóng góp" của từng thay đổi (CV 5-fold, cùng fold) ---
    T.tieu_de("NÂNG CẤP. MÔ HÌNH THỨ 6: GRADIENT BOOSTING + ĐẶC TRƯNG NGHIỆP VỤ")
    dong = [("Random Forest đã tinh chỉnh (bản gốc)", goi_rf["do_do_cv"]["roc_auc"], goi_rf["do_do_cv"]["roc_auc_std"])]
    for nhan, pipe in [("HGB, cấu hình mặc định, đặc trưng gốc", tao_pipeline(hgb(learning_rate=0.05, max_leaf_nodes=15,
                           l2_regularization=1.0, max_features=1.0))),
                       ("HGB, cấu hình mặc định, + đặc trưng mới", tao_pipeline(hgb(learning_rate=0.05, max_leaf_nodes=15,
                           l2_regularization=1.0, max_features=1.0), nang_cao=True))]:
        _, a = T.danh_gia_cv(pipe, X_tr, y_tr); dong.append((nhan, a.mean(), a.std())); print(f"{nhan}: {a.mean():.4f}")
    pipe_hgb = tao_pipeline(hgb(), nang_cao=True)
    xac_suat, auc = T.danh_gia_cv(pipe_hgb, X_tr, y_tr)
    dong.append(("HGB đã tinh chỉnh + đặc trưng mới (mô hình cuối)", auc.mean(), auc.std()))
    print(f"HGB cuối: {auc.mean():.4f} ± {auc.std():.4f}  folds={np.round(auc, 4).tolist()}")
    T.luu_bang(pd.DataFrame(dong, columns=["buoc", "roc_auc_cv", "roc_auc_std"]).set_index("buoc").round(4),
               "nang_cap_dong_gop.csv")

    ung_vien = {TEN: (pipe_hgb, xac_suat, auc, THAM_SO)}
    ten, pipe, xac_suat, nguong, nguong_top_10, do_do_cv, tham_so = T.chon_mo_hinh_cuoi(ung_vien, y_tr)
    pipe.fit(X_tr, y_tr)
    ket_qua_test = T.danh_gia_tap_test(ten, pipe, nguong, nguong_top_10, X_te, y_te)
    # RF đã tinh chỉnh vào ung_vien chỉ để phần MDI (độ quan trọng cây) dùng lại
    ung_vien["Random Forest"] = (goi_rf["pipeline"], None, np.array([goi_rf["do_do_cv"]["roc_auc"]]), goi_rf["tham_so"])
    top_10 = T.phan_tich_do_quan_trong(ten, pipe, ung_vien, bang_goc, X_tr, y_tr)
    k = T.phan_cum_kmeans(X_tr, y_tr, xac_suat, nguong)
    T.luu_mo_hinh(ten, pipe, nguong, nguong_top_10, tham_so, do_do_cv, ket_qua_test, top_10, X_tr)

    tep = THU_MUC_KET_QUA / "tom_tat_huan_luyen.json"
    tt = json.loads(tep.read_text(encoding="utf-8"))
    tt.update({"mo_hinh_cuoi": ten, "tham_so": tham_so, "nguong": nguong, "nguong_top_10": nguong_top_10,
               "do_do_cv": do_do_cv, "do_do_test": ket_qua_test, "so_cum_kmeans": k, "cot_quan_trong": top_10,
               "mo_hinh_rf_goc": {"do_do_cv": goi_rf["do_do_cv"], "do_do_test": goi_rf["do_do_test"]}})
    tep.write_text(json.dumps(tt, ensure_ascii=False, indent=2,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(f"\nHoàn tất sau {(time.time() - t0) / 60:.1f} phút. Test ROC-AUC = {ket_qua_test['roc_auc']:.4f} "
          f"(RF gốc: {goi_rf['do_do_test']['roc_auc']:.4f})")


if __name__ == "__main__":
    main()
