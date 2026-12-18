"""Đọc CSV và dự báo hàng loạt bằng hai pipeline đã huấn luyện."""
import csv
import io

import pandas as pd

from common import COT_SO, xep_muc_nguy_co


def doc_csv_tai_len(noi_dung):
    """Đọc CSV UTF-8 hoặc Windows-1258 theo định dạng thường gặp khi xuất từ Excel."""
    try:
        van_ban = noi_dung.decode("utf-8-sig")
    except UnicodeDecodeError:
        van_ban = noi_dung.decode("cp1258")

    van_ban = van_ban.lstrip("\r\n \t")
    if not van_ban:
        raise ValueError("Tệp CSV trống.")
    tep_csv = io.StringIO(van_ban, newline="")
    tieu_de = tep_csv.readline()
    if tieu_de.count(";") > tieu_de.count(","):
        sep, decimal, dinh_dang = ";", ",", "dấu ';' ngăn cột, dấu ',' thập phân"
    else:
        sep, decimal, dinh_dang = ",", ".", "dấu ',' ngăn cột, dấu '.' thập phân"

    cot = [ten.strip() for ten in next(csv.reader([tieu_de], delimiter=sep, strict=True))]
    if len(cot) != len(set(cot)):
        raise ValueError("Tệp CSV có tên cột trùng nhau.")

    tep_csv.seek(0)
    df = pd.read_csv(tep_csv, sep=sep, decimal=decimal)
    if df.empty:
        raise ValueError("Tệp CSV cần có ít nhất một dòng khách hàng dưới tiêu đề.")
    if not isinstance(df.index, pd.RangeIndex):
        raise ValueError("Có dòng chứa nhiều ô hơn số cột trong tiêu đề.")
    df.columns = df.columns.str.strip()

    # Nếu một ô chứa chữ, pandas có thể giữ cả cột dưới dạng chuỗi và bỏ qua decimal.
    if decimal == ",":
        for c in df.columns.intersection(COT_SO):
            if c != "CreditRating" and not pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].astype("string").str.replace(",", ".", regex=False)
    return df, dinh_dang


def du_bao_hang_loat(df, goi, km):
    """Dự báo trên dữ liệu thô và dùng chung bảng đã làm sạch cho K-means."""
    pipe = goi["pipeline"]
    sach = pipe.named_steps["lam_sach"].transform(df)
    diem = pipe[1:].predict_proba(sach)[:, 1]
    nguong = goi["nguong"]

    ket_qua = df.copy()
    ket_qua["xac_suat_roi_bo"] = diem
    ket_qua["muc_nguy_co"] = xep_muc_nguy_co(diem, nguong, goi["nguong_top_10"])
    ket_qua["cum_kmeans"] = "Không phân cụm (mức Thấp)"
    nguy_co = diem >= nguong
    if nguy_co.any():
        cum = km["pipeline"].predict(sach.loc[nguy_co, km["cot"]])
        ket_qua.loc[nguy_co, "cum_kmeans"] = [f"Cụm {c}" for c in cum]
    return ket_qua
