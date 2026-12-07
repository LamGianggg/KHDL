"""Xuất 3 bảng CSV từ mô hình Logistic Regression của notebook_no_missing.ipynb.

Phần "TÁI LẬP MÔ HÌNH" chỉ dùng khi chạy script bên ngoài notebook. Nó lặp lại
đúng code của notebook (deterministic) và đã được đối chiếu khớp 100% với output
đã lưu trong notebook (AUC 0.7358262952064305, beta -0.681/0.164/-0.018/...).

Chạy: python "exports\xuat_bang_ket_qua.py"  -> ghi 3 CSV vào chính thư mục exports.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:\Năm 3 học kỳ 1\Khoa học dữ liệu\HR Analytics")
DATA_PATH = BASE / "notebooks" / "aug_train.csv"
TEST_PATH = BASE / "aug_test.csv"
LABEL_PATH = Path(r"D:\UserData\Downloads\archive\jobchange_test_target_values.npy")
OUT = BASE / "exports"
NGUONG = 0.5


# ===================== TÁI LẬP MÔ HÌNH (giống hệt notebook) =====================
def rebuild():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    df = pd.read_csv(DATA_PATH, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(DATA_PATH, sep=",")
    df["company_size"] = df["company_size"].replace(
        {"Thg10-49": "10-49", "Oct-49": "10-49", "10/49": "10-49"}
    )
    df = df.drop(columns=["enrollee_id", "city", "gender"])
    df = df.drop(columns=["major_discipline", "company_type", "training_hours"])

    X = df.drop(columns=["target"])
    y = df["target"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numerical_features = ["city_development_index"]
    ordinal_features = ["education_level", "experience", "last_new_job", "company_size"]
    categorical_features = ["enrolled_university", "relevent_experience"]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numerical_features),
        ("ord", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OrdinalEncoder(categories=[
                              ["Primary School", "High School", "Graduate", "Masters", "Phd"],
                              ["<1"] + [str(i) for i in range(1, 21)] + [">20"],
                              ["never", "1", "2", "3", "4", ">4"],
                              ["<10", "10-49", "50-99", "100-500", "500-999",
                               "1000-4999", "5000-9999", "10000+"]],
                              handle_unknown="use_encoded_value", unknown_value=-1))]),
                        ordinal_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]),
         categorical_features),
    ])
    model = Pipeline([("preprocessor", preprocessor),
                      ("classifier", LogisticRegression(solver="liblinear", C=1.0,
                                                        max_iter=2000, random_state=42))])
    model.fit(X_train, y_train)
    return model, X_train, y_train, categorical_features


# ===== XUẤT 3 BẢNG (phần dán vào notebook) =====
def main():
    import scipy.sparse as sp
    import statsmodels.api as sm
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 roc_auc_score)

    model, X_train, y_train, categorical_features = rebuild()

    # Tập kiểm tra = aug_test.csv + nhãn thật lấy từ jobchange_test_target_values.npy
    te = pd.read_csv(TEST_PATH)
    te["company_size"] = te["company_size"].replace(
        {"Thg10-49": "10-49", "Oct-49": "10-49", "10/49": "10-49"}
    )
    X_eval = te[list(X_train.columns)]          # đúng thứ tự cột của mô hình
    y_eval = pd.Series(np.load(LABEL_PATH).astype(int))

    y_prob = model.predict_proba(X_eval)[:, 1]
    assert ((y_prob >= NGUONG).astype(int) == model.predict(X_eval)).all()

    # --- 1) ket_qua_ung_vien.csv ---
    ket_qua = pd.concat([
        pd.DataFrame({
            "ma_ung_vien": te["enrollee_id"].to_numpy(),
            "xac_suat_nhan_viec": y_prob,
            "du_doan": (y_prob >= NGUONG).astype(int),
            "thuc_te": y_eval.to_numpy(),
        }),
        X_eval.reset_index(drop=True),
    ], axis=1)

    # --- 2) he_so_mo_hinh.csv (statsmodels: p-value + CI 95%) ---
    pre = model.named_steps["preprocessor"]
    feature_names = list(pre.get_feature_names_out())
    dense = lambda a: a.toarray() if sp.issparse(a) else np.asarray(a, dtype=float)

    # Bỏ 1 mức gốc mỗi biến one-hot để tránh đa cộng tuyến hoàn hảo (dummy trap)
    ohe = pre.named_transformers_["cat"].named_steps["encoder"]
    baseline = [f"cat__{col}_{cats[0]}"
                for col, cats in zip(categorical_features, ohe.categories_)]
    keep = [i for i, n in enumerate(feature_names) if n not in baseline]

    sm_X = lambda Xp: sm.add_constant(dense(pre.transform(Xp))[:, keep])
    sm_fit = sm.Logit(y_train.to_numpy(), sm_X(X_train)).fit(
        disp=0, method="lbfgs", maxiter=5000)
    assert sm_fit.mle_retvals["converged"], "statsmodels không hội tụ"

    ci = np.asarray(sm_fit.conf_int())
    he_so = pd.DataFrame({
        "bien": ["const"] + [feature_names[i] for i in keep],
        "he_so": np.asarray(sm_fit.params),
        "odds_ratio": np.exp(np.asarray(sm_fit.params)),
        "p_value": np.asarray(sm_fit.pvalues),
        "khoang_tin_cay_95": [f"{lo:.4f} .. {hi:.4f}" for lo, hi in ci],
    })

    # --- 3) chat_luong_mo_hinh.csv ---
    y_pred = (y_prob >= NGUONG).astype(int)
    chat_luong = pd.DataFrame([{
        "AUC": roc_auc_score(y_eval, y_prob),
        "accuracy": accuracy_score(y_eval, y_pred),
        "precision": precision_score(y_eval, y_pred),
        "recall": recall_score(y_eval, y_pred),
        "nguong_phan_loai": NGUONG,
        "so_mau_kiem_tra": len(y_eval),
    }])

    OUT.mkdir(parents=True, exist_ok=True)
    ket_qua.to_csv(OUT / "ket_qua_ung_vien.csv", index=False, encoding="utf-8-sig")
    he_so.to_csv(OUT / "he_so_mo_hinh.csv", index=False, encoding="utf-8-sig")
    chat_luong.to_csv(OUT / "chat_luong_mo_hinh.csv", index=False, encoding="utf-8-sig")

    print("Đã ghi vào:", OUT)
    print(ket_qua.head().to_string(index=False))
    print(he_so.head().to_string(float_format=lambda v: f"{v:.4g}"))
    print(chat_luong.to_string(float_format=lambda v: f"{v:.4f}"))

    # Đối chiếu sklearn (L2, C=1) vs statsmodels (MLE, không điều chuẩn)
    sk_coef = np.asarray(model.named_steps["classifier"].coef_[0])
    numord = [i for i, n in enumerate(feature_names) if not n.startswith("cat__")]
    diff = np.abs(sk_coef[numord]
                  - np.asarray(sm_fit.params)[1:][[keep.index(i) for i in numord]])
    print(f"\nLệch hệ số lớn nhất (num/ord): {diff.max():.4f}")
    print(f"Lệch xác suất lớn nhất: "
          f"{np.abs(sm_fit.predict(sm_X(X_eval)) - y_prob).max():.4f}")
    print("Mức gốc bị bỏ:", baseline)


if __name__ == "__main__":
    main()
