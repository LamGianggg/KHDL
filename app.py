import math
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

# ==============================================================================
# CẤU HÌNH TRANG & CSS TỐI GIẢN SẠCH ĐẸP
# ==============================================================================
st.set_page_config(
    page_title="HR Analytics — Logistic Regression Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .section-card {
            background-color: #ffffff;
            border: 1px solid #e6e9ef;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }
        .section-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #1b263b;
            margin-bottom: 4px;
        }
        .section-desc {
            font-size: 0.92rem;
            color: #5c677d;
            margin-bottom: 0;
        }
        .metric-highlight {
            background: #f8fafc;
            border-left: 4px solid #2b5c8f;
            padding: 12px 16px;
            border-radius: 6px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42

NUMERICAL_FEATURES = ["city_development_index", "training_hours"]
ORDINAL_FEATURES = ["education_level", "experience"]
NOMINAL_MODE_FEATURES = ["enrolled_university"]
CATEGORICAL_FEATURES = [
    "last_new_job",
    "relevent_experience",
    "major_discipline",
    "company_size",
    "company_type",
]
ALL_FEATURES = NUMERICAL_FEATURES + ORDINAL_FEATURES + NOMINAL_MODE_FEATURES + CATEGORICAL_FEATURES

EDU_ORDER = ["Primary School", "High School", "Graduate", "Masters", "Phd"]
EXP_ORDER = ["<1"] + [str(i) for i in range(1, 21)] + [">20"]
JOB_ORDER = ["never", "1", "2", "3", "4", ">4"]


# ==============================================================================
# TẢI DỮ LIỆU & HUẤN LUYỆN MÔ HÌNH ĐÚNG THEO NOTEBOOK.IPYNB
# ==============================================================================
@st.cache_data
def load_data():
    candidates = [
        BASE_DIR / "notebooks" / "aug_train.csv",
        BASE_DIR / "aug_train.csv",
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError("Không tìm thấy file aug_train.csv!")

    df = pd.read_csv(data_path, sep=";")
    # Làm sạch nhất quán nếu file CSV có giá trị Excel Việt hóa
    if "company_size" in df.columns:
        df["company_size"] = df["company_size"].replace(
            {"Thg10-49": "10-49", "Oct-49": "10-49", "10/49": "10-49"}
        )

    columns_to_drop = [c for c in ["enrollee_id", "city", "gender"] if c in df.columns]
    df_model = df.drop(columns=columns_to_drop).copy()
    return df, df_model, str(data_path)


@st.cache_resource
def train_logistic_model(df_model: pd.DataFrame):
    X = df_model.drop(columns=["target"])
    y = df_model["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    ordinal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[EDU_ORDER, EXP_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    # pandas 3.x trả về view read-only khi cắt 1 cột -> copy sang mảng writable cho SimpleImputer (sklearn 1.3)
    to_writable = FunctionTransformer(lambda x: x.to_numpy(copy=True), feature_names_out="one-to-one")

    nominal_mode_transformer = Pipeline(
        steps=[
            ("copy", to_writable),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, NUMERICAL_FEATURES),
            ("ord", ordinal_transformer, ORDINAL_FEATURES),
            ("nom_mode", nominal_mode_transformer, NOMINAL_MODE_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    solver="liblinear",
                    C=1.0,
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "cm": confusion_matrix(y_test, y_pred),
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_df = pd.DataFrame({"FPR": fpr, "TPR": tpr})

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    betas = model.named_steps["classifier"].coef_[0]
    intercept = float(model.named_steps["classifier"].intercept_[0])

    coef_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Coefficient": betas,
                "Abs_Coefficient": np.abs(betas),
                "Odds_Ratio": np.exp(betas),
            }
        )
        .sort_values("Coefficient", ascending=False)
        .reset_index(drop=True)
    )

    return model, X_train, X_test, y_train, y_test, metrics, roc_df, coef_df, intercept


def explain_single_candidate(model: Pipeline, X_sample: pd.DataFrame):
    prep = model.named_steps["preprocessor"]
    clf = model.named_steps["classifier"]

    X_proc = prep.transform(X_sample)
    x_values = X_proc.toarray()[0] if hasattr(X_proc, "toarray") else np.asarray(X_proc)[0]

    feature_names = prep.get_feature_names_out()
    betas = clf.coef_[0]
    beta_0 = float(clf.intercept_[0])
    contributions = x_values * betas

    z = beta_0 + float(np.sum(contributions))
    prob = 1.0 / (1.0 + math.exp(-z))
    pred = int(model.predict(X_sample)[0])

    table = pd.DataFrame(
        {
            "Feature": feature_names,
            "Feature Value (X)": x_values,
            "Coefficient (Beta)": betas,
            "Contribution (Beta * X)": contributions,
            "Abs_Contribution": np.abs(contributions),
        }
    )
    return beta_0, z, prob, pred, table


# ==============================================================================
# KHỞI TẠO DỮ LIỆU & MÔ HÌNH
# ==============================================================================
df_raw, df_model, data_source_path = load_data()
model, X_train, X_test, y_train, y_test, metrics, roc_df, coef_df, beta_0 = train_logistic_model(df_model)

# ==============================================================================
# SIDEBAR ĐIỀU HƯỚNG
# ==============================================================================
st.sidebar.title("📊 HR Analytics Dashboard")
st.sidebar.caption("Mô hình: Logistic Regression (`notebook.ipynb`)")

PAGES = [
    "01 — Tổng quan dữ liệu",
    "02 — Phân tích dữ liệu",
    "03 — Dự đoán ứng viên",
    "04 — Giải thích mô hình",
]
selected_page = st.sidebar.radio("Chọn phân hệ", PAGES)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Cấu trúc 4 phân hệ:**
    - **01 — Tổng quan dữ liệu:** Thống kê ứng viên, tỷ lệ 2 lớp & chỉ số mô hình.
    - **02 — Phân tích dữ liệu:** Biểu đồ tương tác & bộ lọc đa chiều.
    - **03 — Dự đoán ứng viên:** Nhập hồ sơ & nhận xác suất dự đoán.
    - **04 — Giải thích mô hình:** Hệ số Beta, Odds Ratio & giải thích cá nhân.
    """
)
st.sidebar.caption(f"Nguồn dữ liệu: `{Path(data_source_path).name}` ({len(df_model):,} dòng)")


# ==============================================================================
# PHÂN HỆ 01 — TỔNG QUAN DỮ LIỆU
# ==============================================================================
if selected_page == "01 — Tổng quan dữ liệu":
    st.title("01 — Tổng quan dữ liệu")
    st.caption("Thống kê số lượng ứng viên, tỷ lệ hai lớp và các chỉ số mô hình Logistic Regression.")

    total_rows = len(df_model)
    stay_count = int((df_model["target"] == 0).sum())
    leave_count = int((df_model["target"] == 1).sum())
    stay_pct = stay_count / total_rows * 100
    leave_pct = leave_count / total_rows * 100
    total_missing = int(df_model.isna().sum().sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng số ứng viên", f"{total_rows:,}", f"{df_model.shape[1]-1} đặc trưng đầu vào")
    c2.metric("Không gia nhập doanh nghiệp (Target = 0)", f"{stay_count:,}", f"{stay_pct:.1f}%")
    c3.metric("Có gia nhập doanh nghiệp (Target = 1)", f"{leave_count:,}", f"{leave_pct:.1f}%")
    c4.metric("Tổng giá trị thiếu (NaN)", f"{total_missing:,}", f"0 dòng trùng lặp")

    st.markdown("### Hiệu năng mô hình Logistic Regression (Tập Test 20% — 3,832 ứng viên)")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    m2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
    m3.metric("Recall (Lớp 1)", f"{metrics['recall']:.4f}")
    m4.metric("Precision (Lớp 1)", f"{metrics['precision']:.4f}")
    m5.metric("F1-Score", f"{metrics['f1']:.4f}")
    m6.metric("Accuracy", f"{metrics['accuracy']:.4f}")

    st.markdown("---")
    col_left, col_mid, col_right = st.columns(3)

    with col_left:
        st.subheader("Tỷ lệ hai lớp (Class Imbalance)")
        target_df = pd.DataFrame(
            {
                "Nhãn": ["Không gia nhập (0)", "Có gia nhập (1)"],
                "Số lượng": [stay_count, leave_count],
                "Tỷ lệ (%)": [round(stay_pct, 2), round(leave_pct, 2)],
            }
        )
        chart_target = (
            alt.Chart(target_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Nhãn:N", title="Trạng thái"),
                y=alt.Y("Tỷ lệ (%):Q", title="Tỷ lệ (%)"),
                color=alt.Color("Nhãn:N", scale=alt.Scale(range=["#2b5c8f", "#d95f02"]), legend=None),
                tooltip=["Nhãn", "Số lượng", "Tỷ lệ (%)"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_target, width="stretch")

    with col_mid:
        st.subheader("Ma trận nhầm lẫn (Confusion Matrix)")
        cm = metrics["cm"]
        cm_df = pd.DataFrame(
            [
                {"Thực tế": "Không gia nhập (0)", "Dự đoán": "Không gia nhập (0)", "Số lượng": int(cm[0, 0])},
                {"Thực tế": "Không gia nhập (0)", "Dự đoán": "Có gia nhập (1)", "Số lượng": int(cm[0, 1])},
                {"Thực tế": "Có gia nhập (1)", "Dự đoán": "Không gia nhập (0)", "Số lượng": int(cm[1, 0])},
                {"Thực tế": "Có gia nhập (1)", "Dự đoán": "Có gia nhập (1)", "Số lượng": int(cm[1, 1])},
            ]
        )
        base_cm = alt.Chart(cm_df).encode(
            x=alt.X("Dự đoán:N", sort=["Không gia nhập (0)", "Có gia nhập (1)"]),
            y=alt.Y("Thực tế:N", sort=["Không gia nhập (0)", "Có gia nhập (1)"]),
        )
        rect_cm = base_cm.mark_rect().encode(
            color=alt.Color("Số lượng:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=["Thực tế", "Dự đoán", "Số lượng"],
        )
        text_cm = base_cm.mark_text(fontSize=15, fontWeight="bold").encode(
            text="Số lượng:Q",
            color=alt.condition(alt.datum["Số lượng"] > 1200, alt.value("white"), alt.value("black")),
        )
        st.altair_chart((rect_cm + text_cm).properties(height=300), width="stretch")

    with col_right:
        st.subheader("Đường cong ROC Curve")
        roc_line = (
            alt.Chart(roc_df)
            .mark_line(color="#2b5c8f", strokeWidth=2.5)
            .encode(
                x=alt.X("FPR:Q", title="False Positive Rate (FPR)"),
                y=alt.Y("TPR:Q", title="True Positive Rate (TPR)"),
                tooltip=[alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
            )
        )
        diag_df = pd.DataFrame({"x": [0, 1], "y": [0, 1]})
        diag_line = (
            alt.Chart(diag_df)
            .mark_line(color="gray", strokeDash=[5, 5])
            .encode(x="x:Q", y="y:Q")
        )
        st.altair_chart((roc_line + diag_line).properties(height=300), width="stretch")

    tab_preview, tab_missing = st.tabs(["Xem trước dữ liệu (10 dòng đầu)", "Thống kê giá trị thiếu (Missing Values)"])
    with tab_preview:
        st.dataframe(df_model.head(10), width="stretch")
    with tab_missing:
        missing_summary = pd.DataFrame(
            {
                "Số lượng thiếu": df_model.isna().sum(),
                "Tỷ lệ thiếu (%)": (df_model.isna().mean() * 100).round(2),
            }
        ).sort_values("Tỷ lệ thiếu (%)", ascending=False)
        st.dataframe(missing_summary, width="stretch")


# ==============================================================================
# PHÂN HỆ 02 — PHÂN TÍCH DỮ LIỆU
# ==============================================================================
elif selected_page == "02 — Phân tích dữ liệu":
    st.title("02 — Phân tích dữ liệu")
    st.caption("Biểu đồ tương tác, bộ lọc theo kinh nghiệm, học vấn, công ty và các đặc trưng khác.")

    df_eda = df_model.copy()
    for col in ORDINAL_FEATURES + NOMINAL_MODE_FEATURES + CATEGORICAL_FEATURES:
        df_eda[col] = df_eda[col].fillna("Chưa khai báo (Missing)")

    with st.expander("🎛️ Bộ lọc dữ liệu tương tác", expanded=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            edu_opts = sorted(df_eda["education_level"].unique().tolist())
            sel_edu = st.multiselect("Học vấn (`education_level`)", edu_opts, default=edu_opts)

            exp_opts = [e for e in EXP_ORDER if e in df_eda["experience"].unique()] + (
                ["Chưa khai báo (Missing)"] if "Chưa khai báo (Missing)" in df_eda["experience"].unique() else []
            )
            sel_exp = st.multiselect("Kinh nghiệm (`experience`)", exp_opts, default=exp_opts)

        with f2:
            csize_opts = sorted(df_eda["company_size"].unique().tolist())
            sel_csize = st.multiselect("Quy mô công ty (`company_size`)", csize_opts, default=csize_opts)

            ctype_opts = sorted(df_eda["company_type"].unique().tolist())
            sel_ctype = st.multiselect("Loại hình công ty (`company_type`)", ctype_opts, default=ctype_opts)

        with f3:
            univ_opts = sorted(df_eda["enrolled_university"].unique().tolist())
            sel_univ = st.multiselect("Tình trạng học ĐH (`enrolled_university`)", univ_opts, default=univ_opts)

            cdi_min = float(df_eda["city_development_index"].min())
            cdi_max = float(df_eda["city_development_index"].max())
            sel_cdi = st.slider("Chỉ số phát triển thành phố (`CDI`)", cdi_min, cdi_max, (cdi_min, cdi_max), step=0.01)

    filtered = df_eda[
        (df_eda["education_level"].isin(sel_edu))
        & (df_eda["experience"].isin(sel_exp))
        & (df_eda["company_size"].isin(sel_csize))
        & (df_eda["company_type"].isin(sel_ctype))
        & (df_eda["enrolled_university"].isin(sel_univ))
        & (df_eda["city_development_index"].between(sel_cdi[0], sel_cdi[1]))
    ].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Số ứng viên sau lọc", f"{len(filtered):,}", f"{len(filtered)/len(df_eda)*100:.1f}% tổng mẫu")
    if len(filtered) > 0:
        leave_rate_flt = filtered["target"].mean() * 100
        base_rate = df_eda["target"].mean() * 100
        k2.metric("Tỷ lệ gia nhập DN (Nhóm lọc)", f"{leave_rate_flt:.1f}%", f"{leave_rate_flt - base_rate:+.1f}% so với TB chung")
        k3.metric("CDI trung bình", f"{filtered['city_development_index'].mean():.3f}")
        k4.metric("Giờ đào tạo trung bình", f"{filtered['training_hours'].mean():.1f} giờ")
    else:
        st.warning("Không có ứng viên nào khớp với bộ lọc hiện tại. Hãy nới rộng bộ lọc ở trên.")
        st.stop()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Tỷ lệ gia nhập doanh nghiệp theo Học vấn")
        edu_agg = (
            filtered.groupby("education_level", as_index=False)
            .agg(So_luong=("target", "count"), Ty_le_doi_viec=("target", lambda s: round(s.mean() * 100, 2)))
            .sort_values("Ty_le_doi_viec", ascending=False)
        )
        chart_edu = (
            alt.Chart(edu_agg)
            .mark_bar(color="#2b5c8f", cornerRadiusEnd=4)
            .encode(
                y=alt.Y("education_level:N", sort="-x", title="Học vấn"),
                x=alt.X("Ty_le_doi_viec:Q", title="Tỷ lệ gia nhập doanh nghiệp (%)"),
                tooltip=["education_level", "So_luong", "Ty_le_doi_viec"],
            )
            .properties(height=280)
        )
        st.altair_chart(chart_edu, width="stretch")

    with col_b:
        st.subheader("Tỷ lệ gia nhập doanh nghiệp theo Quy mô công ty")
        cs_agg = (
            filtered.groupby("company_size", as_index=False)
            .agg(So_luong=("target", "count"), Ty_le_doi_viec=("target", lambda s: round(s.mean() * 100, 2)))
            .sort_values("Ty_le_doi_viec", ascending=False)
        )
        chart_cs = (
            alt.Chart(cs_agg)
            .mark_bar(color="#d95f02", cornerRadiusEnd=4)
            .encode(
                y=alt.Y("company_size:N", sort="-x", title="Quy mô công ty"),
                x=alt.X("Ty_le_doi_viec:Q", title="Tỷ lệ gia nhập doanh nghiệp (%)"),
                tooltip=["company_size", "So_luong", "Ty_le_doi_viec"],
            )
            .properties(height=280)
        )
        st.altair_chart(chart_cs, width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Tỷ lệ gia nhập doanh nghiệp theo Số năm kinh nghiệm")
        exp_agg = (
            filtered.groupby("experience", as_index=False)
            .agg(So_luong=("target", "count"), Ty_le_doi_viec=("target", lambda s: round(s.mean() * 100, 2)))
        )
        exp_sort = [e for e in EXP_ORDER if e in exp_agg["experience"].values] + ["Chưa khai báo (Missing)"]
        chart_exp = (
            alt.Chart(exp_agg)
            .mark_line(point=True, color="#1b9e77", strokeWidth=2.5)
            .encode(
                x=alt.X("experience:N", sort=exp_sort, title="Số năm kinh nghiệm"),
                y=alt.Y("Ty_le_doi_viec:Q", title="Tỷ lệ gia nhập doanh nghiệp (%)"),
                tooltip=["experience", "So_luong", "Ty_le_doi_viec"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_exp, width="stretch")

    with col_d:
        st.subheader("Phân bố City Development Index theo Target")
        filtered_plot = filtered.copy()
        filtered_plot["Trạng thái"] = filtered_plot["target"].map({0: "Không gia nhập (0)", 1: "Có gia nhập (1)"})
        chart_cdi = (
            alt.Chart(filtered_plot)
            .transform_joinaggregate(group_total="count()", groupby=["Trạng thái"])
            .transform_calculate(pct="100.0 / datum.group_total")
            .mark_bar(opacity=0.65)
            .encode(
                x=alt.X("city_development_index:Q", bin=alt.Bin(maxbins=25), title="Chỉ số phát triển thành phố (CDI)"),
                y=alt.Y("sum(pct):Q", stack=None, title="Tỷ lệ (%)"),
                color=alt.Color("Trạng thái:N", scale=alt.Scale(range=["#2b5c8f", "#d95f02"])),
                tooltip=["Trạng thái", alt.Tooltip("sum(pct):Q", format=".1f", title="Tỷ lệ (%)")],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_cdi, width="stretch")

    with st.expander("📄 Xem bảng dữ liệu chi tiết sau lọc (tối đa 200 dòng đầu)"):
        st.dataframe(filtered.head(200), width="stretch")


# ==============================================================================
# PHÂN HỆ 03 — DỰ ĐOÁN ỨNG VIÊN
# ==============================================================================
elif selected_page == "03 — Dự đoán ứng viên":
    st.title("03 — Dự đoán ứng viên")
    st.caption("Nhập hồ sơ ứng viên, nhấn dự đoán và nhận kết quả xác suất từ mô hình Logistic Regression.")

    # Hỗ trợ nạp nhanh một ứng viên mẫu từ tập Test
    col_preset1, col_preset2 = st.columns([2, 3])
    with col_preset1:
        sample_idx_pick = st.number_input("Hoặc nạp nhanh hồ sơ từ tập Test (chỉ số dòng):", min_value=0, max_value=len(X_test) - 1, value=0, step=1)
    with col_preset2:
        st.write("")
        st.write("")
        if st.button("📥 Nạp hồ sơ mẫu từ tập Test"):
            row_sample = X_test.iloc[int(sample_idx_pick)]
            for col in ALL_FEATURES:
                val = row_sample[col]
                st.session_state[f"inp_{col}"] = None if pd.isna(val) else val
            st.toast(f"Đã nạp ứng viên #{sample_idx_pick} từ tập Test!")

    # Giá trị mặc định
    def get_default(col, fallback):
        key = f"inp_{col}"
        if key in st.session_state and st.session_state[key] is not None:
            return st.session_state[key]
        return fallback

    with st.form("candidate_prediction_form"):
        st.subheader("📝 Nhập thông tin hồ sơ ứng viên (10 đặc trưng)")
        c1, c2 = st.columns(2)

        with c1:
            cdi_val = st.slider(
                "Chỉ số phát triển thành phố (`city_development_index`)",
                min_value=0.40,
                max_value=0.96,
                value=float(get_default("city_development_index", 0.624)),
                step=0.001,
                format="%.3f",
            )
            train_hrs = st.number_input(
                "Số giờ đào tạo (`training_hours`)",
                min_value=1,
                max_value=350,
                value=int(get_default("training_hours", 48)),
                step=1,
            )
            edu_opts = EDU_ORDER + ["(Thiếu / Missing)"]
            def_edu = get_default("education_level", "Graduate")
            edu_val = st.selectbox("Trình độ học vấn (`education_level`)", edu_opts, index=edu_opts.index(def_edu) if def_edu in edu_opts else 2)

            exp_opts = EXP_ORDER + ["(Thiếu / Missing)"]
            def_exp = str(get_default("experience", "5"))
            exp_val = st.selectbox("Số năm kinh nghiệm (`experience`)", exp_opts, index=exp_opts.index(def_exp) if def_exp in exp_opts else 5)

            job_opts = JOB_ORDER + ["(Thiếu / Missing)"]
            def_job = str(get_default("last_new_job", "1"))
            job_val = st.selectbox("Số năm từ lần chuyển việc gần nhất (`last_new_job`)", job_opts, index=job_opts.index(def_job) if def_job in job_opts else 1)

        with c2:
            rel_opts = ["Has relevent experience", "No relevent experience"]
            def_rel = get_default("relevent_experience", "Has relevent experience")
            rel_val = st.selectbox("Kinh nghiệm liên quan (`relevent_experience`)", rel_opts, index=rel_opts.index(def_rel) if def_rel in rel_opts else 0)

            univ_opts = ["no_enrollment", "Part time course", "Full time course", "(Thiếu / Missing)"]
            def_univ = get_default("enrolled_university", "no_enrollment")
            univ_val = st.selectbox("Đang theo học đại học (`enrolled_university`)", univ_opts, index=univ_opts.index(def_univ) if def_univ in univ_opts else 0)

            major_opts = ["STEM", "Business Degree", "Arts", "Humanities", "No Major", "Other", "(Thiếu / Missing)"]
            def_major = get_default("major_discipline", "STEM")
            major_val = st.selectbox("Chuyên ngành (`major_discipline`)", major_opts, index=major_opts.index(def_major) if def_major in major_opts else 0)

            csize_opts = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+", "(Thiếu / Missing)"]
            def_csize = get_default("company_size", "(Thiếu / Missing)")
            csize_val = st.selectbox("Quy mô công ty (`company_size`)", csize_opts, index=csize_opts.index(def_csize) if def_csize in csize_opts else len(csize_opts) - 1)

            ctype_opts = ["Pvt Ltd", "Funded Startup", "Early Stage Startup", "Public Sector", "NGO", "Other", "(Thiếu / Missing)"]
            def_ctype = get_default("company_type", "(Thiếu / Missing)")
            ctype_val = st.selectbox("Loại hình công ty (`company_type`)", ctype_opts, index=ctype_opts.index(def_ctype) if def_ctype in ctype_opts else len(ctype_opts) - 1)

        submitted = st.form_submit_button("Dự đoán xác suất gia nhập doanh nghiệp", type="primary", width="stretch")

    if submitted:
        def clean_missing(v):
            return np.nan if v == "(Thiếu / Missing)" else v

        input_df = pd.DataFrame(
            [
                {
                    "city_development_index": float(cdi_val),
                    "training_hours": int(train_hrs),
                    "education_level": clean_missing(edu_val),
                    "experience": clean_missing(exp_val),
                    "last_new_job": clean_missing(job_val),
                    "relevent_experience": rel_val,
                    "enrolled_university": clean_missing(univ_val),
                    "major_discipline": clean_missing(major_val),
                    "company_size": clean_missing(csize_val),
                    "company_type": clean_missing(ctype_val),
                }
            ]
        )

        prob_leave = float(model.predict_proba(input_df)[0, 1])
        prob_stay = 1.0 - prob_leave
        pred_cls = int(model.predict(input_df)[0])

        st.session_state["last_candidate_df"] = input_df
        st.session_state["last_candidate_prob"] = prob_leave

        st.markdown("### 📌 Kết quả dự đoán")
        r1, r2, r3 = st.columns(3)
        r1.metric("Xác suất CÓ GIA NHẬP DOANH NGHIỆP (Target = 1)", f"{prob_leave*100:.2f}%")
        r2.metric("Xác suất KHÔNG GIA NHẬP DOANH NGHIỆP (Target = 0)", f"{prob_stay*100:.2f}%")
        r3.metric("Phân loại (Ngưỡng 0.50)", "CÓ GIA NHẬP (1)" if pred_cls == 1 else "KHÔNG GIA NHẬP (0)")

        st.progress(min(max(prob_leave, 0.0), 1.0))

        if prob_leave >= 0.70:
            st.error("⚠️ **Mức độ rủi ro: KHẨN CẤP (P ≥ 70%)** — Ứng viên có khả năng rất cao sẽ gia nhập doanh nghiệp, nên ưu tiên liên hệ phỏng vấn/tuyển dụng ngay.")
        elif prob_leave >= 0.50:
            st.warning("🟠 **Mức độ rủi ro: CAO (50% ≤ P < 70%)** — Ứng viên có tiềm năng gia nhập doanh nghiệp ở mức cao, nên đưa vào danh sách ưu tiên.")
        else:
            st.success("✅ **Mức độ rủi ro: THẤP (P < 50%)** — Ứng viên có xu hướng không gia nhập doanh nghiệp.")

        st.info("💡 Chuyển sang mục **04 — Giải thích mô hình** ở thanh bên trái để xem chi tiết từng yếu tố đã đóng góp bao nhiêu vào kết quả dự đoán này!")


# ==============================================================================
# PHÂN HỆ 04 — GIẢI THÍCH MÔ HÌNH
# ==============================================================================
elif selected_page == "04 — Giải thích mô hình":
    st.title("04 — Giải thích mô hình")
    st.caption("Hiển thị hệ số Beta, đóng góp của từng đặc trưng và giải thích kết quả cá nhân.")

    tab_global, tab_local = st.tabs(["🌐 1. Hệ số Beta & Odds Ratio (Toàn cục)", "👤 2. Đóng góp đặc trưng & Giải thích cá nhân"])

    with tab_global:
        st.subheader("Hệ số hồi quy Beta (β) và Tỉ số chênh (Odds Ratio = e^β)")
        st.markdown(
            """
            - **Beta < 0 (Màu xanh):** Khi giá trị đặc trưng tăng, xác suất gia nhập doanh nghiệp **giảm**.
            - **Beta > 0 (Màu đỏ):** Khi giá trị đặc trưng tăng, xác suất gia nhập doanh nghiệp **tăng**.
            - *Lưu ý (`DS04` trang 13):* Hệ số phản ánh **mối liên hệ thống kê (tương quan)** trong mô hình, không đồng nghĩa quan hệ nhân quả tuyệt đối.
            """
        )

        top_n = st.slider("Số lượng đặc trưng mạnh nhất hiển thị trên biểu đồ:", 5, len(coef_df), min(20, len(coef_df)))
        top_coef_df = coef_df.sort_values("Abs_Coefficient", ascending=False).head(top_n).sort_values("Coefficient")
        top_coef_df["Hướng tác động"] = np.where(top_coef_df["Coefficient"] < 0, "Giảm nguy cơ (Beta < 0)", "Tăng nguy cơ (Beta > 0)")

        chart_beta = (
            alt.Chart(top_coef_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y("Feature:N", sort=top_coef_df["Feature"].tolist(), title="Đặc trưng sau mã hóa"),
                x=alt.X("Coefficient:Q", title="Hệ số Beta (β)"),
                color=alt.Color(
                    "Hướng tác động:N",
                    scale=alt.Scale(
                        domain=["Giảm nguy cơ (Beta < 0)", "Tăng nguy cơ (Beta > 0)"],
                        range=["#2ca02c", "#d62728"],
                    ),
                ),
                tooltip=[
                    "Feature",
                    alt.Tooltip("Coefficient:Q", format=".4f"),
                    alt.Tooltip("Odds_Ratio:Q", format=".4f"),
                ],
            )
            .properties(height=max(350, top_n * 24))
        )
        st.altair_chart(chart_beta, width="stretch")

        st.subheader("Bảng toàn bộ hệ số Beta & Odds Ratio")
        st.dataframe(
            coef_df[["Feature", "Coefficient", "Odds_Ratio"]].style.format({"Coefficient": "{:.4f}", "Odds_Ratio": "{:.4f}"}),
            width="stretch",
        )

    with tab_local:
        st.subheader("Giải thích kết quả cá nhân: Z = β₀ + Σ(βᵢ · Xᵢ)")

        has_last = "last_candidate_df" in st.session_state
        source_options = ["Chọn ứng viên trong tập Test (X_test)"]
        if has_last:
            source_options.insert(0, "Ứng viên vừa nhập ở mục 03")

        src_choice = st.radio("Nguồn hồ sơ cần giải thích:", source_options, horizontal=True)

        if src_choice == "Ứng viên vừa nhập ở mục 03":
            X_sample = st.session_state["last_candidate_df"]
            st.caption("Đang giải thích cho hồ sơ bạn vừa nhập ở phân hệ **03 — Dự đoán ứng viên**.")
        else:
            sample_idx = st.number_input(
                "Nhập chỉ số ứng viên trong tập Test (`sample_index` từ 0 đến 3831):",
                min_value=0,
                max_value=len(X_test) - 1,
                value=0,
                step=1,
            )
            X_sample = X_test.iloc[[int(sample_idx)]]
            actual_y = int(y_test.iloc[int(sample_idx)])
            st.caption(f"Đang giải thích cho ứng viên **#{int(sample_idx)}** trong tập Test | Nhãn thực tế: **{'Có gia nhập (1)' if actual_y == 1 else 'Không gia nhập (0)'}**")

        with st.expander("📋 Thông tin hồ sơ gốc của ứng viên đang phân tích", expanded=True):
            st.dataframe(X_sample, width="stretch")

        b0, z_val, prob_val, pred_val, contrib_df = explain_single_candidate(model, X_sample)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Hệ số chặn (β₀)", f"{b0:.4f}")
        k2.metric("Tổng tuyến tính (Z)", f"{z_val:.4f}")
        k3.metric("Xác suất Sigmoid P(Y=1)", f"{prob_val*100:.2f}%")
        k4.metric("Dự đoán phân lớp", "Có gia nhập (1)" if pred_val == 1 else "Không gia nhập (0)")

        st.markdown("#### Biểu đồ đóng góp của từng đặc trưng (`Contribution = βᵢ · Xᵢ`)")
        active_contrib = contrib_df[contrib_df["Abs_Contribution"] > 1e-6].sort_values("Abs_Contribution", ascending=False).head(15).sort_values("Contribution (Beta * X)")
        active_contrib["Tác động"] = np.where(active_contrib["Contribution (Beta * X)"] < 0, "Kéo giảm xác suất gia nhập doanh nghiệp", "Đẩy tăng xác suất gia nhập doanh nghiệp")

        chart_contrib = (
            alt.Chart(active_contrib)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y("Feature:N", sort=active_contrib["Feature"].tolist(), title="Đặc trưng"),
                x=alt.X("Contribution (Beta * X):Q", title="Mức đóng góp (Beta × X)"),
                color=alt.Color(
                    "Tác động:N",
                    scale=alt.Scale(
                        domain=["Kéo giảm xác suất gia nhập doanh nghiệp", "Đẩy tăng xác suất gia nhập doanh nghiệp"],
                        range=["#2ca02c", "#d62728"],
                    ),
                ),
                tooltip=[
                    "Feature",
                    alt.Tooltip("Feature Value (X):Q", format=".4f"),
                    alt.Tooltip("Coefficient (Beta):Q", format=".4f"),
                    alt.Tooltip("Contribution (Beta * X):Q", format=".4f"),
                ],
            )
            .properties(height=max(320, len(active_contrib) * 26))
        )
        st.altair_chart(chart_contrib, width="stretch")

        st.markdown("#### Bảng chi tiết tính toán đóng góp từng đặc trưng")
        st.dataframe(
            contrib_df.sort_values("Abs_Contribution", ascending=False)
            .drop(columns=["Abs_Contribution"])
            .style.format({"Feature Value (X)": "{:.4f}", "Coefficient (Beta)": "{:.4f}", "Contribution (Beta * X)": "{:.4f}"}),
            width="stretch",
        )
