"""HR Analytics Dashboard (Streamlit) sử dụng mô hình Logistic Regression."""

import html
import math
from pathlib import Path
from string import Template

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

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
RANDOM_STATE = 42

NUMERICAL_FEATURES = ["city_development_index", "training_hours"]
ORDINAL_FEATURES = ["education_level", "experience"]
NOMINAL_MODE_FEATURES = ["enrolled_university", "last_new_job", "relevent_experience"]
CATEGORICAL_FEATURES = ["company_type", "company_size", "major_discipline"]
ALL_FEATURES = NUMERICAL_FEATURES + ORDINAL_FEATURES + NOMINAL_MODE_FEATURES + CATEGORICAL_FEATURES

EDU_ORDER = ["Primary School", "High School", "Graduate", "Masters", "Phd"]
EXP_ORDER = ["<1"] + [str(i) for i in range(1, 21)] + [">20"]
JOB_ORDER = ["never", "1", "2", "3", "4", ">4"]

PAGES = {
    "01 — Tổng quan dữ liệu": ("01 — Tổng quan dữ liệu", "Thống kê số lượng ứng viên, tỷ lệ hai lớp và các chỉ số mô hình Logistic Regression."),
    "02 — Phân tích dữ liệu": ("02 — Phân tích dữ liệu", "Biểu đồ tương tác, bộ lọc theo kinh nghiệm, học vấn, công ty và các đặc trưng khác."),
    "03 — Dự đoán ứng viên": ("03 — Dự đoán ứng viên", "Nhập hồ sơ ứng viên, nhấn dự đoán và nhận kết quả xác suất từ mô hình Logistic Regression."),
    "04 — Giải thích mô hình": ("04 — Giải thích mô hình", "Hiển thị hệ số Beta, đóng góp của từng đặc trưng và giải thích kết quả cá nhân."),
}


def load_web_asset(filename: str) -> str:
    """Đọc file tĩnh trong thư mục web/."""
    return (WEB_DIR / filename).read_text(encoding="utf-8")


def render_html(template_name: str, **context: object) -> None:
    """Render template HTML với các giá trị đã escape an toàn."""
    safe_ctx = {k: html.escape(str(v)) for k, v in context.items()}
    markup = Template(load_web_asset(template_name)).safe_substitute(safe_ctx)
    st.markdown(markup, unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Đọc aug_train.csv và chuẩn hóa các cột dùng cho mô hình."""
    candidates = [BASE_DIR / "aug_train.csv", BASE_DIR / "data" / "aug_train.csv"]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        st.error("Không tìm thấy file dữ liệu `aug_train.csv`.")
        st.stop()

    df = pd.read_csv(data_path, sep=";")
    if "company_size" in df.columns:
        df["company_size"] = df["company_size"].replace(
            {"Thg10-49": "10-49", "Oct-49": "10-49", "10/49": "10-49"}
        )

    drop_cols = [c for c in ["enrollee_id", "city", "gender"] if c in df.columns]
    df_model = df.drop(columns=drop_cols).copy()
    return df, df_model, str(data_path)


@st.cache_resource
def train_logistic_model(df_model: pd.DataFrame):
    """Huấn luyện Pipeline tiền xử lý + Logistic Regression trên tập Train 80%."""
    X = df_model.drop(columns=["target"])
    y = df_model["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    ordinal_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[EDU_ORDER, EXP_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    # pandas 3.x trả về view read-only khi cắt 1 cột -> copy sang mảng writable cho SimpleImputer (sklearn 1.3)
    nominal_mode_transformer = Pipeline([
        ("copy", FunctionTransformer(lambda x: x.to_numpy(copy=True), feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_transformer, NUMERICAL_FEATURES),
        ("ord", ordinal_transformer, ORDINAL_FEATURES),
        ("nom_mode", nominal_mode_transformer, NOMINAL_MODE_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            solver="liblinear",
            C=1.0,
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])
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
        pd.DataFrame({
            "Feature": feature_names,
            "Coefficient": betas,
            "Abs_Coefficient": np.abs(betas),
        })
        .sort_values("Coefficient", ascending=False)
        .reset_index(drop=True)
    )

    return model, X_train, X_test, y_train, y_test, metrics, roc_df, coef_df, intercept


def explain_single_candidate(model: Pipeline, X_sample: pd.DataFrame):
    """Tính đóng góp từng biến (Beta_i * X_i), Z và xác suất Sigmoid cho 1 hồ sơ."""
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

    table = pd.DataFrame({
        "Feature": feature_names,
        "Feature Value (X)": x_values,
        "Coefficient (Beta)": betas,
        "Contribution (Beta * X)": contributions,
        "Abs_Contribution": np.abs(contributions),
    })
    return beta_0, z, prob, pred, table


def plot_group_rate_bar(df: pd.DataFrame, group_col: str, label_title: str, color: str) -> alt.Chart:
    """Vẽ biểu đồ cột ngang thể hiện tỷ lệ gia nhập (%) theo nhóm phân loại."""
    agg_df = (
        df.groupby(group_col, as_index=False)
        .agg(So_luong=("target", "count"), Ty_le=("target", lambda s: round(s.mean() * 100, 2)))
        .sort_values("Ty_le", ascending=False)
    )
    return (
        alt.Chart(agg_df)
        .mark_bar(color=color, cornerRadiusEnd=4)
        .encode(
            y=alt.Y(f"{group_col}:N", sort="-x", title=label_title),
            x=alt.X("Ty_le:Q", title="Tỷ lệ gia nhập doanh nghiệp (%)"),
            tooltip=[group_col, "So_luong", "Ty_le"],
        )
        .properties(height=280)
    )


def render_page_01(df_model: pd.DataFrame, metrics: dict, roc_df: pd.DataFrame, test_count: int) -> None:
    total_rows = len(df_model)
    stay_count = int((df_model["target"] == 0).sum())
    leave_count = int((df_model["target"] == 1).sum())
    stay_pct = stay_count / total_rows * 100
    leave_pct = leave_count / total_rows * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng số ứng viên", f"{total_rows:,}", f"{df_model.shape[1] - 1} đặc trưng đầu vào")
    c2.metric("Không gia nhập doanh nghiệp (0)", f"{stay_count:,}", f"{stay_pct:.1f}%")
    c3.metric("Có gia nhập doanh nghiệp (1)", f"{leave_count:,}", f"{leave_pct:.1f}%")
    c4.metric("Tổng giá trị thiếu (NaN)", f"{int(df_model.isna().sum().sum()):,}", "0 dòng trùng lặp")

    st.markdown(f"### Hiệu năng mô hình Logistic Regression (Tập Test 20% — {test_count:,} ứng viên)")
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
        target_df = pd.DataFrame({
            "Nhãn": ["Không gia nhập (0)", "Có gia nhập (1)"],
            "Số lượng": [stay_count, leave_count],
            "Tỷ lệ (%)": [round(stay_pct, 2), round(leave_pct, 2)],
        })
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
        cm_df = pd.DataFrame([
            {"Thực tế": "Không gia nhập (0)", "Dự đoán": "Không gia nhập (0)", "Số lượng": int(cm[0, 0])},
            {"Thực tế": "Không gia nhập (0)", "Dự đoán": "Có gia nhập (1)", "Số lượng": int(cm[0, 1])},
            {"Thực tế": "Có gia nhập (1)", "Dự đoán": "Không gia nhập (0)", "Số lượng": int(cm[1, 0])},
            {"Thực tế": "Có gia nhập (1)", "Dự đoán": "Có gia nhập (1)", "Số lượng": int(cm[1, 1])},
        ])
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
        diag_line = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            color="gray", strokeDash=[5, 5]
        ).encode(x="x:Q", y="y:Q")
        st.altair_chart((roc_line + diag_line).properties(height=300), width="stretch")

    tab_preview, tab_missing = st.tabs(["Xem trước dữ liệu (10 dòng đầu)", "Thống kê giá trị thiếu (Missing Values)"])
    with tab_preview:
        st.dataframe(df_model.head(10), width="stretch")
    with tab_missing:
        missing_summary = pd.DataFrame({
            "Số lượng thiếu": df_model.isna().sum(),
            "Tỷ lệ thiếu (%)": (df_model.isna().mean() * 100).round(2),
        }).sort_values("Tỷ lệ thiếu (%)", ascending=False)
        st.dataframe(missing_summary, width="stretch")


def render_page_02(df_model: pd.DataFrame) -> None:
    df_eda = df_model.copy()
    for col in ORDINAL_FEATURES + NOMINAL_MODE_FEATURES + CATEGORICAL_FEATURES:
        df_eda[col] = df_eda[col].fillna("Chưa khai báo (Missing)")

    with st.expander("Bộ lọc dữ liệu tương tác", expanded=True):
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
        df_eda["education_level"].isin(sel_edu)
        & df_eda["experience"].isin(sel_exp)
        & df_eda["company_size"].isin(sel_csize)
        & df_eda["company_type"].isin(sel_ctype)
        & df_eda["enrolled_university"].isin(sel_univ)
        & df_eda["city_development_index"].between(sel_cdi[0], sel_cdi[1])
    ].copy()

    if filtered.empty:
        st.warning("Không có ứng viên nào khớp với bộ lọc hiện tại. Hãy nới rộng bộ lọc ở trên.")
        return

    k1, k2, k3, k4 = st.columns(4)
    leave_rate_flt = filtered["target"].mean() * 100
    base_rate = df_eda["target"].mean() * 100
    k1.metric("Số ứng viên sau lọc", f"{len(filtered):,}", f"{len(filtered) / len(df_eda) * 100:.1f}% tổng mẫu")
    k2.metric("Tỷ lệ gia nhập DN (Nhóm lọc)", f"{leave_rate_flt:.1f}%", f"{leave_rate_flt - base_rate:+.1f}% so với TB chung")
    k3.metric("CDI trung bình", f"{filtered['city_development_index'].mean():.3f}")
    k4.metric("Giờ đào tạo trung bình", f"{filtered['training_hours'].mean():.1f} giờ")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Tỷ lệ gia nhập doanh nghiệp theo Học vấn")
        st.altair_chart(plot_group_rate_bar(filtered, "education_level", "Học vấn", "#2b5c8f"), width="stretch")
    with col_b:
        st.subheader("Tỷ lệ gia nhập doanh nghiệp theo Quy mô công ty")
        st.altair_chart(plot_group_rate_bar(filtered, "company_size", "Quy mô công ty", "#d95f02"), width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Tỷ lệ gia nhập doanh nghiệp theo Số năm kinh nghiệm")
        exp_agg = filtered.groupby("experience", as_index=False).agg(
            So_luong=("target", "count"),
            Ty_le=("target", lambda s: round(s.mean() * 100, 2)),
        )
        exp_sort = [e for e in EXP_ORDER if e in exp_agg["experience"].values] + ["Chưa khai báo (Missing)"]
        chart_exp = (
            alt.Chart(exp_agg)
            .mark_line(point=True, color="#1b9e77", strokeWidth=2.5)
            .encode(
                x=alt.X("experience:N", sort=exp_sort, title="Số năm kinh nghiệm"),
                y=alt.Y("Ty_le:Q", title="Tỷ lệ gia nhập doanh nghiệp (%)"),
                tooltip=["experience", "So_luong", "Ty_le"],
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

    with st.expander("Xem bảng dữ liệu chi tiết sau lọc (tối đa 200 dòng đầu)"):
        st.dataframe(filtered.head(200), width="stretch")


def render_page_03(model: Pipeline, X_test: pd.DataFrame) -> None:
    col_preset1, col_preset2 = st.columns([2, 3])
    with col_preset1:
        sample_idx_pick = st.number_input(
            "Hoặc nạp nhanh hồ sơ từ tập Test (chỉ số dòng):",
            min_value=0,
            max_value=len(X_test) - 1,
            value=0,
            step=1,
        )
    with col_preset2:
        st.write("")
        st.write("")
        if st.button("Nạp hồ sơ mẫu từ tập Test"):
            row_sample = X_test.iloc[int(sample_idx_pick)]
            for col in ALL_FEATURES:
                val = row_sample[col]
                st.session_state[f"inp_{col}"] = None if pd.isna(val) else val
            st.toast(f"Đã nạp ứng viên #{sample_idx_pick} từ tập Test!")

    def get_default(col: str, fallback):
        key = f"inp_{col}"
        return st.session_state[key] if key in st.session_state and st.session_state[key] is not None else fallback

    with st.form("candidate_prediction_form"):
        st.subheader("Nhập thông tin hồ sơ ứng viên (10 đặc trưng)")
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
        clean = lambda v: np.nan if v == "(Thiếu / Missing)" else v
        input_df = pd.DataFrame([{
            "city_development_index": float(cdi_val),
            "training_hours": int(train_hrs),
            "education_level": clean(edu_val),
            "experience": clean(exp_val),
            "last_new_job": clean(job_val),
            "relevent_experience": rel_val,
            "enrolled_university": clean(univ_val),
            "major_discipline": clean(major_val),
            "company_size": clean(csize_val),
            "company_type": clean(ctype_val),
        }])

        prob_leave = float(model.predict_proba(input_df)[0, 1])
        prob_stay = 1.0 - prob_leave
        pred_cls = int(model.predict(input_df)[0])

        st.session_state["last_candidate_df"] = input_df
        st.session_state["last_candidate_prob"] = prob_leave

        st.markdown("### Kết quả dự đoán")
        r1, r2, r3 = st.columns(3)
        r1.metric("Xác suất CÓ GIA NHẬP DOANH NGHIỆP (Target = 1)", f"{prob_leave * 100:.2f}%")
        r2.metric("Xác suất KHÔNG GIA NHẬP DOANH NGHIỆP (Target = 0)", f"{prob_stay * 100:.2f}%")
        r3.metric("Phân loại (Ngưỡng 0.50)", "CÓ GIA NHẬP (1)" if pred_cls == 1 else "KHÔNG GIA NHẬP (0)")

        st.progress(min(max(prob_leave, 0.0), 1.0))
        render_html(
            "prediction_summary.html",
            label_text="Có gia nhập doanh nghiệp (1)" if pred_cls == 1 else "Không gia nhập doanh nghiệp (0)",
            prob_pct=f"{prob_leave * 100:.2f}",
            badge_class="join" if pred_cls == 1 else "",
            badge_text="Target = 1" if pred_cls == 1 else "Target = 0",
        )
        st.info("Chuyển sang mục **04 — Giải thích mô hình** ở thanh bên trái để xem chi tiết từng yếu tố đã đóng góp bao nhiêu vào kết quả dự đoán này.")


def render_page_04(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, coef_df: pd.DataFrame) -> None:
    tab_global, tab_local = st.tabs(["1. Hệ số Beta (Toàn cục)", "2. Đóng góp đặc trưng & Giải thích cá nhân"])

    with tab_global:
        st.subheader("Hệ số hồi quy Beta (β)")
        st.markdown(
            """
            - **Beta < 0 (Màu xanh):** Khi giá trị đặc trưng tăng, xác suất gia nhập doanh nghiệp **giảm**.
            - **Beta > 0 (Màu đỏ):** Khi giá trị đặc trưng tăng, xác suất gia nhập doanh nghiệp **tăng**.
            - *Lưu ý (`DS04` trang 13):* Hệ số phản ánh **mối liên hệ thống kê (tương quan)** trong mô hình, không đồng nghĩa quan hệ nhân quả tuyệt đối.
            """
        )

        top_n = st.slider("Số lượng đặc trưng mạnh nhất hiển thị trên biểu đồ:", 5, len(coef_df), min(20, len(coef_df)))
        top_coef_df = coef_df.sort_values("Abs_Coefficient", ascending=False).head(top_n).sort_values("Coefficient")
        top_coef_df["Hướng tác động"] = np.where(
            top_coef_df["Coefficient"] < 0, "Giảm xác suất (Beta < 0)", "Tăng xác suất (Beta > 0)"
        )

        chart_beta = (
            alt.Chart(top_coef_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y(
                    "Feature:N",
                    sort=top_coef_df["Feature"].tolist(),
                    title="Đặc trưng sau mã hóa",
                    axis=alt.Axis(labelLimit=350),
                ),
                x=alt.X("Coefficient:Q", title="Hệ số Beta (β)"),
                color=alt.Color(
                    "Hướng tác động:N",
                    scale=alt.Scale(
                        domain=["Giảm xác suất (Beta < 0)", "Tăng xác suất (Beta > 0)"],
                        range=["#2ca02c", "#d62728"],
                    ),
                ),
                tooltip=["Feature", alt.Tooltip("Coefficient:Q", format=".4f"), alt.Tooltip("Abs_Coefficient:Q", format=".4f")],
            )
            .properties(height=max(350, top_n * 24))
        )
        st.altair_chart(chart_beta, width="stretch")

        st.subheader("Bảng toàn bộ hệ số Beta")
        st.dataframe(
            coef_df[["Feature", "Coefficient", "Abs_Coefficient"]].style.format({"Coefficient": "{:.4f}", "Abs_Coefficient": "{:.4f}"}),
            width="stretch",
        )

    with tab_local:
        st.subheader("Giải thích kết quả cá nhân: Z = β₀ + Σ(βᵢ · Xᵢ)")
        source_options = ["Chọn ứng viên trong tập Test (X_test)"]
        if "last_candidate_df" in st.session_state:
            source_options.insert(0, "Ứng viên vừa nhập ở mục 03")

        src_choice = st.radio("Nguồn hồ sơ cần giải thích:", source_options, horizontal=True)
        if src_choice == "Ứng viên vừa nhập ở mục 03":
            X_sample = st.session_state["last_candidate_df"]
            st.caption("Đang giải thích cho hồ sơ bạn vừa nhập ở phân hệ **03 — Dự đoán ứng viên**.")
        else:
            sample_idx = st.number_input(
                f"Nhập chỉ số ứng viên trong tập Test (`sample_index` từ 0 đến {len(X_test) - 1}):",
                min_value=0,
                max_value=len(X_test) - 1,
                value=0,
                step=1,
            )
            X_sample = X_test.iloc[[int(sample_idx)]]
            actual_y = int(y_test.iloc[int(sample_idx)])
            st.caption(
                f"Đang giải thích cho ứng viên **#{int(sample_idx)}** trong tập Test | Nhãn thực tế: "
                f"**{'Có gia nhập (1)' if actual_y == 1 else 'Không gia nhập (0)'}**"
            )

        with st.expander("Thông tin hồ sơ gốc của ứng viên đang phân tích", expanded=True):
            st.dataframe(X_sample, width="stretch")

        b0, z_val, prob_val, pred_val, contrib_df = explain_single_candidate(model, X_sample)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Hệ số chặn (β₀)", f"{b0:.4f}")
        k2.metric("Tổng tuyến tính (Z)", f"{z_val:.4f}")
        k3.metric("Xác suất Sigmoid P(Y=1)", f"{prob_val * 100:.2f}%")
        k4.metric("Dự đoán phân lớp", "Có gia nhập (1)" if pred_val == 1 else "Không gia nhập (0)")

        st.markdown("#### Biểu đồ đóng góp của từng đặc trưng (`Contribution = βᵢ · Xᵢ`)")
        active_contrib = (
            contrib_df[contrib_df["Abs_Contribution"] > 1e-6]
            .sort_values("Abs_Contribution", ascending=False)
            .head(15)
            .sort_values("Contribution (Beta * X)")
        )
        active_contrib["Tác động"] = np.where(
            active_contrib["Contribution (Beta * X)"] < 0,
            "Kéo giảm xác suất gia nhập doanh nghiệp",
            "Đẩy tăng xác suất gia nhập doanh nghiệp",
        )

        chart_contrib = (
            alt.Chart(active_contrib)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y(
                    "Feature:N",
                    sort=active_contrib["Feature"].tolist(),
                    title="Đặc trưng",
                    axis=alt.Axis(labelLimit=350),
                ),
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


def main() -> None:
    st.set_page_config(
        page_title="HR Analytics — Logistic Regression Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(f"<style>{load_web_asset('style.css')}</style>", unsafe_allow_html=True)

    _, df_model, data_source_path = load_data()
    model, _, X_test, _, y_test, metrics, roc_df, coef_df, _ = train_logistic_model(df_model)

    st.sidebar.title("HR Analytics Dashboard")
    st.sidebar.caption("Mô hình: Logistic Regression (`notebook.ipynb`)")
    selected_page = st.sidebar.radio("Chọn phân hệ", list(PAGES.keys()))
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        **Cấu trúc 4 phân hệ:**
        - **01 — Tổng quan dữ liệu:** Thống kê ứng viên, tỷ lệ 2 lớp & chỉ số mô hình.
        - **02 — Phân tích dữ liệu:** Biểu đồ tương tác & bộ lọc đa chiều.
        - **03 — Dự đoán ứng viên:** Nhập hồ sơ & nhận xác suất dự đoán.
        - **04 — Giải thích mô hình:** Hệ số Beta & giải thích cá nhân.
        """
    )
    st.sidebar.caption(f"Nguồn dữ liệu: `{Path(data_source_path).name}` ({len(df_model):,} dòng)")

    title, subtitle = PAGES[selected_page]
    render_html("page_header.html", title=title, subtitle=subtitle)

    if selected_page == "01 — Tổng quan dữ liệu":
        render_page_01(df_model, metrics, roc_df, len(X_test))
    elif selected_page == "02 — Phân tích dữ liệu":
        render_page_02(df_model)
    elif selected_page == "03 — Dự đoán ứng viên":
        render_page_03(model, X_test)
    else:
        render_page_04(model, X_test, y_test, coef_df)

    st.iframe(f"<script>{load_web_asset('app.js')}</script>", height=1)


main()
