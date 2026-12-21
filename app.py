import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Survival Kanker Payudara (SEER)",
    page_icon="🩺",
    layout="wide",
)

@st.cache_resource
def load_artifacts():
    model_best = joblib.load("model_terbaik_uas.pkl")
    model_base = joblib.load("model_baseline_uas.pkl")
    kolom_onehot = joblib.load("kolom_onehot_uas.pkl")
    fitur_terpilih = joblib.load("fitur_terpilih_uas.pkl")
    return model_best, model_base, kolom_onehot, fitur_terpilih

@st.cache_data
def load_eval_table():
    return pd.read_csv("hasil_evaluasi_uas.csv")

model_best, model_base, kolom_onehot, fitur_terpilih = load_artifacts()
df_eval = load_eval_table()

st.title("Prediksi Survival Kanker Payudara (Dataset SEER)")
st.caption(
    "UAS Sistem Cerdas — Vian Ardhana (2413030114 / 3A) | "
    "Adaptasi metodologi Nag et al. (2025) & penanganan imbalanced data pada dataset reihanenamdari/breast-cancer"
)

tab_pred, tab_eval = st.tabs(["Prediksi Pasien", "Komparasi Evaluasi Model"])

with tab_pred:
    st.subheader("Input Data Klinis Pasien")
    with st.form("form_prediksi"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age (Usia)", min_value=18, max_value=100, value=54)
            tumor_size = st.number_input("Tumor Size (mm)", min_value=1, max_value=200, value=30)
            reg_examined = st.number_input("Regional Node Examined", min_value=1, max_value=70, value=14)
            reg_positive = st.number_input("Reginol Node Positive", min_value=0, max_value=70, value=2)
            survival_months = st.number_input("Survival Months", min_value=1, max_value=120, value=72)

        with col2:
            race = st.selectbox("Race", ["White", "Black", "Other"])
            marital = st.selectbox(
                "Marital Status",
                ["Married", "Single", "Divorced", "Widowed", "Separated"],
            )
            t_stage = st.selectbox("T Stage", ["T1", "T2", "T3", "T4"])
            n_stage = st.selectbox("N Stage", ["N1", "N2", "N3"])
            stage_6th = st.selectbox("6th Stage", ["IIA", "IIB", "IIIA", "IIIB", "IIIC"])

        with col3:
            grade = st.selectbox("Grade", ["1", "2", "3", "anaplastic; Grade IV"])
            a_stage = st.selectbox("A Stage", ["Regional", "Distant"])
            estrogen = st.selectbox("Estrogen Status", ["Positive", "Negative"])
            progesterone = st.selectbox("Progesterone Status", ["Positive", "Negative"])

        submit = st.form_submit_button("Jalankan Prediksi", type="primary")

    if submit:
        data_input = pd.DataFrame([{
            "Age": age,
            "Race": race,
            "Marital Status": marital,
            "T Stage": t_stage,
            "N Stage": n_stage,
            "6th Stage": stage_6th,
            "Grade": grade,
            "A Stage": a_stage,
            "Tumor Size": tumor_size,
            "Estrogen Status": estrogen,
            "Progesterone Status": progesterone,
            "Regional Node Examined": reg_examined,
            "Reginol Node Positive": reg_positive,
            "Survival Months": survival_months,
        }])

        kolom_kat = data_input.select_dtypes(include="object").columns.tolist()
        X_input = pd.get_dummies(data_input, columns=kolom_kat, drop_first=False, dtype=int)
        X_input = X_input.reindex(columns=kolom_onehot, fill_value=0)
        X_input_sel = X_input[fitur_terpilih]

        pred_best = int(model_best.predict(X_input_sel)[0])
        prob_best = model_best.predict_proba(X_input_sel)[0]

        pred_base = int(model_base.predict(X_input)[0])
        prob_base = model_base.predict_proba(X_input)[0]

        st.divider()
        c_res1, c_res2 = st.columns(2)

        with c_res1:
            st.markdown("#### Model Utama: Two-Tier Hierarchical + SMOTE")
            if pred_best == 1:
                st.error(f"Prediksi: **Dead (Risiko Tinggi)** — Probabilitas Dead: **{prob_best[1]*100:.2f}%**")
            else:
                st.success(f"Prediksi: **Alive (Bertahan)** — Probabilitas Alive: **{prob_best[0]*100:.2f}%**")
            st.progress(float(prob_best[1]))

        with c_res2:
            st.markdown("#### Pembanding: Baseline Decision Tree")
            if pred_base == 1:
                st.warning(f"Prediksi: **Dead** — Probabilitas Dead: **{prob_base[1]*100:.2f}%**")
            else:
                st.info(f"Prediksi: **Alive** — Probabilitas Alive: **{prob_base[0]*100:.2f}%**")
            st.progress(float(prob_base[1]))

        with st.expander("Lihat 8 Fitur Aktif yang Dipakai Model Utama"):
            st.write(fitur_terpilih)
            st.dataframe(X_input_sel, use_container_width=True)

with tab_eval:
    st.subheader("Tabel Komparasi Hasil Eksperimen (Data Uji: 805 Pasien)")
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

    m1, m2, m3, m4 = st.columns(4)
    best_acc = df_eval.loc[df_eval["Accuracy (%)"].idxmax()]
    best_f1 = df_eval.loc[df_eval["F1-Score (Dead)"].idxmax()]
    best_rec = df_eval.loc[df_eval["Recall (Dead)"].idxmax()]
    base_row = df_eval.iloc[0]

    m1.metric("Baseline Accuracy", f"{base_row['Accuracy (%)']:.2f}%")
    m2.metric("Akurasi Tertinggi", f"{best_acc['Accuracy (%)']:.2f}%", f"{best_acc['Accuracy (%)'] - base_row['Accuracy (%)']:+.2f}%")
    m3.metric("F1-Score (Dead) Tertinggi", f"{best_f1['F1-Score (Dead)']:.4f}")
    m4.metric("Recall (Dead) Tertinggi", f"{best_rec['Recall (Dead)']:.4f}")

    st.markdown("#### Perbandingan Akurasi (%) dan F1-Score Kelas Dead")
    col_ch1, col_ch2 = st.columns(2)
    with col_ch1:
        st.bar_chart(df_eval.set_index("Eksperimen")["Accuracy (%)"])
    with col_ch2:
        st.bar_chart(df_eval.set_index("Eksperimen")["F1-Score (Dead)"])

    st.info(
        "**Catatan Adaptasi Metodologi:** Penelitian Nag et al. (2025) menggunakan registri SEER historis 1973–2011 "
        "(676.128 baris bersih, 322 atribut termasuk HER2 dan tempat lahir). Implementasi ini mengadaptasi alur "
        "seleksi fitur (korelasi > 0,85, ANOVA F-test, RFE → 8 fitur) serta arsitektur Two-Tier Hierarchical Ensemble "
        "pada subset SEER Kaggle (4.023 baris bersih) tanpa atribut HER2/tempat lahir."
    )