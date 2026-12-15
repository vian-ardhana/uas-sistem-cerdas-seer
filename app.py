import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Survival Kanker Payudara (SEER) - UAS Sistem Cerdas",
    layout="wide"
)

# Load artefak model & daftar kolom dari Notebook 1 dan Notebook 2
@st.cache_resource
def load_artifacts():
    m_nb1 = joblib.load("model_nb1_revisi_uts.pkl")
    cols_nb1 = joblib.load("kolom_fitur_nb1.pkl")
    m_nb2 = joblib.load("model_nb2_hybrid_stacking.pkl")
    cols_nb2 = joblib.load("kolom_fitur_nb2.pkl")
    return m_nb1, cols_nb1, m_nb2, cols_nb2

model_nb1, cols_nb1, model_nb2, cols_nb2 = load_artifacts()

st.title("Sistem Prediksi Kelangsungan Hidup Pasien Kanker Payudara (Dataset SEER)")
st.caption("Implementasi Penanganan Class Imbalance (SMOTE & Hybrid Stacking XGBoost–Logistic Regression)")

tab_prediksi, tab_evaluasi = st.tabs([
    "Simulasi Prediksi Pasien",
    "Komparasi Evaluasi Model & Skenario Imbalance"
])

# ==============================================================================
# TAB 1: FORM INPUT PREDIKSI REAL-TIME
# ==============================================================================
with tab_prediksi:
    pilih_model = st.radio(
        "Pilih Arsitektur Model:",
        [
            "Notebook 2 (Artikel Jurnal): SMOTE + Hybrid Stacking (XGBoost + GB + LR)",
            "Notebook 1 (Revisi UTS): SMOTE + Tuned Gradient Boosting"
        ],
        horizontal=True
    )

    st.subheader("Input Data Klinis & Demografis Pasien")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Usia Saat Diagnosis (Age)", min_value=18, max_value=100, value=54)
        race = st.selectbox("Ras (Race)", ["White", "Black", "Other"])
        marital = st.selectbox(
            "Status Pernikahan (Marital Status)",
            ["Married", "Single", "Divorced", "Widowed", "Separated"]
        )
        t_stage = st.selectbox("T Stage (Ukuran Tumor Primer)", ["T1", "T2", "T3", "T4"], index=1)
        n_stage = st.selectbox("N Stage (Penyebaran Kelenjar Getah Bening)", ["N1", "N2", "N3"], index=0)

    with col2:
        sixth_stage = st.selectbox("6th Stage", ["IIA", "IIB", "IIIA", "IIIB", "IIIC"], index=1)
        grade = st.selectbox("Grade Histologis", ["1", "2", "3", "anaplastic; Grade IV"], index=1)
        a_stage = st.selectbox("A Stage (Penyebaran)", ["Regional", "Distant"], index=0)
        tumor_size = st.number_input("Ukuran Tumor (mm)", min_value=1, max_value=200, value=30)
        survival_months = st.number_input("Survival Months (Bulan Observasi)", min_value=1, max_value=120, value=60)

    with col3:
        estrogen = st.selectbox("Estrogen Status", ["Positive", "Negative"], index=0)
        progesterone = st.selectbox("Progesterone Status", ["Positive", "Negative"], index=0)
        node_examined = st.number_input("Regional Node Examined", min_value=1, max_value=100, value=14)
        node_positive = st.number_input("Reginol Node Positive", min_value=0, max_value=100, value=2)

    if st.button("Jalankan Prediksi Status Pasien", type="primary", use_container_width=True):
        # 1. Mapping sesuai preprocessing Colab
        t_map = {'T1': 1, 'T2': 2, 'T3': 3, 'T4': 4}
        n_map = {'N1': 1, 'N2': 2, 'N3': 3}
        s6_map = {'IIA': 1, 'IIB': 2, 'IIIA': 3, 'IIIB': 4, 'IIIC': 5}
        g_map = {'1': 1, '2': 2, '3': 3, 'anaplastic; Grade IV': 4}

        t_val = t_map[t_stage]
        n_val = n_map[n_stage]
        g_val = g_map[grade]
        er_val = 1 if estrogen == "Positive" else 0
        pr_val = 1 if progesterone == "Positive" else 0
        a_val = 1 if a_stage == "Distant" else 0

        # 2. Susun fitur dasar + Feature Engineering
        data_dict = {
            'Age': age,
            'T Stage': t_val,
            'N Stage': n_val,
            '6th Stage': s6_map[sixth_stage],
            'Grade': g_val,
            'A Stage': a_val,
            'Tumor Size': tumor_size,
            'Estrogen Status': er_val,
            'Progesterone Status': pr_val,
            'Regional Node Examined': node_examined,
            'Reginol Node Positive': node_positive,
            'Survival Months': survival_months,
            'Node_Positive_Ratio': node_positive / max(node_examined, 1),
            'Hormone_Receptor_Score': er_val + pr_val,
            'Stage_Severity_Index': t_val + n_val + g_val,
            'Age_x_NodePos': age * node_positive,
            'TumorSize_x_Grade': tumor_size * g_val,
            'ER_x_PR': er_val * pr_val,
            'Race_Other': 1 if race == "Other" else 0,
            'Race_White': 1 if race == "White" else 0,
            'Marital Status_Married': 1 if marital == "Married" else 0,
            'Marital Status_Separated': 1 if marital == "Separated" else 0,
            'Marital Status_Single': 1 if marital == "Single" else 0,
            'Marital Status_Widowed': 1 if marital == "Widowed" else 0,
        }

        df_input = pd.DataFrame([data_dict])

        # 3. Sesuaikan urutan kolom dengan model yang dipilih
        if "Notebook 2" in pilih_model:
            X_ready = df_input.reindex(columns=cols_nb2, fill_value=0)
            pred = model_nb2.predict(X_ready)[0]
            prob = model_nb2.predict_proba(X_ready)[0]
        else:
            X_ready = df_input.reindex(columns=cols_nb1, fill_value=0)
            pred = model_nb1.predict(X_ready)[0]
            prob = model_nb1.predict_proba(X_ready)[0]

        st.divider()
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            if pred == 0:
                st.success(f"Hasil Prediksi: **ALIVE (Bertahan Hidup)** — Probabilitas: {prob[0]*100:.2f}%")
            else:
                st.error(f"Hasil Prediksi: **DEAD (Risiko Tinggi Mortalitas)** — Probabilitas: {prob[1]*100:.2f}%")
        with res_col2:
            st.metric("Probabilitas Risiko Mortalitas (Kelas Dead)", f"{prob[1]*100:.2f}%")
            st.progress(float(prob[1]))

# ==============================================================================
# TAB 2: DOKUMENTASI KOMPARASI SKENARIO & JUSTIFIKASI METODE
# ==============================================================================
with tab_evaluasi:
    st.subheader("Ringkasan Skenario Penanganan Data Imbalance (SEER Dataset: 84,7% Alive vs 15,3% Dead)")
    st.markdown("""
    * **Skenario 1 — SMOTE (*Data-Level*):** Diterapkan secara ketat hanya pada data latih (`X_train`) di dalam `imblearn.pipeline.Pipeline` setelah *stratified split* 80:20 untuk mencegah *data leakage*, menghasilkan sampel sintetis kelas minoritas (`Dead`) hingga rasio 0,55.
    * **Skenario 2 — Class Weighting (*Algorithm-Level*):** Memberikan penalti kesalahan lebih besar pada kelas minoritas (`class_weight='balanced_subsample'` dan `scale_pos_weight`) tanpa mengubah distribusi fitur asli.
    * **Justifikasi Pemilihan:** Metode *Random Undersampling* ditolak karena membuang lebih dari 80% data kelas mayoritas (`Alive`), yang menghilangkan informasi klinis penting pada dataset medis berukuran 4.024 baris.
    """)

    st.info("Catatan: Lengkapi tabel di bawah ini dengan salinan output angka evaluasi dari Colab Notebook 1 dan Notebook 2 jika diperlukan untuk presentasi.")