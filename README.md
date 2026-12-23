# Prediksi Survival Kanker Payudara (Dataset SEER)

Aplikasi web interaktif berbasis Streamlit untuk memprediksi status *survival* pasien kanker payudara menggunakan dataset SEER dengan alur pengembangan CRISP-DM. Proyek ini dibuat sebagai bagian dari UAS Mata Kuliah Sistem Cerdas (Semester 5, S1 Sistem Informasi).

## Live Demo
- Aplikasi Streamlit: https://uas-sistem-cerdas-seer-fbhf4d35ynxznehvlfzrdo.streamlit.app

## Tampilan Aplikasi
<img width="1918" height="1089" alt="Streamlit" src="https://github.com/user-attachments/assets/0df53b4f-f08b-40f3-8a71-6ac24b04321d" /> ##Prediksi Pasien
<img width="1919" height="963" alt="streamlitt" src="https://github.com/user-attachments/assets/4851fd11-70ba-474a-9af0-5e04bb97e486" /> ##Komparasi Evaluasi Model


## Ringkasan Metodologi
- **Dataset:** SEER Breast Cancer Dataset dari Kaggle (`reihanenamdari/breast-cancer`), `Breast_Cancer.csv` berjumlah 4.024 baris dengan distribusi kelas tidak seimbang (84,69% *Alive*, 15,31% *Dead*).
- **Pendekatan:** Kerangka kerja CRISP-DM dengan seleksi fitur mengacu pada penelitian Nag et al. (2025).
- **Pemodelan & Evaluasi:** Pengujian strategi penanganan ketidakseimbangan kelas (*SMOTE* vs *Class Weighting*) dan pemodelan *Hierarchical Ensemble*. Model utama yang di-*deploy* ke antarmuka Streamlit adalah **Nag Usulan: Hierarchical + SMOTE**.

## Struktur Berkas
- `app.py` — kode utama antarmuka web Streamlit.
- `requirements.txt` — daftar dependensi dan versi pustaka untuk *deployment*.
- `notebooks/Breast-Cancer_UAS.ipynb` — dokumentasi eksperimen, EDA, dan pelatihan model di Google Colab.
- `model_terbaik_uas.pkl` & `model_baseline_uas.pkl` — artefak model terlatih.
- `kolom_onehot_uas.pkl` & `fitur_terpilih_uas.pkl` — artefak pra-pemrosesan dan fitur terpilih.
- `hasil_evaluasi_uas.csv` — ringkasan hasil evaluasi model.

## Cara Menjalankan Lokal
```bash
git clone https://github.com/vian-ardhana/uas-sistem-cerdas-seer.git
cd uas-sistem-cerdas-seer
pip install -r requirements.txt
streamlit run app.py
```
