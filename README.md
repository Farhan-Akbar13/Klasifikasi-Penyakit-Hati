# 🩺 Klasifikasi Penyakit Hati Berdasarkan Hasil Tes Darah Menggunakan Logistic Regression

UTS Pembelajaran Mesin — aplikasi web (Streamlit) untuk mengklasifikasikan pasien penyakit hati
berdasarkan *Indian Liver Patient Dataset (ILPD)*.

> ⚠️ Bukan alat diagnosis medis. Hanya untuk pembelajaran/penelitian.

## Struktur
```
├── app.py               # aplikasi Streamlit
├── train.py             # pipeline training (python train.py -> membuat model/liver_lr.joblib)
├── data/ILPD.csv        # dataset (UCI / Kaggle)
├── model/liver_lr.joblib# model hasil training (pipeline + metadata evaluasi)
├── requirements.txt
└── .streamlit/config.toml
```

## Jalankan lokal
```bash
pip install -r requirements.txt
python train.py          # opsional: latih ulang model
streamlit run app.py
```
Jika `model/liver_lr.joblib` tidak ada atau versi scikit-learn berbeda, `app.py` akan melatih ulang
model secara otomatis dari `data/ILPD.csv`.

## Deploy gratis ke Streamlit Community Cloud
1. Buat repository GitHub baru (public) dan unggah **seluruh isi folder ini**.
2. Buka https://share.streamlit.io → *Sign in with GitHub* → **Create app / New app**.
3. Pilih repository, branch `main`, **Main file path: `app.py`**.
4. (Opsional) *Advanced settings* → pilih Python 3.11 atau 3.12.
5. Klik **Deploy**. Tautan `https://<nama-app>.streamlit.app` itulah yang dikumpulkan sebagai link aplikasi.

## Alur model
Hapus duplikat → imputasi median → `log(1+x)` → standarisasi → Logistic Regression
(`class_weight='balanced'`, C dituning dengan GridSearchCV 5-fold, skor ROC-AUC).

## Sumber data
Ramana, B. & Venkateswarlu, N. (2022). *ILPD (Indian Liver Patient Dataset)*.
UCI Machine Learning Repository. https://doi.org/10.24432/C5D02C

## Troubleshooting
- **App error saat deploy:** buka app → *Manage app* (pojok kanan bawah) → lihat *Logs*. Pastikan struktur repo persis seperti di atas
  (`app.py` dan `train.py` sejajar, ada folder `data/` berisi `ILPD.csv`, dan `requirements.txt` di root repo).
- **Versi Python:** di *Advanced settings* pilih Python 3.11 atau 3.12.
- **Jalankan lokal:** `streamlit run app.py` (path file sudah absolut, aman dari folder mana pun).
- Jika file model hilang atau versi scikit-learn berbeda, app melatih ulang otomatis dari `data/ILPD.csv`.
