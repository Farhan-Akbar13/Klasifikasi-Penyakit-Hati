import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import train as T

st.set_page_config(page_title="Klasifikasi Penyakit Hati", page_icon="🩺", layout="wide")

# ----------------------------------------------------------------------------
# Muat model (fallback: latih ulang bila file model hilang / versi scikit-learn beda)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Menyiapkan model...")
def get_bundle():
    if os.path.exists(T.MODEL_PATH):
        try:
            b = joblib.load(T.MODEL_PATH)
            if T.validate_bundle(b):
                return b, "dimuat dari file"
        except Exception:
            pass  # file rusak / beda versi library -> latih ulang
    return T.train_bundle(T.DATA_PATH), "dilatih ulang otomatis"


try:
    bundle, source = get_bundle()
except FileNotFoundError:
    st.error("File dataset tidak ditemukan. Pastikan folder `data/` berisi `ILPD.csv` "
             "dan struktur repository sama seperti di README.")
    st.stop()
except Exception as e:  # tampilkan pesan yang bisa dibaca, bukan traceback panjang
    st.error(f"Model gagal disiapkan: {type(e).__name__}: {e}")
    st.stop()
pipe, meta = bundle["pipeline"], bundle["meta"]
stats = meta["feature_stats"]

# ----------------------------------------------------------------------------
# Konfigurasi input
# ----------------------------------------------------------------------------
FIELDS = {
    # fitur: (label, satuan/bantuan, min, max, step)
    "Age": ("Usia (tahun)", "Usia pasien", 1, 100, 1),
    "Total_Bilirubin": ("Total Bilirubin (mg/dL)", "Rujukan umum ± 0,1–1,2 mg/dL", 0.1, 100.0, 0.1),
    "Direct_Bilirubin": ("Direct Bilirubin (mg/dL)", "Rujukan umum ± 0–0,3 mg/dL", 0.0, 30.0, 0.1),
    "Alkaline_Phosphotase": ("Alkaline Phosphatase (IU/L)", "Rujukan umum ± 44–147 IU/L", 10, 3000, 1),
    "Alamine_Aminotransferase": ("ALT / SGPT (IU/L)", "Rujukan umum ± 7–56 IU/L", 1, 3000, 1),
    "Aspartate_Aminotransferase": ("AST / SGOT (IU/L)", "Rujukan umum ± 10–40 IU/L", 1, 6000, 1),
    "Total_Protiens": ("Total Protein (g/dL)", "Rujukan umum ± 6,0–8,3 g/dL", 1.0, 12.0, 0.1),
    "Albumin": ("Albumin (g/dL)", "Rujukan umum ± 3,5–5,0 g/dL", 0.5, 7.0, 0.1),
    "Albumin_and_Globulin_Ratio": ("Rasio Albumin/Globulin", "Rujukan umum ± 1,0–2,2", 0.1, 4.0, 0.01),
}
NICE = {k: v[0] for k, v in FIELDS.items()}
NICE["Gender"] = "Jenis Kelamin"


def default_values():
    d = {f: stats[f]["median"] for f in T.NUM_FEATURES}
    d["Gender"] = 1.0
    return d


def set_values(vals):
    for f in T.NUM_FEATURES:
        lo, hi = FIELDS[f][2], FIELDS[f][3]
        st.session_state[f"in_{f}"] = float(min(max(vals[f], lo), hi))
    st.session_state["in_Gender"] = "Laki-laki" if vals["Gender"] >= 0.5 else "Perempuan"


if "in_Age" not in st.session_state:
    set_values(default_values())

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    thr = st.slider(
        "Ambang keputusan (threshold)", 0.30, 0.70, 0.50, 0.05,
        help="Prediksi 'pasien penyakit hati' bila probabilitas ≥ threshold. "
             "Threshold lebih rendah → lebih sensitif (lebih sedikit pasien terlewat), "
             "tetapi lebih banyak alarm palsu.")
    st.caption("Metrik di tab *Performa Model* dihitung pada threshold 0,50.")
    st.divider()
    st.subheader("Isi contoh data")
    for nm, vals in meta.get("examples", {}).items():
        st.button(nm, on_click=set_values, args=(vals,))
    st.button("Reset ke nilai median", on_click=set_values, args=(default_values(),),
              )
    st.divider()
    st.caption(f"Model: Logistic Regression (C = {meta['best_C']}) · {source}")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🩺 Klasifikasi Penyakit Hati")
st.markdown(
    "Aplikasi ini memprediksi apakah seorang pasien **termasuk kelompok pasien penyakit hati** "
    "berdasarkan hasil tes darah, menggunakan algoritma **Logistic Regression** yang dilatih pada "
    "*Indian Liver Patient Dataset (ILPD)*.")
st.warning(
    "⚠️ **Bukan alat diagnosis medis.** Hasil hanya untuk tujuan pembelajaran/penelitian. "
    "Konsultasikan kondisi kesehatan Anda kepada dokter.")

tab1, tab2, tab3 = st.tabs(["🔍 Prediksi", "📊 Performa Model", "ℹ️ Tentang Dataset & Metode"])

# ----------------------------------------------------------------------------
# Tab 1 — Prediksi
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Masukkan data pasien")
    cols = st.columns(3)
    values = {}
    for i, f in enumerate(T.NUM_FEATURES):
        label, hlp, lo, hi, step = FIELDS[f]
        is_int = isinstance(step, int)
        with cols[i % 3]:
            values[f] = st.number_input(
                label, min_value=float(lo), max_value=float(hi), step=float(step),
                format="%.0f" if is_int else "%.2f", key=f"in_{f}", help=hlp)
    with cols[len(T.NUM_FEATURES) % 3]:
        g = st.radio("Jenis Kelamin", ["Laki-laki", "Perempuan"], horizontal=True, key="in_Gender")
    values["Gender"] = 1 if g == "Laki-laki" else 0

    row = pd.DataFrame([values])[T.FEATURES]
    if st.button("🔎 Prediksi", type="primary"):
        st.session_state["last_row"] = row.iloc[0].to_dict()

    last = st.session_state.get("last_row")
    if last is not None:
        row_r = pd.DataFrame([last])[T.FEATURES]
        prob = float(pipe.predict_proba(row_r)[0, 1])
        label = int(prob >= thr)
        st.divider()
        st.caption("Hasil untuk data yang terakhir diprediksi (tekan *Prediksi* lagi setelah mengubah input).")
        c1, c2 = st.columns([1, 1])
        with c1:
            if label == 1:
                st.error(f"### Prediksi: {T.LABEL_NAMES[1]}")
            else:
                st.success(f"### Prediksi: {T.LABEL_NAMES[0]}")
            st.metric("Probabilitas pasien penyakit hati", f"{prob*100:.1f}%")
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(f"Threshold yang dipakai: {thr:.2f}. "
                       "Probabilitas hanyalah perkiraan model, bukan kepastian klinis.")
        with c2:
            st.markdown("**Faktor yang paling memengaruhi hasil ini**")
            ex = T.explain(pipe, row_r)
            ex["Fitur"] = ex["Fitur"].map(NICE)
            chart = ex.set_index("Fitur")["Kontribusi"]
            try:
                st.bar_chart(chart, horizontal=True)
            except TypeError:  # versi Streamlit lama tanpa parameter horizontal
                st.bar_chart(chart)
            st.caption("Kontribusi = koefisien × nilai terstandarisasi (terhadap log-odds). "
                       "Positif mendorong ke 'pasien penyakit hati', negatif ke sebaliknya.")

# ----------------------------------------------------------------------------
# Tab 2 — Performa model
# ----------------------------------------------------------------------------
with tab2:
    tm = meta["test_metrics"]
    st.subheader("Hasil pada data uji (20%, stratified)")
    m = st.columns(6)
    m[0].metric("Akurasi", f"{tm['accuracy']*100:.1f}%")
    m[1].metric("Presisi", f"{tm['precision']*100:.1f}%")
    m[2].metric("Recall", f"{tm['recall']*100:.1f}%")
    m[3].metric("Spesifisitas", f"{tm['specificity']*100:.1f}%")
    m[4].metric("F1-score", f"{tm['f1']*100:.1f}%")
    m[5].metric("ROC-AUC", f"{tm['roc_auc']:.3f}")

    cm = np.array(meta["confusion_matrix"])
    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(4, 3.4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Bukan", "Pasien"])
        ax.set_yticks([0, 1], ["Bukan", "Pasien"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title("Confusion Matrix")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=14)
        st.pyplot(fig)
        plt.close(fig)
    with b:
        fig, ax = plt.subplots(figsize=(4, 3.4))
        ax.plot(meta["roc_curve"]["fpr"], meta["roc_curve"]["tpr"], lw=2,
                label=f"AUC = {tm['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Kurva ROC")
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close(fig)

    cvm, cvs = meta["cv_metrics"], meta["cv_std"]
    st.markdown("**Cross-validation 5-fold (data latih):** " + " · ".join(
        f"{k} {cvm[k]*100:.1f}±{cvs[k]*100:.1f}%" if k != "roc_auc" else f"roc_auc {cvm[k]:.3f}±{cvs[k]:.3f}"
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]))

    st.markdown("**Pengaruh threshold (data uji)**")
    st.dataframe(pd.DataFrame(meta["thresholds"]), hide_index=True)
    st.caption("Menurunkan threshold menaikkan recall (lebih sedikit pasien terlewat) "
               "namun menurunkan spesifisitas (lebih banyak alarm palsu).")

    st.markdown("**Perbandingan skenario Logistic Regression**")
    st.dataframe(pd.DataFrame(meta["experiments"]), hide_index=True)
    st.markdown("**Pembanding dengan algoritma lain (data uji yang sama)**")
    st.dataframe(pd.DataFrame(meta["benchmark"]), hide_index=True)

    st.markdown("**Koefisien Logistic Regression** (fitur terstandarisasi; odds ratio per kenaikan 1 simpangan baku)")
    cdf = pd.DataFrame(meta["coefficients"])
    cdf["Fitur"] = cdf["Fitur"].map(NICE)
    st.dataframe(cdf, hide_index=True)

# ----------------------------------------------------------------------------
# Tab 3 — Tentang
# ----------------------------------------------------------------------------
with tab3:
    cc = meta["class_counts"]
    st.subheader("Dataset")
    st.markdown(
        f"""
**Indian Liver Patient Dataset (ILPD)** — UCI Machine Learning Repository / Kaggle.
Data dikumpulkan dari wilayah timur laut Andhra Pradesh, India.

- Jumlah baris mentah: **{meta['n_rows_raw']}**, duplikat dihapus: **{meta['n_duplicates']}**, dipakai: **{meta['n_rows']}**
- Kelas: **pasien penyakit hati = {cc['1']}**, **bukan pasien = {cc['0']}** (tidak seimbang)
- 10 fitur: usia, jenis kelamin, total & direct bilirubin, alkaline phosphatase, ALT (SGPT), AST (SGOT),
  total protein, albumin, dan rasio albumin/globulin
- Missing value hanya pada rasio A/G (diimputasi median)
""")
    st.subheader("Alur pemodelan")
    st.markdown(
        """
1. Hapus data duplikat → encoding jenis kelamin → pisah data latih/uji 80:20 (*stratified*)
2. Imputasi median → transformasi `log(1+x)` (mengurangi kemiringan distribusi) → standarisasi
3. **Logistic Regression** dengan `class_weight='balanced'` untuk menangani ketidakseimbangan kelas
4. Tuning parameter regularisasi **C** dengan GridSearchCV (5-fold, skor ROC-AUC)
5. Evaluasi: akurasi, presisi, recall, spesifisitas, F1, ROC-AUC, confusion matrix
""")
    st.subheader("Keterbatasan")
    st.markdown(
        """
- Dataset kecil (±570 baris) dan berasal dari satu wilayah, sehingga belum tentu berlaku untuk populasi lain.
- Performa model sedang (akurasi sekitar 70–75%, sejalan dengan banyak penelitian pada dataset ini).
- Model tidak menggantikan pemeriksaan klinis, pencitraan, maupun penilaian dokter.
""")
