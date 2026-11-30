"""
Modul training & utilitas model: Klasifikasi Penyakit Hati (ILPD) dengan Logistic Regression.
Dipakai oleh app.py (fallback training ulang) dan bisa dijalankan langsung:  python train.py
"""
import os
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
# path absolut relatif ke lokasi file ini, supaya aman dijalankan dari folder mana pun
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "ILPD.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "liver_lr.joblib")

RAW_COLS = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Protiens", "Albumin",
    "Albumin_and_Globulin_Ratio", "Dataset",
]
FEATURES = RAW_COLS[:-1]
NUM_FEATURES = [c for c in FEATURES if c != "Gender"]
# urutan fitur setelah ColumnTransformer: numerik dulu, lalu Gender
TRANSFORMED_ORDER = NUM_FEATURES + ["Gender"]

LABEL_NAMES = {0: "Bukan pasien penyakit hati", 1: "Pasien penyakit hati"}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    """Baca CSV ILPD (dengan/tanpa header) dan kembalikan DataFrame berkolom standar."""
    df = pd.read_csv(path, header=None)
    if not pd.api.types.is_numeric_dtype(df[0]):  # file punya baris header
        df = pd.read_csv(path, header=0)
    df = df.iloc[:, :11].copy()
    df.columns = RAW_COLS
    for c in RAW_COLS:
        if c != "Gender":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def prepare(df):
    """Hapus duplikat, encoding Gender (Male=1), target: 1 = pasien hati, 0 = bukan."""
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True).copy()
    n_dup = n_raw - len(df)
    df["Gender"] = (df["Gender"].astype(str).str.lower() == "male").astype(int)
    y = (df["Dataset"] == 1).astype(int)
    X = df[FEATURES]
    return X, y, n_raw, n_dup


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def build_pipeline(C=1.0, class_weight="balanced", use_log=True):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if use_log:
        steps.append(("log", FunctionTransformer(np.log1p)))
    steps.append(("sc", StandardScaler()))
    prep = ColumnTransformer(
        [("num", Pipeline(steps), NUM_FEATURES), ("gen", "passthrough", ["Gender"])]
    )
    clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=2000,
                             random_state=RANDOM_STATE)
    return Pipeline([("prep", prep), ("clf", clf)])


def metrics_at(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def explain(pipeline, row_df):
    """Kontribusi tiap fitur terhadap log-odds (positif = mendorong ke 'pasien hati')."""
    z = pipeline.named_steps["prep"].transform(row_df[FEATURES])[0]
    coef = pipeline.named_steps["clf"].coef_[0]
    out = pd.DataFrame({"Fitur": TRANSFORMED_ORDER, "Kontribusi": coef * z})
    return out.sort_values("Kontribusi", key=np.abs, ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Training lengkap -> bundle {pipeline, meta}
# ----------------------------------------------------------------------------
def train_bundle(path=DATA_PATH):
    df = load_data(path)
    X, y, n_raw, n_dup = prepare(df)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    # --- skenario perbandingan (pengaruh imbalance & log transform)
    scenarios = {
        "LR dasar (tanpa log, tanpa class weight)": build_pipeline(1.0, None, False),
        "LR + log transform": build_pipeline(1.0, None, True),
        "LR + class_weight balanced": build_pipeline(1.0, "balanced", False),
        "LR + log + class_weight balanced": build_pipeline(1.0, "balanced", True),
    }
    experiments = []
    for name, p in scenarios.items():
        p.fit(Xtr, ytr)
        m = metrics_at(yte, p.predict_proba(Xte)[:, 1])
        experiments.append({"Skenario": name, **{k: round(v, 4) for k, v in m.items()}})

    # --- tuning C (class_weight balanced + log), skor ROC-AUC, 5-fold stratified
    gs = GridSearchCV(
        build_pipeline(1.0, "balanced", True),
        {"clf__C": [0.01, 0.05, 0.1, 0.5, 1, 5, 10]},
        cv=skf, scoring="roc_auc", n_jobs=1)
    gs.fit(Xtr, ytr)
    best = gs.best_estimator_
    best_C = float(gs.best_params_["clf__C"])

    proba = best.predict_proba(Xte)[:, 1]
    test_m = metrics_at(yte, proba)
    pred = (proba >= 0.5).astype(int)
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(yte, proba)

    cv = cross_validate(best, Xtr, ytr, cv=skf,
                        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    cv_m = {k[5:]: float(v.mean()) for k, v in cv.items() if k.startswith("test_")}
    cv_sd = {k[5:]: float(v.std()) for k, v in cv.items() if k.startswith("test_")}

    thresholds = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        m = metrics_at(yte, proba, t)
        thresholds.append({"Threshold": t, **{k: round(v, 4) for k, v in m.items() if k != "roc_auc"}})

    coef = best.named_steps["clf"].coef_[0]
    coefficients = [
        {"Fitur": f, "Koefisien": round(float(c), 4), "Odds Ratio": round(float(np.exp(c)), 4)}
        for f, c in zip(TRANSFORMED_ORDER, coef)]
    coefficients.sort(key=lambda d: abs(d["Koefisien"]), reverse=True)

    # --- benchmark model lain (hanya pembanding)
    bench_models = {
        "Logistic Regression (model utama)": best,
        "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(200, class_weight="balanced", random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(5),
        "SVM (RBF)": SVC(class_weight="balanced", probability=True, random_state=RANDOM_STATE),
    }
    benchmark = []
    for name, m in bench_models.items():
        if name.startswith("Logistic"):
            p = m
        else:
            p = Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler()), ("m", m)]).fit(Xtr, ytr)
        mm = metrics_at(yte, p.predict_proba(Xte)[:, 1])
        benchmark.append({"Model": name, **{k: round(v, 4) for k, v in mm.items()}})

    stats = {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                 "median": float(X[c].median())} for c in NUM_FEATURES}

    # contoh pasien dari data uji: satu yang paling meyakinkan 'pasien', satu 'bukan'
    te = Xte.copy()
    te["p"] = proba
    te["y"] = yte.values
    pos = te[te.y == 1].sort_values("p", ascending=False).iloc[0]
    neg = te[te.y == 0].sort_values("p", ascending=True).iloc[0]
    ex = {nm: {f: float(r[f]) for f in FEATURES}
          for nm, r in [("Contoh 1 (pasien penyakit hati)", pos),
                        ("Contoh 2 (bukan pasien)", neg)]}

    meta = {
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "n_rows_raw": int(n_raw), "n_duplicates": int(n_dup), "n_rows": int(len(X)),
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "best_C": best_C,
        "cv_best_roc_auc": float(gs.best_score_),
        "test_metrics": {k: float(v) for k, v in test_m.items()},
        "cv_metrics": cv_m, "cv_std": cv_sd,
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "experiments": experiments, "benchmark": benchmark,
        "thresholds": thresholds, "coefficients": coefficients,
        "feature_stats": stats, "examples": ex,
    }
    return {"pipeline": best, "meta": meta}


def validate_bundle(bundle):
    """Bundle valid bila strukturnya benar dan versi scikit-learn sama dengan runtime."""
    return (isinstance(bundle, dict) and "pipeline" in bundle and "meta" in bundle
            and bundle["meta"].get("sklearn_version") == sklearn.__version__)


if __name__ == "__main__":
    b = train_bundle()
    joblib.dump(b, MODEL_PATH)
    m = b["meta"]
    print("Model tersimpan ->", MODEL_PATH)
    print("C terbaik:", m["best_C"])
    print({k: round(v, 3) for k, v in m["test_metrics"].items()})
    print("Confusion matrix [[TN,FP],[FN,TP]]:", m["confusion_matrix"])
    for e in m["experiments"]:
        print(e)
    for e in m["benchmark"]:
        print(e)
    for e in m["thresholds"]:
        print(e)
    print(m["coefficients"])
    print(m["examples"])
