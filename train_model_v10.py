
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from app import preprocessing


# ==========================================
# 1. KONFIGURASI
# ==========================================

DATASET_ASLI = "datasets/dataset_final_audit_v22.xlsx"
MODEL_DIR = "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

MAX_FEATURES_OPTIONS = [
    3000,
    5000
]

NGRAM_OPTIONS = [
    (1, 1),
    (1, 2)
]

ALPHA_OPTIONS = [
    0.05,
    0.1,
    0.5,
    1.0,
    2.0
]

LABEL_VALID = ["positif", "negatif", "netral"]

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# 2. MEMBACA DATASET ASLI
# ==========================================

print("\n=== MEMBACA DATASET ASLI V22 ===")

df = pd.read_excel(DATASET_ASLI)

print("Jumlah data awal:", len(df))

if len(df) != 459:
    raise ValueError("Jumlah data V22 tidak sesuai: seharusnya 459.")

df = df.dropna(subset=["text", "sentiment"]).copy()

df["text"] = df["text"].astype(str).str.strip()

df["sentiment"] = (
    df["sentiment"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df = df[
    (df["text"] != "") &
    (df["sentiment"].isin(LABEL_VALID))
].copy()

konflik = df.groupby("text")["sentiment"].nunique()
konflik = konflik[konflik > 1]

if not konflik.empty:
    raise ValueError("Ditemukan teks dengan label berbeda.")

df = df.drop_duplicates(subset=["text"]).copy()

print("Setelah pembersihan:", len(df))


# ==========================================
# 3. PREPROCESSING
# ==========================================

print("\n=== PREPROCESSING ===")

df["processed"] = df["text"].apply(preprocessing)

df["processed"] = (
    df["processed"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df = df[df["processed"] != ""].copy()

konflik = df.groupby("processed")["sentiment"].nunique()
konflik = konflik[konflik > 1]

if not konflik.empty:
    raise ValueError(
        "Hasil preprocessing memiliki label berbeda."
    )

df = df.drop_duplicates(subset=["processed"]).copy()

print("Jumlah data setelah preprocessing:", len(df))
print("\nDistribusi sentimen:")
print(df["sentiment"].value_counts())


# ==========================================
# 4. MEMBAGI DATA TRAINING DAN TESTING
# ==========================================

print("\n=== PEMBAGIAN DATA ===")

X = df["processed"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Data training:", len(X_train))
print("Data testing:", len(X_test))

print("\nDistribusi training:")
print(y_train.value_counts())

print("\nDistribusi testing:")
print(y_test.value_counts())


# ==========================================
# 5. MEMBAGI TRAINING MENJADI TRAIN DAN VALIDASI
# ==========================================

print("\n=== PEMBAGIAN DATA VALIDASI ===")

X_train_sub, X_valid, y_train_sub, y_valid = train_test_split(
    X_train,
    y_train,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train
)

print("Training internal:", len(X_train_sub))
print("Validasi:", len(X_valid))


# ==========================================
# 6. PENCARIAN KONFIGURASI TERBAIK
# ==========================================

print("\n=== EKSPERIMEN TF-IDF DAN NAIVE BAYES ===")

hasil_eksperimen = []

konfigurasi_terbaik = None
macro_f1_terbaik = -1

nomor = 1
WEIGHT_OPTIONS = [
    "standard",
    "balanced"
]

for max_features in MAX_FEATURES_OPTIONS:

    for ngram in NGRAM_OPTIONS:

        for alpha in ALPHA_OPTIONS:

            for weighting in WEIGHT_OPTIONS:

                print(f"\nEksperimen {nomor}")
                print("Max features:", max_features)
                print("N-gram:", ngram)
                print("Alpha:", alpha)
                print("Pembobotan:", weighting)

                vectorizer = TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram
                )

                X_train_tfidf = vectorizer.fit_transform(X_train_sub)
                X_valid_tfidf = vectorizer.transform(X_valid)

                model = MultinomialNB(alpha=alpha)

                if weighting == "balanced":

                    sample_weight = compute_sample_weight(
                        class_weight="balanced",
                        y=y_train_sub
                    )

                    model.fit(
                        X_train_tfidf,
                        y_train_sub,
                        sample_weight=sample_weight
                    )

                else:
                    model.fit(X_train_tfidf, y_train_sub)

                prediksi_validasi = model.predict(X_valid_tfidf)

                akurasi_validasi = accuracy_score(
                    y_valid,
                    prediksi_validasi
                )

                macro_f1 = f1_score(
                    y_valid,
                    prediksi_validasi,
                    labels=LABEL_VALID,
                    average="macro",
                    zero_division=0
                )

                print(f"Akurasi validasi: {akurasi_validasi * 100:.2f}%")
                print(f"Macro F1 validasi: {macro_f1:.4f}")

                hasil_eksperimen.append({
                    "max_features": max_features,
                    "ngram_range": str(ngram),
                    "alpha": alpha,
                    "weighting": weighting,
                    "akurasi_validasi": akurasi_validasi,
                    "macro_f1_validasi": macro_f1
                })

                if macro_f1 > macro_f1_terbaik:
                    macro_f1_terbaik = macro_f1

                    konfigurasi_terbaik = {
                        "max_features": max_features,
                        "ngram_range": ngram,
                        "alpha": alpha,
                        "weighting": weighting
                    }

                nomor += 1


# ==========================================
# 7. MENAMPILKAN HASIL EKSPERIMEN
# ==========================================

print("\n=== HASIL SELURUH EKSPERIMEN ===")

df_hasil = pd.DataFrame(hasil_eksperimen)

print(df_hasil.to_string(index=False))

print("\n=== KONFIGURASI TERBAIK ===")
print("Max features:", konfigurasi_terbaik["max_features"])
print("N-gram:", konfigurasi_terbaik["ngram_range"])
print("Alpha:", konfigurasi_terbaik["alpha"])
print("Pembobotan:", konfigurasi_terbaik["weighting"])
print(f"Macro F1 validasi: {macro_f1_terbaik:.4f}")


# ==========================================
# 8. TRAINING ULANG DENGAN SELURUH DATA TRAINING
# ==========================================

print("\n=== TRAINING FINAL V10 ===")

tfidf = TfidfVectorizer(
    max_features=konfigurasi_terbaik["max_features"],
    ngram_range=konfigurasi_terbaik["ngram_range"]
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

model = MultinomialNB(
    alpha=konfigurasi_terbaik["alpha"]
)

if konfigurasi_terbaik["weighting"] == "balanced":

    sample_weight_final = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    model.fit(
        X_train_tfidf,
        y_train,
        sample_weight=sample_weight_final
    )

else:
    model.fit(X_train_tfidf, y_train)

print("Training final V10 selesai!")
print("Jumlah fitur TF-IDF:", len(tfidf.vocabulary_))


# ==========================================
# 9. EVALUASI AKHIR PADA DATA TESTING ASLI
# ==========================================

print("\n=== EVALUASI AKHIR V10 ===")

y_pred = model.predict(X_test_tfidf)

akurasi = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    labels=LABEL_VALID,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    labels=LABEL_VALID,
    average="weighted",
    zero_division=0
)

laporan = classification_report(
    y_test,
    y_pred,
    labels=LABEL_VALID,
    zero_division=0
)

matriks = confusion_matrix(
    y_test,
    y_pred,
    labels=LABEL_VALID
)

print(f"\nAkurasi: {akurasi * 100:.2f}%")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print("\nClassification Report:")
print(laporan)

print("\nConfusion Matrix:")
print("Urutan label:", LABEL_VALID)
print(matriks)


# ==========================================
# 10. ANALISIS KESALAHAN
# ==========================================

print("\n=== ANALISIS KESALAHAN ===")

hasil = pd.DataFrame({
    "komentar_asli": df.loc[X_test.index, "text"],
    "preprocessing": X_test,
    "sentimen_asli": y_test,
    "prediksi": y_pred
}, index=X_test.index)

kesalahan = hasil[
    hasil["sentimen_asli"] != hasil["prediksi"]
]

print("Jumlah prediksi salah:", len(kesalahan))

for _, baris in kesalahan.iterrows():
    print("\nKomentar:", baris["komentar_asli"])
    print("Preprocessing:", baris["preprocessing"])
    print("Label asli:", baris["sentimen_asli"])
    print("Prediksi:", baris["prediksi"])
    print("-" * 50)


# ==========================================
# 11. MENYIMPAN MODEL V10
# ==========================================

print("\n=== MENYIMPAN MODEL V10 ===")

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "model_marine_sentiment_v10.joblib")
)

joblib.dump(
    tfidf,
    os.path.join(MODEL_DIR, "tfidf_marine_sentiment_v10.joblib")
)

with open(
    os.path.join(MODEL_DIR, "evaluasi_v10.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write("EVALUASI MODEL MARINESENTIMENT V10\n\n")

    file.write("Dataset: dataset_final_audit_v22.xlsx\n")
    file.write("Data sintetis: Tidak digunakan\n")
    file.write(f"Random state: {RANDOM_STATE}\n")
    file.write(f"Test size: {TEST_SIZE}\n\n")

    file.write("Konfigurasi terbaik:\n")
    file.write(str(konfigurasi_terbaik) + "\n\n")

    file.write("Hasil seluruh eksperimen validasi:\n")
    file.write(df_hasil.to_string(index=False))
    file.write("\n\n")

    file.write(f"Akurasi testing: {akurasi * 100:.2f}%\n")
    file.write(f"Macro F1 testing: {macro_f1:.4f}\n")
    file.write(f"Weighted F1 testing: {weighted_f1:.4f}\n\n")

    file.write("Classification Report:\n")
    file.write(laporan)

    file.write("\nUrutan label confusion matrix:\n")
    file.write(str(LABEL_VALID))

    file.write("\n\nConfusion Matrix:\n")
    file.write(str(matriks))

print("\nModel V10 berhasil disimpan!")
print("File model: models/model_marine_sentiment_v10.joblib")
print("File TF-IDF: models/tfidf_marine_sentiment_v10.joblib")
print("Evaluasi: models/evaluasi_v10.txt")
print("\nModel V4 tetap aman dan tidak diubah.")
