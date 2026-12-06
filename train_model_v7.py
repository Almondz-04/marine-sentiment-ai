
import os
import joblib
import pandas as pd

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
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
DATASET_GABUNGAN = "datasets/dataset_gabungan_1000_v2.xlsx"

MODEL_DIR = "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2

MAX_FEATURES = 3000
NGRAM_RANGE = (1, 2)
ALPHA = 1.0

LABEL_VALID = ["positif", "negatif", "netral"]

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# 2. MEMBACA DAN MEMVALIDASI DATASET
# ==========================================

print("\n=== MEMBACA DATASET ===")

df_asli = pd.read_excel(DATASET_ASLI)
df_gabungan = pd.read_excel(DATASET_GABUNGAN)

data_sintetis = df_gabungan[
    df_gabungan["jenis_data"] == "data_sintetis"
].copy()

data_asli_gabungan = df_gabungan[
    df_gabungan["jenis_data"] == "data_asli"
].copy()

print("Data V22:", len(df_asli))
print("Data asli gabungan:", len(data_asli_gabungan))
print("Data sintetis:", len(data_sintetis))

if len(df_asli) != 459:
    raise ValueError("Jumlah data V22 tidak sesuai: seharusnya 459.")

if len(data_asli_gabungan) != 459:
    raise ValueError("Jumlah data asli pada dataset gabungan tidak sesuai.")

if len(data_sintetis) != 541:
    raise ValueError("Jumlah data sintetis tidak sesuai: seharusnya 541.")


# Memastikan data asli pada dataset gabungan
# sama dengan dataset V22.

def hitung_pasangan(data):
    return Counter(
        zip(
            data["text"].fillna(""),
            data["sentiment"].fillna("")
        )
    )


if hitung_pasangan(df_asli) != hitung_pasangan(data_asli_gabungan):
    raise ValueError(
        "Data asli pada dataset gabungan tidak cocok dengan V22."
    )

print("\nValidasi data asli berhasil!")


# ==========================================
# 3. PEMBERSIHAN DATA
# ==========================================

def bersihkan_dataset(data):
    data = data.dropna(
        subset=["text", "sentiment"]
    ).copy()

    data["text"] = data["text"].astype(str).str.strip()

    data["sentiment"] = (
        data["sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    data = data[
        (data["text"] != "") &
        (data["sentiment"].isin(LABEL_VALID))
    ].copy()

    konflik = data.groupby("text")["sentiment"].nunique()
    konflik = konflik[konflik > 1]

    if not konflik.empty:
        raise ValueError(
            "Ditemukan teks yang memiliki label berbeda."
        )

    return data.drop_duplicates(subset=["text"]).copy()


df_asli = bersihkan_dataset(df_asli)
data_sintetis = bersihkan_dataset(data_sintetis)

print("\nJumlah data asli setelah pembersihan:", len(df_asli))
print("Jumlah sintetis setelah pembersihan:", len(data_sintetis))


# ==========================================
# 4. PREPROCESSING
# ==========================================

print("\n=== PREPROCESSING ===")

df_asli["processed"] = df_asli["text"].apply(preprocessing)
data_sintetis["processed"] = data_sintetis["text"].apply(preprocessing)

for data in [df_asli, data_sintetis]:
    data["processed"] = (
        data["processed"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

df_asli = df_asli[df_asli["processed"] != ""].copy()
data_sintetis = data_sintetis[
    data_sintetis["processed"] != ""
].copy()


def periksa_duplikasi_processed(data, nama):
    konflik = data.groupby("processed")["sentiment"].nunique()
    konflik = konflik[konflik > 1]

    if not konflik.empty:
        raise ValueError(
            f"Ada hasil preprocessing {nama} "
            "yang memiliki label berbeda."
        )

    return data.drop_duplicates(
        subset=["processed"]
    ).copy()


df_asli = periksa_duplikasi_processed(df_asli, "data asli")
data_sintetis = periksa_duplikasi_processed(
    data_sintetis,
    "data sintetis"
)

print("Data asli setelah preprocessing:", len(df_asli))
print("Data sintetis setelah preprocessing:", len(data_sintetis))


# ==========================================
# 5. MEMBAGI DATA ASLI
# ==========================================

print("\n=== PEMBAGIAN DATA ASLI ===")

X_asli = df_asli["processed"]
y_asli = df_asli["sentiment"]

X_train_asli, X_test, y_train_asli, y_test = train_test_split(
    X_asli,
    y_asli,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_asli
)

print("Training asli:", len(X_train_asli))
print("Testing asli:", len(X_test))

print("\nDistribusi training asli:")
print(y_train_asli.value_counts())

print("\nDistribusi testing asli:")
print(y_test.value_counts())


# ==========================================
# 6. MENAMBAHKAN DATA SINTETIS
# ==========================================

print("\n=== MENAMBAHKAN DATA SINTETIS ===")

# Hindari data sintetis yang hasil preprocessing-nya
# sama dengan data asli, termasuk data testing.

teks_asli = set(df_asli["processed"])

jumlah_sintetis_awal = len(data_sintetis)

data_sintetis = data_sintetis[
    ~data_sintetis["processed"].isin(teks_asli)
].copy()

print(
    "Data sintetis yang dikeluarkan karena duplikasi:",
    jumlah_sintetis_awal - len(data_sintetis)
)

# Gabungkan hanya dengan training asli.

data_train = pd.DataFrame({
    "processed": X_train_asli.values,
    "sentiment": y_train_asli.values
})

data_sintetis_train = data_sintetis[
    ["processed", "sentiment"]
].copy()

data_train = pd.concat(
    [data_train, data_sintetis_train],
    ignore_index=True
)

print("\nJumlah training akhir:", len(data_train))
print("\nDistribusi training akhir:")
print(data_train["sentiment"].value_counts())


# ==========================================
# 7. TF-IDF
# ==========================================

print("\n=== TF-IDF ===")

tfidf = TfidfVectorizer(
    max_features=MAX_FEATURES,
    ngram_range=NGRAM_RANGE
)

X_train_tfidf = tfidf.fit_transform(
    data_train["processed"]
)

# Testing hanya menggunakan transform.
X_test_tfidf = tfidf.transform(X_test)

print("Jumlah fitur TF-IDF:", len(tfidf.vocabulary_))


# ==========================================
# 8. TRAINING NAIVE BAYES
# ==========================================

print("\n=== TRAINING MULTINOMIAL NAIVE BAYES V7 ===")

model = MultinomialNB(alpha=ALPHA)

model.fit(
    X_train_tfidf,
    data_train["sentiment"]
)

print("Training V7 selesai!")


# ==========================================
# 9. EVALUASI MODEL
# ==========================================

print("\n=== EVALUASI MODEL V7 ===")

y_pred = model.predict(X_test_tfidf)

akurasi = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    labels=LABEL_VALID,
    average="macro",
    zero_division=0
)

print(f"\nAkurasi: {akurasi * 100:.2f}%")
print(f"Macro F1: {macro_f1:.4f}")

print("\nClassification Report:")

laporan = classification_report(
    y_test,
    y_pred,
    labels=LABEL_VALID,
    zero_division=0
)

print(laporan)

print("\nConfusion Matrix:")

matriks = confusion_matrix(
    y_test,
    y_pred,
    labels=LABEL_VALID
)

print("Urutan label:", LABEL_VALID)
print(matriks)


# ==========================================
# 10. ANALISIS KESALAHAN
# ==========================================

print("\n=== ANALISIS KESALAHAN ===")

hasil = pd.DataFrame({
    "komentar_asli": df_asli.loc[X_test.index, "text"],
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
# 11. MENYIMPAN MODEL V7
# ==========================================

print("\n=== MENYIMPAN MODEL V7 ===")

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "model_marine_sentiment_v7.joblib")
)

joblib.dump(
    tfidf,
    os.path.join(MODEL_DIR, "tfidf_marine_sentiment_v7.joblib")
)

with open(
    os.path.join(MODEL_DIR, "evaluasi_v7.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write(f"Akurasi: {akurasi * 100:.2f}%\n")
    file.write(f"Macro F1: {macro_f1:.4f}\n\n")
    file.write("Classification Report:\n")
    file.write(laporan)
    file.write("\nUrutan label confusion matrix:\n")
    file.write(str(LABEL_VALID))
    file.write("\n\nConfusion Matrix:\n")
    file.write(str(matriks))

print("\nModel V7 berhasil disimpan!")
print("V4 tetap aman dan tidak diubah.")

