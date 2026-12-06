
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from app import preprocessing


# ==========================================
# 1. KONFIGURASI
# ==========================================

DATASET = "datasets/dataset_final_audit_v22.xlsx"

MODEL_PATH = "models/model_marine_sentiment_v8.joblib"
TFIDF_PATH = "models/tfidf_marine_sentiment_v8.joblib"

OUTPUT = "analisis_kesalahan_v8.xlsx"

RANDOM_STATE = 42
TEST_SIZE = 0.2

LABEL_VALID = ["positif", "negatif", "netral"]


# ==========================================
# 2. MEMBACA DATASET
# ==========================================

print("\n=== MEMBACA DATASET ===")

df = pd.read_excel(DATASET)

df = df.dropna(subset=["text", "sentiment"]).copy()

df["text"] = df["text"].astype(str).str.strip()
df["sentiment"] = (
    df["sentiment"].astype(str).str.strip().str.lower()
)

df = df[
    (df["text"] != "") &
    (df["sentiment"].isin(LABEL_VALID))
].copy()

df = df.drop_duplicates(subset=["text"]).copy()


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

df = df.drop_duplicates(subset=["processed"]).copy()

print("Jumlah data:", len(df))


# ==========================================
# 4. PEMBAGIAN DATA
# ==========================================

print("\n=== MEMBAGI DATA ===")

X = df["processed"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Data testing:", len(X_test))


# ==========================================
# 5. MEMUAT MODEL V8
# ==========================================

print("\n=== MEMUAT MODEL V8 ===")

model = joblib.load(MODEL_PATH)
tfidf = joblib.load(TFIDF_PATH)

print("Model dan TF-IDF berhasil dimuat!")


# ==========================================
# 6. PREDIKSI
# ==========================================

print("\n=== MELAKUKAN PREDIKSI ===")

X_test_tfidf = tfidf.transform(X_test)

y_pred = model.predict(X_test_tfidf)

hasil = pd.DataFrame({
    "komentar_asli": df.loc[X_test.index, "text"].values,
    "hasil_preprocessing": X_test.values,
    "sentimen_asli": y_test.values,
    "prediksi_model": y_pred
}, index=X_test.index)


# ==========================================
# 7. MEMISAHKAN HASIL
# ==========================================

kesalahan = hasil[
    hasil["sentimen_asli"] != hasil["prediksi_model"]
].copy()

netral_jadi_positif = kesalahan[
    (kesalahan["sentimen_asli"] == "netral") &
    (kesalahan["prediksi_model"] == "positif")
].copy()

netral_salah_lainnya = kesalahan[
    (kesalahan["sentimen_asli"] == "netral") &
    (kesalahan["prediksi_model"] != "positif")
].copy()


# ==========================================
# 8. MENAMPILKAN RINGKASAN
# ==========================================

print("\n=== RINGKASAN EVALUASI ===")

print("Jumlah data testing:", len(hasil))
print("Jumlah prediksi salah:", len(kesalahan))
print("Netral diprediksi positif:", len(netral_jadi_positif))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=LABEL_VALID,
    zero_division=0
))

print("\nConfusion Matrix:")
print("Urutan label:", LABEL_VALID)
print(confusion_matrix(
    y_test,
    y_pred,
    labels=LABEL_VALID
))


# ==========================================
# 9. MENYIMPAN KE EXCEL
# ==========================================

print("\n=== MENYIMPAN HASIL ANALISIS ===")

with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:

    hasil.to_excel(
        writer,
        sheet_name="Semua_Prediksi",
        index=False
    )

    kesalahan.to_excel(
        writer,
        sheet_name="Semua_Kesalahan",
        index=False
    )

    netral_jadi_positif.to_excel(
        writer,
        sheet_name="Netral_Jadi_Positif",
        index=False
    )

    netral_salah_lainnya.to_excel(
        writer,
        sheet_name="Kesalahan_Netral_Lain",
        index=False
    )

print("\nAnalisis berhasil disimpan!")
print("File:", OUTPUT)
