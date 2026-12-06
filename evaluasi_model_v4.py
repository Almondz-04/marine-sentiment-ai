
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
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

DATASET = "datasets/dataset_final_audit_v22.xlsx"
MODEL_PATH = "models/model_marine_sentiment_v4.joblib"
TFIDF_PATH = "models/tfidf_marine_sentiment_v4.joblib"

LABEL_VALID = ["positif", "negatif", "netral"]


# ==========================================
# 2. MEMBACA DAN MEMBERSIHKAN DATASET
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

konflik = df.groupby("text")["sentiment"].nunique()
konflik = konflik[konflik > 1]

if not konflik.empty:
    raise ValueError("Ada teks dengan label yang berbeda.")

df = df.drop_duplicates(subset=["text"]).copy()


# ==========================================
# 3. PREPROCESSING
# ==========================================

print("\n=== PREPROCESSING ===")

df["processed"] = df["text"].apply(preprocessing)
df["processed"] = (
    df["processed"].fillna("").astype(str).str.strip()
)

df = df[df["processed"] != ""].copy()

konflik = df.groupby("processed")["sentiment"].nunique()
konflik = konflik[konflik > 1]

if not konflik.empty:
    raise ValueError("Ada hasil preprocessing dengan label berbeda.")

df = df.drop_duplicates(subset=["processed"]).copy()

print("Jumlah data:", len(df))


# ==========================================
# 4. MEMBAGI DATA TRAINING DAN TESTING
# ==========================================

X = df["processed"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Data training:", len(X_train))
print("Data testing:", len(X_test))


# ==========================================
# 5. MEMUAT MODEL V4
# ==========================================

print("\n=== MEMUAT MODEL V4 ===")

model = joblib.load(MODEL_PATH)
tfidf = joblib.load(TFIDF_PATH)

X_test_tfidf = tfidf.transform(X_test)


# ==========================================
# 6. EVALUASI
# ==========================================

print("\n=== HASIL EVALUASI V4 ===")

prediksi = model.predict(X_test_tfidf)

print("Accuracy:", accuracy_score(y_test, prediksi))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        prediksi,
        labels=LABEL_VALID,
        zero_division=0
    )
)

print("\nMacro F1-Score:")
print(
    f1_score(
        y_test,
        prediksi,
        labels=LABEL_VALID,
        average="macro",
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        prediksi,
        labels=LABEL_VALID
    )
)
print("\nUrutan kelas: positif, negatif, netral")
