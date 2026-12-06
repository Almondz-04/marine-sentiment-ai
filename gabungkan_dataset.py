
import pandas as pd

# Membaca kedua dataset
lama = pd.read_excel("datasets/dataset_final.xlsx")
baru = pd.read_excel("datasets/dataset_tambahan.xlsx")

# Membuat kunci pembanding teks
def normalisasi_kunci(teks):
    return str(teks).strip().casefold()

# Menyimpan teks dari dataset lama
teks_lama = set(
    lama["text"]
    .dropna()
    .apply(normalisasi_kunci)
)

# Memilih komentar baru yang belum ada di dataset lama
data_baru = baru[
    ~baru["text"].fillna("").apply(normalisasi_kunci).isin(teks_lama)
].copy()

# Menggabungkan dengan urutan data lama terlebih dahulu
gabungan = pd.concat(
    [lama, data_baru],
    ignore_index=True
)

# Menyimpan hasil
output = "datasets/dataset_gabungan.xlsx"
gabungan.to_excel(output, index=False)

print("=== DATASET BERHASIL DIGABUNGKAN ===")
print("Dataset lama:", len(lama))
print("Dataset tambahan:", len(baru))
print("Data tambahan baru:", len(data_baru))
print("Total dataset gabungan:", len(gabungan))

print("\n=== DISTRIBUSI LABEL ===")
print(gabungan["sentiment"].value_counts(dropna=False))

print("\nFile tersimpan:", output)
