
import re
import pandas as pd

FILE_PATH = "datasets/normalisasi/colloquial-indonesian-lexicon.csv"

# ==========================================
# 1. MEMBACA KAMUS
# ==========================================

kamus = pd.read_csv(FILE_PATH)

kamus["slang"] = (
    kamus["slang"].astype("string").str.strip().str.lower()
)

kamus["formal"] = (
    kamus["formal"].astype("string").str.strip().str.lower()
)

kamus = kamus.dropna(subset=["slang", "formal"])

kamus = kamus[
    (kamus["slang"] != "") &
    (kamus["formal"] != "")
]

# ==========================================
# 2. MEMILIH PASANGAN YANG DIPERCAYA
# ==========================================

kamus["In-dictionary"] = pd.to_numeric(
    kamus["In-dictionary"], errors="coerce"
)

# Utamakan entri yang In-dictionary = 1
kamus_prioritas = kamus[kamus["In-dictionary"] == 1]

# Periksa kata yang masih memiliki beberapa bentuk formal
jumlah_bentuk = kamus_prioritas.groupby("slang")["formal"].nunique()

konflik = jumlah_bentuk[jumlah_bentuk > 1].index

# Hanya ambil kata yang memiliki satu bentuk formal
kamus_aman = kamus_prioritas[
    ~kamus_prioritas["slang"].isin(konflik)
].drop_duplicates(subset="slang")

normalisasi = dict(
    zip(kamus_aman["slang"], kamus_aman["formal"])
)

# ==========================================
# 3. NORMALISASI TAMBAHAN
# ==========================================

normalisasi_khusus = {
    "gak": "tidak",
    "gk": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "tdk": "tidak",
    "tida": "tidak",
    "bgt": "banget",
    "aja": "saja",
    "kesini": "ke sini",
    "kesana": "ke sana",
    "disini": "di sini",
    "disana": "di sana",
}

# Aturan khusus mengutamakan bentuk baku yang kita tentukan
normalisasi.update(normalisasi_khusus)

# ==========================================
# 4. FUNGSI NORMALISASI
# ==========================================

def normalisasi_teks(teks):

    teks = str(teks).lower()

    # Mengurangi huruf berulang berlebihan
    teks = re.sub(r"([a-z])\1{2,}", r"\1", teks)

    # Mengganti kata tanpa menghilangkan tanda baca
    def ganti_kata(match):
        kata = match.group(0)
        return normalisasi.get(kata, kata)

    teks = re.sub(r"[a-z]+", ganti_kata, teks)

    return teks


# ==========================================
# 5. INFORMASI KAMUS
# ==========================================

print("=== INFORMASI KAMUS ===")
print("Jumlah seluruh pasangan:", len(kamus))
print("Jumlah kata slang unik:", kamus["slang"].nunique())
print("Jumlah kata prioritas:", len(kamus_prioritas))
print("Jumlah kata konflik prioritas:", len(konflik))
print("Jumlah kata dalam kamus akhir:", len(normalisasi))

# ==========================================
# 6. UJI NORMALISASI
# ==========================================

contoh = [
    "pantainya bagus bgt",
    "gak nyesel kesini",
    "view nya cakep parah",
    "gk rekomen sih",
    "air lautnya jernihhh banget",
    "pantainya baguuusss sekali!!!",
    "saya tidak mau kembali ke sana."
]

print("\n=== UJI NORMALISASI ===")

for teks in contoh:
    print("Asli :", teks)
    print("Hasil:", normalisasi_teks(teks))
    print()
