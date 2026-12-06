from app import stemmer, stopwords

kata_uji = [
    "berserakan",
    "menyesal",
    "merekomendasikan",
    "kembali",
    "pemandangan",
    "jernih",
    "snorkeling",
]

print("=== PEMERIKSAAN STEMMING ===")

for kata in kata_uji:
    print(
        f"{kata:20} -> {stemmer.stem(kata):15} "
        f"| Stopword: {kata in stopwords}"
    )

print("\n=== PEMERIKSAAN STOPWORD ===")

kata_stopword = [
    "kembali",
    "mau",
    "tidak",
    "bukan",
    "belum",
    "jangan",
    "kurang",
]

for kata in kata_stopword:
    print(f"{kata:15} -> {kata in stopwords}")