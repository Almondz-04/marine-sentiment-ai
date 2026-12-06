from app import preprocessing

contoh = [
    "Pantainya bagus bgt!",
    "Gak nyesel kesini.",
    "View nya cakep parah.",
    "Gk rekomen sih.",
    "Air lautnya jernihhh banget!",
    "Saya suka snorkling di pulau kecil.",
    "Terumbu karang rusak karena sampah dimana mana.",
    "Saya tidak mau kembali ke pantai itu."
]

print("=== PENGUJIAN PREPROCESSING LENGKAP ===")

for teks in contoh:
    hasil = preprocessing(teks)

    print("Asli :", teks)
    print("Hasil:", hasil)
    print("-" * 50)