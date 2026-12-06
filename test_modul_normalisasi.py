from normalisasi import normalisasi_teks

contoh = [
    "Pantainya bagus bgt!",
    "Gak nyesel kesini.",
    "View nya cakep parah.",
    "Gk rekomen sih.",
    "Air lautnya jernihhh banget!",
    "Saya suka snorkling di pulau kecil.",
    "Terumbu karang rusak karena sampah dimana mana.",
    "Pantai nya indah sekali.",
]

for teks in contoh:
    print("Asli :", teks)
    print("Hasil:", normalisasi_teks(teks))
    print("-" * 45)