
from kamus_wisata_bahari import KAMUS_WISATA_BAHARI
import re

def normalisasi_bahari(teks):
    teks = teks.lower()

    # Urutkan berdasarkan panjang frasa agar frasa panjang diproses dahulu
    for kata in sorted(KAMUS_WISATA_BAHARI, key=len, reverse=True):
        pengganti = KAMUS_WISATA_BAHARI[kata]

        pola = r"\b" + re.escape(kata) + r"\b"

        teks = re.sub(pola, pengganti, teks)

    return teks


contoh = [
    "View pantainya bagus banget!",
    "Airnya bening sekali.",
    "Saya suka snorkling di pulau kecil.",
    "Tempat ini cocok untuk nyelam.",
    "Terumbu karang rusak karena sampah dimana mana.",
    "Pantai nya indah sekali.",
]

print("=== PENGUJIAN KAMUS WISATA BAHARI ===")

for teks in contoh:
    print("Asli :", teks)
    print("Hasil:", normalisasi_bahari(teks))
    print("-" * 45)
