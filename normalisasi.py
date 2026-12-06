
import re
import pandas as pd
from kamus_wisata_bahari import KAMUS_WISATA_BAHARI
from pathlib import Path

# Lokasi file kamus
BASE_DIR = Path(__file__).resolve().parent

FILE_PATH = (
    BASE_DIR
    / "datasets"
    / "normalisasi"
    / "colloquial-indonesian-lexicon.csv"
)

def load_normalisasi():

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

    kamus["In-dictionary"] = pd.to_numeric(
        kamus["In-dictionary"],
        errors="coerce"
    )

    # Mengutamakan entri yang sudah terverifikasi
    prioritas = kamus[kamus["In-dictionary"] == 1]

    # Menghindari kata dengan beberapa bentuk formal
    jumlah_bentuk = prioritas.groupby("slang")["formal"].nunique()

    konflik = jumlah_bentuk[jumlah_bentuk > 1].index

    aman = prioritas[
        ~prioritas["slang"].isin(konflik)
    ].drop_duplicates(subset="slang")

    hasil = dict(zip(aman["slang"], aman["formal"]))

    # Normalisasi khusus
    khusus = {
        "gak": "tidak",
        "gk": "tidak",
        "ga": "tidak",
        "nggak": "tidak",
        "enggak": "tidak",
        "tdk": "tidak",
        "bgt": "banget",
        "aja": "saja",
        "cakep": "bagus",
        "kesini": "ke sini",
        "kesana": "ke sana",
        "disini": "di sini",
        "disana": "di sana",
    }

    hasil.update(khusus)

    # Tambahkan kamus khusus wisata bahari
    hasil.update(KAMUS_WISATA_BAHARI)

    return hasil


# Muat kamus satu kali ketika modul digunakan
KAMUS_NORMALISASI = load_normalisasi()




def normalisasi_teks(teks):

    teks = str(teks).lower()

    # 1. Mengurangi huruf berulang berlebihan
    teks = re.sub(r"([a-z])\1{2,}", r"\1", teks)

    # 2. Normalisasi frasa khusus
    pola_frasa = {
        r"\bso\s+beautifull\b": "sangat indah",
        r"\bso\s+beautiful\b": "sangat indah",

        r"\b(gak|gk|ga|nggak|enggak|tdk|tidak)\s+rekomen\b":
            "tidak merekomendasikan",

        r"\b(gak|gk|ga|nggak|enggak|tdk)\s+nyesel\b":
            "tidak menyesal",
    }

    for pola, pengganti in pola_frasa.items():
        teks = re.sub(pola, pengganti, teks)

    # 3. Normalisasi frasa wisata bahari
    for kata in sorted(KAMUS_WISATA_BAHARI, key=len, reverse=True):
        pengganti = KAMUS_WISATA_BAHARI[kata]
        pola = r"\b" + re.escape(kata) + r"\b"
        teks = re.sub(pola, pengganti, teks)
    
    teks = re.sub(
        r"\bpemandangan\s+nya\b",
        "pemandangan",
        teks
    )

    # 4. Normalisasi kata bahasa gaul
    def ganti_kata(match):
        kata = match.group(0)
        return KAMUS_NORMALISASI.get(kata, kata)

    teks = re.sub(r"[a-z]+", ganti_kata, teks)

    return teks
