
import pandas as pd
import random
from pathlib import Path

# ==========================================
# KONFIGURASI
# ==========================================

INPUT_FILE = Path("datasets/dataset_gabungan_1000.xlsx")
OUTPUT_FILE = Path("datasets/dataset_gabungan_1000_v2.xlsx")

random.seed(42)

JUMLAH_SINTETIS = {
    "positif": 202,
    "netral": 128,
    "negatif": 211
}

# ==========================================
# KOMPONEN KOMENTAR
# ==========================================

tempat = [
    "Raja Ampat", "Wakatobi", "Bunaken", "Derawan",
    "Karimunjawa", "Labuan Bajo", "Pulau Weh",
    "Belitung", "Pantai Ngurbloat", "Nusa Penida",
    "Pulau Morotai", "Kepulauan Seribu"
]

# Komentar positif
fitur_positif = [
    "air lautnya jernih banget",
    "pemandangan bawah lautnya indah",
    "pantainya bersih dan nyaman",
    "terumbu karangnya masih terlihat cantik",
    "suasana pantainya tenang",
    "pemandangan lautnya memanjakan mata",
    "fasilitas wisatanya cukup lengkap",
    "akses menuju lokasinya semakin mudah",
    "pelayanan petugasnya ramah",
    "pengalaman snorkelingnya menyenangkan",
    "alam bawah lautnya benar-benar menarik",
    "lingkungannya terlihat terawat"
]

reaksi_positif = [
    "jadi pengen liburan ke sana",
    "benar-benar layak masuk daftar liburan",
    "pengalaman seperti ini sulit dilupakan",
    "semoga kebersihannya terus dijaga",
    "pasti menyenangkan kalau berkunjung langsung",
    "saya tertarik untuk datang bersama keluarga",
    "tempat seperti ini patut dipertahankan",
    "rasanya ingin kembali berkunjung",
    "destinasi ini memang menarik untuk wisata bahari",
    "senang melihat wisata alam yang masih terjaga"
]

pola_positif = [
    "{tempat} memang menarik, {fitur}. {reaksi}.",
    "Kalau lihat {tempat}, jadi ingin berkunjung. {fitur}!",
    "Suka banget sama {tempat}, apalagi {fitur}.",
    "{fitur} di {tempat}. Semoga {reaksi}.",
    "Wah, {tempat} keren juga! {fitur}, {reaksi}.",
    "Salah satu alasan ingin ke {tempat} adalah karena {fitur}."
]

# Komentar netral
topik_netral = [
    "harga tiket masuk",
    "biaya sewa perahu",
    "jadwal kapal menuju pulau",
    "ketersediaan penginapan",
    "lokasi penyewaan alat snorkeling",
    "rute transportasi menuju pantai",
    "fasilitas kamar mandi",
    "jam operasional tempat wisata",
    "aturan berkunjung ke kawasan laut",
    "paket wisata yang tersedia"
]

pertanyaan_netral = [
    "Apakah ada informasi mengenai {topik} di {tempat}?",
    "Untuk berkunjung ke {tempat}, bagaimana cara mengetahui {topik}?",
    "Ada yang tahu informasi terbaru tentang {topik} di {tempat}?",
    "Saya ingin bertanya, apakah {topik} tersedia di {tempat}?",
    "Kalau ke {tempat}, di mana bisa mendapatkan informasi {topik}?",
    "Boleh berbagi informasi tentang {topik} untuk wisatawan yang datang ke {tempat}?"
]

# Komentar negatif
masalah_negatif = [
    "sampah masih ditemukan di sekitar pantai",
    "harga makanan dan minumannya terlalu mahal",
    "fasilitas kamar mandinya kurang terawat",
    "akses jalannya sulit dilalui",
    "informasi keselamatan untuk pengunjung masih minim",
    "perahu wisata kurang memperhatikan kebersihan laut",
    "pelayanan kepada wisatawan terasa kurang baik",
    "area pantainya terlihat kotor",
    "fasilitas umum belum memadai",
    "biaya transportasi menuju lokasi cukup memberatkan",
    "terumbu karang terlihat mengalami kerusakan",
    "pengelolaan sampah di kawasan wisata masih buruk"
]

dampak_negatif = [
    "hal ini membuat pengunjung kurang nyaman",
    "kondisi tersebut perlu segera diperbaiki",
    "wisatawan seharusnya mendapat pelayanan yang lebih baik",
    "pengelola perlu lebih memperhatikan masalah ini",
    "sayang sekali potensi wisatanya jadi kurang maksimal",
    "semoga ada perbaikan sebelum semakin parah",
    "masalah seperti ini tidak boleh dianggap sepele",
    "pengalaman berkunjung jadi kurang menyenangkan",
    "keselamatan dan kenyamanan wisatawan harus diperhatikan",
    "lingkungan laut seharusnya lebih dijaga"
]

pola_negatif = [
    "Kecewa dengan kondisi {tempat}, {masalah}. {dampak}.",
    "Sayang sekali, di {tempat} {masalah}. {dampak}.",
    "Menurut saya, {masalah} di {tempat}. {dampak}.",
    "Pengalaman di {tempat} kurang menyenangkan karena {masalah}.",
    "{masalah} saat berkunjung ke {tempat}. {dampak}.",
    "Potensi {tempat} sebenarnya bagus, tetapi {masalah}. {dampak}."
]

# ==========================================
# GENERATOR KOMENTAR
# ==========================================

def buat_komentar(sentimen, jumlah):
    hasil = set()
    percobaan = 0
    batas_percobaan = jumlah * 1000

    while len(hasil) < jumlah and percobaan < batas_percobaan:
        percobaan += 1

        p = random.choice(tempat)

        if sentimen == "positif":
            fitur = random.choice(fitur_positif)
            reaksi = random.choice(reaksi_positif)
            pola = random.choice(pola_positif)

            komentar = pola.format(
                tempat=p,
                fitur=fitur,
                reaksi=reaksi
            )

        elif sentimen == "netral":
            topik = random.choice(topik_netral)
            pola = random.choice(pertanyaan_netral)

            komentar = pola.format(
                tempat=p,
                topik=topik
            )

        else:
            masalah = random.choice(masalah_negatif)
            dampak = random.choice(dampak_negatif)
            pola = random.choice(pola_negatif)

            komentar = pola.format(
                tempat=p,
                masalah=masalah,
                dampak=dampak
            )

        hasil.add(komentar)

    if len(hasil) != jumlah:
        raise ValueError(
            f"Gagal membuat {jumlah} komentar unik untuk {sentimen}."
        )

    return list(hasil)


# ==========================================
# MEMBACA DATASET LAMA
# ==========================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"File tidak ditemukan: {INPUT_FILE}")

semua_sheet = pd.read_excel(INPUT_FILE, sheet_name=None)

if "dataset_final" not in semua_sheet:
    raise ValueError("Sheet dataset_final tidak ditemukan.")

df_lama = semua_sheet["dataset_final"].copy()

# Pastikan hanya mengambil data asli.
if "jenis_data" not in df_lama.columns:
    raise ValueError("Kolom jenis_data tidak ditemukan.")

df_asli = df_lama[
    df_lama["jenis_data"].astype(str).str.lower() == "data_asli"
].copy()

df_asli["sentiment"] = (
    df_asli["sentiment"].astype(str).str.lower().str.strip()
)

jumlah_asli = df_asli["sentiment"].value_counts().to_dict()

target_asli = {
    "positif": 298,
    "netral": 122,
    "negatif": 39
}

if len(df_asli) != 459 or jumlah_asli != target_asli:
    raise ValueError(
        "Jumlah atau distribusi data asli tidak sesuai perkiraan.\n"
        f"Jumlah ditemukan: {len(df_asli)}\n"
        f"Distribusi ditemukan: {jumlah_asli}"
    )

print("Data asli berhasil diperiksa:")
print(jumlah_asli)

# ==========================================
# MEMBUAT DATA SINTETIS BARU
# ==========================================

baris_sintetis = []

for sentimen, jumlah in JUMLAH_SINTETIS.items():
    komentar_list = buat_komentar(sentimen, jumlah)

    for komentar in komentar_list:
        baris_sintetis.append({
            "video_title": "Data sintetis pariwisata bahari",
            "text": komentar,
            "sentiment": sentimen,
            "region": "Sintetis",
            "video_id": "",
            "video_url": "",
            "relevansi": "relevan",
            "status_tinjauan": "sintetis_belum_dianotasi_manusia",
            "catatan_label": "Komentar sintetis; bukan komentar asli dari media sosial.",
            "sumber_data": "data_sintetis",
            "jenis_data": "data_sintetis",
            "metode_pelabelan": "Label ditetapkan berdasarkan pola kalimat sintetis"
        })

df_sintetis = pd.DataFrame(baris_sintetis)

# Samakan kolom agar data asli tidak kehilangan kolom tambahan.
semua_kolom = list(dict.fromkeys(
    list(df_asli.columns) + list(df_sintetis.columns)
))

df_asli = df_asli.reindex(columns=semua_kolom)
df_sintetis = df_sintetis.reindex(columns=semua_kolom)

# ==========================================
# MENGGABUNGKAN DATA
# ==========================================

df_final = pd.concat(
    [df_asli, df_sintetis],
    ignore_index=True
)

df_final = df_final.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Pemeriksaan akhir
distribusi = df_final["sentiment"].value_counts().to_dict()

target_final = {
    "positif": 500,
    "netral": 250,
    "negatif": 250
}

assert len(df_final) == 1000
assert distribusi == target_final

# Periksa duplikasi khusus pada data sintetis.
teks_asli = set(
    df_asli["text"].dropna().astype(str).str.strip()
)

teks_sintetis = (
    df_sintetis["text"].dropna().astype(str).str.strip()
)

if teks_sintetis.duplicated().any():
    raise ValueError("Masih ada komentar sintetis yang duplikat.")

if set(teks_sintetis) & teks_asli:
    raise ValueError("Ada komentar sintetis yang sama dengan data asli.")

print("Pemeriksaan duplikasi data sintetis: LULUS")

print("\n=== HASIL DATASET BARU ===")
print("Total komentar:", len(df_final))
print("\nDistribusi sentimen:")
print(df_final["sentiment"].value_counts())

print("\nDistribusi sumber:")
print(df_final["jenis_data"].value_counts())

# ==========================================
# MENYIMPAN EXCEL BARU
# ==========================================

semua_sheet["dataset_final"] = df_final
semua_sheet["data_sintetis_541"] = df_sintetis

semua_sheet["ringkasan_sumber"] = (
    df_final["jenis_data"]
    .value_counts()
    .rename_axis("jenis_data")
    .reset_index(name="jumlah")
)

semua_sheet["ringkasan_sentimen"] = (
    df_final["sentiment"]
    .value_counts()
    .rename_axis("sentiment")
    .reset_index(name="jumlah")
)

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    for nama_sheet, data in semua_sheet.items():
        data.to_excel(
            writer,
            sheet_name=nama_sheet[:31],
            index=False
        )

print("\nDataset berhasil dibuat!")
print("File:", OUTPUT_FILE)

