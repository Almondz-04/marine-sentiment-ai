
import os
import re
import pandas as pd

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


# ==========================================
# 1. KONFIGURASI
# ==========================================

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")

if not API_KEY:
    raise ValueError(
        "YOUTUBE_API_KEY tidak ditemukan. "
        "Periksa file .env."
    )

youtube = build("youtube", "v3", developerKey=API_KEY)

OUTPUT_FILE = "datasets/dataset_tambahan.xlsx"

MAX_VIDEO_PER_KEYWORD = 3
MAX_COMMENT_PER_VIDEO = 30


# ==========================================
# 2. KATA KUNCI WISATA BAHARI INDONESIA
# ==========================================

KEYWORDS = {
    "Kepulauan Riau": [
        "wisata bahari Batam Bintan Anambas"
    ],
    "Aceh": [
        "wisata bahari Sabang Pulau Weh"
    ],
    "Sumatra Barat": [
        "wisata bahari Mentawai"
    ],
    "Jawa Tengah": [
        "wisata Karimunjawa pantai"
    ],
    "Bali": [
        "wisata bahari Nusa Penida"
    ],
    "Nusa Tenggara Timur": [
        "wisata bahari Labuan Bajo"
    ],
    "Kalimantan Timur": [
        "wisata bahari Derawan Maratua"
    ],
    "Sulawesi Utara": [
        "wisata bahari Bunaken"
    ],
    "Sulawesi Tenggara": [
        "wisata bahari Wakatobi"
    ],
    "Maluku": [
        "wisata bahari Banda Neira"
    ],
    "Papua Barat Daya": [
        "wisata bahari Raja Ampat"
    ]
}


# ==========================================
# 3. MENCARI VIDEO YOUTUBE
# ==========================================

def cari_video(keyword):

    response = youtube.search().list(
        part="snippet",
        q=keyword,
        type="video",
        regionCode="ID",
        relevanceLanguage="id",
        maxResults=10,
        order="relevance"
    ).execute()

    videos = []

    for item in response.get("items", []):

        video_id = item["id"]["videoId"]

        videos.append({
            "video_id": video_id,
            "video_title": item["snippet"]["title"],
            "video_url": (
                f"https://www.youtube.com/watch?v={video_id}"
            )
        })

    return videos[:MAX_VIDEO_PER_KEYWORD]


# ==========================================
# 4. MENGAMBIL KOMENTAR VIDEO
# ==========================================

def ambil_komentar(video_id):

    komentar = []
    next_page_token = None

    while len(komentar) < MAX_COMMENT_PER_VIDEO:

        jumlah = min(
            100,
            MAX_COMMENT_PER_VIDEO - len(komentar)
        )

        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=jumlah,
            textFormat="plainText",
            pageToken=next_page_token
        ).execute()

        for item in response.get("items", []):

            teks = item["snippet"]["topLevelComment"][
                "snippet"
            ].get("textOriginal", "")

            teks = re.sub(r"\s+", " ", teks).strip()

            if teks:
                komentar.append(teks)

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            break

    return komentar


# ==========================================
# 5. PENGUMPULAN DATA
# ==========================================

def main():

    os.makedirs("datasets", exist_ok=True)

    if os.path.exists(OUTPUT_FILE):
        data_lama = pd.read_excel(OUTPUT_FILE)
    else:
        data_lama = pd.DataFrame(
            columns=[
                "video_title",
                "text",
                "sentiment",
                "region",
                "video_id",
                "video_url"
            ]
        )

    # Mencegah komentar yang sudah ada dikumpulkan lagi
    komentar_terkumpul = set(
        data_lama["text"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    data_baru = []

    print("\n=== PENGUMPULAN DATA WISATA BAHARI ===\n")

    for region, keywords in KEYWORDS.items():

        for keyword in keywords:

            print(f"\nMencari: {keyword}")

            try:
                videos = cari_video(keyword)

            except HttpError as error:
                print(f"Gagal mencari video: {error}")
                continue

            for video in videos:

                video_id = video["video_id"]

                # Lewati video yang sudah pernah diproses
                if (
                    "video_id" in data_lama.columns
                    and video_id in set(
                        data_lama["video_id"].dropna().astype(str)
                    )
                ):
                    print("Video sudah dikumpulkan, dilewati.")
                    continue

                print(
                    f"\nVideo: {video['video_title']}"
                )

                try:
                    komentar = ambil_komentar(video_id)

                except HttpError as error:
                    print(
                        f"Komentar tidak dapat diambil: {error}"
                    )
                    continue

                jumlah_video = 0

                for teks in komentar:

                    kunci = teks.strip().casefold()

                    if kunci in komentar_terkumpul:
                        continue

                    komentar_terkumpul.add(kunci)

                    data_baru.append({
                        "video_title": video["video_title"],
                        "text": teks,
                        "sentiment": "belum_dilabeli",
                        "region": region,
                        "video_id": video_id,
                        "video_url": video["video_url"]
                    })

                    jumlah_video += 1

                print(
                    f"Komentar baru: {jumlah_video}"
                )

    # ======================================
    # 6. SIMPAN DATA
    # ======================================

    if data_baru:

        df_baru = pd.DataFrame(data_baru)

        hasil = pd.concat(
            [data_lama, df_baru],
            ignore_index=True
        )

        hasil = hasil.drop_duplicates(
            subset=["text"],
            keep="first"
        )

        hasil.to_excel(OUTPUT_FILE, index=False)

        print("\n=== SELESAI ===")
        print(f"Data baru: {len(data_baru)}")
        print(f"Total data: {len(hasil)}")
        print(f"File: {OUTPUT_FILE}")

    else:
        print("\nTidak ada komentar baru yang berhasil dikumpulkan.")


if __name__ == "__main__":
    main()
