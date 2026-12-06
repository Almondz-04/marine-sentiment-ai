
import os
import re
import joblib
import sqlite3

from datetime import datetime
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from normalisasi import normalisasi_teks

load_dotenv()

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
print("API Key tersedia:", bool(YOUTUBE_API_KEY))

app = Flask(__name__)

# =====================================
# LOAD MODEL DAN TF-IDF
# =====================================

# Menggunakan model V4 hasil eksperimen TF-IDF
model = joblib.load("models/model_marine_sentiment_v4.joblib")
tfidf = joblib.load("models/tfidf_marine_sentiment_v4.joblib")

print("Model MarineSentiment V4 berhasil dimuat!")

# =====================================
# DATABASE KOREKSI SENTIMEN
# =====================================

DATABASE = "/tmp/corrections.db" if os.getenv("VERCEL") else "corrections.db"

def init_db():
    conn = sqlite3.connect(DATABASE)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            comment TEXT NOT NULL,
            processed TEXT,
            predicted_sentiment TEXT NOT NULL,
            corrected_sentiment TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


init_db()

# =====================================
# SETUP PREPROCESSING
# =====================================

factory_stemmer = StemmerFactory()
stemmer = factory_stemmer.create_stemmer()

factory_stopword = StopWordRemoverFactory()
stopwords = set(factory_stopword.get_stop_words())

kata_penting = {
    "tidak",
    "bukan",
    "belum",
    "jangan",
    "kurang",
    "kembali"
}

stopwords = stopwords - kata_penting


def preprocessing(teks):
    # 1. Normalisasi bahasa gaul dan istilah wisata bahari
    teks = normalisasi_teks(teks)

    # 2. Membersihkan URL, mention, dan hashtag
    teks = re.sub(r"http\S+|www\S+", "", teks)
    teks = re.sub(r"@\w+|#\w+", "", teks)

    # 3. Menghapus angka dan karakter khusus
    teks = re.sub(r"[^a-zA-Z\s]", " ", teks)

    # 4. Merapikan spasi
    teks = re.sub(r"\s+", " ", teks).strip()

    # 5. Tokenisasi
    tokens = teks.split()

    # 6. Menghapus stopword, tetapi mempertahankan kata negasi
    tokens = [
        kata for kata in tokens
        if kata not in stopwords
    ]

    # Kata tertentu dipertahankan agar maknanya tidak berubah
    kata_tetap = {
        "berserakan",
        "pemandangan",
        "snorkeling",
        "menyelam",
        "pemalakan"
    }

    tokens = [
        kata if kata in kata_tetap else stemmer.stem(kata)
        for kata in tokens
    ]

    return " ".join(tokens)

def extract_video_id(url):
    parsed_url = urlparse(url)

    if parsed_url.hostname in ["youtu.be", "www.youtu.be"]:
        return parsed_url.path.lstrip("/")

    if parsed_url.hostname in [
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com"
    ]:
        if parsed_url.path == "/watch":
            return parse_qs(parsed_url.query).get("v", [None])[0]

        if parsed_url.path.startswith(("/shorts/", "/embed/", "/live/")):
            return parsed_url.path.split("/")[2]

    return None

def get_youtube_comments(video_id, max_comments=100):
    youtube = build(
        "youtube",
        "v3",
        developerKey=YOUTUBE_API_KEY
    )

    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        jumlah = min(100, max_comments - len(comments))

        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=jumlah,
            textFormat="plainText",
            pageToken=next_page_token
        ).execute()

        for item in response.get("items", []):
            komentar = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            comments.append(komentar)

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            break

    return comments

def get_youtube_title(video_id):
    youtube = build(
        "youtube",
        "v3",
        developerKey=YOUTUBE_API_KEY
    )

    response = youtube.videos().list(
        part="snippet",
        id=video_id
    ).execute()

    print("\n=== DEBUG JUDUL VIDEO ===")
    print("Video ID:", video_id)
    print("Respons YouTube API:", response)
    print("=========================\n")

    items = response.get("items", [])

    if not items:
        return "Judul video tidak tersedia"

    return items[0]["snippet"]["title"]


# =====================================
# HALAMAN UTAMA
# =====================================

@app.route("/")
def index():
    return render_template("index.html")


# =====================================
# API PREDIKSI SENTIMEN
# =====================================

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    komentar = data.get("comment", "").strip()

    if not komentar:
        return jsonify({"error": "Komentar tidak boleh kosong."}), 400

    hasil_preprocessing = preprocessing(komentar)

    if not hasil_preprocessing:
        return jsonify({"error": "Komentar tidak memiliki kata yang dapat dianalisis."}), 400

    data_tfidf = tfidf.transform([hasil_preprocessing])
    prediksi = model.predict(data_tfidf)[0]

    return jsonify({
        "comment": komentar,
        "processed": hasil_preprocessing,
        "sentiment": str(prediksi)
    })

@app.route("/analyze-youtube", methods=["POST"])
def analyze_youtube():
    data = request.get_json(silent=True) or {}

    url = data.get("url", "").strip()

    if not url:
        return jsonify({"error": "Link YouTube harus diisi."}), 400

    video_id = extract_video_id(url)

    if not video_id:
        return jsonify({"error": "Link YouTube tidak valid."}), 400

    try:
        max_comments = int(data.get("max_comments", 100))
        max_comments = max(1, min(max_comments, 500))
    except (ValueError, TypeError):
        max_comments = 100

    if not YOUTUBE_API_KEY:
        return jsonify({"error": "YouTube API Key belum dikonfigurasi."}), 500

    try:
        video_title = get_youtube_title(video_id)
        print("Judul yang diterima route:", video_title)
        comments = get_youtube_comments(video_id, max_comments)

        if not comments:
            return jsonify({
                "video_id": video_id,
                "video_title": video_title,
                "total_comments": 0,
                "sentiment_counts": {
                    "positive": 0,
                    "negative": 0,
                    "neutral": 0
                },
                "results": []
            })

        hasil = []

        for komentar in comments:
            teks_bersih = preprocessing(komentar)

            if not teks_bersih:
                continue

            data_tfidf = tfidf.transform([teks_bersih])
            prediksi = str(model.predict(data_tfidf)[0])

            hasil.append({
                "comment": komentar,
                "processed": teks_bersih,
                "sentiment": prediksi
            })

        jumlah_sentimen = {
            "positive": 0,
            "negative": 0,
            "neutral": 0
        }

        print("\n=== DEBUG HASIL SENTIMEN ===")
        print("Jumlah komentar berhasil diproses:", len(hasil))

        print("Label yang dikeluarkan model:")
        print(set(item["sentiment"] for item in hasil))

        print("Contoh 5 prediksi pertama:")
        for item in hasil[:5]:
            print(item["sentiment"], "|", item["comment"])

        # Menyamakan label Bahasa Indonesia dan Inggris
        label_mapping = {
            "positif": "positive",
            "positive": "positive",
            "negatif": "negative",
            "negative": "negative",
            "netral": "neutral",
            "neutral": "neutral"
        }

        for item in hasil:
            label = str(item["sentiment"]).strip().lower()
            label_english = label_mapping.get(label)

            if label_english:
                jumlah_sentimen[label_english] += 1

        print("Jumlah sentimen:", jumlah_sentimen)
        print("============================\n")

        return jsonify({
            "video_id": video_id,
            "video_title": video_title,
            "total_comments": len(hasil),
            "sentiment_counts": jumlah_sentimen,
            "results": hasil
        })

    except HttpError as error:
        return jsonify({
            "error": "Gagal mengambil komentar dari YouTube. Periksa akses API dan ketersediaan komentar video."
        }), 400

# =====================================
# API SIMPAN KOREKSI SENTIMEN
# =====================================

@app.route("/save-correction", methods=["POST"])
def save_correction():
    data = request.get_json(silent=True) or {}

    video_id = data.get("video_id", "").strip()
    komentar = data.get("comment", "").strip()
    processed = data.get("processed", "").strip()
    predicted = data.get("predicted_sentiment", "").strip().upper()
    corrected = data.get("corrected_sentiment", "").strip().upper()

    label_valid = {"POSITIF", "NEGATIF", "NETRAL"}

    if not video_id or not komentar:
        return jsonify({
            "error": "Data video dan komentar harus tersedia."
        }), 400

    if predicted not in label_valid or corrected not in label_valid:
        return jsonify({
            "error": "Label sentimen tidak valid."
        }), 400

    if predicted == corrected:
        return jsonify({
            "error": "Label koreksi harus berbeda dari prediksi AI."
        }), 400

    conn = sqlite3.connect(DATABASE)

    conn.execute("""
        INSERT INTO corrections (
            video_id,
            comment,
            processed,
            predicted_sentiment,
            corrected_sentiment,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        video_id,
        komentar,
        processed,
        predicted,
        corrected,
        datetime.now().isoformat(timespec="seconds")
    ))

    conn.commit()
    conn.close()

    return jsonify({
        "success": True,
        "message": "Koreksi berhasil disimpan."
    })

if __name__ == "__main__":
    app.run(debug=True)
