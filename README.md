# MarineSentiment AI 🌊

**MarineSentiment AI** adalah aplikasi berbasis kecerdasan buatan untuk melakukan analisis sentimen terhadap komentar media sosial mengenai pariwisata bahari.

Proyek ini menggunakan metode **TF-IDF** untuk mengubah teks menjadi representasi numerik dan algoritma **Naive Bayes** untuk mengklasifikasikan sentimen.

## 🎯 Tujuan Proyek

Proyek ini dibuat untuk mengetahui opini atau tanggapan masyarakat terhadap pariwisata bahari melalui komentar di media sosial.

Hasil analisis sentimen dibagi menjadi tiga kategori:

- **Positif** – Komentar yang menunjukkan tanggapan baik.
- **Negatif** – Komentar yang menunjukkan tanggapan buruk.
- **Netral** – Komentar yang tidak menunjukkan kecenderungan positif atau negatif.

## ✨ Fitur

- Analisis sentimen teks secara manual.
- Analisis komentar dari YouTube.
- Klasifikasi sentimen positif, negatif, dan netral.
- Visualisasi hasil analisis.
- Fitur koreksi hasil prediksi.

## 🛠️ Teknologi yang Digunakan

- Python
- Flask
- HTML, CSS, dan JavaScript
- Tailwind CSS
- Scikit-learn
- TF-IDF
- Multinomial Naive Bayes
- SQLite
- YouTube Data API

## 📂 Struktur Folder

```text
marine-sentiment-ai/
├── app.py
├── normalisasi.py
├── kamus_wisata_bahari.py
├── requirements.txt
├── Procfile
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   └── js/
├── models/
│   ├── model_marine_sentiment_v4.joblib
│   └── tfidf_marine_sentiment_v4.joblib
└── datasets/
    └── normalisasi/
        └── colloquial-indonesian-lexicon.csv
```

## 💻 Cara Instalasi dan Menjalankan

### 1. Clone Repository

Buka terminal, kemudian jalankan:

```bash
git clone https://github.com/Almondz-04/marine-sentiment-ai.git
```

Masuk ke folder proyek:

```bash
cd marine-sentiment-ai
```

### 2. Buat Virtual Environment

```bash
python -m venv .venv
```

Aktifkan virtual environment.

**Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 3. Instal Dependensi

```bash
pip install -r requirements.txt
```

### 4. Konfigurasi API Key

Buat file bernama `.env` di folder utama proyek.

Isi file tersebut dengan:

```env
YOUTUBE_API_KEY=masukkan_api_key_anda
```

Untuk mendapatkan API Key, gunakan Google Cloud Console dan aktifkan YouTube Data API v3.

Jangan membagikan API Key kepada orang lain atau mengunggah file `.env` ke GitHub.

### 5. Jalankan Aplikasi

```bash
python app.py
```

Setelah Flask berjalan, buka browser dan akses:

```text
http://127.0.0.1:5000
```

## 🌐 Demo Aplikasi

Aplikasi dapat diakses melalui:

[MarineSentiment AI - Website](https://marine-sentiment-ai.vercel.app)

## 🧠 Metode yang Digunakan

**TF-IDF (Term Frequency-Inverse Document Frequency)**

Digunakan untuk mengubah data teks menjadi representasi numerik berdasarkan tingkat kepentingan kata dalam dokumen.

**Naive Bayes**

Digunakan untuk mengklasifikasikan teks berdasarkan probabilitas dan menentukan kategori sentimennya.

## 👥 Informasi Proyek

- Mata Kuliah: Kecerdasan Buatan
- Program Studi: Teknik Informatika
- Universitas: Universitas Maritim Raja Ali Haji (UMRAH)
- Kelompok: 7
- Bidang AI: Natural Language Processing (NLP)
- Topik: Analisis Sentimen Media Sosial tentang Pariwisata Bahari

---

**MarineSentiment AI** — Memanfaatkan kecerdasan buatan untuk memahami opini masyarakat terhadap pariwisata bahari. 🌊
