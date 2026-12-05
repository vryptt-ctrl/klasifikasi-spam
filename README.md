# Klasifikasi Spam SMS

Proyek machine learning simpel buat misahin SMS mana yang **spam** dan mana yang **ham** (pesan biasa). Modelnya pakai TF-IDF buat ngubah teks jadi angka, terus diklasifikasi pakai algoritma Multinomial Naive Bayes dari scikit-learn.

## Fitur

- Ngelatih model dari kumpulan pesan yang udah dikasih label.
- Ngecek performa model dengan misahin data latih dan data uji.
- Nyimpen model yang udah dilatih ke `models/spam-classifier.joblib`.
- Nebak pesan baru langsung dari terminal, lengkap sama confidence-nya.
- Nampilin matriks TF-IDF, jadi kamu bisa lihat gimana pesan diubah jadi fitur.

## Struktur proyek

```text
.
├── dataset/
│   └── spam.csv
├── models/
│   └── spam-classifier.joblib
├── latih.py
├── main.py
├── prediksi.py
└── README.md
```

## Yang perlu disiapin

- Python 3
- pandas
- scikit-learn
- joblib

## Instalasi

Buka terminal di folder proyek, terus install dependensinya:

```bash
pip install -r requirments.txt
```

## Cara jalaninnya

### 1. Latih modelnya dulu

```bash
python latih.py
```

Skrip ini bakal baca `dataset/spam.csv`, bagi datanya dengan rasio 80:20, nampilin laporan evaluasi, terus nyimpen modelnya ke `models/spam-classifier.joblib`. Jalaninnya dari folder utama proyek ya, biar file-filenya ketemu.

### 2. Coba prediksi pesan

```bash
python prediksi.py
```

Tinggal ketik pesannya pas diminta. Kalau udah selesai, ketik `exit` buat keluar.

Contohnya gini:

```text
Masukkan pesan (exit untuk keluar): Selamat, Anda memenangkan hadiah! Klik sekarang
Prediction : SPAM
Confidence : 90.0%
```

Hasil dan angka confidence-nya bisa beda-beda, tergantung model yang dilatih sama isi datasetnya.

### 3. Intip fitur TF-IDF

```bash
python main.py
```

Skrip ini nampilin kosakata, matriks TF-IDF, dan ukuran matriks dari pesan-pesan di dataset.

## Format dataset

File `dataset/spam.csv` harus berupa CSV yang punya dua kolom ini:

| Kolom | Isi |
|---|---|
| `message` | Teks pesan SMS |
| `label` | Label kelasnya, misalnya `spam` atau `ham` |

Pastiin tiap label datanya cukup, soalnya pas ngebagi dataset dipakai stratifikasi.

## Catatan

- Confidence itu probabilitas tertinggi dari prediksi model, jadi bukan jaminan tebakannya pasti bener.
- Dataset di proyek ini isinya contoh pesan bahasa Indonesia dan Inggris. Bagus nggaknya prediksi tergantung seberapa lengkap dan berkualitas data latihnya.
- Pakai file model `.joblib` dari sumber yang bisa dipercaya aja. Buka file pickle/joblib dari sumber nggak jelas bisa bikin kode berbahaya ikut jalan.