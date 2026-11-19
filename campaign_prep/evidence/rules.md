# Competition rules and evaluation (data-slayer-4, fetched 2026-11-17)

## data-description
Dataset pada kompetisi **Data Slayer 4.0** terdiri dari dua kategori utama, yaitu **normal** (non-cheat) dan **cheat** (kecurangan ujian). Setiap kategori mencakup empat jenis perilaku yang direkam melalui dua sudut kamera.



1. **Normal**: Kategori ini terdiri dari empat kondisi normal, yaitu **Writing Answers**, **Thinking**, **Looking Around**, dan **Checking Smartwatch**, yang juga direkam dari dua angle yaitu **Front** dan **Side**.

2. **Cheat**: Kategori ini terdiri dari empat jenis perilaku, yaitu **Looking Under the Desk**, **Reading Hidden Notes**, **Repeated Peeking**, dan **Using Smartwatch**. Masing-masing direkam dari dua angle yaitu **Front** dan **Side**.

Dalam dataset ini, label digunakan sebagai berikut:
- `0 = normal`

- `1 = cheat`

## **Struktur Dataset**

- Dataset `train` terdiri dari **26 subjek**, dengan setiap subjek memiliki **16 video** (2 kategori × 4 perilaku × 2 sudut kamera). 
- Dataset `test` berisi **folder sequence**, di mana setiap sequence memuat **30 frame** (durasi 1 detik, direkam pada **30 FPS**) dari **satu** sudut kamera, dengan resolusi **1280 × 720** piksel.
- File `sample_submission.csv` disediakan sebagai contoh format pengiriman prediksi.

Peserta diharapkan membangun model klasifikasi yang mampu mengidentifikasi kategori **normal** dan **cheat** secara akurat berdasarkan data yang tersedia.

## Evaluation
Pada kompetisi ini, peserta akan dievaluasi menggunakan metrik ***F1-Macro Score***, yang dihitung sebagai:
$$ F1_{macro} = \frac{1}{N} \sum_{i=1}^{N} F1_i $$

## rules
# **RULES**
1. **Kerja sama antar tim dilarang dalam bentuk apa pun**.
2. **Peserta diperbolehkan menggunakan tools, library, dan algoritma model apa pun** selama tidak melanggar aturan kompetisi.
3. **Setiap tim wajib mematuhi seluruh peraturan** yang telah ditetapkan tanpa pengecualian.
4. **Panitia berhak mendiskualifikasi** tim yang terbukti melakukan kecurangan atau pelanggaran sebelum, selama, atau setelah kompetisi berlangsung.
5. **Panitia berhak mencabut gelar juara** apabila pemenang terbukti melakukan tindakan curang atau pelanggaran terhadap aturan.
6. **Keputusan dewan juri dan panitia bersifat final dan tidak dapat diganggu gugat.**
7. Dilarang melakukan prediksi secara manual
8. Dilarang menggunakan data diluar kompetisi ini atau data eksternal

# **Aturan Terkait Privasi & Data**
7. Dataset yang digunakan dalam kompetisi ini berisi **data sensitif berupa wajah manusia**. Oleh karena itu:
    - **Dilarang keras** menggunakan, membagikan, mempublikasikan, atau mendistribusikan dataset di luar kepentingan kompetisi tanpa **izin resmi dari panitia**.
    - Peserta tidak diperbolehkan mengunggah kembali dataset ke platform publik mana pun.
    - Seluruh penggunaan dataset harus mengikuti prinsip keamanan dan privasi yang berlaku.

# **Perubahan Aturan**
8. **Aturan tambahan dapat ditetapkan sewaktu-waktu apabila diperlukan.**
9. Pengumuman perubahan aturan atau informasi terkait kompetisi akan dipublikasikan melalui:
    - Instagram: @dataslayer.tup
    - WhatsApp Group Competition

