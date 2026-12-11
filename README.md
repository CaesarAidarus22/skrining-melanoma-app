# Skrining Melanoma pada Citra Dermatoskopi

Prototipe web penelitian Tugas Akhir, Program Studi Informatika, Universitas Syiah Kuala:
*Deteksi Melanoma pada Citra Dermatoskopi Menggunakan Transfer Learning dengan Arsitektur ResNet50*.

Aplikasi menerima satu citra dermatoskopi (JPG/JPEG/PNG). Aplikasi menampilkan probabilitas melanoma menurut model
dan kelas prediksi (Melanoma / Non-melanoma) berdasarkan ambang keputusan yang dipilih pada data validasi.

> **Bukan alat diagnosis.** Keluaran aplikasi adalah hasil model penelitian untuk mendukung skrining awal, bukan
> diagnosis klinis. Sistem tidak dapat memastikan bahwa citra yang diunggah adalah citra dermatoskopi.
> Konsultasikan kondisi kulit ke tenaga medis.

## Model

- ResNet50 dengan transfer learning (bobot ImageNet), input 224×224 (sisi pendek 256 px lalu *center crop*).
- Prediksi memakai rata-rata 4 variasi flip (*test-time augmentation*).
- Threshold dan konfigurasi tersimpan di `model/model_info.json`. Ringkasan kinerja pada data uji ada di
  `model/test_summary.json`.

## Privasi

Citra yang diunggah hanya diproses di memori untuk satu kali prediksi. Aplikasi **tidak menyimpan** citra unggahan,
tidak membuat riwayat, dan tidak meminta data pribadi.

## Dataset dan lisensi

Model dilatih dan dievaluasi pada dataset HAM10000:

> Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source
> dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.
> https://doi.org/10.1038/sdata.2018.161

Dataset HAM10000 dilisensikan di bawah **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0). Model
dalam repositori ini diturunkan dari data tersebut dan hanya untuk keperluan penelitian dan pendidikan
non-komersial.

## Menjalankan secara lokal

Python 3.12 disarankan.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`. Pada Linux x86_64 terpasang `tensorflow-cpu`; pada platform lain (mis. macOS Apple
Silicon) terpasang `tensorflow` dengan versi yang sama.

## Struktur

```
app.py                  antarmuka Streamlit
inference.py            pemrosesan citra dan prediksi (identik dengan pipeline evaluasi)
model/best_model.keras  bobot model
model/model_info.json   threshold dan konfigurasi praproses
model/test_summary.json ringkasan evaluasi data uji
.streamlit/config.toml  tema tampilan
requirements.txt        versi library dikunci
```

M. Caesar Aidarus · Informatika, Universitas Syiah Kuala · 2026
