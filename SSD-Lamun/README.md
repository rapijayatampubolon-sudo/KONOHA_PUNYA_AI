# SSD-Lamun — Deteksi Jenis Lamun

## Deskripsi
Proyek ini menggunakan model **SSD300-VGG16** berbasis PyTorch untuk mendeteksi empat jenis lamun pada gambar.

Kelas yang digunakan:
1. Cymodocea rotundata
2. Enhalus acoroides
3. Syringodium isoetifolium
4. Thalassia hemprichii

Model utama yang digunakan untuk prediksi dan evaluasi:
`models/ssd_lamun_extended_best.pth`

## Struktur Folder
- `train.py` — kode training model.
- `dataset.py` — membaca dataset dan anotasinya.
- `evaluate.py` — mengevaluasi model pada data test.
- `predict.py` — membuat gambar hasil prediksi.
- `test_dataset.py` — pengujian pembacaan dataset.
- `test_ssd.py` — skrip pengujian SSD.
- `models/` — file bobot model (`.pth`).
- `evaluation_results/` — hasil evaluasi model.
- `prediction_results/` — gambar visualisasi prediksi.
- `hasil_test_ssd.jpg` — gambar hasil pengujian (jika tersedia).

## Dataset
Dataset tidak disertakan dalam ZIP ini jika sudah dibagikan secara terpisah.

Kode saat ini menggunakan lokasi dataset berikut:
`C:\code gabut\dataset_lamun_ssd`

Dataset diharapkan memiliki struktur:
```text
dataset_lamun_ssd/
├── train/
│   └── images/
├── valid/
│   └── images/
├── test/
│   └── images/
└── annotations/
    ├── instances_train.json
    ├── instances_valid.json
    └── instances_test.json
```

Jika dataset berada di lokasi lain, sesuaikan nilai `ROOT` di `train.py`, `evaluate.py`, dan `predict.py` sebelum menjalankan skrip.

## Persiapan Environment
Disarankan menggunakan Python 3 dan virtual environment.

Buka terminal pada folder proyek, lalu jalankan:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision pillow torchmetrics
```

Jika perintah aktivasi PowerShell diblokir oleh kebijakan sistem, buka terminal Command Prompt dan gunakan:
```bat
.venv\Scripts\activate.bat
```

Catatan: versi PyTorch yang tepat dapat bergantung pada versi Python dan sistem yang digunakan. Jika instalasi bermasalah, ikuti petunjuk instalasi resmi PyTorch untuk sistem tersebut. Jangan menyalin folder `.venv` dari laptop lain.

## Menjalankan Prediksi
Pastikan dataset berada di lokasi yang sesuai dan file model utama tersedia. Aktifkan virtual environment, kemudian jalankan:

```powershell
python predict.py
```

Gambar hasil prediksi akan disimpan ke folder `prediction_results/`. Skrip menggunakan ambang confidence yang ditentukan di `predict.py`.

## Menjalankan Evaluasi
Untuk mengevaluasi model pada dataset test:

```powershell
python evaluate.py
```

Hasil evaluasi disimpan di folder `evaluation_results/`. Perhatikan bahwa menjalankan evaluasi lagi dapat menimpa file hasil dengan nama yang sama. Salin hasil lama terlebih dahulu jika ingin menyimpan perbandingan antar-model.

Evaluasi sebelumnya untuk model extended:
- Jumlah gambar test: 172
- mAP@0.5: 39,67%
- Precision: 71,43%
- Recall: 26,04%

Angka tersebut adalah hasil evaluasi yang pernah diperoleh pada konfigurasi proyek ini; hasil dapat berbeda jika kode, dataset, threshold, atau konfigurasi evaluasi diubah.

## Training
Training ulang tidak diperlukan hanya untuk menjalankan prediksi atau evaluasi menggunakan model yang sudah disimpan.

Jika ingin melakukan training, periksa terlebih dahulu pengaturan dan jalur checkpoint pada `train.py`. Training dapat memakan waktu lama, terutama jika hanya menggunakan CPU. Pastikan model hasil sebelumnya dicadangkan sebelum melakukan eksperimen.

## Catatan
- Folder `.venv/` dan `__pycache__/` tidak perlu disertakan dalam ZIP.
- File model `.pth` perlu disertakan agar prediksi dapat dijalankan tanpa training ulang.
- Dataset perlu tersedia secara terpisah sesuai struktur yang dijelaskan di atas.
- Model ini masih memiliki keterbatasan dalam mendeteksi beberapa kelas; gunakan hasil evaluasi dan visualisasi prediksi saat membahas performanya.
