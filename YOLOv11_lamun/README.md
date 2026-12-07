# 🌿 Deteksi dan Klasifikasi Jenis Lamun Menggunakan YOLOv11

## 📌 Deskripsi Proyek

Proyek ini merupakan implementasi algoritma **YOLOv11 (You Only Look Once)** untuk mendeteksi dan mengklasifikasikan jenis lamun (*seagrass*) berdasarkan citra atau gambar.

Sistem menggunakan metode *Object Detection* berbasis Deep Learning untuk mengenali objek lamun, menentukan lokasi objek menggunakan *Bounding Box*, serta mengidentifikasi jenis lamun berdasarkan kelas yang telah dipelajari selama proses training.

Model YOLOv11 yang digunakan telah dilatih menggunakan dataset lamun dengan empat kelas, yaitu:

1. Cymodocea rotundata
2. Enhalus acoroides
3. Syringodium isoetifolium
4. Thalassia hemprichii

Program dikembangkan menggunakan Python dengan library Ultralytics YOLO dan OpenCV.

## 🎯 Tujuan Proyek

- Menerapkan algoritma YOLOv11 untuk deteksi objek lamun.
- Mengklasifikasikan empat jenis lamun berdasarkan citra.
- Menentukan lokasi objek lamun menggunakan Bounding Box.
- Menampilkan nama kelas dan nilai Confidence Score hasil deteksi.
- Mengevaluasi performa model menggunakan Precision, Recall, mAP50, dan mAP50-95.

## 🧠 Algoritma YOLOv11

YOLOv11 merupakan algoritma Deep Learning untuk mendeteksi objek secara otomatis dalam satu proses prediksi.

Dalam proyek ini, YOLOv11 menggunakan tiga komponen utama:

### 1. Backbone
Berfungsi mengekstraksi fitur penting dari gambar, seperti bentuk, tekstur, dan pola visual lamun.

### 2. Neck
Berfungsi menggabungkan fitur dari berbagai skala agar model dapat mengenali objek dengan ukuran yang berbeda.

### 3. Detection Head
Berfungsi menghasilkan prediksi berupa:
- Lokasi objek (Bounding Box).
- Kelas atau jenis objek (Class).
- Tingkat keyakinan prediksi (Confidence Score).

## ⚙️ Alur Kerja Sistem

Berikut tahapan proses deteksi lamun menggunakan YOLOv11:

1. **Load Model**  
   Program memuat model YOLOv11 yang telah dilatih sebelumnya melalui file `best.pt`.

2. **Input Gambar**  
   Pengguna memilih gambar lamun melalui jendela pemilihan file.

3. **Preprocessing**  
   Gambar dipersiapkan sebelum masuk ke proses inferensi, termasuk penyesuaian ukuran input.

4. **Proses Deteksi**  
   Gambar diproses oleh YOLOv11 melalui Backbone, Neck, dan Detection Head.

5. **Prediksi Kelas**  
   Model menghasilkan Class ID, koordinat Bounding Box, dan Confidence Score.

6. **Klasifikasi Jenis Lamun**  
   Class ID diterjemahkan menjadi nama jenis lamun berdasarkan daftar kelas model.

7. **Visualisasi Hasil**  
   Program menampilkan Bounding Box, nama jenis lamun, dan Confidence Score.

8. **Penyimpanan Hasil**  
   Gambar hasil deteksi disimpan ke folder `hasil_deteksi`.

## 📂 Struktur Folder

```text
YOLOv11_lamun/
│
├── dataset_lamun_final/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml
│
├── models/
│   └── best.pt
│
├── testing/
│   └── gambar_lamun_1.jpg
│
├── hasil_deteksi/
│   └── hasil_lamun.jpg
│
├── hasil_evaluasi/
│   └── hasil_evaluasi_yolo11.csv
│
├── main.py
├── evaluasi.py
└── README.md
```

### Keterangan Folder

| Folder/File | Fungsi |
|---|---|
| `dataset_lamun_final` | Dataset gambar dan anotasi lamun |
| `train` | Data pelatihan model |
| `valid` | Data validasi model |
| `test` | Data pengujian model |
| `models/best.pt` | Bobot model hasil training |
| `testing` | Contoh gambar untuk pengujian deteksi |
| `hasil_deteksi` | Penyimpanan gambar hasil deteksi |
| `hasil_evaluasi` | Penyimpanan hasil evaluasi model |
| `main.py` | Program utama deteksi lamun |
| `evaluasi.py` | Program evaluasi performa model |

## 🛠️ Teknologi yang Digunakan

- Python
- YOLOv11
- Ultralytics
- OpenCV
- PyTorch
- Tkinter
- CSV

## 💻 Instalasi dan Persiapan

### 1. Clone Repository

```bash
git clone https://github.com/rapijayatampubolon-sudo/YOLOv11_lamun.git
```

Masuk ke direktori proyek:

```bash
cd YOLOv11_lamun
```

### 2. Install Library

Pastikan Python sudah terinstal, kemudian jalankan:

```bash
pip install ultralytics
pip install opencv-python
```

Tkinter juga diperlukan untuk menampilkan jendela pemilihan gambar. Pada beberapa instalasi Python, Tkinter sudah tersedia secara bawaan.

### 3. Persiapkan Model

Pastikan file model hasil training tersedia pada lokasi:

```text
models/best.pt
```

### 4. Konfigurasi Dataset

Periksa file:

```text
dataset_lamun_final/data.yaml
```

Sesuaikan bagian `path` dengan lokasi folder dataset di komputer masing-masing.

Contoh konfigurasi menggunakan path relatif:

```yaml
path: ./dataset_lamun_final

train: train/images
val: valid/images
test: test/images

nc: 4

names:
  0: Cymodocea_rotundata
  1: Enhalus_acoroides
  2: Syringodium_isoetifolium
  3: Thalassia_hemprichii
```

## 🚀 Cara Menjalankan Program

### 1. Menjalankan Deteksi Lamun

Jalankan perintah:

```bash
python main.py
```

Tahapan penggunaan:

1. Program memuat model YOLOv11 dari `models/best.pt`.
2. Jendela pemilihan gambar akan muncul.
3. Pilih gambar lamun dengan format JPG, JPEG, PNG, atau BMP.
4. Model melakukan proses deteksi dan klasifikasi.
5. Hasil deteksi ditampilkan pada layar.
6. Hasil gambar otomatis disimpan di folder `hasil_deteksi`.

### 2. Parameter Deteksi

Proses prediksi menggunakan konfigurasi berikut:

```python
results = model.predict(
    source=image_path,
    conf=0.25,
    imgsz=640,
    save=False
)
```

Keterangan:

| Parameter | Nilai | Fungsi |
|---|---|---|
| `source` | image_path | Gambar input |
| `conf` | 0.25 | Confidence threshold |
| `imgsz` | 640 | Ukuran input model |
| `save` | False | Tidak menyimpan hasil otomatis dari fungsi predict |

## 📊 Evaluasi Model

Evaluasi dilakukan menggunakan file `evaluasi.py` dengan dataset pengujian pada bagian `test`.

Jalankan perintah:

```bash
python evaluasi.py
```

Evaluasi menggunakan beberapa metrik:

- **Precision:** Mengukur ketepatan prediksi positif model.
- **Recall:** Mengukur kemampuan model menemukan objek yang sebenarnya ada.
- **mAP50:** Mengukur rata-rata performa deteksi pada ambang IoU 0.5.
- **mAP50-95:** Mengukur rata-rata performa pada berbagai ambang IoU dari 0.5 sampai 0.95.

### Hasil Evaluasi Model

Berdasarkan hasil pengujian yang tersimpan pada file `hasil_evaluasi_yolo11.csv`, diperoleh hasil sebagai berikut:

| Metrik | Hasil |
|---|---:|
| Precision | 58.85% |
| Recall | 55.34% |
| mAP50 | 54.82% |
| mAP50-95 | 25.79% |

### Hasil mAP50-95 Berdasarkan Kelas

| Jenis Lamun | mAP50-95 |
|---|---:|
| Cymodocea rotundata | 28.10% |
| Enhalus acoroides | 41.19% |
| Syringodium isoetifolium | 8.24% |
| Thalassia hemprichii | 25.63% |

Berdasarkan hasil evaluasi, Enhalus acoroides memperoleh nilai mAP50-95 tertinggi sebesar 41.19%, sedangkan Syringodium isoetifolium memperoleh nilai terendah sebesar 8.24%.

Hasil tersebut menunjukkan bahwa kemampuan model dalam mendeteksi setiap kelas lamun masih berbeda-beda dan masih memiliki peluang untuk ditingkatkan.

## 📷 Hasil Deteksi

Program menghasilkan gambar yang telah dilengkapi dengan:

- Bounding Box sebagai penanda lokasi objek.
- Nama kelas untuk menunjukkan jenis lamun.
- Confidence Score untuk menunjukkan tingkat keyakinan prediksi.

Hasil deteksi disimpan secara otomatis pada:

```text
hasil_deteksi/hasil_lamun.jpg
```

## 📝 Kesimpulan

Implementasi YOLOv11 pada proyek ini digunakan untuk mendeteksi dan mengklasifikasikan empat jenis lamun berdasarkan citra.

Model dapat menghasilkan prediksi berupa lokasi objek, nama jenis lamun, dan Confidence Score secara otomatis.

Berdasarkan hasil evaluasi, model memperoleh mAP50 sebesar 54.82% dan mAP50-95 sebesar 25.79%. Hasil ini menunjukkan bahwa model telah mampu melakukan deteksi lamun, tetapi performanya masih dapat ditingkatkan melalui pengembangan dataset dan proses pelatihan lebih lanjut.

---

**Developed with Python and YOLOv11** 🌿
