# KLASIFIKASI CITRA ALFABET BAHASA ISYARAT INDONESIA (SIBI)
## Perbandingan Metode Vision Transformer dan InceptionV3

---

## 1. Deskripsi Proyek

Proyek ini merupakan implementasi penelitian di bidang computer vision yang berfokus pada klasifikasi citra alfabet Bahasa Isyarat Indonesia (SIBI) menggunakan pendekatan deep learning.

Penelitian ini membandingkan dua arsitektur, yaitu InceptionV3 dan Vision Transformer (ViT), untuk mengetahui perbedaan performa keduanya dalam mengenali bentuk tangan pada citra alfabet SIBI.

Kedua model menggunakan bobot pretrained ImageNet sebagai ekstraktor fitur. Fitur yang dihasilkan kemudian digunakan sebagai masukan untuk linear classifier yang bertugas mengklasifikasikan gambar ke dalam 24 kategori alfabet.

Implementasi program dikembangkan menggunakan bahasa pemrograman Python dengan framework PyTorch.

**Judul penelitian:**

Klasifikasi Citra Alfabet Bahasa Isyarat Indonesia (SIBI) Menggunakan Perbandingan Metode Vision Transformer dan InceptionV3.

## 2. Tujuan Program

Program ini dikembangkan untuk mendukung penelitian dengan tujuan:

1. Mengimplementasikan metode InceptionV3 untuk mengekstraksi fitur citra alfabet SIBI.
2. Mengimplementasikan Vision Transformer untuk mengekstraksi fitur citra alfabet SIBI.
3. Melatih linear classifier berdasarkan fitur yang dihasilkan oleh masing-masing metode.
4. Mengukur performa klasifikasi kedua model menggunakan data pengujian.
5. Membandingkan performa InceptionV3 dan Vision Transformer berdasarkan accuracy, precision, recall, dan F1-score.
6. Mengimplementasikan fungsi prediksi untuk mengenali alfabet SIBI dari gambar masukan.

## 3. Dataset

### 3.1 Sumber Dataset

Dataset yang digunakan dalam penelitian ini adalah **Labeled Official Indonesian Sign Language (SIBI) Alphabet** yang diperoleh dari Mendeley Data.

Dataset yang dipilih adalah:

`sibi_alphabet_multi_bg_no_augmentation`

Dataset berisi gambar bentuk tangan yang merepresentasikan alfabet Bahasa Isyarat Indonesia.

### 3.2 Jumlah dan Pembagian Dataset

Jumlah keseluruhan gambar yang digunakan adalah 7.200 gambar dengan pembagian sebagai berikut:

| Pembagian | Jumlah Gambar | Persentase |
|---|---:|---:|
| Training | 6.120 | 85% |
| Validation | 720 | 10% |
| Testing | 360 | 5% |
| **Total** | **7.200** | **100%** |

Setiap pembagian data memiliki 24 kelas alfabet dengan jumlah gambar yang seimbang.

### 3.3 Kelas Alfabet

Kelas yang digunakan dalam penelitian berjumlah 24 alfabet, yaitu:

`A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y`

Huruf J dan Z tidak termasuk dalam kelas yang digunakan.

### 3.4 Struktur Dataset

Dataset disimpan di dalam folder:

```text
dataset/
└── sibi_alphabet_multi_bg_no_augmentation/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── labels/
    └── sibi_alphabet_multi_bg_no_augmentation.zip
```

Label kelas diperoleh dari nama file gambar. Data gambar kemudian diproses menggunakan transformasi sesuai dengan bobot pretrained masing-masing model.

## 4. Metode yang Digunakan

Penelitian ini menggunakan dua arsitektur deep learning sebagai pembanding.

### 4.1 InceptionV3

InceptionV3 merupakan arsitektur Convolutional Neural Network (CNN) yang digunakan untuk memperoleh fitur visual dari citra.

Pada penelitian ini, InceptionV3 menggunakan bobot pretrained ImageNet. Bagian fully connected layer atau classification layer diganti dengan Identity sehingga model menghasilkan representasi fitur sebelum proses klasifikasi.

Dimensi fitur yang dihasilkan:

`2048`

Implementasi terdapat pada:

`src/ekstraksi_inception.py`

### 4.2 Vision Transformer (ViT)

Vision Transformer merupakan arsitektur berbasis Transformer yang memanfaatkan mekanisme attention untuk mempelajari hubungan antarbagian citra.

Pada penelitian ini digunakan arsitektur ViT-B/16 dengan bobot pretrained ImageNet. Bagian classification head diganti dengan Identity agar model menghasilkan representasi fitur untuk proses klasifikasi berikutnya.

Dimensi fitur yang dihasilkan:

`768`

Implementasi terdapat pada:

`src/ekstraksi_vit.py`

### 4.3 Linear Classifier

Fitur yang telah diekstraksi dari InceptionV3 dan Vision Transformer digunakan sebagai masukan untuk linear classifier.

Linear classifier merupakan lapisan klasifikasi yang dilatih untuk membedakan 24 kelas alfabet SIBI.

Konfigurasi pelatihan yang digunakan:

| Parameter | Nilai |
|---|---|
| Random seed | 42 |
| Batch size | 128 |
| Epoch maksimum | 30 |
| Learning rate | 0.001 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Loss function | Cross Entropy Loss |
| Early stopping patience | 5 |
| Perangkat pemrosesan | CPU |

Backbone InceptionV3 dan Vision Transformer dibekukan selama proses pelatihan. Dengan demikian, pelatihan dilakukan pada linear classifier, bukan dengan melakukan fine-tuning seluruh parameter backbone.

Implementasi terdapat pada:

`src/latih_classifier.py`

### 4.4 Evaluasi Model

Evaluasi dilakukan menggunakan data testing sebanyak 360 gambar.

Metrik yang digunakan meliputi:

- **Accuracy:** mengukur proporsi keseluruhan prediksi yang benar.
- **Precision:** mengukur ketepatan prediksi pada setiap kelas.
- **Recall:** mengukur kemampuan model mengenali data yang benar-benar termasuk dalam suatu kelas.
- **F1-score:** mengukur keseimbangan antara precision dan recall.

Precision, recall, dan F1-score pada hasil perbandingan menggunakan rata-rata macro (Macro Average).

Selain itu, digunakan confusion matrix untuk melihat jumlah prediksi benar dan kesalahan klasifikasi pada masing-masing alfabet.

Implementasi terdapat pada:

`src/evaluasi_test.py`

## 5. Alur Kerja Program

Tahapan implementasi penelitian dilakukan sebagai berikut:

1. Menyiapkan dataset citra alfabet SIBI.
2. Memeriksa kelas dan kondisi dataset.
3. Membagi data menjadi training, validation, dan testing.
4. Memuat model pretrained InceptionV3.
5. Melakukan ekstraksi fitur InceptionV3 pada seluruh pembagian dataset.
6. Memuat model pretrained Vision Transformer.
7. Melakukan ekstraksi fitur Vision Transformer pada seluruh pembagian dataset.
8. Menyimpan hasil ekstraksi fitur.
9. Melatih linear classifier untuk masing-masing model menggunakan data training.
10. Menggunakan data validation untuk memantau performa dan menentukan checkpoint terbaik.
11. Menguji kedua model menggunakan data testing.
12. Menghitung metrik evaluasi dan menghasilkan confusion matrix.
13. Membandingkan hasil klasifikasi kedua model.
14. Melakukan prediksi terhadap gambar masukan melalui program utama.

Data testing digunakan untuk evaluasi akhir dan tidak digunakan dalam proses pelatihan classifier.

## 6. Struktur Folder dan File Proyek

Struktur proyek disusun berdasarkan fungsi program dan penyimpanan hasil penelitian.

```text
SIBI-Comparison/
│
├── .venv/
│
├── dataset/
│   └── sibi_alphabet_multi_bg_no_augmentation/
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       ├── labels/
│       └── sibi_alphabet_multi_bg_no_augmentation.zip
│
├── outputs/
│   ├── features/
│   ├── logs/
│   ├── metrics/
│   ├── models/
│   └── plots/
│
├── src/
│   ├── cek_duplikasi.py
│   ├── cek_kelas.py
│   ├── cek_model.py
│   ├── ekstraksi_inception.py
│   ├── ekstraksi_vit.py
│   ├── evaluasi_test.py
│   ├── latih_classifier.py
│   ├── main.py
│   ├── prediksi_gambar.py
│   ├── uji_dataloader.py
│   ├── uji_training_inception.py
│   ├── uji_training_vit.py
│   └── unduh_bobot.py
│
├── audit_gambar.py
├── cek_dataset.py
├── cek_jumlah_anotasi.py
├── cek_ketidaksesuaian.py
├── foto_saya_C.jpg
├── uji_1.jpg
├── uji_2.jpg
├── uji_C.jpg
│
└── README.md
```

### 6.1 Fungsi File pada Folder `src/`

| Nama File | Fungsi |
|---|---|
| `main.py` | Menyediakan menu utama untuk menjalankan program |
| `ekstraksi_inception.py` | Melakukan ekstraksi fitur menggunakan InceptionV3 |
| `ekstraksi_vit.py` | Melakukan ekstraksi fitur menggunakan Vision Transformer |
| `latih_classifier.py` | Melatih linear classifier untuk kedua model |
| `evaluasi_test.py` | Melakukan evaluasi menggunakan data testing |
| `prediksi_gambar.py` | Melakukan prediksi terhadap gambar masukan |
| `cek_duplikasi.py` | Memeriksa duplikasi gambar |
| `cek_kelas.py` | Memeriksa kategori kelas dataset |
| `cek_model.py` | Memeriksa model yang digunakan |
| `uji_dataloader.py` | Menguji proses pemuatan data |
| `uji_training_inception.py` | Menguji proses training InceptionV3 |
| `uji_training_vit.py` | Menguji proses training Vision Transformer |
| `unduh_bobot.py` | Mengunduh bobot pretrained model |

### 6.2 File Pemeriksaan Dataset pada Folder Utama

| Nama File | Fungsi |
|---|---|
| `audit_gambar.py` | Melakukan audit terhadap gambar dataset |
| `cek_dataset.py` | Memeriksa kondisi dataset |
| `cek_jumlah_anotasi.py` | Memeriksa jumlah anotasi |
| `cek_ketidaksesuaian.py` | Memeriksa ketidaksesuaian data |

### 6.3 Folder `outputs/`

Folder ini digunakan untuk menyimpan hasil dari seluruh proses pengolahan dan evaluasi model.

| Folder | Isi |
|---|---|
| `features/` | Hasil ekstraksi fitur kedua model |
| `models/` | File model classifier hasil pelatihan |
| `metrics/` | Classification report, prediksi, dan perbandingan metrik |
| `plots/` | Visualisasi confusion matrix |
| `logs/` | Riwayat proses pelatihan |

## 7. Teknologi dan Library

Teknologi dan library yang digunakan dalam pengembangan program:

| Teknologi/Library | Kegunaan |
|---|---|
| Python 3.10.6 | Bahasa pemrograman |
| PyTorch | Implementasi model deep learning |
| Torchvision | Arsitektur pretrained dan transformasi citra |
| NumPy | Pengolahan data numerik |
| Pandas | Pengolahan dan penyimpanan data hasil evaluasi |
| Matplotlib | Visualisasi hasil evaluasi |
| Seaborn | Visualisasi confusion matrix |
| Scikit-learn | Perhitungan metrik evaluasi |
| Pillow | Membaca dan memproses gambar |

## 8. Cara Instalasi dan Menjalankan Program

### 8.1 Persiapan Lingkungan

Pastikan Python telah terpasang dan proyek sudah dibuka melalui Visual Studio Code.

Buka terminal PowerShell pada folder utama proyek.

Aktifkan virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 8.2 Instalasi Library

Jika library belum terpasang, jalankan:

```powershell
python -m pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn pillow tqdm
```

### 8.3 Menjalankan Program Utama

Jalankan perintah berikut dari folder utama proyek:

```powershell
python src/main.py
```

Program akan menampilkan menu utama:

```text
============================================================
KLASIFIKASI ALFABET BAHASA ISYARAT INDONESIA
PERBANDINGAN INCEPTIONV3 DAN VISION TRANSFORMER
============================================================
1. Cek status file proyek
2. Prediksi gambar SIBI
3. Evaluasi ulang kedua model
4. Jalankan pipeline lengkap
0. Keluar

Pilih menu:
```

### 8.4 Fungsi Menu Program

**Menu 1 - Cek Status File Proyek**

Digunakan untuk memeriksa ketersediaan file utama yang diperlukan program, seperti fitur hasil ekstraksi, model classifier, dan hasil perbandingan evaluasi.

**Menu 2 - Prediksi Gambar SIBI**

Digunakan untuk melakukan klasifikasi terhadap gambar alfabet SIBI yang dimasukkan pengguna.

Contoh nama gambar:

```text
foto_saya_C.jpg
```

Gambar dapat dimasukkan menggunakan nama file atau lokasi file sesuai direktori kerja program.

Program akan menampilkan hasil prediksi dari InceptionV3 dan Vision Transformer beserta nilai confidence masing-masing model.

**Menu 3 - Evaluasi Ulang Kedua Model**

Digunakan untuk menjalankan kembali evaluasi terhadap kedua model menggunakan fitur data testing yang telah disimpan.

Hasil evaluasi meliputi:
- Accuracy
- Precision Macro
- Recall Macro
- F1-score Macro
- Classification report
- Confusion matrix
- File perbandingan hasil pengujian

**Menu 4 - Jalankan Pipeline Lengkap**

Digunakan untuk menjalankan kembali tahapan utama penelitian, mulai dari ekstraksi fitur, pelatihan classifier, hingga evaluasi model.

Proses ini membutuhkan waktu pemrosesan lebih lama karena ekstraksi fitur dilakukan kembali menggunakan kedua model.

**Menu 0 - Keluar**

Digunakan untuk mengakhiri program.

## 9. Hasil Implementasi dan Evaluasi

### 9.1 Hasil Pelatihan

Berdasarkan proses pelatihan yang telah dilakukan, diperoleh hasil validasi terbaik sebagai berikut:

| Model | Best Epoch | Validation Accuracy |
|---|---:|---:|
| InceptionV3 | 30 | 75,69% |
| Vision Transformer | 19 | 87,36% |

Hasil validation accuracy digunakan untuk memantau proses pelatihan dan menentukan checkpoint terbaik dari masing-masing model.

### 9.2 Hasil Pengujian

Pengujian dilakukan terhadap 360 gambar testing yang terdiri dari 24 kelas alfabet SIBI.

Hasil pengujian kedua model adalah:

| Metrik | InceptionV3 | Vision Transformer |
|---|---:|---:|
| Accuracy | 77,78% | 81,39% |
| Precision Macro | 78,71% | 81,44% |
| Recall Macro | 77,78% | 81,39% |
| F1-score Macro | 77,61% | 81,07% |

### 9.3 Analisis Perbandingan

Berdasarkan hasil pengujian, Vision Transformer memperoleh accuracy sebesar 81,39%, sedangkan InceptionV3 memperoleh accuracy sebesar 77,78%.

Terdapat selisih accuracy sebesar 3,61 poin persentase yang menunjukkan bahwa Vision Transformer memberikan hasil lebih tinggi pada pengujian dataset yang digunakan.

Vision Transformer juga memperoleh nilai precision, recall, dan F1-score macro yang lebih tinggi dibandingkan InceptionV3.

Meskipun demikian, kedua model masih mengalami kesalahan klasifikasi pada beberapa kelas alfabet. Hal tersebut dapat diamati melalui confusion matrix dan classification report.

Hasil ini menunjukkan bahwa performa model dapat berbeda pada setiap kelas alfabet dan tidak seluruh gambar dapat dikenali dengan benar.

### 9.4 Confusion Matrix

Confusion matrix digunakan untuk memperlihatkan perbandingan antara label sebenarnya dan label hasil prediksi model.

File hasil visualisasi disimpan pada:

```text
outputs/
└── plots/
    ├── inception_confusion_matrix.png
    └── vit_confusion_matrix.png
```

Pada confusion matrix, sumbu vertikal menunjukkan kelas sebenarnya (*True Label*), sedangkan sumbu horizontal menunjukkan kelas hasil prediksi (*Predicted Label*).

Nilai pada diagonal utama menunjukkan jumlah prediksi yang benar. Nilai di luar diagonal menunjukkan kesalahan klasifikasi.

### 9.5 File Hasil Evaluasi

Hasil evaluasi disimpan dalam folder:

```text
outputs/metrics/
├── inception_report.txt
├── vit_report.txt
├── inception_predictions.csv
├── vit_predictions.csv
└── perbandingan_test.csv
```

Riwayat pelatihan disimpan dalam:

```text
outputs/logs/
├── inception_history.csv
└── vit_history.csv
```

## 10. Hasil Keluaran Program

Program menghasilkan beberapa jenis file keluaran.

### A. Hasil Ekstraksi Fitur

Disimpan pada `outputs/features/`:

- `inception_train.pt`
- `inception_val.pt`
- `inception_test.pt`
- `vit_train.pt`
- `vit_val.pt`
- `vit_test.pt`

### B. Model Hasil Pelatihan

Disimpan pada `outputs/models/`:

- `inception_classifier.pth`
- `vit_classifier.pth`

### C. Hasil Evaluasi

Disimpan pada `outputs/metrics/`:

- `inception_report.txt`
- `vit_report.txt`
- `inception_predictions.csv`
- `vit_predictions.csv`
- `perbandingan_test.csv`

### D. Visualisasi

Disimpan pada `outputs/plots/`:

- `inception_confusion_matrix.png`
- `vit_confusion_matrix.png`

### E. Riwayat Pelatihan

Disimpan pada `outputs/logs/`:

- `inception_history.csv`
- `vit_history.csv`

## 11. Batasan Implementasi Program

Implementasi program memiliki beberapa batasan:

1. Klasifikasi hanya mencakup 24 kelas alfabet SIBI yang tersedia dalam dataset, yaitu A sampai Y dengan pengecualian huruf J.
2. Program mengklasifikasikan citra alfabet statis dan belum melakukan pengenalan gerakan atau bahasa isyarat secara berkelanjutan.
3. Model menggunakan bobot pretrained ImageNet sebagai ekstraktor fitur, sedangkan pelatihan dilakukan pada linear classifier.
4. Pengujian utama dilakukan menggunakan dataset testing yang telah disiapkan.
5. Prediksi gambar dari luar dataset dapat menghasilkan keluaran berbeda karena variasi sudut pengambilan gambar, pencahayaan, latar belakang, dan posisi tangan.
6. Program belum dikembangkan menjadi aplikasi mobile atau sistem penerjemah bahasa isyarat secara real-time.

## 12. Kesimpulan Implementasi

Berdasarkan implementasi dan pengujian yang telah dilakukan, InceptionV3 dan Vision Transformer berhasil digunakan untuk melakukan klasifikasi citra alfabet Bahasa Isyarat Indonesia.

Vision Transformer memperoleh accuracy sebesar 81,39%, sedangkan InceptionV3 memperoleh accuracy sebesar 77,78%.

Pada dataset dan skenario pengujian yang digunakan, Vision Transformer menunjukkan hasil yang lebih tinggi pada seluruh metrik evaluasi, yaitu accuracy, precision macro, recall macro, dan F1-score macro.

Dengan demikian, implementasi program ini berhasil mendukung penelitian perbandingan metode InceptionV3 dan Vision Transformer dalam klasifikasi citra alfabet SIBI.

---

**Catatan:** README ini merupakan dokumentasi implementasi program pendukung penelitian. Pembahasan latar belakang, rumusan masalah, tujuan penelitian, manfaat penelitian, dan batasan masalah secara akademik disajikan dalam dokumen Bab I laporan penelitian.