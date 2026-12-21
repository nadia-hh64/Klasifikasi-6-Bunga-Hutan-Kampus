Aplikasi web untuk mengenali **7 jenis bunga** di hutan kampus dari foto mahkotanya, lalu menampilkan informasi edukatif tentang bunga tersebut. Proyek ini dibuat untuk mata kuliah **Kecerdasan Artifisial dan Analisis Big Data**, Program Studi Teknik Elektro, Universitas Negeri Surabaya (UNESA).

**Demo:** https://klasifikasi-bunga-kampus.streamlit.app

## Latar Belakang

Di hutan kampus banyak tanaman berbunga, tetapi jarang ada label nama. Mahasiswa dan pengunjung sulit mengetahui nama bunga, nama ilmiahnya, atau manfaatnya. Proyek ini membantu mengenali bunga dari foto dan menyajikan penjelasan yang mudah dipahami.

## Tujuan

- Mengenali jenis bunga dari foto mahkota dengan model *Convolutional Neural Network* (CNN).
- Membandingkan beberapa arsitektur CNN untuk memilih model yang paling baik.
- Menyajikan informasi edukatif (nama ilmiah, struktur bunga, ciri pembeda, varietas, dan manfaat) berdasarkan sumber ilmiah.

## Bunga yang Dikenali

| Nama lokal | Nama ilmiah | Famili |
|---|---|---|
| Bougenville | *Bougainvillea* spp. | Nyctaginaceae |
| Kembang Sepatu | *Hibiscus rosa-sinensis* | Malvaceae |
| Soka | *Ixora coccinea* | Rubiaceae |
| Melati Jepang | *Pseuderanthemum reticulatum* | Acanthaceae |
| Kencana Ungu | *Ruellia simplex* | Acanthaceae |
| Tabebuya | *Tabebuia* / *Handroanthus* spp. | Bignoniaceae |
| Flamboyan | *Delonix regia* | Fabaceae |

## Sumber Data

- **Foto dari Roboflow dan iNaturalist** dengan lisensi terbuka (hanya gambar berlisensi Creative Commons yang diunduh).
- **Foto dokumentasi kelompok** dari lingkungan hutan kampus.
- Jumlah foto per kelas: [ISI]
- Pembagian data: 70% latih, 15% validasi, 15% uji, dengan `seed = 42`.

Dataset tidak disertakan di repositori ini karena ukurannya besar.

## Arsitektur Sistem

Sistem terdiri dari enam tahap:

1. **Pengumpulan data:** foto dari sumber terbuka dan dokumentasi kelompok.
2. **Pra-proses data:** konversi format, pengubahan ukuran ke 224×224 piksel, dan pembagian data.
3. **Training model:** perbandingan empat arsitektur CNN dengan transfer learning.
4. **Evaluasi:** akurasi, precision, recall, F1-score macro, confusion matrix, dan penentuan ambang keyakinan.
5. **Knowledge base:** informasi edukatif dalam format JSON, dicari berdasarkan nama kelas hasil prediksi.
6. **Aplikasi web:** antarmuka Streamlit untuk mengunggah foto atau menggunakan kamera.

```mermaid
flowchart LR
    A[Foto mahkota bunga] --> B[Pra-proses<br/>224 x 224 piksel]
    B --> C[model_bunga.keras<br/>EfficientNetB0]
    C --> D{Keyakinan >= AMBANG?}
    D -- ya --> E[knowledge_base.json]
    E --> F[Tampilan Streamlit<br/>5 tab informasi]
    D -- tidak --> G[Bunga belum dikenali]
```

Pemisahan ini disengaja. CNN hanya dipakai untuk mengenali jenis bunga. Informasi tentang struktur dan manfaat diambil dari knowledge base, sehingga isinya tetap bisa diperiksa dan diperbarui tanpa melatih ulang model.

## Model

- **Model terpilih:** EfficientNetB0 dengan transfer learning, bobot awal dari ImageNet.
- **Pembanding:** MobileNetV2, ResNet50V2, DenseNet121.
- **Struktur model:** basis EfficientNetB0 yang dibekukan → GlobalAveragePooling2D → Dropout (0,3) → Dense 7 neuron dengan softmax.
- **Augmentasi data latih:** flip horizontal, rotasi 0,15, zoom 0,15, dan kontras 0,1. Augmentasi warna tidak dipakai karena warna merupakan ciri penting bunga.
- **Hyperparameter:** ukuran input 224×224, batch 16, optimizer Adam (learning rate 1e-3), loss sparse categorical crossentropy, maksimal 20 epoch, dengan early stopping (patience 5) dan pemulihan bobot terbaik.
- **Pemilihan model:** berdasarkan F1-score macro pada data uji, lalu akurasi.

### Hasil Evaluasi

| Peringkat | Model | Akurasi | Precision | Recall | F1-score macro | Epoch | Waktu training (detik) | Ukuran (MB) |
|---|---|---|---|---|---|---|---|---|
| 1 | EfficientNetB0 (terpilih) | 98,4% | 0,980 | 0,981 | 0,980 | 20 | 1165 | 17,2 |
| 2 | DenseNet121 | 97,7% | 0,975 | 0,965 | 0,970 | 20 | 1872 | 29,8 |
| 3 | MobileNetV2 | 96,6% | 0,951 | 0,964 | 0,956 | 20 | 796 | 9,7 |
| 4 | ResNet50V2 | 95,6% | 0,952 | 0,946 | 0,948 | 20 | 1437 | 95,1 |

Pemilihan model dilakukan berdasarkan F1-score macro, lalu akurasi. EfficientNetB0 unggul di kedua metrik tersebut dan ukuran filenya paling kecil di antara model dengan performa tinggi.
Ambang keyakinan (AMBANG) ditentukan dari histogram keyakinan pada data uji: 0.5.

## Knowledge Base

File `knowledge_base.json` berisi satu entri
