# Kenali Bunga di Hutan Kampus

Aplikasi web untuk mengenali **7 jenis bunga** di hutan kampus dari foto mahkotanya, lalu menampilkan informasi edukatif tentang bunga tersebut. Proyek ini dibuat untuk mata kuliah **Kecerdasan Artifisial dan Analisis Big Data**, Program Studi Teknik Elektro, Universitas Negeri Surabaya (UNESA).

**Demo:** https://klasifikasi-bunga-kampus.streamlit.app

## Latar Belakang

Di hutan kampus banyak tanaman berbunga, tetapi jarang ada label nama. Mahasiswa dan pengunjung sulit mengetahui nama bunga, nama ilmiahnya, atau manfaatnya. Proyek ini membantu mengenali bunga dari foto dan menyajikan penjelasan yang mudah dipahami.

## Tujuan

- Mengenali jenis bunga dari foto mahkota dengan *Convolutional Neural Network* (CNN).
- Membandingkan empat arsitektur CNN untuk memilih model terbaik.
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

## Sumber Dataset per Kelas

| Kelas | Sumber |
|---|---|
| Bougenville | https://www.kaggle.com/datasets/aksha05/flower-image-dataset?select=flowers |
| Kembang Sepatu | https://www.kaggle.com/datasets/bogdancretu/flower299 |
| Soka | https://www.kaggle.com/datasets/bogdancretu/flower299 |
| Melati Jepang | https://www.inaturalist.org/taxa/1378512-Pseuderanthemum-maculatum |
| Kencana Ungu | https://www.gbif.org/occurrence/search?occurrenceStatus=DETECTED&taxonKey=4TNKD&publishingOrg=da86174a-a605-43a4-a5e8-53d484152cd3&mediaType=StillImage |
| Tabebuya | https://www.gbif.org/occurrence/search?occurrenceStatus=DETECTED&taxonKey=549MF&mediaType=StillImage&publishingOrg=da86174a-a605-43a4-a5e8-53d484152cd3 |
| Flamboyan | https://www.gbif.org/occurrence/search?occurrenceStatus=DETECTED&taxonKey=34H4K&publishingOrg=da86174a-a605-43a4-a5e8-53d484152cd3&mediaType=StillImage |

Dataset lengkap tidak disertakan di repositori karena ukurannya besar. Untuk menjalankan ulang training, unduh foto dari setiap sumber dan letakkan di folder `dataset_raw/` sesuai nama kelasnya.
## Sumber Data

- **Roboflow dan iNaturalist**, hanya gambar dengan lisensi Creative Commons.
- **Dokumentasi kelompok** dari lingkungan hutan kampus.
- Pembagian data: 70% latih, 15% validasi, 15% uji, dengan `seed = 42`.

Dataset tidak disertakan di repositori karena ukurannya besar.

## Arsitektur Sistem

Sistem terdiri dari enam tahap:

1. **Pengumpulan data:** foto dari sumber terbuka dan dokumentasi kelompok.
2. **Pra-proses data:** konversi format, pengubahan ukuran ke 224×224 piksel, dan pembagian data.
3. **Training model:** perbandingan empat arsitektur CNN dengan transfer learning.
4. **Evaluasi:** akurasi, precision, recall, F1-score macro, confusion matrix, dan penentuan ambang keyakinan.
5. **Knowledge base:** informasi edukatif dalam format JSON, dicari berdasarkan nama kelas hasil prediksi.
6. **Aplikasi web:** antarmuka Streamlit untuk mengunggah foto atau menggunakan kamera.

```mermaid
flowchart TB
    subgraph TRAIN[Tahap training di notebook]
        direction LR
        D1[Dataset dataset_raw: 7 folder kelas] --> D2[Pembagian data 70/15/15]
        D2 --> D3[Augmentasi hanya data latih]
        D3 --> D4[Basis EfficientNetB0 dengan bobot ImageNet, dibekukan]
        D4 --> D5[GlobalAveragePooling, Dropout 0.3, Dense 7 softmax]
        D5 --> D6[Adam lr 1e-3, EarlyStopping]
        D6 --> D7[File model: model_bunga.keras]
    end

    subgraph INFER[Tahap inferensi di aplikasi Streamlit]
        direction LR
        I1[Foto dari upload atau kamera] --> I2[Ubah ke RGB 224 x 224]
        I2 --> I3[Prediksi CNN]
        I3 --> I4{Keyakinan >= AMBANG?}
        I4 -- ya --> I5[File knowledge base: knowledge_base.json]
        I5 --> I6[Tampilan 5 tab informasi]
        I4 -- tidak --> I7[Bunga belum dikenali]
    end

    D7 -.-> I3
```

Pemisahan ini disengaja. CNN hanya dipakai untuk mengenali jenis bunga. Informasi tentang struktur dan manfaat diambil dari knowledge base, sehingga isinya bisa diperiksa dan diperbarui tanpa melatih ulang model.

## Model

- **Model terpilih:** EfficientNetB0 dengan transfer learning dan bobot awal dari ImageNet.
- **Pembanding:** DenseNet121, MobileNetV2, dan ResNet50V2.
- **Struktur model:** basis EfficientNetB0 yang dibekukan → GlobalAveragePooling2D → Dropout (0,3) → Dense 7 neuron dengan softmax.
- **Augmentasi data latih:** flip horizontal, rotasi 0,15, zoom 0,15, dan kontras 0,1. Augmentasi warna tidak dipakai karena warna merupakan ciri penting bunga.
- **Hyperparameter:** input 224×224, batch 16, optimizer Adam (learning rate 1e-3), loss sparse categorical crossentropy, maksimal 20 epoch, early stopping (patience 5), dan pemulihan bobot terbaik.
- **Pemilihan model:** berdasarkan F1-score macro pada data uji, lalu akurasi.

### Hasil Evaluasi

| Peringkat | Model | Akurasi | Precision | Recall | F1-score macro | Epoch | Waktu training (detik) | Ukuran (MB) |
|---|---|---|---|---|---|---|---|---|
| 1 | EfficientNetB0 (terpilih) | 98,4% | 0,980 | 0,981 | 0,980 | 20 | 1165 | 17,2 |
| 2 | DenseNet121 | 97,7% | 0,975 | 0,965 | 0,970 | 20 | 1872 | 29,8 |
| 3 | MobileNetV2 | 96,6% | 0,951 | 0,964 | 0,956 | 20 | 796 | 9,7 |
| 4 | ResNet50V2 | 95,6% | 0,952 | 0,946 | 0,948 | 20 | 1437 | 95,1 |

Pemilihan model dilakukan berdasarkan F1-score macro, lalu akurasi. EfficientNetB0 unggul di kedua metrik tersebut dan ukuran filenya paling kecil di antara model dengan performa tinggi.

Ambang keyakinan (AMBANG) ditentukan dari histogram keyakinan pada data uji. Nilai usulan dari notebook adalah **0,50**. Pada data uji, keyakinan prediksi benar minimal 49% dan keyakinan prediksi salah maksimal 76%, sehingga sebagian prediksi salah masih bisa melewati ambang ini.

## Knowledge Base

File `knowledge_base.json` berisi satu entri untuk setiap jenis bunga, dengan kolom:

`nama_lokal`, `nama_ilmiah`, `famili`, `asal`, `deskripsi_morfologi`, `struktur_mahkota`, `struktur_bunga`, `ciri_pembeda`, `spesies_varietas`, `manfaat`, `manfaat_edukatif`, `fakta_menarik`, dan `sumber`.

Klaim manfaat diambil dari penelitian laboratorium, hewan, atau tradisional, dan sumbernya dicantumkan di kolom `sumber`. Sebagian besar belum diuji pada manusia, sehingga aplikasi menampilkan peringatan bahwa informasi tersebut bersifat edukatif dan bukan anjuran pengobatan.

## Struktur Repositori

| Berkas | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit: memuat model, melakukan prediksi, dan menampilkan informasi |
| `model_bunga.keras` | Model EfficientNetB0 hasil training (±16,4 MB) |
| `class_names.json` | Daftar nama kelas sesuai urutan output model |
| `knowledge_base.json` | Informasi edukatif untuk setiap bunga |
| `requirements.txt` | Daftar library untuk menjalankan aplikasi |
| `README.md` | Dokumentasi proyek |

## Cara Menjalankan Aplikasi di Komputer Lokal

```bash
git clone https://github.com/nadia-hh64/Klasifikasi-6-Bunga-Hutan-Kampus.git
cd Klasifikasi-6-Bunga-Hutan-Kampus
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka di `http://localhost:8501`.

## Menjalankan Notebook Training

Notebook `perbandingan_model.ipynb` memerlukan library tambahan yang tidak ada di `requirements.txt`:

```bash
pip install scikit-learn matplotlib pillow-heif
```

## Teknologi

- **Bahasa:** Python 3.12
- **Deep learning:** TensorFlow 2.21.0 dan Keras
- **Antarmuka:** Streamlit
- **Pengolahan gambar dan data:** Pillow, NumPy
- **Evaluasi dan visualisasi (notebook):** scikit-learn, Matplotlib
- **Deployment:** Streamlit Community Cloud

## Keterbatasan

- Sistem hanya mengenali 7 jenis bunga. Foto bunga lain bisa ditolak jika keyakinannya rendah, tetapi bisa juga salah dikenali sebagai salah satu dari tujuh jenis tersebut.
- Akurasi bergantung pada foto yang jelas dan pencahayaan yang cukup.
- Jarak pengambilan foto yang optimal belum diuji secara sistematis. Disarankan memotret mahkota dari dekat.
- Informasi manfaat masih terbatas pada penelitian awal dan belum diuji pada manusia.

## Referensi

- Kaushik, D. dkk. (2023). *Journal of Agriculture and Food Research*, 12, 100570.
- Bala, R. dkk. (2022). *International Journal of Health Sciences*, 6(S3), 5165–5193. https://doi.org/10.53730/ijhs.v6nS3.7050
- Baliga, M. S. & Kurian, P. J. (2012). *Chinese Journal of Integrative Medicine*, 18(1), 72–79. https://doi.org/10.1007/s11655-011-0881-3
- Sheela, S. M. & Vimala, J. R. (2021). *Oriental Journal of Chemistry*, 37(4), 984–990. https://doi.org/10.13005/ojc/370428
- Kanwal, S. dkk. (2024). *Saudi Pharmaceutical Journal*, 32(2), 101939.
- Jiménez-González, F. J. dkk. (2018). *Pharmacognosy Magazine*, 14(55s), S25–S31. https://doi.org/10.4103/pm.pm_624_17
- Solomon, S. dkk. (2016). *Journal of Bioscience and Applied Research*, 2(9), 621–625. https://doi.org/10.21608/jbaar.2016.109003
- POWO – Plants of the World Online, Kew. https://powo.science.kew.org
