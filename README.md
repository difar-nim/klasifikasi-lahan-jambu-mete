# Klasifikasi Kesesuaian Lahan Pertanian untuk Jambu Mete di Sulawesi Tenggara Menggunakan Decision Tree, Random Forest, dan Forward Chaining dengan Certainty Factor

Repositori ini berisi kode sumber, dataset spasial-agroekologi bersih Sulawesi Tenggara, artefak model terlatih, serta aplikasi web interaktif untuk proyek akhir mata kuliah **Kecerdasan Buatan (EEA63032)**, Program Studi Teknik Informatika, Universitas Halu Oleo.

| Identitas | Keterangan |
| :--- | :--- |
| **Nama Mahasiswa** | Dino Fahri |
| **NIM** | E1E125007 |
| **Program Studi** | Teknik Informatika, Fakultas Teknik, Universitas Halu Oleo |
| **Dosen Pengampu** | Rizal Adi Saputra, S.T., M.Kom. |
| **Target Publikasi** | Jurnal Ilmu Komputer dan Agri-Informatika (JIKA) |
| **Lisensi Data & Kode** | CC BY 4.0 / MIT |

---

## 1. Ringkasan Sistem Hibrida

Sistem menggabungkan **pembelajaran mesin (*Machine Learning*)** dan **sistem pakar berbasis aturan (*AI Klasik*)** untuk mengevaluasi kesesuaian lahan budidaya jambu mete (*Anacardium occidentale* L.) ke dalam 4 kelas utama: **S1 (Sangat Sesuai)**, **S2 (Cukup Sesuai)**, **S3 (Sesuai Marginal)**, dan **N (Tidak Sesuai)**.

1. **Modul Machine Learning (13 Parameter Biofisik):**
   - Mengevaluasi parameter topografi (`elev_m`, `lereng_pct`), iklim & hidrologi (`suhu_wc_C`, `hujan_mm`, `bulan_basah`, `bulan_kering`, `rh_pct`), serta sifat kimia dan tekstur tanah (`ph`, `ktk_cmol`, `corg_pct`, `pasir_pct`, `debu_pct`, `liat_pct`).
   - Membandingkan dua algoritma: **Decision Tree** (`max_depth=8`, `min_samples_leaf=10`) dan **Random Forest** (`n_estimators=150`, `max_depth=12`, `min_samples_leaf=4`).
2. **Modul Inferensi Klasik — Forward Chaining & Certainty Factor (10 Aturan `R1`–`R10`):**
   - Mengevaluasi hasil klasifikasi utama *Random Forest* dan probabilitas keyakinannya terhadap 10 aturan agroklimat dan tanah pada modul [`app/engine.py`](app/engine.py).
   - Menghitung nilai keyakinan gabungan (*CF Combine* rumus MYCIN) untuk menetapkan sub-kelas faktor pembatas lahan beserta rekomendasi intervensi agronomi.

---

## 2. Basis Pengetahuan Aturan (`R1`–`R10`)

| Kode | Kondisi (*Antecedent*) | Fakta / Sub-Kelas | CF Pakar | Rekomendasi Tindakan |
| :---: | :--- | :---: | :---: | :--- |
| **R1** | `lereng_pct > 30%` | `pembatas_erosi_berat` | `0,92` | Risiko erosi & longsor tinggi; tidak disarankan untuk budidaya |
| **R2** | `15% < lereng_pct <= 30%` | `pembatas_erosi_sedang` | `0,85` | Terapkan konservasi mekanis (teras bangku/guludan searah kontur) |
| **R3** | `elev_m > 700 m` atau `suhu_wc_C < 22,5°C` | `pembatas_suhu_elevasi` | `0,90` | Suhu rendah/elevasi tinggi menghambat fase pembungaan jambu mete |
| **R4** | `ph < 5,0` | `pembatas_kemasaman` | `0,86` | Tanah bereaksi masam; aplikasikan kapur pertanian/dolomit |
| **R5** | `ktk_cmol < 14,0` atau `corg_pct < 2,8%` | `pembatas_hara_rendah` | `0,80` | Retensi & bahan organik rendah; tambahkan kompos/pupuk kandang |
| **R6** | `hujan_mm > 2350 mm` dan `bulan_kering == 0` | `pembatas_kelembaban_tinggi` | `0,84` | Kelembaban tinggi memicu penyakit jamur; atur jarak tanam & pangkas tajuk |
| **R7** | `kelas_ml == S1` tanpa faktor pembatas `R1`–`R6` | **S1** | `0,94` | Lahan sangat optimal; lakukan pemupukan NPK berimbang & pemeliharaan rutin |
| **R8** | `kelas_ml in (S2, S3)` dengan pembatas hara/kelembaban | **S2/S3-nr** | `0,88` | Tambahkan bahan organik (10–15 kg/lubang) & perbaiki sirkulasi tajuk |
| **R9** | `kelas_ml in (S2, S3)` dengan pembatas erosi/kemasaman | **S3-eh/oa** | `0,87` | Bangun terasering, tanam *cover crop*, dan berikan dolomit 1–2 ton/ha |
| **R10** | `kelas_ml == N` atau pembatas berat (`R1` / `R3`) | **N** | `0,95` | Tidak sesuai untuk jambu mete; alihkan untuk tanaman kehutanan/konservasi |

---

## 3. Ringkasan Hasil Pengujian (`n = 5.320` Titik Sampel)

Dataset [`dataset/sultra_jambumete_bersih.csv`](dataset/sultra_jambumete_bersih.csv) terdiri atas **5.320 titik sampel** daratan Sulawesi Tenggara hasil ekstraksi Google Earth Engine (SRTM, WorldClim, ERA5-Land, dan SoilGrids) yang telah dibersihkan dari titik perairan.

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | 5-Fold CV Accuracy | 5-Fold CV F1-Macro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** (13 Fitur) | 85,81% | 77,38% | 77,34% | 77,31% | 87,08% | 79,06% |
| **Random Forest** (13 Fitur) | **89,85%** | **83,82%** | **83,39%** | **83,59%** | **88,56%** | **81,31%** |

- **Model Utama Produksi:** **Random Forest** dipilih sebagai model utama pada mesin inferensi karena unggul pada seluruh metrik pengujian serta konsisten pada validasi silang *5-Fold Stratified Cross-Validation*.

---

## 4. Struktur Repositori & Cara Menjalankan Aplikasi

```text
klasifikasi-lahan-jambu-mete/
├── app/
│   ├── models/
│   │   ├── model_dt.joblib                  # Model terlatih Decision Tree
│   │   ├── model_rf.joblib                  # Model terlatih Random Forest
│   │   └── model_jambumete.json             # Metadata fitur & cadangan aturan pohon
│   ├── app.py                               # Antarmuka web interaktif (Streamlit)
│   ├── engine.py                            # Mesin inferensi hibrida (ML + Forward Chaining CF)
│   └── README.md                            # Panduan operasional & troubleshooting aplikasi
├── dataset/
│   └── sultra_jambumete_bersih.csv          # Dataset bersih 5.320 titik sampel Sultra
├── Proyek_Final_KB_Jambu_Mete_Sultra.ipynb  # Notebook pelatihan, evaluasi, & ekspor model
├── PERNYATAAN_PENGGUNAAN_AI.md              # Deklarasi transparansi penggunaan AI
├── requirements.txt                         # Daftar dependensi pustaka Python
└── .gitignore
