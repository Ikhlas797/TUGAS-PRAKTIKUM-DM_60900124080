# Laporan Singkat Pengujian - Praktikum Model Deployment

## 1. Dataset dan pemodelan
- Dataset: `day.csv`
- Jumlah data: 731 baris, 16 kolom.
- Target regresi: `cnt` (total penyewaan sepeda per hari).
- Fitur input: season, yr, mnth, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed.
- Jumlah input aplikasi: 11 (memenuhi minimal 5 input).
- Pembagian data: 80% data latih (584 baris) dan 20% data uji (147 baris), `random_state=42`.
- Algoritma: Linear Regression.
- Preprocessing: imputasi median untuk numerik, imputasi modus untuk kategorikal, One-Hot Encoding kategorikal, dan StandardScaler numerik.
- Seluruh preprocessing dan model disimpan sebagai satu pipeline dengan Joblib.

**Pencegahan target leakage:** kolom `casual` dan `registered` tidak dipakai sebagai fitur karena secara definisi keduanya merupakan komponen dari `cnt`. Kolom identitas/tanggal `instant` dan `dteday` juga tidak digunakan sebagai input model.

## 2. Evaluasi model
| Metrik | Hasil |
|---|---:|
| MAE | 583.02 |
| RMSE | 796.46 |
| R² | 0.8418 |

## 3. Lima skenario pengujian
Skenario di bawah menggunakan lima baris dari data uji yang tidak digunakan saat fitting model. Nilai aktual digunakan hanya untuk membandingkan hasil prediksi dalam laporan pengujian.

| Skenario   | Input                                                                                                                          |   Aktual (cnt) |   Prediksi (cnt) |   Absolut Error |
|:-----------|:-------------------------------------------------------------------------------------------------------------------------------|---------------:|-----------------:|----------------:|
| Uji 1      | season=4; yr=1; mnth=12; holiday=0; weekday=2; workingday=1; weathersit=1; temp=0.476; atemp=0.469; hum=0.734; windspeed=0.174 |           6606 |             5922 |          683.79 |
| Uji 2      | season=1; yr=0; mnth=2; holiday=0; weekday=4; workingday=1; weathersit=1; temp=0.187; atemp=0.178; hum=0.438; windspeed=0.278  |           1550 |             1350 |          199.62 |
| Uji 3      | season=4; yr=0; mnth=10; holiday=0; weekday=5; workingday=1; weathersit=2; temp=0.331; atemp=0.319; hum=0.586; windspeed=0.229 |           3747 |             3508 |          238.84 |
| Uji 4      | season=2; yr=1; mnth=4; holiday=0; weekday=0; workingday=0; weathersit=2; temp=0.426; atemp=0.417; hum=0.676; windspeed=0.172  |           6041 |             4717 |         1324.07 |
| Uji 5      | season=4; yr=1; mnth=9; holiday=0; weekday=2; workingday=1; weathersit=1; temp=0.550; atemp=0.544; hum=0.570; windspeed=0.236  |           7538 |             7412 |          125.56 |

## 4. Pemeriksaan aplikasi
- Model dimuat menggunakan `@st.cache_resource`.
- Input aplikasi terdiri dari 11 atribut yang digunakan saat pemodelan.
- Input kategorikal menggunakan `selectbox`/`radio`; input numerik menggunakan `number_input` dengan batas 0 sampai 1 sesuai skala dataset.
- Penanganan error disediakan untuk file model yang tidak ditemukan dan kegagalan prediksi.
- Aplikasi menampilkan hasil prediksi dan visualisasi batang atribut cuaca/suhu.
- Informasi algoritma, dataset, target, fitur, dan preprocessing tersedia pada bagian informasi model.

## 5. Versi library
| Library | Versi |
|---|---|
| Python | 3.13.5 (lingkungan pembuatan) |
| pandas | 2.2.3 |
| NumPy | 2.3.5 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |

Versi Python pada Streamlit Community Cloud perlu disesuaikan dengan versi yang kompatibel dengan library tersebut.

## 6. GitHub dan deployment
Unggah `app.py`, `model_bike_sharing_pipeline.pkl`, `requirements.txt`, dan `README.md` ke root repository GitHub publik. Pada Streamlit Community Cloud pilih repository, branch `main`, dan main file `app.py`.

**Status:** berkas proyek dan model telah disiapkan serta model diuji secara lokal melalui lima sampel holdout. Tautan GitHub, URL Streamlit, dan tangkapan layar pengujian online harus diisi setelah pemilik akun melakukan push dan deployment. Dokumen ini tidak mengklaim deployment online telah dilakukan.
