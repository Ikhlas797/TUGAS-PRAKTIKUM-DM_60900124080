# Prediksi Penyewaan Sepeda Harian

Aplikasi Streamlit untuk memprediksi total penyewaan sepeda harian (`cnt`) menggunakan dataset `day.csv` dan algoritma Linear Regression.

## Berkas
- `app.py`: aplikasi Streamlit.
- `model_bike_sharing_pipeline.pkl`: pipeline preprocessing dan model hasil pelatihan.
- `requirements.txt`: dependensi dan versi library.
- `laporan_pengujian.md`: ringkasan pemodelan, evaluasi, dan lima skenario pengujian.

## Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Buat repository GitHub publik.
2. Unggah `app.py`, `model_bike_sharing_pipeline.pkl`, `requirements.txt`, dan `README.md` ke root repository.
3. Buka https://share.streamlit.io dan masuk menggunakan GitHub.
4. Pilih **Create app**, repository, branch `main`, dan main file `app.py`.
5. Deploy. Setelah aplikasi berhasil berjalan, lakukan lima pengujian melalui URL aplikasi dan ambil tangkapan layar untuk laporan.

## Detail model
- Dataset: Bike Sharing `day.csv` (731 baris).
- Target: `cnt`.
- Fitur: season, yr, mnth, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed.
- Algoritma: Linear Regression.
- Preprocessing: imputasi, One-Hot Encoding, StandardScaler.
- Model dan preprocessing disimpan bersama dalam satu pipeline Joblib.

Kolom `casual` dan `registered` sengaja tidak dipakai sebagai prediktor karena merupakan bagian pembentuk `cnt` dan berpotensi menyebabkan target leakage.
