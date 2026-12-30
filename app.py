import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Prediksi Penyewaan Sepeda", page_icon="🚲", layout="wide")

MODEL_PATH = Path(__file__).parent / "model_bike_sharing_pipeline.pkl"

@st.cache_resource
def load_model(path):
    return joblib.load(path)

st.title("🚲 Prediksi Jumlah Penyewaan Sepeda Harian")
st.write(
    "Aplikasi memperkirakan total penyewaan sepeda harian (`cnt`) berdasarkan "
    "informasi kalender, cuaca, dan kondisi suhu."
)
st.caption("Model: Linear Regression | Dataset: Bike Sharing Day (day.csv)")

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error("File model_bike_sharing_pipeline.pkl tidak ditemukan. Pastikan file berada satu folder dengan ipk_app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Model gagal dimuat: {exc}")
    st.stop()

st.subheader("Masukkan atribut prediksi")
left, right = st.columns(2)

with left:
    season = st.selectbox("Musim (season)", [1, 2, 3, 4], format_func=lambda x: {
        1: "1 - Semi", 2: "2 - Panas", 3: "3 - Gugur", 4: "4 - Dingin"
    }[x])
    yr = st.selectbox("Tahun (yr)", [0, 1], format_func=lambda x: "0 - 2011" if x == 0 else "1 - 2012")
    mnth = st.selectbox("Bulan (mnth)", list(range(1, 13)))
    holiday = st.radio("Hari libur (holiday)", [0, 1], format_func=lambda x: "Tidak" if x == 0 else "Ya", horizontal=True)
    weekday = st.selectbox("Hari dalam minggu (weekday)", list(range(7)), format_func=lambda x: [
        "Minggu (0)", "Senin (1)", "Selasa (2)", "Rabu (3)",
        "Kamis (4)", "Jumat (5)", "Sabtu (6)"
    ][x])
    workingday = st.radio("Hari kerja (workingday)", [0, 1], format_func=lambda x: "Bukan hari kerja" if x == 0 else "Hari kerja", horizontal=True)

with right:
    weathersit = st.selectbox("Kondisi cuaca (weathersit)", [1, 2, 3, 4], format_func=lambda x: {
        1: "1 - Cerah / sedikit berawan",
        2: "2 - Berkabut / berawan",
        3: "3 - Hujan ringan / salju ringan",
        4: "4 - Hujan lebat / cuaca ekstrem"
    }[x])
    temp = st.number_input("Suhu ternormalisasi (temp)", min_value=0.0, max_value=1.0, value=0.50, step=0.01)
    atemp = st.number_input("Suhu terasa ternormalisasi (atemp)", min_value=0.0, max_value=1.0, value=0.48, step=0.01)
    hum = st.number_input("Kelembapan ternormalisasi (hum)", min_value=0.0, max_value=1.0, value=0.60, step=0.01)
    windspeed = st.number_input("Kecepatan angin ternormalisasi (windspeed)", min_value=0.0, max_value=1.0, value=0.20, step=0.01)

if st.button("Prediksi jumlah penyewaan", type="primary", use_container_width=True):
    values = {
        "season": season, "yr": yr, "mnth": mnth, "holiday": holiday,
        "weekday": weekday, "workingday": workingday, "weathersit": weathersit,
        "temp": temp, "atemp": atemp, "hum": hum, "windspeed": windspeed
    }
    try:
        input_df = pd.DataFrame([values])
        prediction = float(model.predict(input_df)[0])
        prediction = max(0.0, prediction)
        st.subheader("Hasil prediksi")
        st.metric("Estimasi total penyewaan sepeda", f"{prediction:,.0f} sepeda")
        st.info("Prediksi merupakan estimasi model berdasarkan pola data historis, bukan jumlah aktual.")
        st.bar_chart(pd.DataFrame({"Nilai": [temp, atemp, hum, windspeed]},
                                  index=["Suhu", "Suhu terasa", "Kelembapan", "Kecepatan angin"]))
    except Exception as exc:
        st.error(f"Prediksi gagal dilakukan: {exc}")


st.divider()
st.subheader("Evaluasi Model")

st.write(
    "Evaluasi dilakukan menggunakan 147 data Testing yang tidak digunakan "
    "saat pelatihan model."
)

metric1, metric2, metric3 = st.columns(3)
metric1.metric("MAE", "583,02")
metric2.metric("RMSE", "796,46")
metric3.metric("R² Score", "0,8418")

train_col, test_col = st.columns(2)
train_col.metric("Data Training", "584")
test_col.metric("Data Testing", "147")

with st.expander("Interpretasi hasil evaluasi"):
    st.markdown("""
    - **MAE 583,02:** rata-rata selisih absolut antara prediksi dan nilai aktual
      sekitar 583 peminjaman sepeda.
    - **RMSE 796,46:** ukuran kesalahan prediksi yang memberi penalti lebih besar
      terhadap kesalahan yang besar.
    - **R² Score 0,8418:** model dapat menjelaskan sekitar 84,18% variasi jumlah
      peminjaman sepeda pada data Testing.

    Nilai MAE dan RMSE yang lebih kecil umumnya lebih baik jika dibandingkan
    pada target dan skala data yang sama. Nilai R² yang semakin mendekati 1
    menunjukkan kemampuan model menjelaskan variasi target yang semakin tinggi.
    """)

with st.expander("Informasi model dan dataset"):
    st.markdown("""
    - **Algoritma:** Linear Regression.
    - **Dataset:** `day.csv` (Bike Sharing Dataset).
    - **Target:** `cnt` (total penyewaan sepeda harian).
    - **Fitur:** 7 atribut kategorikal dan 4 atribut numerik.
    - **Preprocessing:** imputasi nilai kosong, One-Hot Encoding untuk atribut kategorikal,
      dan StandardScaler untuk atribut numerik.
    - **Catatan:** `casual` dan `registered` tidak digunakan sebagai fitur karena keduanya
      merupakan komponen pembentuk target `cnt` dan dapat menyebabkan target leakage.
    """)
    st.write("Evaluasi model dilakukan pada data uji terpisah. Lihat `laporan_pengujian.md` untuk hasil metrik dan lima skenario uji.")
